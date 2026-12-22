package org.bytedeco.edgellm.examples;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.bytedeco.edgellm.action.*;
import org.bytedeco.edgellm.backends.*;
import org.bytedeco.edgellm.builder.*;
import org.bytedeco.edgellm.common.*;
import org.bytedeco.edgellm.global.*;
import org.bytedeco.edgellm.kernels.*;
import org.bytedeco.edgellm.multimodal.*;
import org.bytedeco.edgellm.plugins.*;
import org.bytedeco.edgellm.profiling.*;
import org.bytedeco.edgellm.runtime.*;
import org.bytedeco.edgellm.sampler.*;
import org.bytedeco.edgellm.scheduler.*;
import org.bytedeco.edgellm.runtime.PleTable.Sample;
import org.bytedeco.edgellm.runtime.PleTable.ShardSource;
import org.bytedeco.edgellm.runtime.PleTable.Source;
import org.bytedeco.edgellm.runtime.PleTable.Shard;
import org.bytedeco.edgellm.runtime.PleTable.RowLocation;
import org.bytedeco.edgellm.runtime.SpecJumpGrafter.Limits;
import org.bytedeco.edgellm.runtime.EngineExecutor.BindingSnapshot;
import org.bytedeco.edgellm.runtime.PleCache.Miss;
import org.bytedeco.edgellm.runtime.KVCacheManager.Config;
import org.bytedeco.edgellm.runtime.JumpForwardCoordinator.Applied;
import org.bytedeco.edgellm.runtime.JumpForwardCoordinator.TreeWalkLimits;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest.FormattedRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest.Request;
import org.bytedeco.edgellm.runtime.CheckpointReader.TensorLocation;
import org.bytedeco.edgellm.runtime.CheckpointReader.View;
import org.bytedeco.edgellm.runtime.BoundedSwaKVPageManager.ExternalPageLifecycle;
import org.bytedeco.edgellm.runtime.BoundedSwaKVPageManager.BeginRequestResult;
import org.bytedeco.edgellm.runtime.PleRowStore.Stats;
import org.bytedeco.edgellm.runtime.Message.MessageContent;
import org.bytedeco.edgellm.runtime.Message.ToolCall;
import org.bytedeco.edgellm.runtime.CompactMediaReservation.Shape;
import org.bytedeco.edgellm.runtime.CompactMediaReservation.Sources;
import org.bytedeco.edgellm.runtime.ContextCacheCoordinator.AdmissionResult;
import org.bytedeco.edgellm.runtime.ContextCacheCoordinator.AdmitSequenceResult;
import org.bytedeco.edgellm.runtime.HybridCacheManager.AuxConvStateConfig;
import org.bytedeco.edgellm.runtime.HybridCacheManager.KVHeadDimGroupView;
import org.bytedeco.edgellm.runtime.HybridCacheManager.TreeKVCommitGroup;
import org.bytedeco.edgellm.kernels.XQALaunchParams.KVCache;
import org.bytedeco.edgellm.multimodal.CodePredictor.Binding;
import org.bytedeco.edgellm.multimodal.CodePredictor.FramePlan;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.TerminalOutcome;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.Progress;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.Released;
import org.bytedeco.edgellm.common.ChatTemplate.Options;
import org.bytedeco.edgellm.presets.*;
import static org.bytedeco.edgellm.global.Common.*;
import org.bytedeco.edgellm.runtime.PleRowStore.RequestLease;

/**
 * Minimal Qwen (GPT-2 style byte-level BPE) tokenizer implemented in pure
 * Java, reading {@code vocab.json} and {@code merges.txt}.
 *
 * <p>It also applies Qwen's ChatML template:
 * {@code <|im_start|>role\n ... <|im_end|>\n}.</p>
 *
 * <p>This is only used to build prompts for the benchmark; the runtime itself
 * tokenizes through the engine directory's tokenizer.json.</p>
 */
public final class QwenTokenizer {

    /** GPT-2 byte-level <-> unicode mapping. */
    private static final char[] BYTE_TO_CHAR = new char[256];
    private static final Map<Character, Integer> CHAR_TO_BYTE = new HashMap<>();

    /** token -> id, 含普通词表与特殊 token。 */
    private final Map<String, Integer> vocab = new HashMap<>();
    /** BPE merge 规则 -> 优先级 (越小越先合并)。 */
    private final Map<String, Integer> ranks = new HashMap<>();
    /** 特殊 token 文本 -> id。 */
    private final Map<String, Integer> specialTokens = new HashMap<>();

    static {
        List<Integer> bs = new ArrayList<>();
        for (int b = '!'; b <= '~'; b++) bs.add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.add(b);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n++;
            }
        }
        for (int i = 0; i < bs.size(); i++) {
            BYTE_TO_CHAR[bs.get(i)] = (char) (int) cs.get(i);
            CHAR_TO_BYTE.put((char) (int) cs.get(i), bs.get(i));
        }
    }

    /** Same pattern as Qwen's tokenizer.json pre-tokenizer. */
    private static final Pattern SPLIT = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");


    public QwenTokenizer(Path modelDir) throws IOException {
        Map<String, Integer> raw = QwenTokenizer.parseVocab(Files.readString(modelDir.resolve("vocab.json"), StandardCharsets.UTF_8));
        vocab.putAll(raw);

        List<String> lines = Files.readAllLines(modelDir.resolve("merges.txt"), StandardCharsets.UTF_8);
        int rank = 0;
        for (String line : lines) {
            if (line.isEmpty() || line.startsWith("#")) continue;
            ranks.put(line, rank++);
        }

        // Added tokens from tokenizer_config.json (e.g. <|im_start|>, <|im_end|>).
        String cfg = Files.readString(modelDir.resolve("tokenizer_config.json"), StandardCharsets.UTF_8);
        Matcher m = Pattern.compile(
                "\"added_tokens_decoder\"\\s*:\\s*\\{(.*?)\\}\\s*,\\s*\"", Pattern.DOTALL)
                .matcher(cfg);
        if (m.find()) {
            Matcher e = Pattern.compile("\"(\\d+)\"\\s*:\\s*\\{[^}]*?\"content\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)+)\"")
                    .matcher(m.group(1));
            while (e.find()) {
                specialTokens.put(unescapeJson(e.group(2)), Integer.parseInt(e.group(1)));
            }
        }
        specialTokens.putIfAbsent("<|endoftext|>", 151643);
        specialTokens.putIfAbsent("<|im_start|>", 151644);
        specialTokens.putIfAbsent("<|im_end|>", 151645);
    }

    /** Encodes a single user message with the Qwen ChatML template. */
    public int[] encodeUserPrompt(String text) {
        return encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n");
    }

    public int[] encode(String text) {
        List<Integer> out = new ArrayList<>();
        int i = 0;
        while (i < text.length()) {
            // Longest special token match first.
            String matched = null;
            for (String sp : specialTokens.keySet()) {
                if (text.startsWith(sp, i) && (matched == null || sp.length() > matched.length())) {
                    matched = sp;
                }
            }
            if (matched != null) {
                out.add(specialTokens.get(matched));
                i += matched.length();
                continue;
            }
            int next = nextSpecial(text, i);
            String chunk = text.substring(i, next);
            Matcher m = SPLIT.matcher(chunk);
            while (m.find()) {
                for (int id : bpe(m.group())) {
                    out.add(id);
                }
            }
            i = next;
        }
        int[] ids = new int[out.size()];
        for (int k = 0; k < ids.length; k++) ids[k] = out.get(k);
        return ids;
    }

    private int nextSpecial(String text, int from) {
        int best = text.length();
        for (String sp : specialTokens.keySet()) {
            int p = text.indexOf(sp, from);
            if (p >= 0 && p < best) best = p;
        }
        return best;
    }

    private List<Integer> bpe(String token) {
        StringBuilder sb = new StringBuilder();
        for (byte b : token.getBytes(StandardCharsets.UTF_8)) {
            sb.append(BYTE_TO_CHAR[b & 0xFF]);
        }
        List<String> parts = new ArrayList<>();
        for (char c : sb.toString().toCharArray()) parts.add(String.valueOf(c));

        while (parts.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            int bestIdx = -1;
            for (int i = 0; i < parts.size() - 1; i++) {
                Integer r = ranks.get(parts.get(i) + " " + parts.get(i + 1));
                if (r != null && r < bestRank) {
                    bestRank = r;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            String merged = parts.get(bestIdx) + parts.get(bestIdx + 1);
            parts.set(bestIdx, merged);
            parts.remove(bestIdx + 1);
        }

        List<Integer> ids = new ArrayList<>();
        for (String p : parts) {
            Integer id = vocab.get(p);
            if (id == null) {
                // Fall back to per-character ids.
                for (char c : p.toCharArray()) {
                    Integer cid = vocab.get(String.valueOf(c));
                    if (cid != null) ids.add(cid);
                }
            } else {
                ids.add(id);
            }
        }
        return ids;
    }

    private static Map<String, Integer> parseVocab(String json) {
        Map<String, Integer> map = new HashMap<>();
        Matcher m = Pattern.compile("\"((?:[^\"\\\\]|\\\\.)+)\"\\s*:\\s*(\\d+)").matcher(json);
        while (m.find()) {
            map.put(unescapeJson(m.group(1)), Integer.parseInt(m.group(2)));
        }
        return map;
    }

    private static String unescapeJson(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '\\' || i + 1 >= s.length()) {
                sb.append(c);
                continue;
            }
            char n = s.charAt(++i);
            switch (n) {
                case 'n': sb.append('\n'); break;
                case 't': sb.append('\t'); break;
                case 'r': sb.append('\r'); break;
                case 'b': sb.append('\b'); break;
                case 'f': sb.append('\f'); break;
                case 'u':
                    sb.append((char) Integer.parseInt(s.substring(i + 1, i + 5), 16));
                    i += 4;
                    break;
                default: sb.append(n); break;
            }
        }
        return sb.toString();
    }
}
