package org.bytedeco.edgellm.examples;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;

import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.runtime.ContextCacheConfig;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.edgellm.runtime.RuntimeBenchmarkOptions;

import static org.bytedeco.cuda.global.cudart.cudaDeviceSynchronize;
import static org.bytedeco.cuda.global.cudart.cudaStreamCreate;
import static org.bytedeco.cuda.global.cudart.cudaStreamDestroy;
import static org.bytedeco.cuda.global.cudart.cudaStreamSynchronize;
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
import org.bytedeco.cuda.cudart.*;
import org.bytedeco.edgellm.runtime.PleRowStore.RequestLease;

/**
 * 中文多轮对话压测: 多条会话 × 多轮提问, 逐轮统计 TTFT 与纯 decode 速率。
 *
 * <p><b>为什么要单独做多轮:</b> 单轮压测只反映一次 prefill + 一段 decode;
 * 真实对话里第 2 轮开始输入是「历史 + 新问题」, prefill 长度逐轮增长, 且
 * 各轮之间共享同一段前缀 —— 这正是 paged KV cache 与 context cache 要解决的
 * 场景, 单轮压测完全测不到。所以这里的每一轮都把完整历史作为 messages 数组
 * 发出去, 让运行时自己去复用前缀。</p>
 *
 * <p><b>TTFT 与 decode 速率的测法:</b> 每轮发两次请求 ——
 * 先发一次 {@code maxGenerateLength=1} 的请求量出「prefill + 首个 token」的
 * 时间 (即 TTFT), 再发完整长度的请求量总时间。于是
 * {@code decode_step = (t_total - t_ttft) / (n - 1)}。这个差式对
 * context cache 是否命中都成立: 命中时两次请求都只算新后缀, 不命中时两次
 * 都含同样的 prefill, 相减后 prefill 项自然消掉。</p>
 *
 * <pre>
 * java -cp &lt;主jar&gt;:&lt;native jar&gt;:... org.bytedeco.edgellm.examples.ChineseChatBenchmark \
 *     --engine /home/muller/qwen3_0.6b_edge_engine \
 *     [--turns 4] [--max-new-tokens 96] [--warmup 1] [--iters 3] \
 *     [--context-cache] [--greedy] [--show-text]
 * </pre>
 */
public final class ChineseChatBenchmark {

    // ------------------------------------------------------------------
    // 对话素材: 每条会话是一个多轮中文对话
    // ------------------------------------------------------------------
    /**
     * 会话里的每条 user 提问。assistant 的回答由模型自己生成并留在历史里,
     * 所以后面几轮的输入既包含用户问题, 也包含模型之前的输出 —— 与真实
     * 多轮对话一致。
     */
    private static final String[][] CONVERSATIONS = {
        {
            "你好，请用两句话介绍一下你自己。",
            "你刚才说的能力和边缘设备有什么关系？",
            "那如果我要在笔记本的显卡上跑你，需要注意哪些限制？",
            "总结一下我们这三轮聊了什么。",
        },
        {
            "什么是分页 KV cache？请用通俗的话解释。",
            "它和普通 KV cache 相比省了多少显存？",
            "为什么有了它，多轮对话的第二轮会变快？",
            "举一个具体的数字例子说明。",
        },
        {
            "帮我把这句话翻译成英文：今天的天气很好，适合出去散步。",
            "再翻译回中文，看看意思有没有偏移。",
            "你觉得机器翻译最容易在什么地方出错？",
            "给我三个提高翻译质量的实际建议。",
        },
        {
            "写一段关于秋天的短诗，四句就好。",
            "把第二句改写得更含蓄一些。",
            "解释一下你改写时考虑了什么。",
            "整首诗适合配什么样的画面？",
        },
        {
            "Java 和 C++ 在性能上差在哪里？",
            "JNI 调用本身有多少开销？",
            "那为什么还要用 Java 去调 C++ 的推理引擎？",
            "给一个适合这么做的真实场景。",
        },
    };

    // ------------------------------------------------------------------
    // 参数
    // ------------------------------------------------------------------
    private static final class Args {
        String engineDir;
        int turns = 0;              // 0 = 用会话自带的全部轮次
        int maxNewTokens = 96;
        int warmup = 1;
        int iters = 3;
        boolean contextCache;
        boolean greedy = true;
        boolean showText;
        boolean cudaGraph = true;
    }

    private static Args parse(String[] argv) {
        Args a = new Args();
        for (int i = 0; i < argv.length; i++) {
            String key = argv[i];
            String val = "";
            int eq = key.indexOf('=');
            if (eq > 0) {
                val = key.substring(eq + 1);
                key = key.substring(0, eq);
            }
            switch (key) {
                case "--engine": a.engineDir = val.isEmpty() ? argv[++i] : val; break;
                case "--turns": a.turns = Integer.parseInt(val.isEmpty() ? argv[++i] : val); break;
                case "--max-new-tokens": a.maxNewTokens = Integer.parseInt(val.isEmpty() ? argv[++i] : val); break;
                case "--warmup": a.warmup = Integer.parseInt(val.isEmpty() ? argv[++i] : val); break;
                case "--iters": a.iters = Integer.parseInt(val.isEmpty() ? argv[++i] : val); break;
                case "--context-cache": a.contextCache = true; break;
                case "--greedy": a.greedy = true; break;
                case "--sampling": a.greedy = false; break;
                case "--show-text": a.showText = true; break;
                case "--no-cuda-graph": a.cudaGraph = false; break;
                case "-h": case "--help": usage(); System.exit(0); break;
                default: throw new IllegalArgumentException("未知参数: " + argv[i]);
            }
        }
        if (a.engineDir == null) {
            usage();
            System.exit(2);
        }
        return a;
    }

    private static void usage() {
        System.out.println("用法: ChineseChatBenchmark --engine <engineDir> [选项]");
        System.out.println("  --turns N           每条会话最多跑几轮 (默认跟随素材)");
        System.out.println("  --max-new-tokens N  每轮最大生成 token 数 (默认 96)");
        System.out.println("  --warmup N          每条会话预热轮数 (默认 1)");
        System.out.println("  --iters N           每条会话重复次数 (默认 3)");
        System.out.println("  --context-cache     开启跨请求 KV 前缀复用");
        System.out.println("  --sampling          用采样解码 (默认贪心)");
        System.out.println("  --show-text         打印每轮生成的文本");
        System.out.println("  --no-cuda-graph     不捕获 decode CUDA Graph");
    }

    // ------------------------------------------------------------------
    // 统计
    // ------------------------------------------------------------------
    private static double pct(List<Double> values, double p) {
        if (values.isEmpty()) return Double.NaN;
        double[] s = values.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        int idx = (int) Math.min(s.length - 1L, Math.max(0, Math.round(s.length * p / 100.0) - 1));
        return s[idx];
    }

    private static double mean(List<Double> values) {
        return values.isEmpty() ? Double.NaN : values.stream().mapToDouble(Double::doubleValue).average().orElse(Double.NaN);
    }

    private static String fmt(double v) {
        return Double.isNaN(v) ? "-" : String.format(Locale.ROOT, "%.2f", v);
    }

    // ------------------------------------------------------------------
    // 请求构造: 把一段多轮历史整体作为 messages 发出去
    // ------------------------------------------------------------------
    /**
     * 用「系统提示 + 若干轮 user/assistant + 最后一条 user」构造请求。
     *
     * <p>messages 是 {@code std::vector<Message>}, JavaCPP 生成的是连续数组视图,
     * 每个 setter 作用在 {@code ptr + position} 上, 所以写第 i 条之前必须先
     * {@code position(i)}, 否则所有写入都会落在第 0 个元素上。</p>
     */
    private static LLMGenerationRequest buildRequest(Args a, List<String> userTurns, List<String> assistantTurns, String systemPrompt, int maxNewTokens) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.temperature(a.greedy ? 0.0f : 0.7f);
        req.topP(a.greedy ? 1.0f : 0.9f);
        req.topK(a.greedy ? 1 : 50);
        req.maxGenerateLength(maxNewTokens);
        req.samplingSeed(new LongPointer(1).put(20261212L));
        // 用引擎目录里的 chat_template.jinja 渲染, 这样 role 与特殊 token 的
        // 处理完全交给模型自带的模板, Java 侧不硬编码任何格式。
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);
        req.enableThinking(false);
        // 压测要固定生成量, 否则模型一说 <|im_end|> 就提前收尾, 速率口径不可比
        req.ignoreEos(true);

        // 组装消息: [system] + (user, assistant) * k + user
        List<String[]> msgs = new ArrayList<>();
        if (systemPrompt != null && !systemPrompt.isEmpty()) {
            msgs.add(new String[]{"system", systemPrompt});
        }
        for (int i = 0; i < userTurns.size(); i++) {
            msgs.add(new String[]{"user", userTurns.get(i)});
            // 最后一轮还没有回答, 其余轮把历史回答补进去
            if (i < assistantTurns.size() && assistantTurns.get(i) != null) {
                msgs.add(new String[]{"assistant", assistantTurns.get(i)});
            }
        }

        Message array = new Message(msgs.size());
        for (int i = 0; i < msgs.size(); i++) {
            // 必须先 position(i): 所有 setter 都作用在 ptr + position 上,
            // 不定位的话每条都写在第 0 个槽位, 结果只剩最后一条消息。
            array.position(i);
            String[] m = msgs.get(i);
            array.role(new BytePointer(m[0]));
            Message.MessageContent content = new Message.MessageContent(1);
            content.type(new BytePointer("text"));
            content.content(new BytePointer(m[1]));
            array.contents(content);
            array.hasContent(true);
            array.contentIsArray(false);
        }
        array.position(0);

        LLMGenerationRequest.Request requests = new LLMGenerationRequest.Request(1);
        requests.position(0);
        requests.messages(array);
        requests.position(0);
        req.requests(requests);
        // messages(array) 已经把内容复制进 std::vector<Message>, 这里的数组视图
        // 可以立刻释放, 不需要等 GC。
        array.close();
        return req;
    }

    private static String outputText(LLMGenerationResponse resp) {
        BytePointer texts = resp.outputTexts();
        if (texts == null || texts.isNull()) {
            return "";
        }
        // std::vector<std::string> 的扁平视图: 第 0 个字符串就在首地址
        return texts.getString();
    }

    private static int firstInt(org.bytedeco.javacpp.IntPointer p) {
        return p == null || p.isNull() || p.capacity() == 0 ? 0 : p.get(0);
    }

    private static String reason(LLMInferenceRuntime runtime) {
        BytePointer p = runtime.unavailableReason();
        return p == null ? "(runtime 未给出原因)" : p.getString();
    }

    private static boolean checkEngineLayout(String dir) {
        File root = new File(dir);
        if (!root.isDirectory()) {
            System.err.println("[错误] 引擎目录不存在: " + dir);
            return false;
        }
        if (!new File(root, "llm.engine").isFile()) {
            System.err.println("[错误] 缺少 Edge-LLM 引擎文件: " + new File(root, "llm.engine"));
            return false;
        }
        if (!new File(root, "config.json").isFile()) {
            System.err.println("[错误] 缺少运行时配置: " + new File(root, "config.json"));
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------------
    // main
    // ------------------------------------------------------------------
    public static void main(String[] argv) throws Exception {
        Args a = parse(argv);

        System.out.println("========= TensorRT Edge-LLM 中文多轮对话压测 =========");
        System.out.println("engine dir   : " + a.engineDir);
        System.out.println("会话数       : " + CONVERSATIONS.length);
        System.out.println("每条轮数     : " + (a.turns > 0 ? a.turns : "(跟随素材)"));
        System.out.println("maxNewTokens : " + a.maxNewTokens);
        System.out.println("warmup/iters : " + a.warmup + "/" + a.iters);
        System.out.println("context cache: " + a.contextCache);
        System.out.println("解码         : " + (a.greedy ? "贪心 (temperature=0)" : "采样"));
        System.out.println("======================================================");

        if (!checkEngineLayout(a.engineDir)) {
            System.exit(1);
        }

        Pointer plugin = Common.loadEdgellmPluginLib();
        if (plugin == null || plugin.isNull()) {
            throw new IllegalStateException("loadEdgellmPluginLib() 失败");
        }

        CUstream_st stream = new CUstream_st();
        if (cudaStreamCreate(stream) != 0) {
            throw new IllegalStateException("cudaStreamCreate 失败");
        }

        LLMInferenceRuntime runtime = null;
        try {
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(a.engineDir));

            if (a.contextCache) {
                ContextCacheConfig cache = new ContextCacheConfig();
                cache.enabled(true);
                cache.maxRecords(64);
                cache.maxSnapshots(0);
                cache.encoderEmbeddingCacheBudgetBytes(0);
                options.contextCacheConfig(cache);
            }

            RuntimeBenchmarkOptions bench = new RuntimeBenchmarkOptions();
            bench.maxDecodeRounds(0);
            bench.forcedAcceptanceLength(-1);
            bench.gpuTiming(true);
            options.benchmark(bench);

            long t0 = System.nanoTime();
            runtime = new LLMInferenceRuntime(options, stream);
            cudaStreamSynchronize(stream);
            System.out.printf("runtime 就绪: %.2f s, maxBatch=%d, maxInputLen=%d%n",
                    (System.nanoTime() - t0) / 1e9,
                    runtime.maxBatchSize(), runtime.getBaseModelMaxInputLength());

            if (a.cudaGraph) {
                boolean captured = runtime.captureDecodingCUDAGraph(stream);
                cudaStreamSynchronize(stream);
                System.out.println("decode CUDA Graph: " + captured);
            }
            System.out.println();

            // 汇总统计
            List<Double> allTtft = new ArrayList<>();
            List<Double> allDecodeStep = new ArrayList<>();
            List<Double> allDecodeTps = new ArrayList<>();
            List<Double> allTurnWall = new ArrayList<>();
            long totalGenTokens = 0;
            long totalInputTokens = 0;
            long totalReusedTokens = 0;

            for (int ci = 0; ci < CONVERSATIONS.length; ci++) {
                String[] sc = CONVERSATIONS[ci];
                int turns = a.turns > 0 ? Math.min(a.turns, sc.length) : sc.length;

                System.out.printf("---- 会话 %d/%d (%d 轮) ----%n", ci + 1, CONVERSATIONS.length, turns);
                System.out.println("  Q0: " + sc[0]);

                List<String> userTurns = new ArrayList<>();
                List<String> assistantTurns = new ArrayList<>();
                String systemPrompt = "你是一个简洁、准确的中文助手。回答控制在三句话以内。";

                for (int t = 0; t < turns; t++) {
                    userTurns.add(sc[t]);

                    // 每轮内重复 iters 次; 第 0 次若在 warmup 范围内则不计入统计
                    for (int it = 0; it < a.iters; it++) {
                        boolean counted = it >= a.warmup;

                        // ① 量 TTFT: 只生成 1 个 token, 时间 ≈ prefill + 一步 decode
                        LLMGenerationRequest ttftReq = ChineseChatBenchmark.buildRequest(a, userTurns, assistantTurns, systemPrompt, 1);
                        LLMGenerationResponse ttftResp = new LLMGenerationResponse();
                        long tA = System.nanoTime();
                        if (!runtime.handleRequest(ttftReq, ttftResp, stream)) {
                            throw new IllegalStateException("TTFT 请求失败: " + reason(runtime));
                        }
                        cudaStreamSynchronize(stream);
                        double ttftMs = (System.nanoTime() - tA) / 1e6;

                        // ② 量完整生成
                        LLMGenerationRequest fullReq = ChineseChatBenchmark.buildRequest(a, userTurns, assistantTurns, systemPrompt, a.maxNewTokens);
                        LLMGenerationResponse resp = new LLMGenerationResponse();
                        long tB = System.nanoTime();
                        if (!runtime.handleRequest(fullReq, resp, stream)) {
                            throw new IllegalStateException("生成请求失败: " + reason(runtime));
                        }
                        cudaStreamSynchronize(stream);
                        double wallMs = (System.nanoTime() - tB) / 1e6;

                        int inputTokens = firstInt(resp.inputTokenCounts());
                        int reused = firstInt(resp.reusedInputTokenCounts());
                        long rounds = 0;
                        if (resp.decodeRoundCounts() != null) {
                            for (int i = 0; i < resp.decodeRoundCounts().capacity(); i++) {
                                rounds += resp.decodeRoundCounts().get(i);
                            }
                        }
                        // 每轮 decode 产出 1 个 token, 外加 prefill 阶段采样的那个
                        long generated = rounds + 1;

                        // 差分得到纯 decode 单步耗时; 对 context cache 命中/未命中都成立
                        double decodeStepMs = generated > 1
                                ? Math.max(0.0, (wallMs - ttftMs) / (generated - 1))
                                : wallMs;
                        double decodeTps = decodeStepMs > 0 ? 1000.0 / decodeStepMs : Double.NaN;

                        String text = outputText(resp);

                        if (counted) {
                            allTtft.add(ttftMs);
                            allTurnWall.add(wallMs);
                            if (decodeStepMs > 0) {
                                allDecodeStep.add(decodeStepMs);
                                allDecodeTps.add(decodeTps);
                            }
                            totalGenTokens += generated;
                            totalInputTokens += inputTokens;
                            totalReusedTokens += reused;
                        }

                        if (it == 0) {
                            System.out.printf("  轮 %d: input=%d reused=%d (%.0f%%)  TTFT=%.1f ms  总=%.1f ms  "
                                            + "decode=%.1f ms/tok (%.1f tok/s)  gen=%d%n",
                                    t + 1, inputTokens, reused,
                                    inputTokens > 0 ? 100.0 * reused / inputTokens : 0.0,
                                    ttftMs, wallMs, decodeStepMs, decodeTps, generated);
                        }
                        if (a.showText) {
                                System.out.println("        A: " + oneLine(text, 160));
                            }

                        // 用第一次迭代的输出来代表该轮的 assistant 消息,
                        // 避免重复迭代把历史越堆越长)
                        if (it == 0) {
                            assistantTurns.add(text.isEmpty() ? "（无输出）" : text);
                        }

                        ttftResp.close();
                        resp.close();
                        ttftReq.close();
                        fullReq.close();
                    }
                }
                System.out.println();
            }

            // ---------------- 汇总 ----------------
            System.out.println("================ 汇总 ================");
            System.out.printf("统计轮次          : %d (warmup 已剔除)%n", allTurnWall.size());
            System.out.printf("总输入 token      : %,d%n", totalInputTokens);
            System.out.printf("命中复用的 token  : %,d (%.1f%%)%n", totalReusedTokens, totalInputTokens > 0L ? 100.0 * (double)totalReusedTokens / (double)totalInputTokens : 0.0);
            System.out.printf("TTFT       mean=%.1f ms  p50=%.1f  p90=%.1f  p99=%.1f%n", ChineseChatBenchmark.mean(allTtft), ChineseChatBenchmark.pct(allTtft, 50.0), ChineseChatBenchmark.pct(allTtft, 90.0), ChineseChatBenchmark.pct(allTtft, 99.0));
            System.out.printf("单轮总耗时 mean=%.1f ms  p50=%.1f  p90=%.1f  p99=%.1f%n", ChineseChatBenchmark.mean(allTurnWall), ChineseChatBenchmark.pct(allTurnWall, 50.0), ChineseChatBenchmark.pct(allTurnWall, 90.0), ChineseChatBenchmark.pct(allTurnWall, 99.0));
            System.out.printf("decode 单步 %.2f ms/tok -> %.1f tok/s (均值)%n", ChineseChatBenchmark.mean(allDecodeStep), ChineseChatBenchmark.mean(allDecodeTps));
            System.out.printf("decode 单步 p50=%.2f ms -> %.1f tok/s;  p90=%.2f ms -> %.1f tok/s%n", ChineseChatBenchmark.pct(allDecodeStep, 50.0), 1000.0 / ChineseChatBenchmark.pct(allDecodeStep, 50.0), ChineseChatBenchmark.pct(allDecodeStep, 90.0), 1000.0 / ChineseChatBenchmark.pct(allDecodeStep, 90.0));
            System.out.println("======================================");

            cudaDeviceSynchronize();
        } finally {
            if (runtime != null) {
                runtime.close();
            }
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream.close();
            if (plugin != null) {
                plugin.close();
            }
        }
    }

    private static String oneLine(String s, int max) {
        if (s == null) return "";
        String t = s.replace('\n', ' ').replace('\r', ' ').trim();
        while (t.contains("  ")) t = t.replace("  ", " ");
        return t.length() <= max ? t : t.substring(0, max) + "...";
    }
}
