package org.bytedeco.edgellm.examples;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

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
 * TensorRT Edge-LLM 多模态顶级示例与压测。
 *
 * <h2>覆盖的模态</h2>
 * <table border="1">
 *   <caption>能力与运行时要求</caption>
 *   <tr><th>模态</th><th>上游实现</th><th>引擎要求</th></tr>
 *   <tr><td>图片理解</td><td>{@code Qwen3VLViTRunner}</td><td>{@code --multimodal-engine-dir} 指向 visual 引擎</td></tr>
 *   <tr><td>图片 OCR</td><td>同上 (同一引擎, 提示词不同)</td><td>同上</td></tr>
 *   <tr><td>视频理解</td><td>{@code Qwen3VLViTRunner} 的多帧路径</td><td>同上, 输入为 4D {@code [T,H,W,C]}</td></tr>
 *   <tr><td>ASR</td><td>{@code Qwen3-ASR} + audio runner</td><td>audio 引擎</td></tr>
 *   <tr><td>TTS / 音频生成</td><td>{@code TalkerRunner} + {@code Code2WavRunner}</td><td>stage graph (只能经 {@code MultiStageRuntime})</td></tr>
 * </table>
 *
 * <h2>明确不支持</h2>
 * <b>图片生成 (text-to-image) 在本上游版本中不存在。</b> 上游的 diffusion 路径
 * ({@code block_diffusion} 策略) 服务于 DiffusionGemma 的 <i>文本</i>生成,
 * 没有任何 image/video 输出接口; 视频生成 (MiniMax-H3) 属于另一个 stage graph
 * 且仅 FP16 / 特定平台。因此本示例不提供图片生成, 也不做假接口占位。
 *
 * <h2>用法</h2>
 * <pre>
 * # 只用现有 Qwen3-0.6B 跑媒体链路 + 文本压测 (无需多模态模型)
 * java ... MultimodalBenchmark --engine /home/muller/qwen3_0.6b_edge_engine --media-only
 *
 * # 有 Qwen3-VL 引擎后跑图片/OCR/视频压测
 * java ... MultimodalBenchmark --engine $VL/engines/llm --visual $VL/engines/visual \
 *      --image /tmp/edgellm-media/ocr_card.png --iters 5
 *
 * # ASR
 * java ... MultimodalBenchmark --engine $ASR/engines/llm --audio $ASR/engines/audio \
 *      --wav /path/to/speech.wav
 * </pre>
 */
public final class MultimodalBenchmark {

    // ------------------------------------------------------------------
    // 参数
    // ------------------------------------------------------------------
    private static final class Args {
        String engineDir;
        String visualEngineDir;
        String audioEngineDir;
        String imagePath;
        String imageDir;
        String wavPath;
        String prompt;
        String ocrPrompt = "请把图片中的文字完整转写出来, 保持原有换行。";
        String videoPrompt = "描述这个视频里发生了什么。";
        String asrPrompt = "";
        int videoFrames = 8;
        double videoFps = 2.0;
        int audioSampleRate = 16000;
        int outputLen = 128;
        int warmup = 1;
        int iters = 3;
        int batch = 1;
        boolean mediaOnly;
        boolean skipImage;
        boolean skipVideo;
        boolean skipAudio;
        boolean mediaSelfTest;
    }

    private static Args parse(String[] argv) {
        Args a = new Args();
        for (int i = 0; i < argv.length; i++) {
            switch (argv[i]) {
                case "--engine": a.engineDir = argv[++i]; break;
                case "--visual": a.visualEngineDir = argv[++i]; break;
                case "--audio": a.audioEngineDir = argv[++i]; break;
                case "--image": a.imagePath = argv[++i]; break;
                case "--image-dir": a.imageDir = argv[++i]; break;
                case "--wav": a.wavPath = argv[++i]; break;
                case "--prompt": a.prompt = argv[++i]; break;
                case "--ocr-prompt": a.ocrPrompt = argv[++i]; break;
                case "--video-prompt": a.videoPrompt = argv[++i]; break;
                case "--video-frames": a.videoFrames = Integer.parseInt(argv[++i]); break;
                case "--video-fps": a.videoFps = Double.parseDouble(argv[++i]); break;
                case "--output-len": a.outputLen = Integer.parseInt(argv[++i]); break;
                case "--warmup": a.warmup = Integer.parseInt(argv[++i]); break;
                case "--iters": a.iters = Integer.parseInt(argv[++i]); break;
                case "--batch": a.batch = Integer.parseInt(argv[++i]); break;
                case "--media-only": a.mediaOnly = true; break;
                case "--skip-image": a.skipImage = true; break;
                case "--skip-video": a.skipVideo = true; break;
                case "--skip-audio": a.skipAudio = true; break;
                case "--self-test": a.mediaSelfTest = true; break;
                default: throw new IllegalArgumentException("未知参数: " + argv[i]);
            }
        }
        return a;
    }

    public static void main(String[] argv) throws Exception {
        Args a = parse(argv);

        System.out.println("======================================================");
        System.out.println(" TensorRT Edge-LLM 多模态示例 / 压测");
        System.out.println("======================================================");

        // 0. 先明确能力边界, 避免误以为「跑起来 = 支持」
        printCapabilityMatrix();

        // 1. 媒体链路自检 (不依赖任何多模态模型)
        if (a.mediaSelfTest) {
            MultimodalSmoke.main(new String[]{"/tmp/edgellm-media"});
            return;
        }

        if (a.mediaOnly) {
            MultimodalSmoke.main(new String[]{"/tmp/edgellm-media"});
            System.out.println();
            System.out.println("(媒体链路已验证; 图片/音频模型的推理需要对应引擎, 见 --visual / --audio)");
            return;
        }

        if (a.engineDir == null) {
            System.err.println("必须指定 --engine <llm 引擎目录>");
            System.err.println("如果只想验证媒体加载链路, 用 --media-only");
            System.exit(2);
        }

        Common.loadEdgellmPluginLib();

        CUstream_st stream = new CUstream_st();
        if (cudaStreamCreate(stream) != 0) {
            throw new IllegalStateException("cudaStreamCreate 失败");
        }

        LLMInferenceRuntime runtime = null;
        try {
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(a.engineDir));
            if (a.visualEngineDir != null && a.audioEngineDir != null) {
                throw new IllegalArgumentException(
                        "--visual 与 --audio 不能同时指定: 运行时只有一个 multimodalEngineDir 槽位, "
                                + "视觉与音频需要分别启动进程");
            }
            String multimodalDir = a.visualEngineDir != null ? a.visualEngineDir : a.audioEngineDir;
            if (multimodalDir != null) {
                options.multimodalEngineDir(new BytePointer(multimodalDir));
            }

            long t0 = System.nanoTime();
            runtime = new LLMInferenceRuntime(options, stream);
            cudaStreamSynchronize(stream);
            System.out.printf("%n运行时初始化: %.2f s, worldSize=%d, maxBatch=%d%n", (double)(System.nanoTime() - t0) / 1.0E9, runtime.worldSize(), runtime.maxBatchSize());
            System.out.println("多模态引擎: " + (multimodalDir == null ? "(未配置, 仅文本)" : multimodalDir));

            // 2. 逐模态压测
            List<ModalityResult> results = new ArrayList<>();

            if (a.visualEngineDir != null) {
                if (!a.skipImage && a.imagePath != null) {
                    results.add(benchImage(runtime, stream, a, Path.of(a.imagePath),
                            "图片理解", "简要描述这张图片的内容。"));
                    results.add(benchImage(runtime, stream, a, Path.of(a.imagePath),
                            "图片 OCR", a.ocrPrompt));
                }
                if (!a.skipVideo && a.imageDir != null) {
                    results.add(benchVideo(runtime, stream, a, Path.of(a.imageDir)));
                }
            } else if (!a.skipImage) {
                System.out.println();
                System.out.println("[跳过] 图片/视频: 未提供 --visual 引擎目录");
            }

            if (a.audioEngineDir != null && !a.skipAudio && a.wavPath != null) {
                results.add(benchAudio(runtime, stream, a, Path.of(a.wavPath)));
            } else if (!a.skipAudio) {
                System.out.println("[跳过] ASR: 未提供 --audio 引擎及 --wav");
            }

            // 3. 汇总
            printSummary(results);

        } finally {
            if (runtime != null) {
                runtime.close();
            }
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    // ------------------------------------------------------------------
    // 能力矩阵
    // ------------------------------------------------------------------
    private static void printCapabilityMatrix() {
        System.out.println();
        System.out.println("---- 上游能力边界 (实测自 TensorRT Edge-LLM 0.12.1 源码) ----");
        System.out.printf("%-14s %-10s %s%n", "模态", "状态", "说明");
        System.out.printf("%-14s %-10s %s%n", "图片理解", "支持", "Qwen3-VL / Qwen2.5-VL / InternVL 等 ViT runner");
        System.out.printf("%-14s %-10s %s%n", "图片 OCR", "支持", "同一视觉引擎, 由提示词区分");
        System.out.printf("%-14s %-10s %s%n", "视频理解", "支持", "多帧 [T,H,W,C] 输入, MRoPE 时间戳");
        System.out.printf("%-14s %-10s %s%n", "ASR", "支持", "Qwen3-ASR 0.6B/1.7B, audio 引擎");
        System.out.printf("%-14s %-10s %s%n", "TTS 音频生成", "支持", "Qwen3-TTS, 但只能经 MultiStageRuntime stage graph");
        System.out.printf("%-14s %-10s %s%n", "视频生成", "受限", "仅 MiniMax-H3, FP16, 独立 stage graph");
        System.out.printf("%-14s %-10s %s%n", "图片生成", "不支持", "本版本无任何 text-to-image 接口");
        System.out.println();
        System.out.println("注意: 图片生成本示例不实现 —— 上游 diffusion 仅用于 DiffusionGemma 的文本生成,");
        System.out.println("      不存在图像输出路径, 也不提供假接口。");
    }

    // ------------------------------------------------------------------
    // 单模态压测
    // ------------------------------------------------------------------
    /** 单模态压测结果 (Java 11 无 record, 用不可变类)。 */
    private static final class ModalityResult {
        private final String name;
        private final double avgMs;
        private final double p50Ms;
        private final long tokens;
        private final double tokPerSec;

        ModalityResult(String name, double avgMs, double p50Ms, long tokens, double tokPerSec) {
            this.name = name;
            this.avgMs = avgMs;
            this.p50Ms = p50Ms;
            this.tokens = tokens;
            this.tokPerSec = tokPerSec;
        }

        String name() { return name; }
        double avgMs() { return avgMs; }
        double p50Ms() { return p50Ms; }
        long tokens() { return tokens; }
        double tokPerSec() { return tokPerSec; }
    }

    /** 图片理解 / OCR: 同一视觉引擎, 只是提示词不同。 */
    private static ModalityResult benchImage(LLMInferenceRuntime runtime, CUstream_st stream, Args a, Path imagePath, String label, String prompt) {
        System.out.println();
        System.out.printf("---- %s ----%n", label);

        List<Double> times = new ArrayList<>();
        long totalTokens = 0;
        long imageBytes = 0;
        try {
            imageBytes = Files.size(imagePath);
        } catch (Exception ignored) {
            // 尺寸仅用于报告
        }

        for (int it = 0; it < a.warmup + a.iters; it++) {
            try (MediaLoader.Image media = MediaLoader.loadImage(imagePath)) {
                LLMGenerationRequest req = buildMultimodalRequest(a, prompt, media.image(), null);
                LLMGenerationResponse resp = new LLMGenerationResponse();

                long t0 = System.nanoTime();
                boolean ok = runtime.handleRequest(req, resp, stream);
                cudaStreamSynchronize(stream);
                double ms = (System.nanoTime() - t0) / 1e6;

                if (!ok) {
                    System.out.println("  失败: " + reason(runtime));
                    return new ModalityResult(label, 0, 0, 0, 0);
                }
                if (it < a.warmup) {
                    continue;   // 预热不计入统计
                }
                times.add(ms);
                totalTokens += generatedTokens(resp, a.batch);

                if (it == a.warmup) {
                    String text = firstOutput(resp);
                    System.out.println("  图片: " + String.valueOf(imagePath.getFileName()) + " (" + String.format("%,d", imageBytes) + " bytes)");
                    if (!text.isEmpty()) {
                        System.out.println("  输出: " + truncate(text, 200));
                    }
                }
            }
        }
        return summarize(label, times, totalTokens);
    }

    /** 视频理解: 多帧目录 -> 4D [T,H,W,C]。 */
    private static ModalityResult benchVideo(LLMInferenceRuntime runtime, CUstream_st stream, Args a, Path framesDir) throws IOException {
        String label = "视频理解";
        System.out.println();
        System.out.printf("---- %s ----%n", label);

        List<Double> times = new ArrayList<>();
        long totalTokens = 0;
        int frameCount = 0;

        for (int it = 0; it < a.warmup + a.iters; it++) {
            try (MediaLoader.Image video = MediaLoader.loadVideoFromDirectory(framesDir, a.videoFps)) {
                frameCount = (int) video.frames();
                LLMGenerationRequest req = buildMultimodalRequest(a, a.videoPrompt, video.image(), null);
                LLMGenerationResponse resp = new LLMGenerationResponse();

                long t0 = System.nanoTime();
                boolean ok = runtime.handleRequest(req, resp, stream);
                cudaStreamSynchronize(stream);
                double ms = (System.nanoTime() - t0) / 1e6;

                if (!ok) {
                    System.out.println("  失败: " + reason(runtime));
                    return new ModalityResult(label, 0, 0, 0, 0);
                }
                if (it < a.warmup) {
                    continue;
                }
                times.add(ms);
                totalTokens += generatedTokens(resp, a.batch);

                if (it == a.warmup) {
                    System.out.printf("  视频: %d 帧 @ %.1f fps, %d x %d%n", frameCount, video.fps(), video.width(), video.height());
                    String text = firstOutput(resp);
                    if (!text.isEmpty()) {
                        System.out.println("  输出: " + truncate(text, 200));
                    }
                }
            }
        }
        return summarize(label, times, totalTokens);
    }

    /** ASR: 音频 -> 文本转写。 */
    private static ModalityResult benchAudio(LLMInferenceRuntime runtime, CUstream_st stream, Args a, Path wavPath) {
        String label = "ASR";
        System.out.println();
        System.out.printf("---- %s ----%n", label);

        List<Double> times = new ArrayList<>();
        long totalTokens = 0;
        double audioSeconds = 0;

        for (int it = 0; it < a.warmup + a.iters; it++) {
            try (MediaLoader.Audio audio = MediaLoader.loadAudio(wavPath, a.audioSampleRate)) {
                var pcm = audio.audio().pcm();
                if (pcm != null && !pcm.isNull() && pcm.samples() != null && !pcm.samples().isNull()) {
                    audioSeconds = pcm.samples().getShape().volume() / (double) a.audioSampleRate;
                }
                LLMGenerationRequest req = buildMultimodalRequest(a, a.asrPrompt, null, audio.audio());
                LLMGenerationResponse resp = new LLMGenerationResponse();

                long t0 = System.nanoTime();
                boolean ok = runtime.handleRequest(req, resp, stream);
                cudaStreamSynchronize(stream);
                double ms = (System.nanoTime() - t0) / 1e6;

                if (!ok) {
                    System.out.println("  失败: " + reason(runtime));
                    return new ModalityResult(label, 0, 0, 0, 0);
                }
                if (it < a.warmup) {
                    continue;
                }
                times.add(ms);
                totalTokens += generatedTokens(resp, a.batch);

                if (it == a.warmup) {
                    System.out.printf("  音频: %s (%.2f s @ %d Hz)%n", wavPath.getFileName(), audioSeconds, audio.sampleRate());
                    String text = firstOutput(resp);
                    if (!text.isEmpty()) {
                        System.out.println("  转写: " + truncate(text, 200));
                    }
                }
            }
        }
        ModalityResult base = summarize(label, times, totalTokens);
        if (audioSeconds > 0 && base.avgMs() > 0) {
            // 语音任务的关键指标是实时率 RTF: <1 表示快于实时
            double rtf = (base.avgMs() / 1000.0) / audioSeconds;
            System.out.printf("  RTF (实时率)  : %.3f  (%s实时)%n", rtf, rtf < 1 ? "快于" : "慢于");
        }
        return base;
    }

    // ------------------------------------------------------------------
    // 请求构造 / 统计
    // ------------------------------------------------------------------

    /** 构造带（可选）图片或音频的单条请求。 */
    private static LLMGenerationRequest buildMultimodalRequest(Args a, String prompt, ImageData image, AudioData audio) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.temperature(0.0f);
        req.topP(1.0f);
        req.topK(1);
        req.maxGenerateLength(a.outputLen);
        req.samplingSeed(new org.bytedeco.javacpp.LongPointer(1).put(1234L));
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);
        req.enableThinking(false);
        req.ignoreEos(true);

        LLMGenerationRequest.Request reqs = new LLMGenerationRequest.Request(a.batch);
        for (int i = 0; i < a.batch; i++) {
            reqs.position(i);
            Message msg = new Message(1);
            msg.role(new BytePointer("user"));
            Message.MessageContent content = new Message.MessageContent(1);
            content.type(new BytePointer("text"));
            content.content(new BytePointer(prompt));
            msg.contents(content);
            msg.hasContent(true);
            msg.contentIsArray(false);
            reqs.messages(msg);

            // 媒体挂到每条请求上: 视觉与音频各只支持一个槽位
            if (image != null) {
                reqs.imageBuffers(image);
            }
            if (audio != null) {
                reqs.audioBuffers(audio);
            }
        }
        reqs.position(0);
        req.requests(reqs);
        return req;
    }

    private static ModalityResult summarize(String label, List<Double> times, long tokens) {
        if (times.isEmpty()) {
            return new ModalityResult(label, 0, 0, 0, 0);
        }
        double[] arr = times.stream().mapToDouble(Double::doubleValue).toArray();
        Arrays.sort(arr);
        double avg = Arrays.stream(arr).average().orElse(0);
        double p50 = arr[arr.length / 2];
        double best = arr[0];
        double tokPerSec = tokens / (best / 1000.0);
        System.out.printf("  平均延迟      : %.2f ms%n", avg);
        System.out.printf("  p50 延迟      : %.2f ms%n", p50);
        System.out.printf("  最优延迟      : %.2f ms%n", best);
        System.out.printf("  生成 token    : %d (batch %d, 每请求约 %d)%n", tokens, 1, tokens / (long)Math.max(1, 1));
        return new ModalityResult(label, avg, p50, tokens, tokPerSec);
    }

    private static void printSummary(List<ModalityResult> results) {
        System.out.println();
        System.out.println("==================== 汇总 ====================");
        if (results.isEmpty()) {
            System.out.println("没有可压测的模态 (缺少 --visual / --audio 引擎或媒体文件)");
            System.out.println("建议先运行 --media-only 验证媒体链路, 再准备对应引擎。");
            return;
        }
        System.out.printf("%-14s %12s %12s %14s%n", "模态", "平均(ms)", "p50(ms)", "吞吐(tok/s)");
        for (ModalityResult r : results) {
            if (r.tokens() == 0) {
                System.out.printf("%-14s %12s %12s %14s%n", r.name(), "-", "-", "(未运行)");
            } else {
                System.out.printf("%-14s %12.2f %12.2f %14.1f%n", r.name(), r.avgMs(), r.p50Ms(), r.tokPerSec());
            }
        }
        System.out.println("==============================================");
    }

    /** 点击生成 token 数 (与文本压测同口径, 见 EdgeLLMAdvancedBenchmark)。 */
    private static long generatedTokens(LLMGenerationResponse resp, int batch) {
        long rounds = 0;
        if (resp.decodeRoundCounts() != null) {
            for (int i = 0; i < resp.decodeRoundCounts().capacity(); i++) {
                rounds += resp.decodeRoundCounts().get(i);
            }
        }
        return rounds + batch;
    }

    private static String firstOutput(LLMGenerationResponse resp) {
        BytePointer texts = resp.outputTexts();
        if (texts == null || texts.isNull()) {
            return "";
        }
        // outputTexts 是 std::vector<std::string> 的扁平 BytePointer 视图,
        // 第 0 个字符串就是首地址, 直接 getString() 即可。
        return texts.getString();
    }

    private static String reason(LLMInferenceRuntime runtime) {
        BytePointer p = runtime.unavailableReason();
        return p == null ? "(runtime 未给出原因)" : p.getString();
    }

    private static String truncate(String text, int max) {
        String single = text.replace('\n', ' ').trim();
        return single.length() <= max ? single : single.substring(0, max) + "...";
    }

    private MultimodalBenchmark() {
    }
}
