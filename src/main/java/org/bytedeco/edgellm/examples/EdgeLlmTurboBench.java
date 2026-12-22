package org.bytedeco.edgellm.examples;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Pointer;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.edgellm.common.ChatTemplate;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.global.Profiling;
import org.bytedeco.edgellm.profiling.LLMGenerationMetrics;
import org.bytedeco.edgellm.profiling.LLMPrefillMetrics;
import org.bytedeco.edgellm.profiling.SpecDecodeGenerationMetrics;
import org.bytedeco.edgellm.runtime.ContextCacheConfig;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.edgellm.runtime.RuntimeBenchmarkOptions;
import org.bytedeco.edgellm.runtime.SpecDecodeDraftingConfig;

import static org.bytedeco.cuda.global.cudart.*;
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
 * TensorRT Edge-LLM 顶级用法示例 + 压测。
 *
 * <p>覆盖:</p>
 * <ul>
 *   <li>KV cache / Paged KV + 上下文复用 (context cache)</li>
 *   <li>prefill 与 decode 分离计时</li>
 *   <li>投机解码 (speculative decoding, 有 draft engine 时启用)</li>
 *   <li>CUDA Graph 捕获、GPU 计时、吞吐与 token 速率压测</li>
 * </ul>
 *
 * <pre>
 * java -cp ... org.bytedeco.edgellm.examples.EdgeLlmTurboBench \
 *     --engine-dir=/path/to/engine \
 *     [--checkpoint-dir=/path/to/hf-checkpoint] \
 *     [--draft-engine-dir=/path/to/draft-engine] \
 *     [--warmup=3] [--iterations=10] [--max-new-tokens=128] \
 *     [--context-cache] [--spec] [--batch=1] [--prompt-tokens=512]
 * </pre>
 */
public final class EdgeLlmTurboBench {

    private static final String[] PROMPTS = {
        "你好，请用三句话介绍一下你自己，并说明你能做什么。",
        "北京有哪些著名的旅游景点？请按历史、自然、美食分类说明。",
        "用一句话解释什么是机器学习，再举一个生活中的例子。",
        "帮我写一首关于春天的五言绝句，并解释每一句的意境。",
        "Java 和 Python 有什么区别？从性能、生态、类型系统三方面对比。",
        "如何煮出一碗好吃的番茄鸡蛋面？给出完整步骤。",
        "什么是量子纠缠？请通俗解释，不要用公式。",
        "推荐几本适合入门的历史书，并说明推荐理由。",
        "解釋一下什麼是通貨膨脹，以及它對普通人的影響。",
        "请把 “Good morning, world!” 翻译成中文，并解释翻译思路。",
    };

    // ---------------------------------------------------------------------
    // 配置
    // ---------------------------------------------------------------------

    static final class Args {
        String engineDir;
        String checkpointDir;
        String draftEngineDir;
        int warmup = 3;
        int iterations = 10;
        int maxNewTokens = 128;
        int batch = 1;
        int promptTokens = 0; // >0 时构造长 prompt，用于 prefill 压测
        boolean contextCache = false;
        boolean spec = false;
        boolean gpuTiming = true;
        boolean graph = true;
        boolean dumpText = false;

        static Args parse(String[] argv) {
            Args a = new Args();
            for (String arg : argv) {
                String key = arg;
                String val = "";
                int eq = arg.indexOf('=');
                if (eq > 0) {
                    key = arg.substring(0, eq);
                    val = arg.substring(eq + 1);
                }
                switch (key) {
                    case "--engine-dir": a.engineDir = val; break;
                    case "--checkpoint-dir": a.checkpointDir = val; break;
                    case "--draft-engine-dir": a.draftEngineDir = val; break;
                    case "--warmup": a.warmup = Integer.parseInt(val); break;
                    case "--iterations": a.iterations = Integer.parseInt(val); break;
                    case "--max-new-tokens": a.maxNewTokens = Integer.parseInt(val); break;
                    case "--batch": a.batch = Integer.parseInt(val); break;
                    case "--prompt-tokens": a.promptTokens = Integer.parseInt(val); break;
                    case "--context-cache": a.contextCache = true; break;
                    case "--spec": a.spec = true; break;
                    case "--no-gpu-timing": a.gpuTiming = false; break;
                    case "--no-graph": a.graph = false; break;
                    case "--dump-text": a.dumpText = true; break;
                    case "--help": usage(); System.exit(0); break;
                    default: throw new IllegalArgumentException("Unknown option: " + arg);
                }
            }
            if (a.engineDir == null) {
                usage();
                throw new IllegalArgumentException("--engine-dir is required");
            }
            return a;
        }

        static void usage() {
            System.out.println("Usage: EdgeLlmTurboBench --engine-dir=DIR [--checkpoint-dir=DIR] [--draft-engine-dir=DIR] [--warmup=N] [--iterations=N] [--max-new-tokens=N] [--batch=N] [--prompt-tokens=N] [--context-cache] [--spec] [--no-gpu-timing] [--no-graph] [--dump-text]");
        }
    }

    // ---------------------------------------------------------------------
    // 统计
    // ---------------------------------------------------------------------

    static final class Stats {
        final double[] v;
        Stats(List<Double> values) {
            v = values.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        }
        double pct(double p) {
            if (v.length == 0) return Double.NaN;
            int idx = (int) Math.min(v.length - 1L, Math.max(0, Math.round(v.length * p / 100.0) - 1));
            return v[idx];
        }
        double mean() { return v.length == 0 ? Double.NaN : Arrays.stream(v).average().orElse(Double.NaN); }
        double max() { return v.length == 0 ? Double.NaN : v[v.length - 1]; }
        int n() { return v.length; }
    }

    private static void printStage(String name, Stats s) {
        System.out.printf(Locale.ROOT, "  %-22s n=%3d  mean=%8.2f ms  p50=%8.2f  p90=%8.2f  p99=%8.2f  max=%8.2f%n", name, s.n(), s.mean(), s.pct(50.0), s.pct(90.0), s.pct(99.0), s.max());
    }

    // ---------------------------------------------------------------------
    // 请求构造
    // ---------------------------------------------------------------------

    /**
     * 构造一个 batch 请求。每个序列是一条 user 消息，chat template 由运行时
     * 依据引擎目录里的 chat_template.jinja 应用 (applyChatTemplate=true)。
     */
    static LLMGenerationRequest buildRequest(int batch, String prompt, int maxNewTokens, float temperature, float topP, long topK, long seed) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        LLMGenerationRequest.Request[] reqs = new LLMGenerationRequest.Request[batch];
        for (int i = 0; i < batch; i++) {
            reqs[i] = new LLMGenerationRequest.Request();

            Message msg = new Message();
            msg.role(new BytePointer("user"));
            Message.MessageContent content = new Message.MessageContent();
            content.type(new BytePointer("text"));
            content.content(new BytePointer(prompt));
            msg.contents(content);
            reqs[i].messages(msg);
        }
        // Request[] 作为 std::vector<Request> 的适配器传入: 需要连续的 Request 数组。
        LLMGenerationRequest.Request array = new LLMGenerationRequest.Request(batch);
        for (int i = 0; i < batch; i++) {
            LLMGenerationRequest.Request dst = array.getPointer(i);
            copyRequest(reqs[i], dst);
        }
        req.requests(array);

        req.temperature(temperature);
        req.topP(topP);
        req.topK(topK);
        req.maxGenerateLength(maxNewTokens);
        req.samplingSeed(new org.bytedeco.javacpp.LongPointer(seed).put(seed));
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);
        req.enableThinking(false);
        req.ignoreEos(true);
        req.skipSpecialTokens(true);
        return req;
    }

    /** 把 src 的字段搬到 dst (两者都是 native Request 指针)。 */
    private static void copyRequest(LLMGenerationRequest.Request src, LLMGenerationRequest.Request dst) {
        dst.messages(src.messages());
        dst.presencePenalty(src.presencePenalty());
        dst.frequencyPenalty(src.frequencyPenalty());
        dst.repetitionPenalty(src.repetitionPenalty());
    }

    static String longPrompt(int approxTokens) {
        StringBuilder sb = new StringBuilder("下面是一段用于压测 prefill 的长文本，请仔细阅读后回答问题。\n");
        int i = 0;
        while (sb.length() < approxTokens * 2 && i < 400) {
            sb.append("第").append(i + 1)
              .append("段：TensorRT Edge-LLM 在边缘设备上运行大语言模型，")
              .append("使用分页 KV cache、ragged batching、投机解码与 CUDA Graph 等技术。\n");
            i++;
        }
        sb.append("问题：这段文本主要讲了什么？请简要回答。");
        return sb.toString();
    }

    // ---------------------------------------------------------------------
    // 主流程
    // ---------------------------------------------------------------------

    public static void main(String[] argv) throws Exception {
        Args args = Args.parse(argv);

        System.out.println("========== TensorRT Edge-LLM Turbo Bench ==========");
        System.out.println("engine dir      : " + args.engineDir);
        System.out.println("checkpoint dir  : " + (args.checkpointDir == null ? "(embedded weights)" : args.checkpointDir));
        System.out.println("draft engine    : " + (args.draftEngineDir == null ? "(none)" : args.draftEngineDir));
        System.out.println("warmup/iter     : " + args.warmup + "/" + args.iterations);
        System.out.println("max new tokens  : " + args.maxNewTokens);
        System.out.println("batch           : " + args.batch);

        // 1) 加载 Edge-LLM plugin (NvInfer_edgellm_plugin)。
        Pointer pluginHandle = Common.loadEdgellmPluginLib();
        if (pluginHandle == null || pluginHandle.isNull()) {
            throw new IllegalStateException("loadEdgellmPluginLib() failed");
        }

        // 2) 创建 CUDA stream。运行时所有 GPU 工作都排在这条 stream 上。
        CUstream_st stream = new CUstream_st();
        check(cudaStreamCreate(stream), "cudaStreamCreate");

        LLMInferenceRuntime runtime = null;
        try {
            // 3) 部署选项: 引擎目录 / checkpoint / 上下文缓存 / 投机解码 / 压测开关。
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(args.engineDir));
            if (args.checkpointDir != null) {
                options.checkpointDir(new BytePointer(args.checkpointDir));
            }

            // KV cache 复用: context cache 让相同前缀的请求复用已计算的 KV。
            ContextCacheConfig cacheConfig = new ContextCacheConfig();
            cacheConfig.enabled(args.contextCache);
            cacheConfig.maxRecords(1024);
            cacheConfig.encoderEmbeddingCacheBudgetBytes(0);
            options.contextCacheConfig(cacheConfig);

            // 压测选项: gpuTiming 使用 CUDA event 计时; forcedAcceptanceLength=-1 使用自然接受。
            RuntimeBenchmarkOptions bench = new RuntimeBenchmarkOptions();
            bench.maxDecodeRounds(0);
            bench.forcedAcceptanceLength(-1);
            bench.gpuTiming(args.gpuTiming);
            options.benchmark(bench);

            // 投机解码: 需要配套的 draft engine。
            boolean specEnabled = false;
            if (args.spec || args.draftEngineDir != null) {
                if (args.draftEngineDir == null) {
                    System.out.println("[spec] 跳过: 未提供 --draft-engine-dir (draft engine 必须与 base 一起构建)");
                } else {
                    SpecDecodeDraftingConfig drafting = new SpecDecodeDraftingConfig();
                    drafting.draftTopK(new IntPointer(1));   // 1 = chain, >1 = tree
                    drafting.draftingStep(new IntPointer(6));
                    options.draftingConfig(drafting);
                    specEnabled = true;
                }
            }

            runtime = new LLMInferenceRuntime(options, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(init)");

            System.out.println("world size      : " + runtime.worldSize());
            System.out.println("max batch size  : " + runtime.maxBatchSize());
            System.out.println("max input len   : " + runtime.getBaseModelMaxInputLength());
            System.out.println("hidden size     : " + runtime.getBaseModelHiddenSize());
            System.out.println("has draft model : " + runtime.hasDraftModel());
            System.out.println("default strategy: " + str(runtime.getDefaultDecodingStrategyName()));
            System.out.println("spec strategy   : " + str(runtime.getSpeculativeDecodingStrategyName()));

            // 4) 捕获 decode CUDA Graph: 固定 shape 的 decode 用 graph 回放, 降低 launch 开销。
            if (args.graph) {
                boolean captured = runtime.captureDecodingCUDAGraph(stream);
                check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(graph)");
                System.out.println("cuda graph      : " + (captured ? "captured" : "not captured (eager decode)"));
            }

            Profiling.setProfilingEnabled(args.gpuTiming);

            // 5) 分场景压测。
            runPrefillScenario(runtime, args, stream);
            runDecodeScenario(runtime, args, stream);
            runKvReuseScenario(runtime, args, stream);
            if (specEnabled || runtime.hasDraftModel()) {
                runSpecScenario(runtime, args, stream);
            } else {
                System.out.println("\n[spec] 跳过投机解码场景 (引擎没有 draft model)");
            }
            runStressScenario(runtime, args, stream);

            Profiling.setProfilingEnabled(false);

            // 6) 汇总累计指标。
            printMetrics(runtime);

            check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        } finally {
            if (runtime != null) {
                runtime.close();
            }
            cudaStreamDestroy(stream);
            stream.close();
            if (pluginHandle != null) {
                pluginHandle.close();
            }
        }
    }

    // ---------------------------------------------------------------------
    // 场景 1: prefill (长输入, 短输出)
    // ---------------------------------------------------------------------

    static void runPrefillScenario(LLMInferenceRuntime runtime, Args args, CUstream_st stream) throws Exception {
        int promptTokens = args.promptTokens > 0 ? args.promptTokens : 512;
        String prompt = longPrompt(promptTokens);
        int maxNew = Math.min(args.maxNewTokens, 8);
        System.out.println("\n---------- [1] Prefill (长 prompt, 输出 " + maxNew + " tokens) ----------");

        List<Double> wall = new ArrayList<>();
        List<Double> ttft = new ArrayList<>();
        long inputTokens = 0;
        long reused = 0;

        for (int it = 0; it < args.warmup + args.iterations; it++) {
            LLMGenerationRequest req = buildRequest(args.batch, prompt, maxNew, 0.7f, 0.8f, 50, 1234);
            LLMGenerationResponse resp = new LLMGenerationResponse();

            long t0 = System.nanoTime();
            boolean ok = runtime.handleRequest(req, resp, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(prefill)");
            long t1 = System.nanoTime();
            if (!ok) {
                throw new IllegalStateException("prefill handleRequest failed");
            }
            if (it >= args.warmup) {
                wall.add((t1 - t0) / 1e6);
                // TTFT 近似: 首次 decode 之前的 prefill 时间 (这里用整体墙钟近似)
                ttft.add((t1 - t0) / 1e6);
                inputTokens += first(resp.inputTokenCounts());
                reused += first(resp.reusedInputTokenCounts());
            }
            if (args.dumpText) {
                System.out.println("  out: " + str(resp.outputTexts()));
            }
        }
        Stats s = new Stats(wall);
        printStage("prefill wall", s);
        double tokPerSec = inputTokens / (s.mean() / 1e3);
        System.out.printf(Locale.ROOT, "  %-22s n=%3d  mean=%8.2f ms  p50=%8.2f  p90=%8.2f  p99=%8.2f  max=%8.2f%n"
            + "  input tokens/req=%.0f  reused=%d  prefill 吞吐≈%.1f tok/s%n", "prefill wall", s.n(), s.mean(), s.pct(50.0), s.pct(90.0), s.pct(99.0), s.max(), (double)inputTokens / (double)Math.max(1, args.iterations), reused, tokPerSec);
    }

    // ---------------------------------------------------------------------
    // 场景 2: decode (短输入, 长输出)
    // ---------------------------------------------------------------------

    static void runDecodeScenario(LLMInferenceRuntime runtime, Args args, CUstream_st stream) throws Exception {
        String prompt = "用一段话介绍你自己。";
        System.out.println("\n---------- [2] Decode (短 prompt, 输出 " + args.maxNewTokens + " tokens) ----------");

        List<Double> wall = new ArrayList<>();
        long generated = 0;
        long rounds = 0;

        for (int it = 0; it < args.warmup + args.iterations; it++) {
            LLMGenerationRequest req = buildRequest(args.batch, prompt, args.maxNewTokens, 0.7f, 0.8f, 50, 42);
            LLMGenerationResponse resp = new LLMGenerationResponse();

            long t0 = System.nanoTime();
            boolean ok = runtime.handleRequest(req, resp, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(decode)");
            long t1 = System.nanoTime();
            if (!ok) {
                throw new IllegalStateException("decode handleRequest failed");
            }
            if (it >= args.warmup) {
                wall.add((t1 - t0) / 1e6);
                generated += args.maxNewTokens;
                rounds += first(resp.decodeRoundCounts());
            }
        }
        Stats s = new Stats(wall);
        printStage("decode wall", s);
        double tokPerSec = generated / (s.mean() / 1e3);
        System.out.printf(Locale.ROOT, "  %-22s n=%3d  mean=%8.2f ms  p50=%8.2f  p90=%8.2f  p99=%8.2f  max=%8.2f%n"
            + "  generated=%d  rounds=%d  decode 吞吐≈%.1f tok/s  (每 token %.2f ms)%n", "decode wall", s.n(), s.mean(), s.pct(50.0), s.pct(90.0), s.pct(99.0), s.max(), generated, rounds, tokPerSec, tokPerSec > 0.0 ? 1000.0 / tokPerSec : 0.0);
    }

    // ---------------------------------------------------------------------
    // 场景 3: KV cache 复用 (context cache)
    // ---------------------------------------------------------------------

    static void runKvReuseScenario(LLMInferenceRuntime runtime, Args args, CUstream_st stream) throws Exception {
        System.out.println("\n---------- [3] KV cache / 上下文复用 ----------");
        System.out.println("  context cache: " + (args.contextCache ? "enabled" : "disabled (加 --context-cache 启用)"));

        String system = "你是一个严谨的助手，回答要简洁。";
        String prompt = system + "\n" + longPrompt(256);

        for (int round = 0; round < 2; round++) {
            LLMGenerationRequest req = buildRequest(1, prompt, 16, 0.2f, 0.8f, 50, 7);
            LLMGenerationResponse resp = new LLMGenerationResponse();
            long t0 = System.nanoTime();
            boolean ok = runtime.handleRequest(req, resp, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(kv)");
            long t1 = System.nanoTime();
            if (!ok) {
                throw new IllegalStateException("kv reuse handleRequest failed");
            }
            System.out.printf(Locale.ROOT,
                    "  round %d: %.2f ms  input=%d  reused=%d  new=%d%n",
                    round, (t1 - t0) / 1e6, first(resp.inputTokenCounts()),
                    first(resp.reusedInputTokenCounts()),
                    first(resp.inputTokenCounts()) - first(resp.reusedInputTokenCounts()));
        }

        LLMPrefillMetrics prefill = runtime.getPrefillMetrics();
        System.out.println("  累计 prefill: reused=" + prefill.reusedTokens() + " computed=" + prefill.computedTokens() + " pruned=" + prefill.prunedTokens());
    }

    // ---------------------------------------------------------------------
    // 场景 4: 投机解码
    // ---------------------------------------------------------------------

    static void runSpecScenario(LLMInferenceRuntime runtime, Args args, CUstream_st stream) throws Exception {
        System.out.println("\n---------- [4] 投机解码 (speculative decoding) ----------");
        System.out.println("  strategy: " + EdgeLlmTurboBench.str(runtime.getSpeculativeDecodingStrategyName()) + "  draft model: " + runtime.hasDraftModel());

        String prompt = "请解释什么是投机解码，以及它为什么能加速推理。";
        float[] accepts = new float[args.iterations];
        long verify = 0;
        long generated = 0;

        for (int it = 0; it < args.warmup + args.iterations; it++) {
            LLMGenerationRequest req = buildRequest(1, prompt, args.maxNewTokens, 0.0f, 1.0f, 1, 99);
            LLMGenerationResponse resp = new LLMGenerationResponse();
            boolean ok = runtime.handleRequest(req, resp, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(spec)");
            if (!ok) {
                throw new IllegalStateException("spec handleRequest failed");
            }
            if (it >= args.warmup) {
                FloatPointer acc = resp.specAcceptanceLengths();
                accepts[it - args.warmup] = acc != null && !acc.isNull() && acc.capacity() > 0 ? acc.get(0) : 1.0f;
                verify += first(resp.specVerifyCounts());
                generated += args.maxNewTokens;
            }
        }
        double meanAccept = 1.0;
        if (accepts.length > 0) {
            double sum = 0;
            for (float v : accepts) sum += v;
            meanAccept = sum / accepts.length;
        }
        SpecDecodeGenerationMetrics m = runtime.getSpecDecodeGenerationMetrics();
        System.out.printf(Locale.ROOT, "  平均接受长度=%.2f  verify tokens=%d  generated=%d%n", meanAccept, verify, generated);
        System.out.println("  累计: iterations=" + m.totalIterations() + " generated=" + m.totalGeneratedTokens() + " accepted=" + m.totalAcceptedDraftTokens() + " proposed=" + m.totalProposedDraftTokens());
    }

    // ---------------------------------------------------------------------
    // 场景 5: 吞吐压测
    // ---------------------------------------------------------------------

    static void runStressScenario(LLMInferenceRuntime runtime, Args args, CUstream_st stream) throws Exception {
        System.out.println("\n---------- [5] 吞吐压测 (混合 prompt) ----------");

        List<Double> wall = new ArrayList<>();
        long generated = 0;
        long input = 0;
        int total = args.iterations;
        long t0 = System.nanoTime();

        for (int it = 0; it < args.warmup + total; it++) {
            String prompt = PROMPTS[it % PROMPTS.length];
            LLMGenerationRequest req = buildRequest(args.batch, prompt, args.maxNewTokens, 0.8f, 0.9f, 50, it);
            LLMGenerationResponse resp = new LLMGenerationResponse();
            long r0 = System.nanoTime();
            boolean ok = runtime.handleRequest(req, resp, stream);
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(stress)");
            long r1 = System.nanoTime();
            if (!ok) {
                throw new IllegalStateException("stress handleRequest failed: " + it);
            }
            if (it >= args.warmup) {
                wall.add((r1 - r0) / 1e6);
                generated += (long) args.maxNewTokens * args.batch;
                input += first(resp.inputTokenCounts());
            }
        }
        long elapsedNs = System.nanoTime() - t0;
        Stats s = new Stats(wall);

        double seconds = elapsedNs / 1e9;
        System.out.printf(Locale.ROOT, "  %-22s n=%3d  mean=%8.2f ms  p50=%8.2f  p90=%8.2f  p99=%8.2f  max=%8.2f%n"
            + "  请求数=%d  batch=%d  墙钟=%.2f s%n", "throughput", s.n(), s.mean(), s.pct(50.0), s.pct(90.0), s.pct(99.0), s.max(), total, args.batch, seconds);
        System.out.printf(Locale.ROOT, "  %-22s n=%3d  mean=%8.2f ms  p50=%8.2f  p90=%8.2f  p99=%8.2f  max=%8.2f%n"
            + "  吞吐: %.2f req/s  %.1f gen tok/s  %.1f total tok/s (含 prefill)%n", "throughput", s.n(), s.mean(), s.pct(50.0), s.pct(90.0), s.pct(99.0), s.max(), (double)total / seconds, (double)generated / seconds, (double)(generated + input) / seconds);
    }

    // ---------------------------------------------------------------------
    // 指标
    // ---------------------------------------------------------------------

    static void printMetrics(LLMInferenceRuntime runtime) {
        System.out.println("\n---------- 累计指标 ----------");
        LLMPrefillMetrics prefill = runtime.getPrefillMetrics();
        LLMGenerationMetrics gen = runtime.getGenerationMetrics();
        SpecDecodeGenerationMetrics spec = runtime.getSpecDecodeGenerationMetrics();
        System.out.println("  prefill : reused=" + prefill.reusedTokens() + " computed=" + prefill.computedTokens() + " pruned=" + prefill.prunedTokens());
        System.out.println("  generate: tokens=" + gen.generatedTokens());
        System.out.println("  spec    : iterations=" + spec.totalIterations() + " generated=" + spec.totalGeneratedTokens() + " accepted=" + spec.totalAcceptedDraftTokens() + " proposed=" + spec.totalProposedDraftTokens());
        System.out.println("====================================================");
    }

    // ---------------------------------------------------------------------
    // 工具
    // ---------------------------------------------------------------------

    private static int first(IntPointer p) {
        return p == null || p.isNull() || p.capacity() == 0 ? 0 : p.get(0);
    }

    private static String str(BytePointer p) {
        return p == null || p.isNull() ? "" : p.getString();
    }

    private static void check(int err, String what) {
        if (err != 0) {
            throw new IllegalStateException(what + " failed: cudaError " + err);
        }
    }
}
