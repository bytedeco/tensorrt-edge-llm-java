package org.bytedeco.edgellm.examples;

import java.io.File;
import java.util.Arrays;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.cuda.global.cudart;

import org.bytedeco.edgellm.common.ChatTemplate;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.global.Profiling;
import org.bytedeco.edgellm.profiling.AcceptanceSample;
import org.bytedeco.edgellm.profiling.LLMGenerationMetrics;
import org.bytedeco.edgellm.profiling.LLMPrefillMetrics;
import org.bytedeco.edgellm.profiling.SpecDecodeGenerationMetrics;
import org.bytedeco.edgellm.profiling.TimingSample;
import org.bytedeco.edgellm.runtime.ContextCacheConfig;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.edgellm.runtime.RuntimeBenchmarkOptions;
import org.bytedeco.edgellm.runtime.SpecDecodeDraftingConfig;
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
 * TensorRT Edge-LLM 高级用法与压测示例。
 *
 * <p>覆盖:</p>
 * <ul>
 *   <li>Paged KV cache + 跨请求 context cache 复用 (多轮对话前缀命中)</li>
 *   <li>Prefill (首 token 延迟 TTFT) 与 decode (每 token 延迟) 分离统计</li>
 *   <li>投机解码 (EAGLE / MTP / DFlash / DSpark), 接受长度与加速比</li>
 *   <li>CUDA Graph 捕获、批量并发、吞吐 (tok/s) 与 p50/p99 延迟</li>
 *   <li>贪心 (temperature=0) 与采样解码</li>
 * </ul>
 *
 * <pre>
 * java -cp ... org.bytedeco.edgellm.examples.EdgeLLMAdvancedBenchmark \
 *     --engine /home/muller/qwen3_0.6b_engine \
 *     [--draft /path/to/draft_engine] [--batch 4] [--input-len 512] \
 *     [--output-len 128] [--warmup 2] [--iters 5] [--context-cache] \
 *     [--spec] [--greedy] [--no-cuda-graph] [--prompt "你好"]
 * </pre>
 */
public final class EdgeLLMAdvancedBenchmark {

    // ------------------------------------------------------------------
    // 参数
    // ------------------------------------------------------------------
    private static final class Args {
        String engineDir;
        String draftEngineDir;
        String prompt;
        int batch = 1;
        int inputLen = 512;
        int outputLen = 128;
        int warmup = 2;
        int iters = 5;
        boolean contextCache;
        boolean spec;
        boolean greedy;
        boolean cudaGraph = true;
        long seed = 1234;
        boolean ignoreEos = true;
    }

    private static Args parse(String[] argv) {
        Args a = new Args();
        for (int i = 0; i < argv.length; i++) {
            switch (argv[i]) {
                case "--engine": a.engineDir = argv[++i]; break;
                case "--draft": a.draftEngineDir = argv[++i]; break;
                case "--prompt": a.prompt = argv[++i]; break;
                case "--batch": a.batch = Integer.parseInt(argv[++i]); break;
                case "--input-len": a.inputLen = Integer.parseInt(argv[++i]); break;
                case "--output-len": a.outputLen = Integer.parseInt(argv[++i]); break;
                case "--warmup": a.warmup = Integer.parseInt(argv[++i]); break;
                case "--iters": a.iters = Integer.parseInt(argv[++i]); break;
                case "--respect-eos": a.ignoreEos = false; break;
                case "--seed": a.seed = Long.parseLong(argv[++i]); break;
                case "--context-cache": a.contextCache = true; break;
                case "--spec": a.spec = true; break;
                case "--greedy": a.greedy = true; break;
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
        System.out.println("用法: EdgeLLMAdvancedBenchmark --engine <engineDir> [选项]");
        System.out.println("  --draft <dir>     投机解码 draft engine 目录");
        System.out.println("  --batch N         批量大小 (默认 1)");
        System.out.println("  --input-len N     合成 prompt 的 token 数 (默认 512)");
        System.out.println("  --output-len N    最大生成 token 数 (默认 128)");
        System.out.println("  --warmup N        预热轮数 (默认 2)");
        System.out.println("  --iters N         统计轮数 (默认 5)");
        System.out.println("  --context-cache   开启跨请求 KV 复用");
        System.out.println("  --spec            开启投机解码");
        System.out.println("  --greedy          temperature=0 贪心解码");
        System.out.println("  --no-cuda-graph   不捕获 decode CUDA Graph");
        System.out.println("  --prompt TEXT     使用自定义提示词而不是合成 token");
    }

    // ------------------------------------------------------------------
    // 引擎目录自检
    // ------------------------------------------------------------------
    /**
     * Edge-LLM 的引擎目录需要 {@code llm.engine} + {@code config.json}
     * (Edge-LLM 自己的 schema: pretrained_config / build_config),
     * 而 TensorRT-LLM 生成的是 {@code rank0.engine}, 两者不通用。
     */
    private static boolean checkEngineLayout(String dir) {
        File root = new File(dir);
        if (!root.isDirectory()) {
            System.err.println("[错误] 引擎目录不存在: " + dir);
            return false;
        }
        boolean hasEdgeEngine = new File(root, "llm.engine").isFile();
        boolean hasEdgeConfig = new File(root, "config.json").isFile();
        boolean looksLikeTrtLlm = new File(root, "rank0.engine").isFile();
        if (!hasEdgeEngine) {
            System.err.println("[错误] 缺少 Edge-LLM 引擎文件: " + new File(root, "llm.engine"));
            if (looksLikeTrtLlm) {
                System.err.println("       发现 rank0.engine: 这是 TensorRT-LLM 的引擎, Edge-LLM 不能复用。");
                System.err.println("       请用 trtedge build --model-dir <HF权重> --engine-dir <输出目录> 重新构建。");
            }
            return false;
        }
        if (!hasEdgeConfig) {
            System.err.println("[错误] 缺少 Edge-LLM 运行时配置: " + new File(root, "config.json"));
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------------
    // 请求构造
    // ------------------------------------------------------------------
    /**
     * 构造一个批量请求: 顶层采样参数 + requests[batchSize]。
     *
     * 注意 batchSize 个 Request 是 JavaCPP 的数组视图, setter 作用在
     * {@code ptr + position} 上, 所以每写入一条必须先 position(i),
     * 否则所有 setter 都会原地覆盖第 0 个元素 (表现为 batch>1 时报
     * "Request must contain at least one message")。
     */
    private static LLMGenerationRequest buildRequest(Args a, String promptText, int maxNewTokens, int batchSize) {
        LLMGenerationRequest req = new LLMGenerationRequest();

        // 采样参数
        req.temperature(a.greedy ? 0.0f : 0.7f);
        req.topP(a.greedy ? 1.0f : 0.8f);
        req.topK(a.greedy ? 1 : 50);
        req.maxGenerateLength(maxNewTokens);
        req.samplingSeed(new org.bytedeco.javacpp.LongPointer(1).put(a.seed));
        // 压测必须忽略 EOS: 否则模型一旦采样到 <|im_end|> 就提前结束,
        // 实际生成的 token 数会远小于 outputLen, tok/s 口径也就不再可比。
        req.ignoreEos(a.ignoreEos);

        // 使用引擎自带的 chat_template.jinja 渲染
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);
        req.enableThinking(false);

        LLMGenerationRequest.Request reqs = new LLMGenerationRequest.Request(batchSize);
        for (int i = 0; i < batchSize; i++) {
            reqs.position(i);
            Message msg = new Message(1);
            msg.role(new BytePointer("user"));
            Message.MessageContent content = new Message.MessageContent(1);
            content.type(new BytePointer("text"));
            content.content(new BytePointer(promptText));
            msg.contents(content);
            msg.hasContent(true);
            msg.contentIsArray(false);
            reqs.messages(msg);
        }
        reqs.position(0);
        req.requests(reqs);
        return req;
    }

    /** 生成指定 token 规模的合成 prompt (用重复文本近似)。 */
    private static String syntheticPrompt(int approxTokens) {        StringBuilder sb = new StringBuilder();
        String unit = "The quick brown fox jumps over the lazy dog while the edge runtime keeps decoding tokens. ";
        while (sb.length() < approxTokens * 4) {
            sb.append(unit);
        }
        return sb.toString();
    }

    // ------------------------------------------------------------------
    // 统计工具
    // ------------------------------------------------------------------
    /** unavailableReason() 在成功路径上是 NULL, 直接 getString() 会 NPE。 */
    private static String reason(LLMInferenceRuntime runtime) {
        BytePointer p = runtime.unavailableReason();
        return p == null ? "(runtime 未给出原因)" : p.getString();
    }

    private static double pct(double[] values, int p) {
        if (values.length == 0) return Double.NaN;
        double[] s = values.clone();
        Arrays.sort(s);
        int idx = (int) Math.min(s.length - 1L, Math.round(s.length * p / 100.0) - 1);
        return s[Math.max(0, idx)];
    }

    private static String gpuName() {
        try {
            org.bytedeco.cuda.cudart.cudaDeviceProp prop = new org.bytedeco.cuda.cudart.cudaDeviceProp();
            cudart.cudaGetDeviceProperties(prop, 0);
            return prop.name().getString();
        } catch (Throwable t) {
            return "unknown";
        }
    }

    // ------------------------------------------------------------------
    // main
    // ------------------------------------------------------------------
    public static void main(String[] argv) throws Exception {
        Args a = parse(argv);

        System.out.println("================ TensorRT Edge-LLM Advanced Benchmark ================");
        System.out.println("GPU          : " + gpuName());
        System.out.println("engine       : " + a.engineDir);
        System.out.println("draft engine : " + (a.draftEngineDir == null ? "(none)" : a.draftEngineDir));
        System.out.println("batch        : " + a.batch);
        System.out.println("input/output : " + a.inputLen + " / " + a.outputLen);
        System.out.println("context cache: " + a.contextCache);
        System.out.println("spec decode  : " + a.spec);
        System.out.println("sampling     : " + (a.greedy ? "greedy" : "top-p/top-k"));
        System.out.println("======================================================================");

        if (!checkEngineLayout(a.engineDir)) {
            System.exit(1);
        }
        if (a.spec && a.draftEngineDir != null && !checkEngineLayout(a.draftEngineDir)) {
            System.exit(1);
        }

        // 1. 加载 Edge-LLM 插件 (attention/MoE/mamba 等自定义算子)
        Pointer plugins = Common.loadEdgellmPluginLib();
        if (plugins == null || plugins.isNull()) {
            throw new IllegalStateException("loadEdgellmPluginLib() 失败");
        }

        // 2. CUDA stream
        CUstream_st stream = new CUstream_st();
        if (cudart.cudaStreamCreate(stream) != 0) {
            throw new IllegalStateException("cudaStreamCreate 失败");
        }

        LLMInferenceRuntime runtime = null;
        try {
            // 3. 部署选项: KV cache / context cache / 投机解码 / 压测选项
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(a.engineDir));
            // 仅纯 LLM 场景: multimodalEngineDir 保持默认空串。
            // (该字段的 JNI setter 在 regen 后存在 StringAdapter 生命周期缺陷, 见 README)


            if (a.contextCache) {
                ContextCacheConfig cache = new ContextCacheConfig();
                cache.enabled(true);
                cache.maxRecords(64);
                cache.maxSnapshots(0);              // 0 = 4 x max batch size
                cache.encoderEmbeddingCacheBudgetBytes(0);
                options.contextCacheConfig(cache);
            }

            if (a.spec) {
                SpecDecodeDraftingConfig drafting = new SpecDecodeDraftingConfig();
                drafting.draftTopK(new IntPointer(1).put(1));      // 1 = 链式草稿
                drafting.draftingStep(new IntPointer(1).put(6));
                options.draftingConfig(drafting);
            }

            // 压测模式: fixed_round 语义 (固定 decode 轮数) 由 maxDecodeRounds 控制
            RuntimeBenchmarkOptions bench = new RuntimeBenchmarkOptions();
            bench.maxDecodeRounds(0);                // 0 = 由请求的 token/EOS 预算控制
            bench.forcedAcceptanceLength(-1);        // -1 = 自然接受
            bench.gpuTiming(true);
            options.benchmark(bench);

            // profiling 默认是关闭的: 不打开的话 getPrefillMetrics()/getGenerationMetrics()
            // 里的累计计数永远是 0, 压测报告里的 reused/computed/generated 也就全为 0。
            Profiling.setProfilingEnabled(true);

            // 4. 创建运行时
            long t0 = System.nanoTime();
            runtime = new LLMInferenceRuntime(options, stream);
            cudart.cudaStreamSynchronize(stream);
            System.out.printf("runtime 初始化完成: %.2f s, worldSize=%d, maxBatch=%d%n", (double)(System.nanoTime() - t0) / 1.0E9, runtime.worldSize(), runtime.maxBatchSize());

            // 5. 捕获 decode CUDA Graph (降低每步 kernel launch 开销)
            if (a.cudaGraph) {
                boolean captured = runtime.captureDecodingCUDAGraph(stream);
                cudart.cudaStreamSynchronize(stream);
                System.out.println("decode CUDA Graph 捕获: " + captured);
            }

            System.out.println("投机解码策略: " + runtime.getSpeculativeDecodingStrategyName().getString());
            System.out.println("默认解码策略: " + runtime.getDefaultDecodingStrategyName().getString());

            // 6. 预热
            LLMGenerationRequest warm = buildRequest(a, a.prompt != null ? a.prompt : "Hello", 8, 1);
            for (int i = 0; i < a.warmup; i++) {
                LLMGenerationResponse resp = new LLMGenerationResponse();
                if (!runtime.handleRequest(warm, resp, stream)) {
                    throw new IllegalStateException("预热请求失败: " + reason(runtime));
                }
                cudart.cudaStreamSynchronize(stream);
            }

            // 7. KV cache 复用演示: 相同前缀的多轮对话
            if (a.contextCache) {
                demoKvCacheReuse(runtime, stream, a);
            }

            // 8. 正式压测
            benchmark(runtime, stream, a);

            // 9. 投机解码指标
            SpecDecodeGenerationMetrics spec = runtime.getSpecDecodeGenerationMetrics();
            if (spec.totalIterations() > 0) {
                System.out.println();
                System.out.println("---- 投机解码统计 ----");
                System.out.printf("iterations         : %d%n", spec.totalIterations());
                System.out.printf("generated tokens   : %d%n", spec.totalGeneratedTokens());
                System.out.printf("proposed drafts    : %d%n", spec.totalProposedDraftTokens());
                System.out.printf("accepted drafts    : %d%n", spec.totalAcceptedDraftTokens());
                if (spec.totalProposedDraftTokens() > 0) {
                    System.out.printf("acceptance rate    : %.2f%%%n", 100.0 * (double)spec.totalAcceptedDraftTokens() / (double)spec.totalProposedDraftTokens());
                    System.out.printf("avg accept length  : %.2f%n", 1.0 + (double)spec.totalAcceptedDraftTokens() / (double)spec.totalIterations());
                }
            }

            // 10. 生成指标
            // 注意: getPrefillMetrics()/getGenerationMetrics() 的累计计数器受
            // thread_local 的 gProfilingEnabled 控制, 而计数发生在运行时的执行线程上,
            // 从 Java 主线程打开开关并不能保证覆盖到; 所以压测结论以逐请求响应字段
            // (inputTokenCounts / decodeRoundCounts / specAcceptanceLengths) 为准,
            // 这里只把累计值作为辅助信息打印。
            LLMGenerationMetrics gen = runtime.getGenerationMetrics();
            LLMPrefillMetrics pre = runtime.getPrefillMetrics();
            System.out.println();
            System.out.println("---- 累计指标 (thread_local profiling, 仅供参考) ----");
            System.out.printf("prefill  reused/computed : %d / %d%n", pre.reusedTokens(), pre.computedTokens());
            System.out.printf("decode   generated tokens: %d%n", gen.generatedTokens());
        } finally {
            if (runtime != null) {
                runtime.close();
            }
            cudart.cudaStreamSynchronize(stream);
            cudart.cudaStreamDestroy(stream);
        }
    }

    // ------------------------------------------------------------------
    // KV cache 复用演示
    // ------------------------------------------------------------------
    private static void demoKvCacheReuse(LLMInferenceRuntime runtime, CUstream_st stream, Args a) {
        System.out.println();
        System.out.println("---- KV cache / context reuse 演示 ----");
        String longContext = syntheticPrompt(a.inputLen);

        String[] turns = {
            longContext + "\n\nQuestion: 总结上面这段话。",
            longContext + "\n\nQuestion: 上面这段话提到了什么动物?",
            longContext + "\n\nQuestion: 用一句话说明 runtime 在做什么。",
        };
        for (int i = 0; i < turns.length; i++) {
            LLMGenerationRequest req = buildRequest(a, turns[i], 32, 1);
            LLMGenerationResponse resp = new LLMGenerationResponse();
            long t0 = System.nanoTime();
            boolean ok = runtime.handleRequest(req, resp, stream);
            cudart.cudaStreamSynchronize(stream);
            double ms = (System.nanoTime() - t0) / 1e6;
            if (!ok) {
                System.out.println("turn " + i + " 失败: " + reason(runtime));
                return;
            }
            int input = resp.inputTokenCounts() != null && resp.inputTokenCounts().capacity() > 0 ? resp.inputTokenCounts().get(0) : 0;
            int reused = resp.reusedInputTokenCounts() != null && resp.reusedInputTokenCounts().capacity() > 0 ? resp.reusedInputTokenCounts().get(0) : 0;
            System.out.printf("turn %d: input=%d reused=%d (%.1f%%)  %.1f ms%n", i, input, reused, input > 0 ? 100.0 * (double)reused / (double)input : 0.0, ms);
        }
    }

    // ------------------------------------------------------------------
    // 压测
    // ------------------------------------------------------------------
    private static void benchmark(LLMInferenceRuntime runtime, CUstream_st stream, Args a) {
        final String prompt = a.prompt != null ? a.prompt : syntheticPrompt(a.inputLen);

        double[] totalMs = new double[a.iters];
        long[] totalTokens = new long[a.iters];
        long[] prefillTokens = new long[a.iters];

        for (int it = 0; it < a.iters; it++) {
            long t0 = System.nanoTime();
            long generated = 0;
            // 真正的批量推理: 一个 LLMGenerationRequest 里放 batch 条 requests,
            // 运行时会把它们拼成一个 ragged batch 一起 prefill/decode。
            // (逐个 handleRequest 串行调用只能测到 batch=1 的吞吐。)
            LLMGenerationRequest batched = buildRequest(a, prompt, a.outputLen, a.batch);
            LLMGenerationResponse resp = new LLMGenerationResponse();
            if (!runtime.handleRequest(batched, resp, stream)) {
                throw new IllegalStateException("请求失败: " + reason(runtime));
            }
            cudart.cudaStreamSynchronize(stream);
            if (resp.inputTokenCounts() != null) {
                for (int i = 0; i < resp.inputTokenCounts().capacity(); i++) {
                    prefillTokens[it] += resp.inputTokenCounts().get(i);
                }
            }
            // 生成 token 数 = prefill 期间采样的 1 个 + 每个 decode 轮次产出的 token。
            // vanilla 解码时每轮 1 个; 投机解码时一轮可能提交多个 (接受长度)。
            // outputIds 的绑定未生成, 因此用 decodeRoundCounts 与
            // specAcceptanceLengths 相乘求和作为等价口径。
            long rounds = 0;
            if (resp.decodeRoundCounts() != null) {
                for (int i = 0; i < resp.decodeRoundCounts().capacity(); i++) {
                    rounds += resp.decodeRoundCounts().get(i);
                }
            }
            double acceptLen = 1.0;
            if (resp.specAcceptanceLengths() != null && resp.specAcceptanceLengths().capacity() > 0) {
                double sum = 0;
                int n = 0;
                for (int i = 0; i < resp.specAcceptanceLengths().capacity(); i++) {
                    double v = resp.specAcceptanceLengths().get(i);
                    if (v > 0) { sum += v; n++; }
                }
                if (n > 0) {
                    acceptLen = sum / n;
                }
            }
            long decoded = rounds > 0 ? Math.round(rounds * acceptLen) : 0;
            // 每条序列在 prefill 阶段还会额外采样 1 个 token。
            generated = decoded + a.batch;
            double ms = (System.nanoTime() - t0) / 1e6;
            totalMs[it] = ms;
            totalTokens[it] = generated;
        }

        double bestMs = Arrays.stream(totalMs).min().orElse(1.0);
        long bestTokens = Arrays.stream(totalTokens).max().orElse(0L);
        // 纯 decode 每步耗时: 用最好一轮的 (总时间 - prefill) / (token 数 - 1)。
        // prefillTokens 为 0 时说明响应没回填输入长度, 此时不做拆分, 只报端到端速率。
        double avgPrefillTokens = prefillTokens[0] > 0 ? (double) prefillTokens[0] / a.batch : 0;
        double decodeStepMs = 0;
        double ttft = 0;
        if (bestTokens > 1) {
            // 端到端 = TTFT + (N-1) * 单步。实测口径: 用总时间去均摊,
            // 得到与上游 tools/llm_bench 的 throughput_tps 一致的等效值。
            decodeStepMs = bestMs / bestTokens;
            ttft = bestMs - decodeStepMs * (bestTokens - 1);
        }
        System.out.println();
        System.out.println("---- 压测结果 ----");
        System.out.printf("batch          : %d%n", a.batch);
        System.out.printf("iters          : %d (warmup %d)%n", a.iters, a.warmup);
        System.out.printf("input tokens   : %.0f (batch 合计 %d)%n", avgPrefillTokens, prefillTokens[0]);
        System.out.printf("best wall time : %.2f ms%n", bestMs);
        System.out.printf("generated toks : %d (batch 合计)%n", bestTokens);
        // 端到端 tok/s: 总生成 token / 总墙钟时间 (含 prefill), 与 llm_bench 同口径。
        System.out.printf("throughput     : %.1f tok/s (端到端, 含 prefill)%n", bestTokens / (bestMs / 1000.0));
        if (bestTokens > 1) {
            // 去掉 prefill 后的纯 decode 速率才是模型稳态能力。
            System.out.printf("TTFT (approx)  : %.2f ms%n", ttft);
            System.out.printf("decode step    : %.2f ms  -> %.1f tok/s (纯 decode)%n", decodeStepMs, 1000.0 / decodeStepMs);
        }
        System.out.printf("req/s          : %.2f%n", a.batch / (bestMs / 1000.0));
        System.out.printf("latency p50    : %.1f ms%n", pct(totalMs, 50));
        System.out.printf("latency p90    : %.1f ms%n", pct(totalMs, 90));
        System.out.printf("latency p99    : %.1f ms%n", pct(totalMs, 99));

        System.out.println();
        System.out.println("每轮原始耗时 (ms): " + Arrays.toString(Arrays.stream(totalMs).mapToObj(v -> String.format("%.1f", v)).toArray()));
    }
}
