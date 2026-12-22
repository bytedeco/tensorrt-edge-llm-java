package org.bytedeco.edgellm.examples;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.cuda.global.cudart;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.Pointer;

import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.edgellm.runtime.StreamChannel;
import org.bytedeco.edgellm.runtime.StreamChunk;
import org.bytedeco.edgellm.scheduler.EngineConfig;
import org.bytedeco.edgellm.scheduler.EngineMetrics;
import org.bytedeco.edgellm.scheduler.RequestEngine;
import org.bytedeco.edgellm.scheduler.RequestHandle;
import org.bytedeco.edgellm.scheduler.RequestStats;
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
 * 200 条不同对话文本 / 并发 6 的 <b>真·在途批处理 (in-flight batching)</b> 吞吐压测。
 *
 * <h3>为什么必须用 scheduler::RequestEngine</h3>
 * <p>引擎构建时 {@code max_batch=4}, 单次 forward 塞不进第 5 条序列:
 * {@code llmRankRuntime::validateRequestConfig()} 会硬拒绝
 * {@code Requested batch size 6 exceeds maximum supported batch size 4}。</p>
 *
 * <p>{@code RequestEngine} 提供的正是打破这个限制的机制:</p>
 * <ul>
 *   <li>调用方从<b>任意线程</b> {@link RequestEngine#submit} 提交, 不阻塞;</li>
 *   <li>引擎内有一个 actor 线程独占 runtime, 在<b>每步 (step) 边界</b>把新到的请求
 *       并入正在跑的批次, 最多 {@code maxBatchSize} 条同时驻留;</li>
 *   <li>任一序列结束腾出的 slot <b>立即</b>被队列里的下一条补上 —— 不必等整批跑完。</li>
 * </ul>
 * <p>于是对外可以维持任意多条在途请求 (这里 6 条), 而设备侧始终按能力满载 4 路。
 * 这是单引擎最接近"在线服务"的形态, 吞吐显著高于"攒满一批再发"的静态批处理。</p>
 *
 * <pre>
 * java -cp ... org.bytedeco.edgellm.examples.Conversation200Benchmark \
 *     --engine /home/muller/qwen3_0.6b_edge_engine \
 *     --requests 200 --concurrency 6 --max-new-tokens 64
 * </pre>
 */
public final class Conversation200Benchmark {

    // ------------------------------------------------------------------
    // 200 条互不相同的对话文本
    // ------------------------------------------------------------------
    private static final String[] TOPICS = {
        "量子纠缠", "可控核聚变", "mRNA 疫苗", "固态电池", "引力波探测",
        "区块链共识", "光合作用", "蛋白质折叠", "黑洞蒸发", "室温超导",
        "自动驾驶感知", "联邦学习", "边缘计算", "向量数据库", "知识蒸馏",
        "强化学习对齐", "多模态融合", "语音合成", "图像超分", "神经辐射场",
        "分布式事务", "无服务计算", "内存安全", "编译器优化", "形式化验证",
        "零拷贝网络", "RDMA", "协程调度", "垃圾回收", "写时复制",
        "供应链金融", "碳交易市场", "数字孪生", "工业质检", "预测性维护",
        "精准农业", "智慧港口", "城市大脑", "交通流预测", "冷链物流",
        "蛋白质组学", "单细胞测序", "脑机接口", "合成生物学", "微生物组",
        "地震预警", "台风路径", "海洋环流", "冰川消融", "碳循环",
        "期权定价", "风险价值", "高频交易", "做市策略", "资产配置",
        "推荐系统冷启动", "搜索排序", "广告归因", "用户画像", "因果推断",
        "大模型推理加速", "KV Cache 压缩", "投机解码", "量化感知训练", "稀疏专家模型",
        "图神经网络", "对比学习", "扩散模型", "状态空间模型", "混合专家路由",
        "机器人抓取", "SLAM 建图", "运动规划", "力控装配", "无人机编队",
        "卫星组网", "深空通信", "射电望远镜", "中微子探测", "暗物质搜寻",
        "古气候重建", "同位素测年", "物种迁徙", "珊瑚礁修复", "湿地碳汇",
        "中医经络", "循证医学", "药物重定位", "临床试验设计", "医疗器械审评",
        "版权保护", "数据确权", "隐私计算", "同态加密", "安全多方计算",
        "零信任架构", "威胁狩猎", "蜜罐诱捕", "漏洞利用链", "固件签名",
        "操作系统内核", "虚拟化逃逸", "容器镜像精简", "可观测性", "混沌工程",
    };

    private static final String[] INTENTS = {
        "用一句话解释它的核心原理",
        "它目前最大的工程瓶颈是什么",
        "举一个具体的落地案例并说明收益",
        "初学者最该先掌握哪三个概念",
        "它和相邻领域的边界在哪里",
        "如果要做一个最小可行原型, 你会怎么设计",
        "过去五年最重要的突破是什么",
        "有哪些常见误解需要澄清",
        "它在资源受限设备上如何折中",
        "未来十年最可能出现什么变化",
        "请给出一个反例说明它不适用",
        "如何评估它做得好不好",
        "它在规模化时会遇到什么非线性问题",
        "有哪些被低估的风险",
        "用类比的方式向非专业人士讲解",
        "如果要在生产中监控它, 看哪些指标",
        "它和主流替代方案相比取舍如何",
        "请指出一个典型的性能陷阱",
        "它依赖哪些前置基础能力",
        "如果预算只有十分之一, 你会砍掉什么",
        "它的理论下限在哪里",
        "有哪些场景看起来适用其实不适合",
        "如何设计一个可复现的评测集",
        "它在极端输入下的失效模式是什么",
        "如果要做长期维护, 架构上要注意什么",
    };

    /** 生成 n 条互不相同的对话文本。 */
    private static List<String> buildCorpus(int n) {
        List<String> out = new ArrayList<>(n);
        for (int k = 0; k < n; k++) {
            String topic = TOPICS[k % TOPICS.length];
            // 步长 7 与 25/110 都互质, 保证 (topic,intent) 组合在 200 条内不重复
            String intent = INTENTS[(k * 7) % INTENTS.length];
            out.add("第" + (k + 1) + "问: 关于「" + topic + "」, " + intent + "。");
        }
        return out;
    }

    // ------------------------------------------------------------------
    // 参数
    // ------------------------------------------------------------------
    private static final class Args {
        String engineDir;
        int requests = 200;
        int concurrency = 6;
        int maxNewTokens = 64;
        int warmup = 4;
        boolean greedy = true;
        boolean ignoreEos = true;
        long seed = 20261212L;
    }

    private static Args parse(String[] argv) {
        Args a = new Args();
        for (int i = 0; i < argv.length; i++) {
            switch (argv[i]) {
                case "--engine": a.engineDir = argv[++i]; break;
                case "--requests": a.requests = Integer.parseInt(argv[++i]); break;
                case "--concurrency": a.concurrency = Integer.parseInt(argv[++i]); break;
                case "--max-new-tokens": a.maxNewTokens = Integer.parseInt(argv[++i]); break;
                case "--warmup": a.warmup = Integer.parseInt(argv[++i]); break;
                case "--seed": a.seed = Long.parseLong(argv[++i]); break;
                case "--sample": a.greedy = false; break;
                case "--respect-eos": a.ignoreEos = false; break;
                case "-h": case "--help": usage(); System.exit(0); break;
                default: throw new IllegalArgumentException("未知参数: " + argv[i]);
            }
        }
        if (a.engineDir == null) { usage(); System.exit(2); }
        return a;
    }

    private static void usage() {
        System.out.println("用法: Conversation200Benchmark --engine <engineDir> [选项]");
        System.out.println("  --requests N       请求总数 (默认 200)");
        System.out.println("  --concurrency N    同时在途的请求数 (默认 6)");
        System.out.println("  --max-new-tokens N 每请求最大生成 token (默认 64)");
        System.out.println("  --warmup N         预热请求数 (默认 4)");
        System.out.println("  --sample           采样解码 (默认贪心)");
        System.out.println("  --respect-eos      遇 EOS 提前结束 (默认忽略以保证 tok 口径可比)");
    }

    // ------------------------------------------------------------------
    // 请求构造 (单条)
    // ------------------------------------------------------------------
    private static LLMGenerationRequest buildRequest(Args a, String prompt) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.temperature(a.greedy ? 0.0f : 0.7f);
        req.topP(a.greedy ? 1.0f : 0.8f);
        req.topK(a.greedy ? 1 : 50);
        req.maxGenerateLength(a.maxNewTokens);
        req.samplingSeed(new LongPointer(1).put(a.seed));
        req.ignoreEos(a.ignoreEos);
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);
        req.enableThinking(false);

        LLMGenerationRequest.Request reqs = new LLMGenerationRequest.Request(1);
        reqs.position(0);
        Message msg = new Message(1);
        msg.role(new BytePointer("user"));
        Message.MessageContent content = new Message.MessageContent(1);
        content.type(new BytePointer("text"));
        content.content(new BytePointer(prompt));
        msg.contents(content);
        msg.hasContent(true);
        msg.contentIsArray(false);
        reqs.messages(msg);
        reqs.position(0);
        req.requests(reqs);
        return req;
    }

    // ------------------------------------------------------------------
    // 统计
    // ------------------------------------------------------------------
    private static final class Result {
        int index;
        boolean ok;
        long submitNanos;
        long doneNanos;
        int generatedTokens;
        int promptTokens;
        int textBytes;
        long ttftUs = -1;
        long queueUs = -1;
        String error;
    }

    /**
     * 逐 token 精确统计。
     *
     * <p>不走 {@code LLMGenerationResponse}: 它上面的 {@code outputIds}
     * ({@code vector<vector<int32_t>>}) 目前没有生成绑定, 而 {@code outputTexts} 是
     * {@code vector<string>} —— 单请求只有一个元素, 拿不到 token 数。</p>
     *
     * <p>权威来源是 {@code StreamChannel}: actor 线程每步把 delta token 逐个推成
     * {@link StreamChunk}, 其 {@code tokenIds} 就是本次增量 (spec-decode 下可能 >1),
     * 累加即是精确的输出 token 数; {@code promptTokenCount} 是经过 chat template
     * 与媒体展开之后的真实输入长度。</p>
     */
    private static final class Counts {
        int outTokens;
        int promptTokens = -1;
        int textChars;
        boolean finished;
        int reason = -1;
    }

    /** 消费一条请求的完整流。会阻塞到 channel 结束。 */
    private static Counts drain(RequestHandle handle) {
        Counts c = new Counts();
        StreamChannel ch = handle.stream();
        StringBuilder sb = new StringBuilder();
        // waitPop 会给一个有限的超时, 返回 null 说明这段时间没新 chunk;
        // 只要 channel 未结束就继续等, 避免把"暂时没数据"误判成"已结束"。
        while (!ch.isFinished() && !ch.isCancelled()) {
            StreamChunk chunk = ch.waitPop(1000);
            if (chunk == null) {
                if (ch.isFinished() || ch.isCancelled()) break;
                continue;
            }
            IntPointer ids = chunk.tokenIds();
            if (ids != null && !ids.isNull()) {
                c.outTokens += (int) ids.capacity();
            }
            if (chunk.promptTokenCount() >= 0) {
                c.promptTokens = chunk.promptTokenCount();
            }
            BytePointer text = chunk.text();
            if (text != null && !text.isNull()) {
                String s = text.getString();
                if (s != null) {
                    c.textChars += s.length();
                    sb.append(s);
                }
            }
            if (chunk.finished()) {
                c.finished = true;
                // reason() 未生成绑定 (Pointer 是上游 scoped enum)
                c.reason = -1;
                break;
            }
        }
        return c;
    }

    private static int promptOf(RequestStats stats) {
        return stats == null ? 0 : stats.promptTokens();
    }

    private static double pct(double[] v, double p) {
        if (v.length == 0) return Double.NaN;
        double[] s = v.clone();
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
        // 必须早于任何 org.bytedeco.edgellm.global.* 的类初始化:
        // 它们的 <clinit> 会立刻 Loader.load(), 而 Loader 只在那刻合并一次
        // platform.preload / library.path。冷缓存下晚一步就报
        // "libcudart.so.13: cannot open shared object file"。
        org.bytedeco.edgellm.presets.BaseTypeMap.configureNativePaths();

        Args a = parse(argv);
        List<String> corpus = buildCorpus(a.requests);

        System.out.println("========== 200 条对话 / 并发 " + a.concurrency + " (in-flight batching) ==========");
        System.out.println("GPU          : " + gpuName());
        System.out.println("engine       : " + a.engineDir);
        System.out.println("请求总数      : " + a.requests);
        System.out.println("并发(在途)    : " + a.concurrency);
        System.out.println("每请求生成    : " + a.maxNewTokens + " tok (ignoreEos=" + a.ignoreEos + ")");
        System.out.println("采样          : " + (a.greedy ? "greedy" : "top-p/top-k"));
        System.out.println("文本样本      : " + corpus.get(0));
        System.out.println("               " + corpus.get(corpus.size() - 1));
        System.out.println("=====================================================================");

        Pointer plugins = Common.loadEdgellmPluginLib();
        if (plugins == null || plugins.isNull()) throw new IllegalStateException("loadEdgellmPluginLib() 失败");

        CUstream_st stream = new CUstream_st();
        if (cudart.cudaStreamCreate(stream) != 0) throw new IllegalStateException("cudaStreamCreate 失败");

        RequestEngine engine = null;
        try {
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(a.engineDir));
            // 在途批处理的前提: KV 存储在加载执行器之前就按 slot 分好,
            // 否则请求无法在 step 边界中途并入正在跑的批次。
            options.requiresSeatedAdmission(true);

            long t0 = System.nanoTime();
            LLMInferenceRuntime runtime = new LLMInferenceRuntime(options, stream);
            cudart.cudaStreamSynchronize(stream);
            int engineMaxBatch = runtime.maxBatchSize();
            int worldSize = runtime.worldSize();
            System.out.printf("runtime 初始化: %.2f s, maxBatch=%d, worldSize=%d, stepped=%s, seated=%s%n", (double)(System.nanoTime() - t0) / 1.0E9, engineMaxBatch, worldSize, runtime.supportsSteppedExecution(), runtime.supportsSeatedAdmission());

            // CUDA Graph 必须在移交给 engine 之前捕获:
            // 之后只有 actor 线程能碰 runtime, 而 actor 没有"首次请求前"的钩子。
            boolean captured = runtime.captureDecodingCUDAGraph(stream);
            cudart.cudaStreamSynchronize(stream);
            System.out.println("decode CUDA Graph: " + captured);

            EngineConfig config = new EngineConfig();
            // 驻留上限必须 = 引擎构建时的 batch, 且不可超:
            // 超了 actor 会让 runtime 去 seat 一个引擎跑不下的行。
            config.maxBatchSize(engineMaxBatch);
            // 已接受但未终结的请求上限, 覆盖队列 + actor 自己的 backlog。
            config.maxPendingRequests(Math.max(256, a.requests));
            config.commandQueueCapacity(256);
            config.scheduling().maxNumTokens(4096);

            // 三参重载 (带 EngineConfig) 是必须的:
            // 两参重载会用默认 EngineConfig{maxBatchSize=1}, 引擎按 1 条序列分配
            // KV page 表, 提交多条即在 actor 线程踩坏内存。
            engine = new RequestEngine(runtime, stream, config);
            // 所有权已交给 engine 的 std::unique_ptr, Java 侧必须彻底放手:
            // deallocate(false) 把 holder 从 GC 队列摘掉但不调析构器,
            // 否则 GC 时会对 engine 正在用的 runtime 再析构一次。
            runtime.deallocate(false);
            runtime = null;

            System.out.println("调度器: running=" + engine.running() + ", queued=" + engine.queued() + ", resident=" + engine.resident());

            // ---------------- 预热 ----------------
            // 用真实请求走一遍完整链路 (admission -> prefill -> decode),
            // 让 CUDA Graph / cuBLAS handle / KV page 全部就绪, 避免第一批吃冷启动。
            for (int i = 0; i < a.warmup; i++) {
                RequestHandle h = engine.submit(buildRequest(a, "预热: 你好"));
                h.get();
            }
            System.out.println("预热完成 (" + a.warmup + " 条)\n");

            // ---------------- 正式压测 ----------------
            Result[] results = new Result[a.requests];
            for (int i = 0; i < a.requests; i++) {
                results[i] = new Result();
                results[i].index = i;
                results[i].promptTokens = -1;
            }
            // 记录每条请求首次被判定为"驻留"的时刻, 用于统计真正的排队时间

            final RequestEngine eng = engine;
            final List<String> corpusF = corpus;
            final int requestsF = a.requests;
            final AtomicInteger next = new AtomicInteger(0);
            // 信号量式的"在途闸门": 同时最多 concurrency 条未终结请求。
            final java.util.concurrent.Semaphore inflight =
                    new java.util.concurrent.Semaphore(a.concurrency);
            final CountDownLatch done = new CountDownLatch(requestsF);
            final AtomicInteger failures = new AtomicInteger();

            long wallStart = System.nanoTime();

            // 一个提交线程 + 一个收集线程即可实现窗口控制:
            // submit() 不阻塞, get() 阻塞。为了让"在途"始终 == concurrency,
            // 每个 slot 由独立的小线程负责"提交->等待->释放闸门"。
            List<Thread> workers = new ArrayList<>(a.concurrency);
            for (int w = 0; w < a.concurrency; w++) {
                Thread th = new Thread(() -> {
                    while (true) {
                        int idx = next.getAndIncrement();
                        if (idx >= requestsF) return;
                        try {
                            // 闸门只限制"在途", 取任务本身不必阻塞
                            inflight.acquire();
                            Result res = results[idx];
                            try {
                                RequestHandle h = eng.submit(buildRequest(a, corpusF.get(idx)));
                                res.submitNanos = System.nanoTime();
                                // 关键: 必须消费 stream, 且必须等它 finished。
                                // actor 线程只在 channel 被读走时才推进该序列的 emit 状态;
                                // 若只调 get() 不读流, 缓冲会一直涨, 且拿不到逐 token 计数。
                                Counts counts = drain(h);
                                res.doneNanos = System.nanoTime();
                                RequestStats st = h.stats();
                                res.generatedTokens = counts.outTokens;
                                res.textBytes = counts.textChars;
                                res.promptTokens = counts.promptTokens >= 0
                                        ? counts.promptTokens : promptOf(st);
                                res.ttftUs = st == null ? -1 : st.timeToFirstTokenUs();
                                res.queueUs = st == null ? -1 : st.queueTimeUs();
                                res.ok = counts.outTokens > 0;
                                if (!res.ok) {
                                    res.error = "未产出 token (finished=" + counts.finished
                                            + ", reason=" + counts.reason + ")";
                                    failures.incrementAndGet();
                                }
                            } finally {
                                inflight.release();
                            }
                        } catch (InterruptedException ie) {
                            Thread.currentThread().interrupt();
                            return;
                        } catch (Throwable t) {
                            failures.incrementAndGet();
                            Result res = results[idx];
                            res.doneNanos = System.nanoTime();
                            res.error = t.getClass().getSimpleName() + ": "
                                    + (t.getMessage() == null ? "" : t.getMessage());
                        } finally {
                            done.countDown();
                        }
                    }
                }, "submit-" + w);
                th.setDaemon(true);
                workers.add(th);
                th.start();
            }
            done.await();
            long wallEnd = System.nanoTime();
            double wallSec = (wallEnd - wallStart) / 1e9;

            // ---------------- 汇总 ----------------
            // 权威 token 计数来自 EngineMetrics::stepTokens(): 设备侧每一步真正采样出的
            // token 总数, 不受绑定层字段缺失影响。单请求口径另有 decodeRoundCounts。
            EngineMetrics mx = engine.metrics();
            long metricTokens = mx.stepTokens();
            long metricSteps = mx.decodeSteps() + mx.promptSteps() + mx.mixedSteps() + mx.decodeSubsetSteps();

            int okCount = 0, failCount = 0;
            long totalGen = 0, totalPrompt = 0, totalBytes = 0;
            List<Double> latMs = new ArrayList<>();
            List<Double> ttftMs = new ArrayList<>();
            List<Double> queueMs = new ArrayList<>();
            for (Result r : results) {
                if (!r.ok) {
                    failCount++;
                    if (failCount <= 3 && r.error != null) System.err.println("  [" + r.index + "] " + r.error);
                    continue;
                }
                okCount++;
                totalGen += r.generatedTokens;
                totalBytes += r.textBytes;
                if (r.promptTokens > 0) totalPrompt += r.promptTokens;
                latMs.add((r.doneNanos - r.submitNanos) / 1e6);
                if (r.ttftUs >= 0) ttftMs.add(r.ttftUs / 1000.0);
                if (r.queueUs >= 0) queueMs.add(r.queueUs / 1000.0);
            }
            double[] lat = latMs.stream().mapToDouble(Double::doubleValue).toArray();
            double[] ttft = ttftMs.stream().mapToDouble(Double::doubleValue).toArray();
            double[] queue = queueMs.stream().mapToDouble(Double::doubleValue).toArray();

            System.out.println("------------------------ 吞吐 ------------------------");
            System.out.printf("墙钟时间          : %.3f s%n", wallSec);
            System.out.printf("成功/失败         : %d / %d%n", okCount, failCount);
            System.out.printf("请求吞吐          : %.2f req/s%n", okCount / wallSec);
            System.out.printf("采样 token 总数   : %d  (EngineMetrics.stepTokens)%n", metricTokens);
            System.out.printf("调度步数(总)      : %d  (prompt=%d decode=%d mixed=%d subset=%d)%n", metricSteps, mx.promptSteps(), mx.decodeSteps(), mx.mixedSteps(), mx.decodeSubsetSteps());
            if (metricSteps > 0) {
                System.out.printf("平均每步 token    : %.2f  (体现 IFB 批内合并程度)%n", (double) metricTokens / metricSteps);
            }
            System.out.printf("输入 token 总数   : %d%n", totalPrompt);
            if (totalPrompt > 0) {
                System.out.printf("综合吞吐(in+out)  : %.2f tok/s%n", (metricTokens + totalPrompt) / wallSec);
            }
            System.out.printf("输出文本总字节    : %d  (平均 %.1f B/请求)%n", totalBytes, okCount == 0 ? 0.0 : (double)totalBytes / (double)okCount);
            if (okCount > 0) {
                System.out.printf("单请求平均生成    : %.1f tok  (stepTokens / 成功请求数)%n", (double)metricTokens / (double)okCount);
            }

            System.out.println();
            System.out.println("------------------------ 延迟 ------------------------");
            System.out.printf("单请求 E2E p50/p90/p99: %.1f / %.1f / %.1f ms%n", Conversation200Benchmark.pct(lat, 50.0), Conversation200Benchmark.pct(lat, 90.0), Conversation200Benchmark.pct(lat, 99.0));
            System.out.printf("单请求 E2E mean/min/max: %.1f / %.1f / %.1f ms%n", Arrays.stream(lat).average().orElse(Double.NaN), Arrays.stream(lat).min().orElse(Double.NaN), Arrays.stream(lat).max().orElse(Double.NaN));
            if (ttft.length > 0) {
                System.out.printf("TTFT(排队+prefill) p50/p90/p99: %.1f / %.1f / %.1f ms%n", Conversation200Benchmark.pct(ttft, 50.0), Conversation200Benchmark.pct(ttft, 90.0), Conversation200Benchmark.pct(ttft, 99.0));
            }
            if (queue.length > 0) {
                System.out.printf("调度排队 p50/p90/p99: %.1f / %.1f / %.1f ms%n", Conversation200Benchmark.pct(queue, 50.0), Conversation200Benchmark.pct(queue, 90.0), Conversation200Benchmark.pct(queue, 99.0));
            }

            System.out.println();
            System.out.println("------------------- 在途批处理生效证据 -------------------");
            System.out.println("调度器终态    : running=" + engine.running() + ", queued=" + engine.queued() + ", resident=" + engine.resident());
            System.out.println("提交/接纳     : submitted=" + mx.submitted() + ", completed=" + mx.completed() + ", failed=" + mx.failed() + ", refused=" + mx.refused());
            // admittedMidFlight = 会话正在跑时被并入的请求数。> 0 就证明确实发生了
            // 在途批处理, 而不是"攒满一批再发"。
            System.out.println("在途并入次数  : " + mx.admittedMidFlight()
                    + (mx.admittedMidFlight() > 0
                        ? "  <== 真·in-flight batching 生效 (有请求在会话运行中被中途并入)"
                        : "  (本次无中途并入, 可能请求到达过于集中)"));
            System.out.println("容量不足拒绝  : " + mx.stallsNoCapacity());
            // 每步驻留序列数 = 批内并发度, 接近 maxBatchSize 说明设备被打满
            System.out.println("累计步内序列数: " + mx.stepSequences() + " (maxBatchSize=" + engineMaxBatch + ")");
            if (metricSteps > 0) {
                System.out.printf("步内平均并发度: %.2f / %d%n", (double)mx.stepSequences() / (double)metricSteps, engineMaxBatch);
            }
            System.out.println("=====================================================================\n");

        } finally {
            if (engine != null) {
                // 没绑定 shutdown(): 走 JavaCPP 的 close() -> deallocate() -> 析构,
                // 上游析构函数会 join actor 线程 (官方注释: destructor implies shutdown)。
                try { engine.close(); } catch (Throwable ignore) { }
            }
            try { cudart.cudaStreamDestroy(stream); } catch (Throwable ignore) { }
        }
    }

    private Conversation200Benchmark() { }
}
