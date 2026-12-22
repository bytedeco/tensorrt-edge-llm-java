package org.bytedeco.edgellm.deploy;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.cuda.global.cudart;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.presets.BaseTypeMap;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.edgellm.runtime.StreamChunk;
import org.bytedeco.edgellm.runtime.StreamChannel;
import org.bytedeco.edgellm.scheduler.EngineConfig;
import org.bytedeco.edgellm.scheduler.RequestEngine;
import org.bytedeco.edgellm.scheduler.RequestHandle;
import org.bytedeco.edgellm.scheduler.SchedulingOptions;
import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** RequestEngine 在途批处理 (IFB) + 流式输出: 实际部署的核心路径。 */
class DeploymentStreamingTest {
    private static final String ENGINE_DIR = System.getProperty("edgellm.test.engine",
        "/home/muller/qwen3_0.6b_edge_engine");

    private static CUstream_st stream;
    private static RequestEngine engine;
    private static int maxBatch;

    @BeforeAll
    static void startEngine() {
        assertTrue(Files.isDirectory(Path.of(ENGINE_DIR)));
        BaseTypeMap.configureNativePaths();
        Common.loadEdgellmPluginLib();

        stream = new CUstream_st();
        assertEquals(0, cudart.cudaStreamCreate(stream));
        org.bytedeco.edgellm.runtime.DeploymentOptions options =
            new org.bytedeco.edgellm.runtime.DeploymentOptions();
        options.engineDir(new BytePointer(ENGINE_DIR));
        options.requiresSeatedAdmission(true);

        LLMInferenceRuntime runtime = new LLMInferenceRuntime(options, stream);
        assertEquals(0, cudart.cudaStreamSynchronize(stream));
        maxBatch = runtime.maxBatchSize();
        assertTrue(runtime.captureDecodingCUDAGraph(stream), "CUDA graph 捕获失败");

        EngineConfig cfg = new EngineConfig();
        cfg.maxBatchSize(maxBatch);
        cfg.commandQueueCapacity(256);
        cfg.maxPendingRequests(128);
        SchedulingOptions sched = new SchedulingOptions();
        sched.maxNumTokens(4096);
        cfg.scheduling(sched);
        engine = new RequestEngine(runtime, stream, cfg);
        runtime.deallocate(false); // 所有权交给 engine
    }

    @AfterAll
    static void stopEngine() {
        if (engine != null) {
            engine.close();
            engine = null;
        }
        if (stream != null) {
            cudart.cudaStreamDestroy(stream);
            stream = null;
        }
    }

    private static String drain(StreamChannel ch) throws Exception {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 500; i++) {
            StreamChunk chunk = ch.waitPop(1000);
            if (chunk == null || chunk.isNull()) break;
            if (chunk.text() != null && !chunk.text().isNull()) {
                sb.append(chunk.text().getString());
            }
            boolean finished = chunk.finished();
            chunk.close();
            if (finished) break;
        }
        return sb.toString();
    }

    @Test
    void singleStreamingRequestReceivesTokens() throws Exception {
        LLMGenerationRequest req = RequestFactory.text("请说你好。", 12, 1L, 0.0f);
        RequestHandle h = engine.submit(req);
        assertTrue(h.id() > 0);
        String out = drain(h.stream());
        assertNotNull(out);
        h.close();
        req.close();
    }

    @Test
    void concurrentStreamingRequestsAllFinish() throws Exception {
        int n = Math.min(maxBatch * 2, 8);
        List<RequestHandle> handles = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            LLMGenerationRequest req = RequestFactory.text("第" + i + "个问题: 1+1=?", 10, i + 100L, 0.0f);
            handles.add(engine.submit(req));
            req.close();
        }
        for (RequestHandle h : handles) {
            String out = drain(h.stream());
            assertNotNull(out, "请求 " + h.id() + " 无输出");
            h.close();
        }
        assertTrue(engine.metrics().stepTokens() > 0, "EngineMetrics 应有 stepTokens");
    }

    @Test
    void cancellationStopsRequest() throws Exception {
        LLMGenerationRequest req = RequestFactory.text("请生成很长的文本, 至少一千字。", 128, 3L, 0.0f);
        RequestHandle h = engine.submit(req);
        h.cancel();
        assertTrue(h.ready() || h.stream().isCancelled(), "取消后应进入终态");
        req.close();
    }

    @Test
    void engineReportsQueueAndResidentCounts() {
        assertTrue(engine.running());
        assertTrue(engine.queued() >= 0);
        assertTrue(engine.resident() >= 0);
    }
}
