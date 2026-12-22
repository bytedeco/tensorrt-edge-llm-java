package org.bytedeco.edgellm.deploy;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.cuda.global.cudart;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.presets.BaseTypeMap;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;

import java.nio.file.Files;
import java.nio.file.Path;

/**
 * 部署场景测试的共享 fixture: 加载一次 edge engine, 所有测试复用。
 *
 * <p>运行方式:
 * <pre>
 *   mvn -o test -Dedgellm.skip.native.tests=false \
 *       -Dtest=Deployment*Test
 * </pre>
 */
abstract class DeploymentTestBase {
    static final String ENGINE_DIR = System.getProperty("edgellm.test.engine",
        "/home/muller/qwen3_0.6b_edge_engine");

    static CUstream_st stream;
    static LLMInferenceRuntime runtime;
    static int maxBatch;
    static long loadMs;

    @BeforeAll
    static void loadEngine() throws Exception {
        if (!Files.isDirectory(Path.of(ENGINE_DIR))) {
            throw new IllegalStateException("引擎目录不存在: " + ENGINE_DIR);
        }
        // 必须先配置 native 路径, 再初始化任何 global.* 类
        BaseTypeMap.configureNativePaths();
        Common.loadEdgellmPluginLib();

        stream = new CUstream_st();
        if (cudart.cudaStreamCreate(stream) != 0) {
            throw new IllegalStateException("cudaStreamCreate 失败");
        }

        DeploymentOptions options = new DeploymentOptions();
        options.engineDir(new BytePointer(ENGINE_DIR));
        options.requiresSeatedAdmission(true);

        long t0 = System.currentTimeMillis();
        runtime = new LLMInferenceRuntime(options, stream);
        if (cudart.cudaStreamSynchronize(stream) != 0) {
            throw new IllegalStateException("cudaStreamSynchronize 失败");
        }
        loadMs = System.currentTimeMillis() - t0;
        maxBatch = runtime.maxBatchSize();
        if (maxBatch < 1) {
            throw new IllegalStateException("maxBatchSize < 1: " + maxBatch);
        }
        System.out.printf("[DeploymentTestBase] 引擎加载完成: maxBatch=%d, %d ms%n", maxBatch, loadMs);
    }

    @AfterAll
    static void closeEngine() {
        if (runtime != null) {
            runtime.close();
            runtime = null;
        }
        if (stream != null) {
            cudart.cudaStreamDestroy(stream);
            stream = null;
        }
    }
}
