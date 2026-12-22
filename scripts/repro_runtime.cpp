// 用原生 C++ 加载同一个 Edge-LLM 引擎, 验证引擎本身是否可加载。
// 若本程序正常, 则 Java 侧崩溃必然是 JNI 绑定 (DeploymentOptions 按值拷贝) 的问题。
#include "common/trtUtils.h"
#include "runtime/llmInferenceRuntime.h"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    std::string engineDir = argc > 1 ? argv[1] : "/home/muller/qwen3_0.6b_edge_engine";
    std::string ckptDir = argc > 2 ? argv[2] : "/home/muller/models/Qwen3-0.6B";

    auto plugin = trt_edgellm::loadEdgellmPluginLib();
    std::printf("plugin loaded: %s\n", plugin ? "yes" : "no");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("cudaStreamCreate failed\n");
        return 1;
    }

    trt_edgellm::rt::DeploymentOptions options;
    options.engineDir = engineDir;
    options.checkpointDir = ckptDir;
    std::printf("options.engineDir = %s\n", options.engineDir.c_str());

    std::printf("构造 LLMInferenceRuntime (C++ 侧, 无 JNI)...\n");
    trt_edgellm::rt::LLMInferenceRuntime runtime(options, stream);
    std::printf("ok: worldSize=%d maxBatchSize=%d\n", runtime.worldSize(), runtime.maxBatchSize());

    cudaStreamDestroy(stream);
    return 0;
}
