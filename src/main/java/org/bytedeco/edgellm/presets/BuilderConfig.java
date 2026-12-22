package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 引擎构建层: cpp/builder 全部公开头文件 (LLM / 视觉 / 音频 / action builder 及 safety 子模块)。
 */
@Properties(
    value = @Platform(
        preload = {"edgellm_jnicudart", "NvInfer_edgellm_plugin", "nvinfer@.10", "nvonnxparser@.10", "nvrtc@.13", "cudart@.13"},
        link = "edgellm_builder_java",
        includepath = {
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/cpp",
            "/home/muller/miniconda3/include",
            "/home/muller/IdeaProjects/edgellm-javacpp-bridge/cuda-stubs",
            "/home/muller/trt10_root/include",
            "/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include",
        },
        include = {
            "builder/actionBuilder.h",
            "builder/audioBuilder.h",
            "builder/builderUtils.h",
            "builder/llmBuilder.h",
            "builder/safety/internVLConfig.h",
            "builder/safety/remoteAutoTuningUtils.h",
            "builder/safety/safetyBuilderConfig.h",
            "builder/safety/safetyEngineSerialization.h",
            "builder/safety/safetyLLMBuilder.h",
            "builder/safety/safetyLLMShapeUtils.h",
            "builder/safety/safetyPluginLoader.h",
            "builder/safety/safetyVisualBuilder.h",
            "builder/safety/safetyVisualShapeUtils.h",
            "builder/visualBuilder.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.builder",
    global = "org.bytedeco.edgellm.global.Builder"
)
public class BuilderConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap
            .put(new Info("trt_edgellm::builder").pointerTypes("@Namespace(\"trt_edgellm::builder\")"))
            .put(new Info("trt_edgellm::builder::safety").pointerTypes("@Namespace(\"trt_edgellm::builder::safety\")"));
    }
}
