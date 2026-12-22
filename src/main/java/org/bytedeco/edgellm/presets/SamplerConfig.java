package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 采样层: cpp/sampler 全部公开头文件 (采样、惩罚核、diffusion Gemma 采样)。
 */
@Properties(
    value = @Platform(
        preload = {"edgellm_jnicudart", "NvInfer_edgellm_plugin", "nvinfer@.10", "nvonnxparser@.10", "nvrtc@.13", "cudart@.13"},
        link = "edgellm_core",
        includepath = {
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/cpp",
            "/home/muller/miniconda3/include",
            "/home/muller/IdeaProjects/edgellm-javacpp-bridge/cuda-stubs",
            "/home/muller/trt10_root/include",
            "/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include",
        },
        include = {
            "sampler/sampling.h",
            "sampler/penaltyKernels.h",
            "sampler/diffusionGemma/diffusionGemmaSampling.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.sampler",
    global = "org.bytedeco.edgellm.global.Sampler"
)
public class SamplerConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap.put(new Info("trt_edgellm::sampler").pointerTypes("@Namespace(\"trt_edgellm::sampler\")"));
    }
}
