package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 多模态层: cpp/multimodal 全部公开头文件 (视觉 / 音频编码器与各模型 runner)。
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
            "multimodal/common/audioUtils.h",
            "multimodal/common/imageUtils.h",
            "multimodal/common/modelTypes.h",
            "multimodal/common/multimodalRunner.h",
            "multimodal/cosmos3/cosmos3EdgeViTRunner.h",
            "multimodal/gemma4/gemma4AudioRunner.h",
            "multimodal/gemma4/gemma4UnifiedAudioRunner.h",
            "multimodal/gemma4/gemma4UnifiedVisionRunner.h",
            "multimodal/gemma4/gemma4ViTRunner.h",
            "multimodal/internvl/internViTRunner.h",
            "multimodal/lfm3/lfm3vlViTRunner.h",
            "multimodal/minimax_h3/minimaxH3Engine.h",
            "multimodal/minimax_h3/minimaxH3Stages.h",
            "multimodal/muse_glimmer/museGlimmerViTRunner.h",
            "multimodal/nemotron_omni/nemotronOmniAudioRunner.h",
            "multimodal/nemotron_omni/nemotronOmniViTRunner.h",
            "multimodal/phi4mm/phi4mmViTRunner.h",
            "multimodal/qwen2/qwenViTRunner.h",
            "multimodal/qwen2_5/qwen25vlViTRunner.h",
            "multimodal/qwen3/qwen3vlViTRunner.h",
            "multimodal/qwen3_omni/audioRunner.h",
            "multimodal/qwen3_omni/cloneEncoderRunner.h",
            "multimodal/qwen3_omni/code2WavRunner.h",
            "multimodal/qwen3_omni/code2WavStage.h",
            "multimodal/qwen3_omni/codePredictor.h",
            "multimodal/qwen3_omni/qwen3omniViTRunner.h",
            "multimodal/qwen3_omni/talkerRunner.h",
            "multimodal/qwen3_omni/talkerRunnerKeys.h",
            "multimodal/qwen3_omni/talkerTextFeed.h",
            "multimodal/qwen3_omni/talkerTokenIds.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.multimodal",
    global = "org.bytedeco.edgellm.global.Multimodal"
)
public class MultimodalConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap.put(new Info("trt_edgellm::multimodal").pointerTypes("@Namespace(\"trt_edgellm::multimodal\")"));
    }
}
