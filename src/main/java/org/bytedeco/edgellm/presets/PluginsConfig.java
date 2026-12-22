package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * TensorRT 插件层: cpp/plugins 全部公开头文件
 * (attention / moe / gemm / mamba / gdn / norm / sparse ... 各 plugin)。
 */
@Properties(
    value = @Platform(
        preload = {"edgellm_jnicudart", "NvInfer_edgellm_plugin", "nvinfer@.10", "nvonnxparser@.10", "nvrtc@.13", "cudart@.13"},
        link = "NvInfer_edgellm_plugin",
        includepath = {
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/cpp",
            "/home/muller/miniconda3/include",
            "/home/muller/IdeaProjects/edgellm-javacpp-bridge/cuda-stubs",
            "/home/muller/trt10_root/include",
            "/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include",
        },
        include = {
            "plugins/allReducePlugin/allReducePlugin.h",
            "plugins/attentionPlugin/attentionPlugin.h",
            "plugins/dflash2GroupedDynamicConvPlugin/dflash2GroupedDynamicConvPlugin.h",
            "plugins/dflashTargetKVCacheUpdatePlugin/dflashTargetKVCacheUpdatePlugin.h",
            "plugins/dualGemmPlugin/dualGemmPlugin.h",
            "plugins/fp16MoePlugin/fp16MoePlugin.h",
            "plugins/fusedNvfp4GemmAllReducePlugin/fusedNvfp4GemmAllReducePlugin.h",
            "plugins/gatedDeltaNet/gatedDeltaNetPlugin.h",
            "plugins/gemma4AudioAttentionPlugin/gemma4AudioAttentionPlugin.h",
            "plugins/int4GroupwiseGemmPlugin/int4GroupwiseGemmPlugin.h",
            "plugins/int4GroupwiseGemmPluginV2/cuteDslInt4Gemm.h",
            "plugins/int4GroupwiseGemmPluginV2/cuteDslInt4Gemv.h",
            "plugins/int4GroupwiseGemmPluginV2/int4GroupwiseGemmPluginV2.h",
            "plugins/int4MoePlugin/int4MoePlugin.h",
            "plugins/layerNormPlugin/layerNormPlugin.h",
            "plugins/lowRankCandidateHeadPlugin/lowRankCandidateHeadPlugin.h",
            "plugins/mamba/causalConv1dPlugin.h",
            "plugins/mamba/mambaPlugin.h",
            "plugins/nvfp4A16BlackwellMoePlugin/nvfp4A16BlackwellMoePlugin.h",
            "plugins/nvfp4A16GemmPlugin/nvfp4A16BlackwellDispatchPolicy.h",
            "plugins/nvfp4A16GemmPlugin/nvfp4A16BlackwellGemmPlugin.h",
            "plugins/nvfp4A16GemmPlugin/nvfp4A16GemmPlugin.h",
            "plugins/nvfp4A16MoePlugin/nvfp4A16MoePlugin.h",
            "plugins/nvfp4DualGemmPlugin/nvfp4DualGemmPlugin.h",
            "plugins/nvfp4MoePlugin/nvfp4MoePlugin.h",
            "plugins/nvfp4MoePluginGeforce/nvfp4MoePluginGeforce.h",
            "plugins/pleGatherPlugin/pleGatherPlugin.h",
            "plugins/q8_0LinearPlugin/q8_0LinearPlugin.h",
            "plugins/qkvConcatPlugin/qkvConcatPlugin.h",
            "plugins/qsaAttentionPlugin/qsaAttentionPlugin.h",
            "plugins/rmsNormPlugin/rmsNormPlugin.h",
            "plugins/sparseAttentionPlugin/sparseAttentionPlugin.h",
            "plugins/utils/pluginUtils.h",
            "plugins/utils/raggedPluginMetadata.h",
            "plugins/vitAttentionPlugin/vitAttentionPlugin.h",
            "plugins/w2a16GemmPlugin/w2a16GemmPlugin.h",
            "plugins/w2a16MoePlugin/w2a16MoePlugin.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.plugins",
    global = "org.bytedeco.edgellm.global.Plugins"
)
public class PluginsConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap
            .put(new Info("__half", "__nv_bfloat16", "__nv_fp8_e4m3", "__nv_fp8_e5m2").skip())
            ;
    }
}
