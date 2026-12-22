package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 公共层: cpp/common + cpp/tokenizer + cpp/chatTemplate 的全部公开头文件。
 */
@Properties(
    value = @Platform(
        // preload 里每个名字都会被 JavaCPP 找出来并复制进 cache 目录再加载:
        //  * edgellm_jnicudart     : 我们自己的公共 base 库, 所有 libjni*.so 都 NEEDED 它
        //  * NvInfer_edgellm_plugin: 不在任何 libjni*.so 的 NEEDED 里, 而是被上游
        //    loadEdgellmPluginLib() 用 dlopen 打开 —— 它按「本模块所在目录」找,
        //    所以必须先让 JavaCPP 把它解压到和其它 .so 同一个 cache 目录,
        //    否则只能靠 RUNPATH 里构建机的绝对路径命中, 换机器即失败。
        preload = {"edgellm_jnicudart", "NvInfer_edgellm_plugin", "nvinfer@.10", "nvonnxparser@.10", "nvrtc@.13", "cudart@.13"},
        link = "edgellm_core",
        includepath = {
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/cpp",
            "/home/muller/miniconda3/include",
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/3rdParty/inja/include",
            "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/3rdParty/xgrammar/include",
            "/home/muller/IdeaProjects/edgellm-javacpp-bridge/cuda-stubs",
            "/home/muller/trt10_root/include",
            "/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include",
        },
        include = {
            // common/*.h 全量
            "common/allReducePath.h",
            "common/bindingNames.h",
            "common/checkMacros.h",
            "common/counterRng.h",
            "common/cudaMacros.h",
            "common/cudaUtils.h",
            "common/dataType.h",
            "common/dynamicLibrary.h",
            "common/executionPhase.h",
            "common/fileUtils.h",
            "common/hashUtils.h",
            "common/identityHash.h",
            "common/inputLimits.h",
            "common/logger.h",
            "common/mathUtils.h",
            "common/mmapReader.h",
            "common/pagedKvTypes.h",
            "common/parallelArtifactNames.h",
            "common/ropeUtils.h",
            "common/safetensorsUtils.h",
            "common/skipSoftmaxScaleTable.h",
            "common/specDecodeConfigUtils.h",
            "common/specDecodeLimits.h",
            "common/stringUtils.h",
            "common/tensor.h",
            "common/trtInterop.h",
            "common/trtUtils.h",
            "common/utf8.h",
            "common/version.h",
            // tokenizer/*.h 全量
            "tokenizer/tokenizer.h",
            "tokenizer/tokenEncoder.h",
            "tokenizer/preTokenizer.h",
            "tokenizer/tokenizerUtils.h",
            "tokenizer/unicodeData.h",
            // chatTemplate/*.h 全量
            "chatTemplate/chatTemplate.h",
            "chatTemplate/injaCallbacks.h",
            "chatTemplate/injaJson.h",
            "chatTemplate/injaRenderer.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.common",
    global = "org.bytedeco.edgellm.global.Common"
)
public class CommonConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap
            .put(new Info("trt_edgellm::tokenizer").pointerTypes("@Namespace(\"trt_edgellm::tokenizer\")"))
            .put(new Info("trt_edgellm::chatTemplate").pointerTypes("@Namespace(\"trt_edgellm::chatTemplate\")"));
    }
}
