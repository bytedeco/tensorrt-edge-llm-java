package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * Action / agent 层: cpp/action 全部公开头文件 (动作模型 KV 批、alpamayo runner)。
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
            "action/actionKvBatch.h",
            "action/actionModelTypes.h",
            "action/actionUtils.h",
            "action/alpamayo1ActionRunner.h",
            "action/alpamayo1RunnerUtils.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.action",
    global = "org.bytedeco.edgellm.global.Action"
)
public class ActionConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap
            .put(new Info("trt_edgellm::action").pointerTypes("@Namespace(\"trt_edgellm::action\")"))
            // ActionKvBatchView 的成员全是**引用** (KVPageTable const&, Tensor const&,
            // std::vector<int64_t> const&), 引用成员没有默认构造函数, 也不能被数组化。
            // JavaCPP 默认仍会为 struct 生成 new T() 与 new T[n] 的 allocate,
            // 生成出来的代码必然编译失败:
            //   error: use of deleted function 'ActionKvBatchView::ActionKvBatchView()'
            //   error: uninitialized reference member in 'struct ActionKvBatchView'
            // 它只能由 C++ 侧 materialize() 返回, Java 不该自己 new。
            // 用 skip() 去掉构造/数组分配, 但保留类型本身 (作为函数返回值使用)。
            .put(new Info("trt_edgellm::rt::ActionKvBatchView").skip())
            // mropeDeltas 是 std::vector<int64_t> const&: 只读引用, 不可能赋值。
            // JavaCPP 生成的 setter 会写 const 对象 -> "passing const std::vector as
            // 'this' argument discards qualifiers"。去掉 setter, 只留 getter。
            .put(new Info("trt_edgellm::rt::ActionKvBatchView::mropeDeltas").skip())
            // setKvAllGather 的形参是 std::function<bool(void const*, void*, int, CUstream_st*)>。
            // std::function 已被 skip, JavaCPP 把形参退化成 char*, 于是
            //   cannot convert 'char*' to 'KvAllGatherFn'
            // 这个回调需要从 Java 侧注册 lambda, 当前没有对应机制, 直接跳过该 setter。
            .put(new Info("trt_edgellm::rt::Alpamayo1ActionRunner::setKvAllGather").skip());
    }
}
