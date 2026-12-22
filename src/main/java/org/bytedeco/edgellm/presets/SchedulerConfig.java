package org.bytedeco.edgellm.presets;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 调度层: cpp/scheduler 全部公开头文件 (请求协调、批量调度、命令队列)。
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
            "scheduler/batchCompatibility.h",
            "scheduler/commandQueue.h",
            "scheduler/engineChannel.h",
            "scheduler/engineCommand.h",
            "scheduler/requestCoordinator.h",
            "scheduler/requestEngine.h",
            "scheduler/requestIdentity.h",
            "scheduler/requestRecord.h",
            "scheduler/schedulingPolicy.h",
            "scheduler/stepPlanner.h",
        },
        define = {"NDEBUG", "EDGELLM_CUDA_VERSION=13200", "NV_TENSORRT_MAJOR=10", "NV_TENSORRT_MINOR=16", "NV_TENSORRT_PATCH=1"},
        compiler = {"-std=c++17"}
    ),
    target = "org.bytedeco.edgellm.scheduler",
    global = "org.bytedeco.edgellm.global.Scheduler"
)
public class SchedulerConfig extends BaseTypeMap {
    @Override public void map(InfoMap infoMap) {
        super.map(infoMap);
        infoMap
            .put(new Info("trt_edgellm::scheduler").pointerTypes("@Namespace(\"trt_edgellm::scheduler\")"))
            // ShutdownMode / IfbSchedulingMode 等 scoped enum: JavaCPP 默认不生成对应类,
            // 导致 shutdown(mode) 这类接口整体被跳过。映射成 int 即可按序号传值。
            .put(new Info("trt_edgellm::scheduler::ShutdownMode").valueTypes("int")
                    .pointerTypes("IntPointer").cast())
            .put(new Info("trt_edgellm::scheduler::IfbSchedulingMode").valueTypes("int")
                    .pointerTypes("IntPointer").cast())
            .put(new Info("trt_edgellm::scheduler::SchedulingPolicy").valueTypes("int")
                    .pointerTypes("IntPointer").cast())
            .put(new Info("trt_edgellm::scheduler::PreemptionMode").valueTypes("int")
                    .pointerTypes("IntPointer").cast())
            // RequestEngine 的第三参是 EngineConfig config = {}。JavaCPP 对带默认值的形参
            // 只生成"省略该参数"的重载, 于是 Java 侧永远拿默认 EngineConfig{}(maxBatchSize=1),
            // 引擎按 1 条序列分配 KV page, 提交多条会在 actor 线程踩坏内存。
            // 用 skipDefaults 而不是 javaText(""): 前者让 JavaCPP 丢掉默认值、生成完整签名
            // 的重载; 后者会把 RequestEngine 的全部构造器一起抑制掉 (三参构造随之消失)。
            // 构造器按 "类::类" 全名匹配 info, 所以名字必须写成 RequestEngine::RequestEngine。
            .put(new Info("trt_edgellm::scheduler::RequestEngine::RequestEngine",
                          "trt_edgellm::rt::scheduler::RequestEngine::RequestEngine").skipDefaults());
    }
}
