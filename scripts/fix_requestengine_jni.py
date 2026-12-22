#!/usr/bin/env python3
"""恢复 RequestEngine 两参/三参构造函数的 JNI allocate 实现。

JavaCPP 无法自动绑定 unique_ptr<void> / std::function 参数, 把它们打桩了。
这里手写 JNI:
  - 三参: 从 LLMInferenceRuntime 的裸指针构造 unique_ptr 并 move 进 RequestEngine
  - 两参: SessionFactory (std::function) 测试接缝, 实际生产不用, 保持 stub
"""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "target/javacpp/jniScheduler.cpp")
s = p.read_text(encoding="utf-8")
# RequestEngine 头文件只前向声明 LLMInferenceRuntime,
# 我们需要完整类型来构造 unique_ptr
if '#include "runtime/llmInferenceRuntime.h"' not in s:
    s = s.replace('#include "scheduler/requestEngine.h"',
                  '#include "runtime/llmInferenceRuntime.h"\n#include "scheduler/requestEngine.h"', 1)

sig3 = "JNIEXPORT void JNICALL Java_org_bytedeco_edgellm_scheduler_RequestEngine_allocate__Lorg_bytedeco_edgellm_runtime_LLMInferenceRuntime_2Lorg_bytedeco_javacpp_Pointer_2Lorg_bytedeco_edgellm_scheduler_EngineConfig_2"
i = s.find(sig3)
if i < 0:
    print("三参 allocate 未找到")
    sys.exit(1)
brace = s.index("{", i)
depth, j = 0, brace
while j < len(s):
    if s[j] == "{": depth += 1
    elif s[j] == "}":
        depth -= 1
        if depth == 0: break
    j += 1

impl3 = sig3 + """(JNIEnv* env, jobject obj, jobject arg0, jobject arg1, jobject arg2) {
    trt_edgellm::rt::LLMInferenceRuntime* runtimePtr = (trt_edgellm::rt::LLMInferenceRuntime*)jlong_to_ptr(env->GetLongField(arg0, JavaCPP_addressFID));
    cudaStream_t stream = (cudaStream_t)jlong_to_ptr(env->GetLongField(arg1, JavaCPP_addressFID));
    trt_edgellm::rt::scheduler::EngineConfig* configPtr = (trt_edgellm::rt::scheduler::EngineConfig*)jlong_to_ptr(env->GetLongField(arg2, JavaCPP_addressFID));
    if (runtimePtr == NULL) {
        env->ThrowNew(JavaCPP_getClass(env, 9), "runtime is NULL in RequestEngine constructor");
        return;
    }
    // @UniquePtr 参数: 接管 runtime 指针所有权
    std::unique_ptr<trt_edgellm::rt::LLMInferenceRuntime> runtime(runtimePtr);
    // 清除 Java 侧的地址, 防止 Pointer.deallocate() 二次释放
    env->SetLongField(arg0, JavaCPP_addressFID, ptr_to_jlong(NULL));
    jthrowable exc = NULL;
    try {
        trt_edgellm::rt::scheduler::RequestEngine* rptr = new trt_edgellm::rt::scheduler::RequestEngine(
            std::move(runtime), stream, *configPtr);
        env->SetLongField(obj, JavaCPP_addressFID, ptr_to_jlong(rptr));
    } catch (...) {
        exc = JavaCPP_handleException(env, 9);
    }
    if (exc != NULL) env->Throw(exc);
}"""
s = s[:i] + impl3 + s[j+1:]
p.write_text(s, encoding="utf-8")
print("恢复 RequestEngine 三参 allocate")
