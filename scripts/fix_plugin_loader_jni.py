#!/usr/bin/env python3
"""恢复被 JavaCPP 打桩的 Common.loadEdgellmPluginLib JNI 实现。

C++ 返回 std::unique_ptr<void, DlDeleter>, JavaCPP 无法生成正确的 JNI
(unique_ptr<void> 无默认删除器语义)。这里手写 JNI: 调用真实的 C++ 函数,
把 dlopen 得到的句柄作为 Pointer 返回给 Java。
"""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "target/javacpp/jniCommon.cpp")
s = p.read_text(encoding="utf-8")
head = "JNIEXPORT jobject JNICALL Java_org_bytedeco_edgellm_global_Common_loadEdgellmPluginLib(JNIEnv* env, jclass cls)"
i = s.find(head)
if i < 0:
    print("函数未找到")
    sys.exit(1)
brace = s.index("{", i)
depth, j = 0, brace
while j < len(s):
    if s[j] == "{":
        depth += 1
    elif s[j] == "}":
        depth -= 1
        if depth == 0:
            break
    j += 1
impl = head + """ {
    // 调用上游 C++ 实现: dlopen("libNvInfer_edgellm_plugin.so"), 返回句柄。
    // unique_ptr 由临时对象持有; release() 后句柄随进程常驻 (插件库加载一次即可)。
    auto handle = trt_edgellm::loadEdgellmPluginLib();
    void* raw = handle.release();
    jobject rarg = NULL;
    if (raw != NULL) {
        rarg = JavaCPP_createPointer(env, 0);
        if (rarg != NULL) {
            env->SetLongField(rarg, JavaCPP_addressFID, ptr_to_jlong(raw));
        }
    }
    return rarg;
}"""
s = s[:i] + impl + s[j + 1:]
p.write_text(s, encoding="utf-8")
print("恢复 loadEdgellmPluginLib")
