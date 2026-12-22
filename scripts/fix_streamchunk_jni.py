#!/usr/bin/env python3
"""修复 JavaCPP 为 std::optional<StreamChunk> 生成的错误 JNI 代码。

JavaCPP 把 `std::optional<StreamChunk> tryPop()/waitPop()` 的返回值写成
    new StreamChunk(ptr->tryPop())     // 没有这种构造函数
正确的做法是先取出 optional, 有值时再构造 StreamChunk:
    auto opt = ptr->tryPop();
    new StreamChunk(*opt)
"""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "target/javacpp/jniRuntime.cpp")
s = p.read_text(encoding="utf-8")
changed = 0
for method in ("tryPop()", "waitPop(arg0)"):
    old = f"rptr = new trt_edgellm::rt::StreamChunk(ptr->{method});"
    if old not in s:
        continue
    opt = method.split("(")[0]
    call = method
    if opt == "waitPop":
        # Java 侧形参是 int(毫秒), C++ 侧期望 std::chrono::milliseconds
        call = "waitPop(std::chrono::milliseconds(arg0))"
    new = (f"auto ropt = ptr->{call};\n"
           f"        rptr = ropt ? new trt_edgellm::rt::StreamChunk(*ropt) : NULL;")
    s = s.replace(old, new)
    changed += 1
    print(f"fixed {method}")
if changed:
    p.write_text(s, encoding="utf-8")
