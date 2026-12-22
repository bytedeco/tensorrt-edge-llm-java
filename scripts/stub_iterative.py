#!/usr/bin/env python3
"""迭代打桩: 反复编译 JNI cpp, 把标准库模板实例化错误定位到所属 JNI 函数并打桩。"""
import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

BASE = Path("/home/muller/IdeaProjects/edgellm-javacpp-bridge")
spec = importlib.util.spec_from_file_location("stub", BASE / "scripts/stub_broken_jni.py")
stub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stub)

KEEP_PREFIXES = tuple(stub.KEEP)

def run(cmd):
    p = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
    return p.stdout + p.stderr

cpp = Path(sys.argv[1])
cmd = shlex.split(sys.argv[2])
for it in range(30):
    out = run(cmd + [str(cpp)])
    errs = [(int(m.group(1)), m.group(2))
            for m in re.finditer(rf'{re.escape(str(cpp))}:(\d+):\d+: error: (.*)', out)]
    # 也匹配 "required from here" 里指向 cpp 的行
    reqs = [int(m.group(1)) for m in re.finditer(rf'{re.escape(str(cpp))}:(\d+):\d+:\s+required from here', out)]
    lines = set(errs and [e[0] for e in errs] or []) | set(reqs)
    if not lines:
        print(f"{cpp.name}: 干净 (第 {it} 轮)")
        sys.exit(0)
    text = cpp.read_text(encoding="utf-8")
    # JavaCPP 的回调包装函数 (Class::operator()) 不是 JNIEXPORT, 但同样可能
    # 生成编译不过的 SharedPtrAdapter<void> 等代码, 必须一起纳入打桩范围。
    callback_re = re.compile(r"^void\* (JavaCPP_\w+::operator\(\)\([^;{]*\)) \{", re.M)
    callback_spans = []
    for m in callback_re.finditer(text):
        start = m.start()
        brace = text.find("{", m.end() - 1)
        if brace < 0:
            continue
        depth, i = 0, brace
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        callback_spans.append((start, i + 1, m.group(1)))
    spans = sorted(stub.function_spans(text) + callback_spans, key=lambda x: x[0])
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    bad = set()
    for ln in lines:
        off = line_starts[ln - 1]
        hit = [(s, e, n) for s, e, n in spans if s <= off < e]
        if not hit:
            print(f"  第 {ln} 行错误不属于任何函数")
            continue
        n = hit[0][2]
        if n.startswith(KEEP_PREFIXES):
            print(f"  !! KEEP 函数编译失败: {n}: {dict(errs).get(ln, '')[:80]}")
            sys.exit(1)
        bad.add(hit[0])
    for s, e, n in sorted(bad, key=lambda x: x[0], reverse=True):
        sig = text[s:e]
        head = sig[:sig.find("{")].rstrip()
        m = re.match(r"JNIEXPORT\s+(\S+)\s+JNICALL\s+(\w+)", head)
        ret_is_void = m is not None and m.group(1) == "void"
        if m is None and not head.startswith("void*"):
            print(f"  无法生成桩: {n} (签名: {head[:80]})")
            sys.exit(1)
        body = stub.stub_body(ret_is_void, n)
        if m is None:
            # 非 JNI 回调没有 env 参数, 直接返回空指针即可 (调用方已有异常路径)。
            body = "{ return 0; }"
        text = text[:s] + head + " " + body + text[e:]
        print(f"  打桩 {n}")
    cpp.write_text(text, encoding="utf-8")
print(f"{cpp.name}: 30 轮后仍失败")
return_code = 1
sys.exit(return_code)
