#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扫描上游 C++ 头文件, 生成 "简单类型名 -> 完整限定名" 映射表 (ns_type_map.tsv)。

JavaCPP 生成的 JNI 代码位于全局命名空间, 类型名必须是完整限定名,
例如 trt_edgellm::rt::Tensor 而不是 Tensor。本脚本按 namespace 嵌套
解析 class/struct/enum/using 声明, 输出可被 scripts/qualify_jni.py 使用的映射。
"""
import os
import re
import sys

SRC = "/home/muller/下载/TensorRT-Edge-LLM-0.12.1/cpp"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ns_type_map.tsv")

DECL_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|union)\s+(?:[\w:]+::)?([A-Za-z_]\w*)"
    r"|^\s*(?:enum)\s+(?:class\s+|struct\s+)?([A-Za-z_]\w*)"
    r"|^\s*using\s+([A-Za-z_]\w*)\s*="
)
NS_OPEN = re.compile(r"^\s*namespace\s+([\w:]+)\s*\{?\s*$")
NS_CLOSE = re.compile(r"^\s*\}\s*//\s*namespace")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def scan(path, found):
    try:
        text = strip_comments(open(path, encoding="utf-8", errors="replace").read())
    except OSError:
        return
    stack = []
    for line in text.splitlines():
        m = NS_OPEN.match(line)
        if m:
            stack.append(m.group(1))
            continue
        if NS_CLOSE.match(line) and stack:
            stack.pop()
            continue
        m = DECL_RE.match(line)
        if m:
            name = next(g for g in m.groups() if g)
            qualified = "::".join(stack + [name]) if stack else name
            prev = found.get(name)
            # 同名类型出现在多个命名空间时, 优先保留真正的定义而非前置声明:
            # 规则: 更短的限定名优先; 长度相同则保留先出现的同名同层 namespace 前缀 (稳定)。
            if prev is None or len(qualified) < len(prev):
                found[name] = qualified


def main():
    found = {}
    namespaces = set()
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith((".h", ".hpp", ".cuh")):
                path = os.path.join(root, f)
                scan(path, found)
                # 收集所有命名空间名, 它们不是类型, 不能出现在映射表里
                try:
                    text = strip_comments(open(path, encoding="utf-8", errors="replace").read())
                except OSError:
                    continue
                for line in text.splitlines():
                    m = NS_OPEN.match(line)
                    if m:
                        namespaces.update(m.group(1).split("::"))
    # 去掉命名空间名
    found = {k: v for k, v in found.items() if k not in namespaces}
    with open(OUT, "w", encoding="utf-8") as fh:
        for name in sorted(found):
            fh.write(f"{name}\t{found[name]}\n")
    print(f"写出 {len(found)} 条映射 -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
