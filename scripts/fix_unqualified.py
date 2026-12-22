#!/usr/bin/env python3
"""按编译器 "did you mean" 建议自动补全 JNI 生成代码里的未限定类型名。

JavaCPP 有时会把 `trt_edgellm::rt::PageId` 这类 using 别名剥掉命名空间，
生成裸 `PageId`。g++ 的错误信息里已给出限定名建议, 直接采纳即可。

用法: scripts/fix_unqualified.py <jni.cpp> [--rounds 8]
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SUGGEST_RE = re.compile(
    r"‘(?P<name>\w+)’ was not declared in this scope; did you mean ‘(?P<qualified>[\w:]+)’\?"
)


def compile_cmd(path: Path) -> list[str]:
    cuda = "/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux"
    java_home = subprocess.run(
        ["bash", "-lc", 'dirname "$(dirname "$(readlink -f "$(which java)")")"'],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    cp = subprocess.run(
        ["bash", "-lc", 'find ~/.m2 -name javacpp-1.5.14.jar | head -1'],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    src = "/home/muller/下载/TensorRT-Edge-LLM-0.12.1"
    return [
        "g++", "-std=c++17", "-fsyntax-only", "-fmax-errors=400",
        f"-I{java_home}/include", f"-I{java_home}/include/linux", f"-I{cp}",
        f"-I{src}/cpp", "-I/home/muller/miniconda3/include",
        f"-I{src}/3rdParty/inja/include", f"-I{src}/3rdParty/xgrammar/include",
        "-I/home/muller/trt10_root/include", f"-I{cuda}/include",
        f"-I{ROOT}/cuda-stubs", f"-I{ROOT}/cutedsl-include",
        str(path),
    ]


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stderr


def fix(path: Path, rounds: int) -> int:
    text = path.read_text(encoding="utf-8")
    for rnd in range(rounds):
        err = run(compile_cmd(path))
        pairs = {}
        for m in SUGGEST_RE.finditer(err):
            name, qualified = m.group("name"), m.group("qualified")
            # 只在建议确实以该名字结尾且原处是裸标识符时采纳
            if qualified.endswith(name) and "::" in qualified:
                pairs[name] = qualified
        if not pairs:
            print(f"第 {rnd + 1} 轮: 无更多可采纳的命名空间建议")
            break
        changed = 0
        for name, qualified in pairs.items():
            pattern = re.compile(rf"(?<![\w:]){re.escape(name)}(?![\w:])")
            text, n = pattern.subn(qualified, text)
            changed += n
        path.write_text(text, encoding="utf-8")
        print(f"第 {rnd + 1} 轮: 采纳 {len(pairs)} 个类型, 替换 {changed} 处 -> {path.name}")
        if changed == 0:
            break
    err = run(compile_cmd(path))
    left = len(re.findall(r"error:", err))
    print(f"{path.name}: 剩余 {left} 个错误")
    if left:
        for line in err.splitlines():
            if "error:" in line:
                print("  ", line.strip())
    return left


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rounds = 8
    if "--rounds" in sys.argv:
        rounds = int(sys.argv[sys.argv.index("--rounds") + 1])
    remaining = 0
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            continue
        remaining += fix(Path(arg), rounds)
    return 0 if remaining == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
