#!/usr/bin/env bash
# JNI 构建流水线: 生成 JNI 源 -> 后处理修复 -> 编译链接
# 用法: scripts/jni_build.sh [--clean]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf target/javacpp
fi

# 1) 只生成 JNI 源文件 (不编译)
echo "==> [1/3] 生成 JNI 源文件"
mvn -o -q -Djavacpp.parser.skip=true -Djavacpp.build.generate=true \
    -Djavacpp.build.compile=false -Djavacpp.compiler.skip=false process-classes || exit 1

# 2) 后处理修复生成的 .cpp
echo "==> [2/3] 后处理 JNI 源文件"
mapfile -t cpps < <(find target/javacpp -name '*.cpp')
[[ ${#cpps[@]} -gt 0 ]] || { echo "没有生成任何 .cpp"; exit 1; }
# 复用 TensorRT-LLM 项目的修复器 (若存在)
TRT_SCRIPTS=/home/muller/IdeaProjects/TensorRT-LLM-Javacpp-Bridge/scripts
if [[ -f "$TRT_SCRIPTS/postprocess_jni_cpp.py" ]]; then
    python3 "$TRT_SCRIPTS/postprocess_jni_cpp.py" "${cpps[@]}" || exit 1
fi
# 本项目自己的精确修补
if [[ -f scripts/qualify_jni.py ]]; then
    python3 scripts/gen_ns_map.py
    python3 scripts/qualify_jni.py "${cpps[@]}" || exit 1
fi
if [[ -f scripts/fix_jni_cpp.py ]]; then
    python3 scripts/fix_jni_cpp.py "${cpps[@]}" || exit 1
fi
# 由编译器错误驱动的自动修复 (类型降级 / 多余解引用 / 已删除构造函数等)
if [[ -f scripts/autofix_jni.py && -f scripts/jni_check.sh ]]; then
    scripts/jni_check.sh --autofix "${cpps[@]}" || true
fi

# 3) 编译链接 (复用已生成的源)
echo "==> [3/3] 编译链接 JNI"
mvn -o -Djavacpp.parser.skip=true -Djavacpp.build.generate=false \
    -Djavacpp.build.compile=true -Djavacpp.compiler.skip=false process-classes
