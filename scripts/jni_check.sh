#!/usr/bin/env bash
# 对生成的 JNI 源做语法检查; --autofix 时先跑自动修复。
# 用法: scripts/jni_check.sh [--autofix] [jni .cpp ...]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

AUTOFIX=0
if [[ "${1:-}" == "--autofix" ]]; then
    AUTOFIX=1
    shift
fi
if [[ $# -gt 0 ]]; then
    FILES=("$@")
else
    mapfile -t FILES < <(find target/javacpp -name 'jni*.cpp')
fi

CP=$(find ~/.m2 -name "javacpp-1.5.14.jar" | head -1)
JH=$(dirname "$(dirname "$(readlink -f "$(which java)")")")
# CuTe DSL 宏按目标架构生成 (EDGELLM_GPU_ARCH 默认本机架构)
GPU_ARCH=${EDGELLM_GPU_ARCH:-$(python3 -c "import sys; sys.path.insert(0,'scripts'); from cutedsl_config import detect_arch; print(detect_arch())")}
CUTE_DEFS=$(python3 scripts/cutedsl_config.py --arch "$GPU_ARCH" --defs)
CUTE_INC=$(python3 scripts/cutedsl_config.py --arch "$GPU_ARCH" --include-dir)
DEFS="$(grep -oE '<compilerOption>-D[^<]+' pom.xml | sed 's/<compilerOption>//' | sed -E 's/-DCUTE_DSL_[^ ]*//g' | tr '\n' ' ') $CUTE_DEFS"
INC=(-I"$JH/include" -I"$JH/include/linux" -I"$CP"
     -I"${EDGELLM_SRC:-/home/muller/下载/TensorRT-Edge-LLM-0.12.1}/cpp"
     -I/home/muller/miniconda3/include
     -I"${EDGELLM_SRC:-/home/muller/下载/TensorRT-Edge-LLM-0.12.1}/3rdParty/inja/include"
     -I"${EDGELLM_SRC:-/home/muller/下载/TensorRT-Edge-LLM-0.12.1}/3rdParty/xgrammar/include"
     -I/home/muller/trt10_root/include
     -I/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include
     -Icuda-stubs -I"$CUTE_INC")

if [[ $AUTOFIX -eq 1 ]]; then
    python3 scripts/autofix_jni.py "${FILES[@]}" -- \
        g++ -std=c++17 -fsyntax-only -fmax-errors=1000 "${INC[@]}" $DEFS
fi

fail=0
for f in "${FILES[@]}"; do
    n=$(g++ -std=c++17 -fsyntax-only -fmax-errors=1000 "${INC[@]}" $DEFS "$f" 2>&1 \
        | grep -cE "^[^ ].*error:")
    if [[ $n -gt 0 ]]; then
        echo "  $(basename "$f"): $n 个错误"
        fail=1
    fi
done
[[ $fail -eq 0 ]] && echo "全部 JNI 源语法检查通过"
exit $fail
