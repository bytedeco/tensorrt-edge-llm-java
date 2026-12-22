#!/usr/bin/env bash
# 运行 Java 侧 Edge-LLM 压测。
#
# 用法:
#   scripts/run_bench.sh [--batch 1] [--input-len 512] [--output-len 128] ...
#
# 前置: 已用 trtedge build 生成引擎目录 (默认 $HOME/qwen3_0.6b_edge_engine)。
# 依赖的 native 库:
#   target/classes/org/bytedeco/edgellm/linux-x86_64/libjni*.so  (scripts/native_link.sh 产出)
#   上游 Edge-LLM 的插件与 TensorRT/CUDA 动态库 (见下方 LD_LIBRARY_PATH)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ENGINE=${ENGINE:-$HOME/qwen3_0.6b_edge_engine}
UPSTREAM_BUILD=${UPSTREAM_BUILD:-target/upstream/build}
EDGELLM_LIB=${EDGELLM_LIB:-target/upstream/edgellm/libs}
TRT_LIB=${TRT_LIB:-/home/muller/trt10_root/lib}
CUDA_LIB=${CUDA_LIB:-/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/lib}

if [[ ! -f $ENGINE/llm.engine ]]; then
    echo "找不到 $ENGINE/llm.engine, 请先用 trtedge build 生成引擎 (见 scripts/run_qwen3_bench.sh)"
    exit 1
fi

NATIVE_DIR=$PWD/target/classes/org/bytedeco/edgellm/linux-x86_64
if [[ ! -f $NATIVE_DIR/libjniRuntime.so ]]; then
    echo "找不到 native 库, 先执行: scripts/native_link.sh"
    exit 1
fi

# CUDA 运行时 jar (libjnicudart 等) 由 pom 里的 cuda-platform 依赖带入, 这里只需组装 classpath
CP_FILE=target/bench-classpath.txt
mvn -o -q dependency:build-classpath -Dmdep.outputFile="$CP_FILE" >/dev/null
CP="target/classes:$(cat "$CP_FILE")"

export LD_LIBRARY_PATH="$NATIVE_DIR:$EDGELLM_LIB:$TRT_LIB:$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec java -cp "$CP" \
    -Dorg.bytedeco.javacpp.maxphysicalbytes=8g \
    org.bytedeco.edgellm.examples.EdgeLLMAdvancedBenchmark \
    --engine "$ENGINE" "$@"
