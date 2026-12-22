#!/usr/bin/env bash
# 从 HF 权重构建 Edge-LLM 引擎, 然后跑 Java 压测。
#
# 用法:
#   scripts/run_qwen3_bench.sh /path/to/Qwen3-0.6B
#
# 注意: TensorRT-LLM 的 rank0.engine 不能被 Edge-LLM 复用,
#       必须用 trtedge build 重新产出 llm.engine + config.json。
set -euo pipefail

MODEL_DIR=${1:?usage: $0 <hf-checkpoint-dir>}
ENGINE_DIR=${2:-$HOME/qwen3_0.6b_edgellm_engine}
UPSTREAM=${UPSTREAM:-/home/muller/下载/TensorRT-Edge-LLM-0.12.1}

echo "== 1. 构建引擎 =="
if [ ! -f "$ENGINE_DIR/llm.engine" ]; then
  ( cd "$UPSTREAM" && python3 -m tensorrt_edgellm.cli build \
      --model-dir "$MODEL_DIR" \
      --engine-dir "$ENGINE_DIR" \
      --max-input-len 1024 \
      --max-kv-cache-capacity 2048 \
      --max-batch-size 4 )
else
  echo "已存在 $ENGINE_DIR/llm.engine, 跳过构建"
fi

echo "== 2. 编译 Java =="
( cd "$(dirname "$0")/.." && mvn -q -o compile -DskipTests )

echo "== 3. 压测 =="
CP="$(dirname "$0")/../target/classes:$(cd "$(dirname "$0")/.." && mvn -q -o dependency:build-classpath -Dmdep.outputFile=/dev/stdout)"
java -cp "$CP" org.bytedeco.edgellm.examples.EdgeLLMAdvancedBenchmark \
  --engine "$ENGINE_DIR" \
  --batch 1 --input-len 512 --output-len 128 --warmup 2 --iters 5 \
  --context-cache
