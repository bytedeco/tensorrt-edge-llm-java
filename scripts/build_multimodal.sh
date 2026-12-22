#!/usr/bin/env bash
# 多模态引擎构建 / 运行脚本。
#
# 覆盖: 图片理解 + OCR (Qwen3-VL) / 视频理解 (同一视觉引擎) /
#       ASR (Qwen3-ASR) / TTS 音频生成 (Qwen3-TTS)。
#
# 图片生成本脚本不提供: 上游 TensorRT Edge-LLM 0.12.1 没有任何
# text-to-image 接口 (diffusion 策略只服务 DiffusionGemma 的文本生成)。
#
# 前置条件 (按模态):
#   1. trtedge CLI (Python): 用于 export / quantize。当前 PNG 未安装时,
#      脚本会在需要它的步骤停下并给出安装提示。
#   2. 已导出的 ONNX: <ModelRoot>/onnx/{llm,visual|audio,...}
#   3. C++ 构建工具: target/upstream/build/bin/{llm_build,visual_build,audio_build}
#
# 用法:
#   scripts/build_multimodal.sh export   <model_id> <model_root>   # 依赖 trtedge
#   scripts/build_multimodal.sh vl       <model_root>              # LLM + visual 引擎
#   scripts/build_multimodal.sh asr      <model_root>              # LLM + audio 引擎
#   scripts/build_multimodal.sh tts      <model_root>              # Talker+CodePredictor+Code2Wav
#   scripts/build_multimodal.sh run-vl   <model_root> <image>      # 跑图片理解压测
#   scripts/build_multimodal.sh run-asr  <model_root> <wav>        # 跑 ASR 压测
#   scripts/build_multimodal.sh doctor                             # 环境自检
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ROOT=$PWD
BUILD_BIN=${BUILD_BIN:-$ROOT/target/upstream/build/bin}
JAVA_CP_FILE=target/mm-classpath.txt

die() { echo "错误: $*" >&2; exit 1; }
info() { echo "==> $*"; }

need_bin() {
    local b=$1
    [[ -x $BUILD_BIN/$b ]] || die "缺少构建工具 $BUILD_BIN/$b
       先按上游说明编译 C++ 侧: cmake --build target/upstream/build"
}

need_trtedge() {
    if ! command -v trtedge >/dev/null 2>&1; then
        cat >&2 <<'MSG'
错误: 找不到 trtedge CLI, 无法执行 export / quantize。

安装方式 (上游 Python 包):
  pip install -e /path/to/TensorRT-Edge-LLM
  或  pip install tensorrt-edgellm

若已有导出的 ONNX, 可跳过 export, 直接运行 build 子命令。
MSG
        exit 1
    fi
}

# 运行 Java 压测所需的运行时环境
run_java() {
    local main=$1; shift
    local NATIVE_DIR=$ROOT/target/classes/org/bytedeco/edgellm
    [[ -f $NATIVE_DIR/libjniMedia.so ]] || die "缺少 libjniMedia.so, 先执行 scripts/native_link.sh"

    if [[ ! -f $JAVA_CP_FILE ]]; then
        mvn -o -q dependency:build-classpath -Dmdep.outputFile="$JAVA_CP_FILE" >/dev/null || \
            die "无法生成 classpath"
    fi
    local CP="target/classes:$(cat "$JAVA_CP_FILE")"
    export LD_LIBRARY_PATH="$NATIVE_DIR:$ROOT/target/upstream/edgellm/libs:${TRT_LIB:-/home/muller/trt10_root/lib}:${CUDA_LIB:-/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    java -cp "$CP" -Dorg.bytedeco.javacpp.maxphysicalbytes=8g \
        "org.bytedeco.edgellm.examples.$main" "$@"
}

cmd_doctor() {
    info "环境自检"
    echo "工程根:   $ROOT"
    echo "构建工具: $BUILD_BIN"
    for b in llm_build visual_build audio_build multistage_inference llm_inference; do
        if [[ -x $BUILD_BIN/$b ]]; then echo "  [OK]   $b"; else echo "  [缺失] $b"; fi
    done
    if command -v trtedge >/dev/null 2>&1; then
        echo "  [OK]   trtedge ($(command -v trtedge))"
    else
        echo "  [缺失] trtedge (export/quantize 必需)"
    fi
    echo
    echo "Java native 库:"
    local NATIVE_DIR=$ROOT/target/classes/org/bytedeco/edgellm
    for so in libjniMedia.so libjniRuntime.so; do
        if [[ -f $NATIVE_DIR/$so ]]; then echo "  [OK]   $so"; else echo "  [缺失] $so"; fi
    done
    echo
    echo "GPU:"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  /' || echo "  nvidia-smi 不可用"
    echo
    echo "磁盘可用空间:"
    df -h "$ROOT" | tail -1 | awk '{print "  "$4" 可用 ("$5" 已用)"}'
    echo
    echo "媒体样例 (由 MultimodalSmoke 生成):"
    ls -la /tmp/edgellm-media 2>/dev/null | sed 's/^/  /' || echo "  (尚未生成, 运行 --media-only)"
}

cmd_export() {
    local model_id=${1:?用法: export <model_id> <model_root>}
    local model_root=${2:?用法: export <model_id> <model_root>}
    need_trtedge
    info "导出 $model_id -> $model_root/onnx"
    mkdir -p "$model_root"
    trtedge export "$model_id" "$model_root/onnx" || die "导出失败"
    info "导出完成:"
    find "$model_root/onnx" -maxdepth 2 -name "config.json" | sed 's/^/  /'
    echo
    echo "下一步: scripts/build_multimodal.sh vl|asr|tts $model_root"
}

# 视觉: LLM 主干 + visual 编码器 (图片理解 / OCR / 视频理解共用)
cmd_vl() {
    local model_root=${1:?用法: vl <model_root>}
    local onnx=$model_root/onnx
    local eng=$model_root/engines
    [[ -d $onnx/llm ]]   || die "缺少 $onnx/llm (先执行 export)"
    [[ -d $onnx/visual ]] || die "缺少 $onnx/visual (该模型可能没有视觉塔)"
    need_bin llm_build
    need_bin visual_build

    info "构建 LLM 主干引擎"
    "$BUILD_BIN/llm_build" \
        --onnx-dir "$onnx/llm" \
        --engine-dir "$eng/llm" \
        --max-batch-size 1 \
        --max-input-len 4096 \
        --max-kv-cache-capacity 8192 || die "llm_build 失败"

    info "构建视觉编码器引擎"
    "$BUILD_BIN/visual_build" \
        --onnx-dir "$onnx/visual" \
        --engine-dir "$eng/visual" \
        --min-image-tokens 4 \
        --max-image-tokens 1024 || die "visual_build 失败"

    info "完成"
    echo "  图片理解/OCR/视频理解共用这套引擎:"
    echo "    --engine $eng/llm --visual $eng/visual"
}

# ASR: LLM 主干 + audio 编码器
cmd_asr() {
    local model_root=${1:?用法: asr <model_root>}
    local onnx=$model_root/onnx
    local eng=$model_root/engines
    [[ -d $onnx/llm ]] || die "缺少 $onnx/llm (先执行 export)"
    need_bin llm_build
    need_bin audio_build

    info "构建 LLM 主干引擎"
    "$BUILD_BIN/llm_build" \
        --onnx-dir "$onnx/llm" \
        --engine-dir "$eng/llm" \
        --max-batch-size 1 \
        --max-input-len 1024 \
        --max-kv-cache-capacity 4096 || die "llm_build 失败"

    if [[ -d $onnx/audio ]]; then
        info "构建音频编码器引擎"
        "$BUILD_BIN/audio_build" \
            --onnx-dir "$onnx/audio" \
            --engine-dir "$eng/audio" \
            --min-time-steps 100 \
            --max-time-steps 3000 || die "audio_build 失败"
    else
        echo "[警告] 没有 $onnx/audio, 跳过音频编码器 (部分 ASR 模型把前端并入 LLM)"
    fi

    info "完成"
    echo "  ASR: --engine $eng/llm --audio $eng/audio --wav <音频文件>"
}

# TTS: Talker + CodePredictor + Code2Wav, 只能经 multistage_inference 跑
cmd_tts() {
    local model_root=${1:?用法: tts <model_root>}
    local onnx=$model_root/onnx
    local eng=$model_root/engines
    [[ -d $onnx/llm ]]            || die "缺少 $onnx/llm (Talker)"
    [[ -d $onnx/code_predictor ]] || die "缺少 $onnx/code_predictor"
    [[ -d $onnx/code2wav ]]       || die "缺少 $onnx/code2wav"
    need_bin llm_build
    need_bin audio_build

    info "构建 Talker 引擎"
    "$BUILD_BIN/llm_build" \
        --onnx-dir "$onnx/llm" \
        --engine-dir "$eng/talker" \
        --max-input-len 4096 \
        --max-kv-cache-capacity 4096 \
        --max-batch-size 1 || die "Talker 构建失败"

    info "构建 CodePredictor 引擎"
    "$BUILD_BIN/llm_build" \
        --onnx-dir "$onnx/code_predictor" \
        --engine-dir "$eng/code_predictor" \
        --max-input-len 4096 \
        --max-kv-cache-capacity 4096 \
        --max-batch-size 1 || die "CodePredictor 构建失败"

    info "构建 Code2Wav 声码器引擎"
    # 注意: --engine-dir 给 $eng 而不是 $eng/code2wav, 否则会多一层嵌套
    "$BUILD_BIN/audio_build" \
        --onnx-dir "$onnx/code2wav" \
        --engine-dir "$eng" || die "Code2Wav 构建失败"

    info "生成 stage graph 配置"
    if command -v trtedge >/dev/null 2>&1; then
        trtedge build --graph-only --model-dir "$model_root" --engine-dir "$eng" \
            || echo "[警告] graph 生成失败, 需手工编写 multistage_config.json"
    else
        echo "[警告] 无 trtedge, 无法自动生成 multistage_config.json"
    fi

    info "完成"
    cat <<EOF
  TTS 只能经 stage graph 运行 (llm_inference 不输出语音):
    $BUILD_BIN/multistage_inference --config $eng \\
        --prompt "你好, 这是一个测试。" --voice ryan --out-audio hello.wav

  Java 侧对应 MultiStageRuntime + TalkerRunner/Code2WavRunner,
  见 org.bytedeco.edgellm.runtime.MultiStageRuntime。
EOF
}

cmd_run_vl() {
    local model_root=${1:?用法: run-vl <model_root> <image> [args...]}
    local image=${2:?缺少图片路径}
    shift 2
    local eng=$model_root/engines
    # 需要时自动生成视频帧目录 (复用 media 自检产物)
    run_java MultimodalBenchmark \
        --engine "$eng/llm" --visual "$eng/visual" \
        --image "$image" --image-dir /tmp/edgellm-media/frames \
        "$@"
}

cmd_run_asr() {
    local model_root=${1:?用法: run-asr <model_root> <wav> [args...]}
    local wav=${2:?缺少音频路径}
    shift 2
    local eng=$model_root/engines
    run_java MultimodalBenchmark \
        --engine "$eng/llm" --audio "$eng/audio" --wav "$wav" "$@"
}

case "${1:-}" in
    doctor)   cmd_doctor ;;
    export)   shift; cmd_export "$@" ;;
    vl)       shift; cmd_vl "$@" ;;
    asr)      shift; cmd_asr "$@" ;;
    tts)      shift; cmd_tts "$@" ;;
    run-vl)   shift; cmd_run_vl "$@" ;;
    run-asr)  shift; cmd_run_asr "$@" ;;
    *)
        sed -n '1,30p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
