#!/usr/bin/env bash
# 重新生成 Java 胶水层并后处理:
#   1. 把生成目录移到 target/hold (同一文件系统, 足够快)
#   2. 只编译 presets (javacpp:parse 需要 presets 的 class 在 classpath 上)
#   3. javacpp:parse 重新生成各模块包
#   4. postprocess_generated.py 修正 JavaCPP 的已知缺陷
# 旧生成目录直接丢弃: 所有修正都由 postprocess 脚本确定性地重新施加。
# 用法: scripts/regen.sh [--parse-only]
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=src/main/java/org/bytedeco/edgellm
HOLD=target/hold
rm -rf "$HOLD"
mkdir -p "$HOLD"
for d in common global runtime scheduler sampler builder multimodal action profiling backends kernels plugins; do
    [ -d "$BASE/$d" ] && mv "$BASE/$d" "$HOLD/"
done

mvn -o -q -Djavacpp.compiler.skip=true compile
mvn -o -Djavacpp.parser.skip=false -Djavacpp.compiler.skip=true generate-sources | grep -E 'BUILD'
# javacpp:parse 只重写它本次涉及的类; 其余已生成的类从旧目录恢复, 避免丢失大量绑定
for d in "$HOLD"/*/; do
    d=$(basename "$d")
    mkdir -p "$BASE/$d"
    find "$HOLD/$d" -name '*.java' -exec sh -c 'test -e "$2/$3" || cp "$1" "$2/$3"' _ {} "$BASE/$d" \;
done
rm -rf "$HOLD"
# 后处理需要两遍才能收敛: 第一遍的修剪会暴露出新的孤儿声明
python3 scripts/postprocess_generated.py "$BASE"
python3 scripts/postprocess_generated.py "$BASE"
if [ "${1:-}" != "--parse-only" ]; then
    mvn -o -q -Djavacpp.compiler.skip=true compile || true
fi
