#!/usr/bin/env bash
# 用已经修复的 JNI cpp 逐个编译链接 .so 到 target/classes/org/bytedeco/edgellm/
set -u
cd /home/muller/IdeaProjects/edgellm-javacpp-bridge
OUT=target/classes/org/bytedeco/edgellm
TPL=$(cat /tmp/gpp-action-cmd.txt)
for f in target/javacpp/jni*.cpp; do
    name=$(basename "$f")
    stem=${name#jni}; stem=${stem%.cpp}
    CMD=${TPL//jniAction.cpp/$name}
    CMD=${CMD//libjniAction.so/$OUT/libjni${stem}.so}
    echo "=== $name -> libjni${stem}.so ==="
    if eval "$CMD" > /tmp/gpp-$stem.log 2>&1; then
        echo "OK $(stat -c%s "$OUT/libjni${stem}.so" 2>/dev/null || echo '?') bytes"
    else
        echo "FAIL:"; grep "error:" /tmp/gpp-$stem.log | head -3
    fi
done
