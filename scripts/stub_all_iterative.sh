#!/usr/bin/env bash
# 对所有 JNI cpp 迭代打桩直到编译干净。
set -u
cd /home/muller/IdeaProjects/edgellm-javacpp-bridge
TPL=$(cat /tmp/gpp-action-cmd.txt)
for f in target/javacpp/jni*.cpp; do
    name=$(basename "$f")
    stem=${name#jni}; stem=${stem%.cpp}
    CMD=${TPL//jniAction.cpp/$name}
    CMD=${CMD//libjniAction.so/libjni${stem}.so}
    echo "=== $name ==="
    python3 scripts/stub_iterative.py "$f" "$CMD" 2>&1 | tail -3
done
