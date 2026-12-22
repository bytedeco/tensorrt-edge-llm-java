#!/usr/bin/env python3
"""对所有 javacpp 生成的 JNI cpp 做编译探测 + 打桩, 直到全部能编译。

编译命令从 /tmp/gpp-action-cmd.txt 读取 (从 Maven native-build 日志提取的 g++
命令行模板), 把其中的 jniAction.cpp / libjniAction.so 替换成当前文件。
"""
import glob
import os
import shlex
import subprocess
import sys

TEMPLATE = "/tmp/gpp-action-cmd.txt"
BASE = "/home/muller/IdeaProjects/edgellm-javacpp-bridge"
TPL = open(TEMPLATE).read().strip()
assert "jniAction.cpp" in TPL and "libjniAction.so" in TPL

files = sorted(glob.glob(BASE + "/target/javacpp/jni*.cpp"))
for f in files:
    name = os.path.basename(f)
    stem = name[3:-4]            # jniAction.cpp -> Action
    cmd = TPL.replace("jniAction.cpp", name).replace("libjniAction.so", "libjni" + stem + ".so")
    # stub_broken_jni.py 会在原地改文件; 编译失败的函数被打成抛异常桩
    r = subprocess.run([sys.executable, BASE + "/scripts/stub_broken_jni.py", f, "--"] + shlex.split(cmd),
                       cwd=BASE, capture_output=True, text=True)
    print(name + ": " + r.stdout.strip().replace("\n", " | "))
    if r.returncode != 0:
        print("STDERR:", r.stderr.strip()[:500])
print("done")
