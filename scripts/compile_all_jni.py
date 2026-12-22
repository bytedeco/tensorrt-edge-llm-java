#!/usr/bin/env python3
"""用已修复的 JNI cpp 逐个编译链接 .so 到 target/classes/org/bytedeco/edgellm/。"""
import glob
import os
import shlex
import subprocess

BASE = "/home/muller/IdeaProjects/edgellm-javacpp-bridge"
OUT = BASE + "/target/classes/org/bytedeco/edgellm"
TPL = open("/tmp/gpp-action-cmd.txt").read().strip()

for f in sorted(glob.glob(BASE + "/target/javacpp/jni*.cpp")):
    name = os.path.basename(f)
    stem = name[3:-4]
    cmd = shlex.split(TPL.replace("jniAction.cpp", name).replace("libjniAction.so", OUT + "/libjni" + stem + ".so"))
    p = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
    so = OUT + "/libjni" + stem + ".so"
    if p.returncode == 0 and os.path.exists(so):
        print(f"OK   {name} -> {os.path.basename(so)} {os.path.getsize(so)} bytes")
    else:
        errs = [l for l in (p.stdout + p.stderr).splitlines() if "error:" in l]
        print(f"FAIL {name}: " + (errs[0][:160] if errs else "unknown"))
