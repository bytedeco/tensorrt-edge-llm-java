#!/usr/bin/env python3
"""校验 native 目录中所有 JNI 共享库的未定义符号是否有同目录依赖提供。"""
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
libs = sorted(out.glob('lib*.so'))
provided = set()
for lib in libs:
    res = subprocess.run(['nm', '-D', '--defined-only', str(lib)], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in ('T', 'W', 'D', 'B', 'R', 'V'):
            provided.add(parts[2])

# 外部运行时依赖 (CUDA / TensorRT / NVRTC / xgrammar) 由同目录随包 .so 或系统提供
external = set()
for name in ('libcudart.so.13', 'libcuda.so.1', 'libnvinfer.so.10', 'libnvinfer_plugin.so.10', 'libnvrtc.so.13'):
    path = out / name
    if path.exists():
        res = subprocess.run(['nm', '-D', '--defined-only', str(path)], capture_output=True, text=True)
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3: external.add(parts[2])
provided |= external
# 上游静态库按设计会把符号分别编进不同 libjni*.so (由 JVM 全局符号表共享),
# 校验整个 bundle 的聚合符号集合即可: 只要某个符号至少被一个 .so 定义,
# dlopen(RTLD_GLOBAL) 后所有 JNI 库都能解析到它。
# 若上游源码本身就没编进本次构建 (如 RtxRuntimeCache / SafetyLLMBuilder),
# 对应 JNI 已在 fix_generated_jni.py 中打桩, 只有桩仍在引用时才会报错。
missing = {}
for lib in libs:
    if not lib.name.startswith('libjni') or lib.name == 'libjnijavacpp.so':
        continue
    res = subprocess.run(['nm', '-D', '--undefined-only', str(lib)], capture_output=True, text=True)
    miss = []
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == 'U' and '@' not in parts[1] and parts[1] not in provided:
            # 仅检查 trt_edgellm / xgrammar 命名空间的上游 C++ 符号
            if parts[1].startswith(('_ZN11trt_edgellm', '_ZNK11trt_edgellm', '_ZN8xgrammar', '_ZNK8xgrammar')):
                miss.append(parts[1])
    if miss:
        missing[lib.name] = miss
if missing:
    for k, v in missing.items():
        print(f'!! {k}: {len(v)} symbols not provided in bundle, e.g. {v[:3]}', file=sys.stderr)
    sys.exit(1)
print(f'ok: {len(libs)} native libs, all internal symbols resolved')
