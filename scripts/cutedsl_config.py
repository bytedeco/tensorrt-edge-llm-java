#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按目标 GPU 架构生成 CuTe DSL 的编译宏与 include 目录。

上游 CMake 会读取 CuTe DSL 产物的 metadata.json, 按 groups/variants 逐个
定义 CUTE_DSL_* 宏, 并把产物目录加入 include 路径。我们不走 CMake, 因此用
本脚本复刻这段逻辑, 保证本机 (sm_86) 与部署目标 (Blackwell) 都能正确编译。

用法:
  python3 scripts/cutedsl_config.py                     # 自动探测本机架构
  python3 scripts/cutedsl_config.py --arch 120          # 指定目标架构
  python3 scripts/cutedsl_config.py --arch 86 --defs    # 只打印 -D 宏
  python3 scripts/cutedsl_config.py --multi 86,120      # 多架构产物 (sm_110_sm_120)
  python3 scripts/cutedsl_config.py --arch 120 --bake-dir cutedsl-include

产物来源优先级:
  1. 源码目录中已解压的 cpp/kernels/cuteDSLArtifact/x86_64/sm_<N>/
  2. kernelSrcs/cuteDSLPrebuilt/cutedsl_x86_64_sm_<N>_cuda<M>.tar.gz
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

SRCROOT = "/home/muller/下载/TensorRT-Edge-LLM-0.12.1"
ARTIFACT_ROOT = os.path.join(SRCROOT, "cpp/kernels/cuteDSLArtifact/x86_64")
PREBUILT = os.path.join(SRCROOT, "kernelSrcs/cuteDSLPrebuilt")

# 不带架构后缀的组级宏
GROUP_DEFINES = {
    "causal_conv1d": ["CUTE_DSL_CAUSAL_CONV1D_ENABLED"],
    "f16_moe": ["CUTE_DSL_F16_MOE_ENABLED"],
    "fmha": ["CUTE_DSL_FMHA_ENABLED"],
    "gdn": ["CUTE_DSL_GDN_ENABLED"],
    "gemm": ["CUTE_DSL_GEMM_ENABLED"],
    "layernorm": ["CUTE_DSL_LAYERNORM_ENABLED"],
    "rmsnorm": ["CUTE_DSL_RMSNORM_ENABLED"],
    "ssd": ["CUTE_DSL_SSD_ENABLED"],
    "int4_fp16_gemm": ["CUTE_DSL_INT4_FP16_GEMM_ENABLED"],
}

# 需要 ARTIFACT_SM / ARTIFACT_SMS 元数据的组 (见 cmake/CuteDsl.cmake)
SM_GROUPS = ["f16_moe", "rmsnorm", "layernorm", "ssd"]

# 变体 -> 额外宏, 与 cmake/CuteDsl.cmake 的 list(FIND _variants ...) 一一对应
VARIANT_DEFINES = [
    ("f16_moe_ampere_grouped_fp16", ["CUTE_DSL_F16_MOE_AMPERE_ENABLED"]),
    ("f16_moe_blackwell_grouped_fp16", ["CUTE_DSL_F16_MOE_BLACKWELL_ENABLED"]),
    ("f16_moe_blackwell_geforce_grouped_fp16", ["CUTE_DSL_F16_MOE_BLACKWELL_GEFORCE_ENABLED"]),
    ("gemm_ampere_decode_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_DECODE_ENABLED"]),
    ("gemm_ampere_small_prefill_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_SMALL_PREFILL_ENABLED"]),
    ("gemm_ampere_medium_prefill_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_MEDIUM_PREFILL_ENABLED"]),
    ("gemm_ampere_large_prefill_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_LARGE_PREFILL_ENABLED"]),
    ("gemm_ampere_medium_bias_silu_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_SILU_ENABLED"]),
    ("gemm_ampere_medium_bias_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_ENABLED"]),
    ("gemm_ampere_splitk2_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_SPLITK2_ENABLED"]),
    ("gemm_ampere_splitk4_fp16", ["CUTE_DSL_GEMM_AMPERE_ENABLED", "CUTE_DSL_GEMM_AMPERE_SPLITK4_ENABLED"]),
    ("gemm_blackwell_fp16", ["CUTE_DSL_GEMM_BLACKWELL_ENABLED"]),
    ("gemm_blackwell_bias_fp16", ["CUTE_DSL_GEMM_BLACKWELL_BIAS_ENABLED"]),
    ("gemm_blackwell_bias_silu_fp16", ["CUTE_DSL_GEMM_BLACKWELL_BIAS_SILU_ENABLED"]),
    ("gemm_blackwell_small_fp16", ["CUTE_DSL_GEMM_BLACKWELL_SMALL_ENABLED"]),
    ("gemm_bw_geforce_fp16", ["CUTE_DSL_GEMM_BLACKWELL_GEFORCE_ENABLED"]),
    ("gemm_bw_geforce_small_fp16", ["CUTE_DSL_GEMM_BLACKWELL_GEFORCE_SMALL_ENABLED"]),
    ("gemm_bw_geforce_bias_fp16", ["CUTE_DSL_GEMM_BW_GEFORCE_BIAS_ENABLED"]),
    ("gemm_bw_geforce_bias_silu_fp16", ["CUTE_DSL_GEMM_BW_GEFORCE_BIAS_SILU_ENABLED"]),
    ("gdn_prefill_blackwell_geforce", ["CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED"]),
    ("ssd_prefill_packed_d128_n128", ["CUTE_DSL_SSD_PACKED_ENABLED"]),
    ("ssd_prefill_packed_d128_n128_no_softplus", ["CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED"]),
]


def _available_tags():
    tags = set()
    if os.path.isdir(ARTIFACT_ROOT):
        for d in os.listdir(ARTIFACT_ROOT):
            m = re.match(r"^sm_([0-9]+)$", d)
            if m and os.path.isfile(os.path.join(ARTIFACT_ROOT, d, "metadata.json")):
                tags.add(m.group(1))
    if os.path.isdir(PREBUILT):
        for f in os.listdir(PREBUILT):
            m = re.match(r"^cutedsl_x86_64_sm_([0-9]+)_cuda[0-9]+\.tar\.gz$", f)
            if m:
                tags.add(m.group(1))
    return tags


def resolve_arch(arch):
    """把 GPU 计算能力映射到可用的产物标签。

    sm_89 (Ada) 可以直接运行 sm_86 的 cubin, 因此没有精确产物时
    选用同一大版本内不高于它的最大架构。
    """
    tags = _available_tags()
    if arch in tags or not tags:
        return arch
    major = arch[:-1]
    lower = [t for t in tags if t[:-1] == major and int(t) <= int(arch)]
    if lower:
        return max(lower, key=int)
    return arch


def detect_arch():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        caps = [c.strip().replace(".", "") for c in out.splitlines() if c.strip()]
        if caps:
            return resolve_arch(caps[0])
    except (OSError, subprocess.CalledProcessError):
        pass
    raise SystemExit("无法探测 GPU 架构, 请用 --arch 指定")


def find_artifact(tags):
    """返回 (目录, metadata)。优先已解压目录, 再从预编译包解压到临时目录。"""
    tag_dir = "_".join("sm_%s" % t for t in tags)
    direct = os.path.join(ARTIFACT_ROOT, tag_dir)
    if os.path.isfile(os.path.join(direct, "metadata.json")):
        return direct, json.load(open(os.path.join(direct, "metadata.json")))
    # 单架构时尝试预编译包
    for cuda_major in ("13", "12"):
        tarball = os.path.join(PREBUILT, "cutedsl_x86_64_%s_cuda%s.tar.gz" % (tag_dir, cuda_major))
        if os.path.isfile(tarball):
            tmp = tempfile.mkdtemp(prefix="cutedsl-%s-" % tag_dir)
            with tarfile.open(tarball) as tf:
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(tmp, filter="data")
                else:
                    tf.extractall(tmp)
            d = os.path.join(tmp, tag_dir)
            return d, json.load(open(os.path.join(d, "metadata.json")))
    raise SystemExit("找不到 CuTe DSL 产物: %s (也没有对应的预编译包)" % tag_dir)


def build_config(meta):
    groups = meta.get("groups", [])
    variants = set(meta.get("variants", []))
    gpu_archs = [meta.get("gpu_arch", "")]
    if meta.get("gpu_archs"):
        gpu_archs = meta["gpu_archs"]
    sms = []
    for a in gpu_archs:
        m = re.match(r"^sm_([0-9]+)$", a)
        if m:
            sms.append(m.group(1))
    multi_arch = len(sms) > 1

    defs = []
    for g in groups:
        defs += GROUP_DEFINES.get(g, [])
    if sms:
        defs.append("CUTE_DSL_ARTIFACT_SMS=%s" % ",".join(sms))
    for g in SM_GROUPS:
        if g not in groups:
            continue
        gu = g.upper()
        defs.append("CUTE_DSL_%s_ARTIFACT_SMS=%s" % (gu, ",".join(sms)))
        if multi_arch:
            defs.append("CUTE_DSL_%s_MULTI_ARCH_ENABLED" % gu)
            for sm in sms:
                defs.append("CUTE_DSL_%s_ARTIFACT_SM_%s=1" % (gu, sm))
        else:
            defs.append("CUTE_DSL_%s_ARTIFACT_SM=%s" % (gu, sms[0]))
    # Blackwell FMHA 覆盖层: 上游以其变体名 "fmha_d64" 判定, 实际产物中
    # 对应 fmha_v2_d64 系列 (sm_100/120 产物), sm_86 只有可移植版本。
    if "fmha" in groups and any(v.startswith("fmha_v2_d64") for v in variants):
        if any(sm in ("100", "101", "103", "110", "120", "121") for sm in sms):
            defs.append("CUTE_DSL_FMHA_BLACKWELL_ENABLED")
    # fmha 组的 _ENABLED 宏总是最先定义, BLACKWELL 宏需在其后
    if "CUTE_DSL_FMHA_BLACKWELL_ENABLED" in defs:
        defs.remove("CUTE_DSL_FMHA_BLACKWELL_ENABLED")
        defs.insert(defs.index("CUTE_DSL_FMHA_ENABLED") + 1, "CUTE_DSL_FMHA_BLACKWELL_ENABLED")
    for vid, extra in VARIANT_DEFINES:
        if vid in variants and not any(d in defs for d in extra):
            defs += extra
    # 去重并保持顺序
    seen, ordered = set(), []
    for d in defs:
        k = d.split("=")[0]
        if k not in seen:
            seen.add(k)
            ordered.append(d)
    return ordered


def bake(artifact_dir, target):
    if os.path.isdir(target):
        shutil.rmtree(target)
    shutil.copytree(os.path.join(artifact_dir, "include"), target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", help="目标架构, 例如 86 / 120 / 110 (可逗号分隔)")
    ap.add_argument("--multi", help="多架构产物标签, 例如 86,120")
    ap.add_argument("--defs", action="store_true", help="只打印 -D 宏")
    ap.add_argument("--include-dir", action="store_true", help="只打印 include 目录")
    ap.add_argument("--bake-dir", help="把产物头文件复制到该目录 (供 pom.xml 使用)")
    ap.add_argument("--metadata", action="store_true", help="打印产物摘要")
    args = ap.parse_args()

    tags = (args.multi or args.arch or detect_arch()).split(",")
    tags = [t.strip().replace("sm_", "") for t in tags if t.strip()]
    artifact_dir, meta = find_artifact(tags)

    if args.metadata:
        print("artifact:", artifact_dir)
        print("gpu_arch:", meta.get("gpu_arch"), "groups:", len(meta.get("groups", [])),
              "variants:", len(meta.get("variants", [])))
        return 0
    if args.include_dir:
        print(os.path.join(artifact_dir, "include"))
        return 0
    if args.bake_dir:
        bake(artifact_dir, args.bake_dir)
        print("已复制 %s -> %s" % (os.path.join(artifact_dir, "include"), args.bake_dir))
        return 0
    defs = build_config(meta)
    if args.defs:
        print(" ".join("-D" + d for d in defs))
        return 0
    print("include:", os.path.join(artifact_dir, "include"))
    for d in defs:
        print("-D" + d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
