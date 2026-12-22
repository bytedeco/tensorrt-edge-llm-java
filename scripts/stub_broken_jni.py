#!/usr/bin/env python3
"""把生成 JNI 源里“编译不过、且不在推理主路径上”的函数替换成显式抛异常的桩。

背景: javacpp:parse 会为 runtime 模块里 1000+ 个 C++ 类型生成绑定, 其中大量内部类型
(multiStage / PLE / refit / LoRA / RunnerDecl ...) 的签名无法被 JavaCPP 正确表达,
生成出来的 C++ 编译不过。与其让整个 libjniRuntime.so 编译失败, 不如:

  * 推理主路径 (KEEP 列表) 手工修正, 保证语义正确;
  * 其余函数改成 throw UnsupportedOperationException 的桩 —— 一旦被调用立刻
    在 Java 侧得到明确异常, 绝不会静默返回垃圾指针。

这个替换是确定性的: 每次重生成后跑一遍即可。

用法:
    scripts/stub_broken_jni.py target/javacpp/jniRuntime.cpp -- <compiler cmd...>
"""
import re
import subprocess
import sys

# 推理主路径: 这些函数必须真的能跑, 出现编译错误时报错退出, 不生成桩。
# 其余函数若编译失败则打桩 —— 运行到会抛 UnsupportedOperationException,
# 这样能精确地暴露“示例到底用到了哪些绑定”, 再逐个补。
# 压测已覆盖 NVRTC 版本查询, 该函数必须保持真实实现。若它编译失败,
# 宁可让 native_link.sh 失败, 也不能静默打桩 —— 否则会被误判为“链接修好了”。
KEEP = {
    "Java_org_bytedeco_edgellm_global_Kernels_getPluginJitNvrtcMajorVersion",
    "Java_org_bytedeco_edgellm_global_Kernels_mixPluginJitHash",
    "Java_org_bytedeco_edgellm_global_Kernels_kPLUGIN_JIT_FNV_OFFSET_BASIS",
    # 运行时构造 (DeploymentOptions 按值重载) / 销毁
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_allocate__Lorg_bytedeco_edgellm_runtime_DeploymentOptions_2",
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_deallocate",
    # 实际推理调用与指标
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_handleRequest",
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_captureDecodingCUDAGraph",
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_getPrefillMetrics",
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_getGenerationMetrics",
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_getSpecDecodeGenerationMetrics",
    # 流式消费: 在途批处理必须靠它拿逐 token 计数 (StreamChunk::tokenIds)。
    # 之前 waitPop 因 std::chrono::milliseconds 未映射而编译失败, 被打成桩,
    # 于是"任何流式读取都抛 UnsupportedOperationException"。已在 BaseTypeMap 里
    # 补上 chrono 映射; 这里加入 KEEP, 让它以后一旦再编译失败就直接报错而不是静默打桩。
    "Java_org_bytedeco_edgellm_runtime_StreamChannel_waitPop",
    "Java_org_bytedeco_edgellm_runtime_StreamChannel_tryPop",
    "Java_org_bytedeco_edgellm_runtime_StreamChannel_isFinished",
    "Java_org_bytedeco_edgellm_runtime_StreamChannel_isCancelled",
    # 部署测试与示例必需: 读取生成文本和加载 chat template。
    # 历史上因编译脚本的 include 路径缺失被误判为 broken 打成桩, 实际源码可编译。
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationResponse_outputTexts",
    "Java_org_bytedeco_edgellm_common_ChatTemplate_load",
}

JNIEXPORT_RE = re.compile(r"^JNIEXPORT .* JNICALL (\w+)\(", re.M)
ERR_RE = re.compile(r"^(.*?):(\d+):\d+: error: (.*)$")
# 模板实例化失败时, 真正的错误报在标准库头文件里, 而 .cpp 里对应的只是
# "required from here"。这类行同样属于“该函数编译不过”, 必须一起识别。
REQUIRED_RE = re.compile(r"^(.*?):(\d+):\d+:\s+required from here\s*$")


def compile_errors(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    errs = []
    for line in proc.stdout.splitlines() + proc.stderr.splitlines():
        m = ERR_RE.match(line)
        if m:
            errs.append((m.group(1), int(m.group(2)), m.group(3)))
            continue
        m = REQUIRED_RE.match(line)
        if m:
            errs.append((m.group(1), int(m.group(2)), "template instantiation failed"))
    return errs


def function_spans(text):
    """返回 [(start, end, name)], start 指向 JNIEXPORT 行首, end 指向函数体闭合 '}' 之后。"""
    spans = []
    for m in JNIEXPORT_RE.finditer(text):
        i = text.find("{", m.end())
        if i < 0:
            continue
        depth = 0
        j = i
        while j < len(text):
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        spans.append((m.start(), j + 1, m.group(1)))
    return spans


def stub_body(ret_is_void, name):
    ret = "" if ret_is_void else "    return 0;\n"
    return (
        "{\n"
        f'    env->ThrowNew(env->FindClass("java/lang/UnsupportedOperationException"),\n'
        f'        "JavaCPP binding not supported by this build: {name}");\n'
        f"{ret}"
        "}"
    )


def main(argv):
    if "--" not in argv:
        print(__doc__)
        return 2
    cut = argv.index("--")
    files, cmd = argv[1:cut], argv[cut + 1:]
    total_stubbed = total_kept = 0

    for path in files:
        text = open(path, encoding="utf-8").read()
        errs = [e for e in compile_errors(cmd + [path]) if e[0] == path]
        if not errs:
            print(f"{path}: 无错误")
            continue
        line_starts = [0]
        for line in text.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))

        def offset_of(lineno):
            return line_starts[lineno - 1]

        spans = function_spans(text)
        broken = {}
        for _, lineno, msg in errs:
            off = offset_of(lineno)
            hit = [(s, e, n) for s, e, n in spans if s <= off < e]
            if not hit:
                print(f"  !! 第 {lineno} 行的错误不属于任何 JNI 函数: {msg[:100]}")
                continue
            broken.setdefault(hit[0][2], []).append((lineno, msg))

        keep_hit = sorted(n for n in broken if any(n.startswith(k) for k in KEEP))
        todo = sorted(n for n in broken if n not in keep_hit)
        if keep_hit:
            print(f"{path}: KEEP 列表里的函数编译失败, 需要手工修: {keep_hit}")

        # 从后往前替换, 保证前面的偏移仍然有效
        replaced = 0
        for s, e, n in sorted(spans, key=lambda x: x[0], reverse=True):
            if n not in todo:
                continue
            sig = text[s:e]
            brace = sig.find("{")
            head = sig[:brace].rstrip()
            m = re.match(r"JNIEXPORT\s+(\S+)\s+JNICALL\s+(\w+)", head)
            ret_is_void = m is not None and m.group(1) == "void"
            body = stub_body(ret_is_void, n)
            text = text[:s] + head + " " + body + text[e:]
            replaced += 1
        open(path, "w", encoding="utf-8").write(text)
        total_stubbed += replaced
        total_kept += len(keep_hit)
        print(f"{path}: {len(errs)} 个错误 / {len(broken)} 个函数 -> 打桩 {replaced} 个")

    print(f"合计: 打桩 {total_stubbed} 个函数, 需手工修 {total_kept} 个")
    return 0 if total_kept == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
