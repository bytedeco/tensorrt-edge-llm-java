#!/usr/bin/env python3
"""在 JNI cpp 生成后、链接前修正 JavaCPP 对少数 C++ 类型的错误翻译。

这些修正必须通过脚本完成: javacpp:build 每次都会从 Java 胶水层重新生成 cpp,
手改生成物会在下一次构建被覆盖。

修正项:
1. LLMGenerationResponse::outputTexts setter 类型错 + getter 用错 JavaCPP 类索引
   (ResidentRef 而非 BytePointer) — 不修则读输出文本时 AbstractMethodError/JVM 崩溃。
2. ChatTemplate::load(std::filesystem::path const&) 把 char 当 path reinterpret —
   不修则运行期 std::bad_alloc。
3. LLMInferenceRuntime::handleRequest 超容量请求在 C++ 侧 SIGSEGV —
   在进入引擎前加 batch 上限检查, 返回 false + IllegalArgumentException。
"""
import re
import sys
from pathlib import Path

FIXES = {
    "Java_org_bytedeco_edgellm_backends_BackendOptions_enginePath__": [
        (r'rptr = \(rptr\*\)&ptr->enginePath;',
         'std::filesystem::path enginePathValue = ptr->enginePath;\n'
         '    std::string enginePathStr = enginePathValue.string();\n'
         '    rptr = new (std::nothrow) signed char[enginePathStr.size() + 1];\n'
         '    if (rptr != NULL) { std::memcpy(rptr, enginePathStr.c_str(), enginePathStr.size() + 1); }'),
    ],
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationResponse_outputTexts__": [
        (r'JavaCPP_createPointer\(env, 15\)', r'JavaCPP_createPointer(env, __BYTEPOINTER_INDEX__)'),
    ],
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationResponse_outputTexts__Lorg_bytedeco_javacpp_BytePointer_2": [
        (r'ptr->outputTexts = std::string\(\(char\*\)(\w+)\);',
         r'ptr->outputTexts = std::vector<std::string>(1, std::string((char*)\1));'),
    ],
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationRequest_00024Request_stopStrings__Lorg_bytedeco_javacpp_BytePointer_2": [
        (r'ptr->stopStrings = std::string\(\(char\*\)(\w+)\);',
         r'ptr->stopStrings = std::vector<std::string>(1, std::string((char*)\1));'),
    ],
    "Java_org_bytedeco_edgellm_common_ChatTemplate_load__Lorg_bytedeco_javacpp_BytePointer_2": [
        (r'\(const std::filesystem::__cxx11::path&\)\*\(const signed char\*\)ptr0',
         r'std::filesystem::path((const char*)ptr0)'),
    ],
    # Action 模块: JavaCPP 把 std::vector<std::array<float,2>> / std::vector<bool>
    # 都翻译成了 VectorAdapter<X>。前者在 Java 侧暴露为扁平 FloatPointer,
    # 按连续两个 float 组成一个 array<float,2> (FP8 codec 的 scale 对) 还原;
    # std::vector<bool> 是位压缩容器, 没有可写的 bool*, 只能按字节逐位转换。
    # 压测发现的真实 bug: RtxRuntimeCache::resolveCachePath 的上游实现没有进入
    # 本项目 CMake 目标, 而自动生成的 JNI 又把 std::filesystem::path 返回值错误
    # 翻译成单个 signed char, 编译失败后被打成 UnsupportedOperationException 桩。
    # 这里生成一个符合 Java 侧 @ByVal BytePointer ABI 的安全实现: 显式 cachePath
    # 优先, 否则按上游契约派生成 <engine 目录>/runtime.rtxcache。
    # RtxRuntimeCache::createConfig 依赖 TRT-RTX 私有头文件, 当前构建配置下编译失败;
    # 明确打桩, 避免用 --allow-shlib-undefined 打出会在运行期崩溃的库。
    "_RtxRuntimeCache_createConfig": [
        (r'JNIEXPORT .*? JNICALL Java_org_bytedeco_edgellm_backends_RtxRuntimeCache_createConfig\([^)]*\) \{[\s\S]*?\n\}',
         'JNIEXPORT jobject JNICALL Java_org_bytedeco_edgellm_backends_RtxRuntimeCache_createConfig(JNIEnv* env, jobject obj, jobject arg0) {\n'
         '    env->ThrowNew(env->FindClass("java/lang/UnsupportedOperationException"),\n'
         '        "JavaCPP binding not supported by this build: Java_org_bytedeco_edgellm_backends_RtxRuntimeCache_createConfig");\n'
         '    return 0;\n'
         '}'),
    ],
    "_RtxRuntimeCache_resolveCachePath": [
        (r'JNIEXPORT .*? JNICALL Java_org_bytedeco_edgellm_backends_RtxRuntimeCache_resolveCachePath\([^)]*\) \{[\s\S]*?\n\}',
'JNIEXPORT jobject JNICALL Java_org_bytedeco_edgellm_backends_RtxRuntimeCache_resolveCachePath(JNIEnv* env, jclass cls, jobject arg0, jobject arg1) {\n    signed char* ptr0 = arg0 == NULL ? NULL : (signed char*)jlong_to_ptr(env->GetLongField(arg0, JavaCPP_addressFID));\n    if (ptr0 == NULL) {\n        env->ThrowNew(JavaCPP_getClass(env, 7), "Pointer address of argument 0 is NULL.");\n        return 0;\n    }\n    jlong position0 = arg0 == NULL ? 0 : env->GetLongField(arg0, JavaCPP_positionFID);\n    ptr0 += position0;\n    std::filesystem::path cachePathValue;\n    if (arg1 != NULL) {\n        void* owner1 = JavaCPP_getPointerOwner(env, arg1);\n        if (owner1 != NULL) {\n            std::optional<std::filesystem::path> cachePathOptional = *(std::optional<std::filesystem::path>*)owner1;\n            if (cachePathOptional.has_value()) cachePathValue = *cachePathOptional;\n        }\n    }\n    if (cachePathValue.empty()) {\n        cachePathValue = std::filesystem::path((const char*)ptr0).parent_path() / "runtime.rtxcache";\n    }\n    std::string pathStr = cachePathValue.string();\n    signed char* rptr = new (std::nothrow) signed char[pathStr.size() + 1];\n    jobject rarg = NULL;\n    if (rptr != NULL) {\n        std::memcpy(rptr, pathStr.c_str(), pathStr.size() + 1);\n        rarg = JavaCPP_createPointer(env, 11);\n        if (rarg != NULL) {\n            JavaCPP_initPointer(env, rarg, rptr, (jlong)(pathStr.size() + 1), rptr,\n                [](void* p) { delete[] static_cast<signed char*>(p); });\n        } else { delete[] rptr; }\n    }\n    return rarg;\n}'),
    ],
    "Java_org_bytedeco_edgellm_action_ActionConfig_kvCacheScales__Lorg_bytedeco_javacpp_FloatPointer_2": [
        (r'    ptr->kvCacheScales = adapter0;',
         "    ptr->kvCacheScales.clear();\n"
         "    for (jlong i = 0; i + 1 < size0; i += 2) {\n"
         "        ptr->kvCacheScales.push_back(std::array<float, 2>{ptr0[i], ptr0[i + 1]});\n"
         "    }"),
    ],
    "Java_org_bytedeco_edgellm_action_ActionConfig_kvCacheScales__": [
        (r'    VectorAdapter< float > radapter\(ptr->kvCacheScales\);\n'
         r'    rptr = radapter;\n'
         r'    jlong rcapacity = \(jlong\)radapter\.size;\n'
         r'    void\* rowner = radapter\.owner;\n'
         r'    void \(\*deallocator\)\(void\*\) = rowner != NULL \? &VectorAdapter< float >::deallocate : 0;',
         "    std::vector<float> flatScales;\n"
         "    flatScales.reserve(ptr->kvCacheScales.size() * 2);\n"
         "    for (const auto& pair : ptr->kvCacheScales) {\n"
         "        flatScales.push_back(pair[0]);\n"
         "        flatScales.push_back(pair[1]);\n"
         "    }\n"
         "    VectorAdapter< float > radapter(flatScales);\n"
         "    rptr = radapter;\n"
         "    jlong rcapacity = (jlong)radapter.size;\n"
         "    void* rowner = radapter.owner;\n"
         "    void (*deallocator)(void*) = rowner != NULL ? &VectorAdapter< float >::deallocate : 0;"),
    ],
    # beginRequest(std::vector<bool> const&, ...): 三个重载的 actionSlots 都是入参,
    # 转成 vector<bool> 后调用即可, 无需回写。
    "Java_org_bytedeco_edgellm_action_ActionKvBatchCollector_beginRequest__Lorg_bytedeco_javacpp_BooleanPointer_2_3J": [
        (r'    VectorAdapter< int64_t > adapter1\(\(int64_t\*\)ptr1, size1, owner1\);\n'
         r'    jthrowable exc = NULL;\n'
         r'    try \{\n'
         r'        ptr->beginRequest\(adapter0, adapter1\);',
         "    std::vector<bool> actionSlots(size0);\n"
         "    for (jlong i = 0; i < size0; i++) {\n"
         "        actionSlots[i] = ptr0[i] != 0;\n"
         "    }\n"
         "    VectorAdapter< int64_t > adapter1((int64_t*)ptr1, size1, owner1);\n"
         "    jthrowable exc = NULL;\n"
         "    try {\n"
         "        ptr->beginRequest(actionSlots, adapter1);"),
    ],
    "Java_org_bytedeco_edgellm_action_ActionKvBatchCollector_beginRequest__Lorg_bytedeco_javacpp_BooleanPointer_2Ljava_nio_LongBuffer_2": [
        (r'    VectorAdapter< int64_t > adapter1\(\(int64_t\*\)ptr1, size1, owner1\);\n'
         r'    jthrowable exc = NULL;\n'
         r'    try \{\n'
         r'        ptr->beginRequest\(adapter0, adapter1\);',
         "    std::vector<bool> actionSlots(size0);\n"
         "    for (jlong i = 0; i < size0; i++) {\n"
         "        actionSlots[i] = ptr0[i] != 0;\n"
         "    }\n"
         "    VectorAdapter< int64_t > adapter1((int64_t*)ptr1, size1, owner1);\n"
         "    jthrowable exc = NULL;\n"
         "    try {\n"
         "        ptr->beginRequest(actionSlots, adapter1);"),
    ],
    "Java_org_bytedeco_edgellm_action_ActionKvBatchCollector_beginRequest__Lorg_bytedeco_javacpp_BooleanPointer_2Lorg_bytedeco_javacpp_LongPointer_2": [
        (r'    VectorAdapter< int64_t > adapter1\(\(int64_t\*\)ptr1, size1, owner1\);\n'
         r'    jthrowable exc = NULL;\n'
         r'    try \{\n'
         r'        ptr->beginRequest\(adapter0, adapter1\);',
         "    std::vector<bool> actionSlots(size0);\n"
         "    for (jlong i = 0; i < size0; i++) {\n"
         "        actionSlots[i] = ptr0[i] != 0;\n"
         "    }\n"
         "    VectorAdapter< int64_t > adapter1((int64_t*)ptr1, size1, owner1);\n"
         "    jthrowable exc = NULL;\n"
         "    try {\n"
         "        ptr->beginRequest(actionSlots, adapter1);"),
    ],
}

# Alpamayo1ActionRunner 的 4 个 allocate 重载都按值接收
# std::vector<std::array<float,2>> kvCacheScales; 先把扁平 FloatPointer 两两成对
# 还原成局部 vector, 再用它构造 runner。声明插入与实参替换按顺序生效。
_KV_PAIR_DECL = (
    r'    VectorAdapter< float > adapter6\(ptr6, size6, owner6\);\n    jthrowable exc = NULL;',
    "    VectorAdapter< float > adapter6(ptr6, size6, owner6);\n"
    "    std::vector<std::array<float, 2>> kvCacheScales6;\n"
    "    kvCacheScales6.reserve(size6 / 2);\n"
    "    for (jlong i = 0; i + 1 < size6; i += 2) {\n"
    "        kvCacheScales6.push_back(std::array<float, 2>{ptr6[i], ptr6[i + 1]});\n"
    "    }\n"
    "    jthrowable exc = NULL;",
)
for _n in (
    "Java_org_bytedeco_edgellm_action_Alpamayo1ActionRunner_allocate__Ljava_lang_String_2Ljava_lang_String_2Lorg_bytedeco_javacpp_Pointer_2Lorg_bytedeco_edgellm_runtime_KVCacheManager_00024Config_2IILorg_bytedeco_javacpp_FloatPointer_2",
    "Java_org_bytedeco_edgellm_action_Alpamayo1ActionRunner_allocate__Lorg_bytedeco_javacpp_BytePointer_2Lorg_bytedeco_javacpp_BytePointer_2Lorg_bytedeco_javacpp_Pointer_2Lorg_bytedeco_edgellm_runtime_KVCacheManager_00024Config_2IILorg_bytedeco_javacpp_FloatPointer_2Z",
    "Java_org_bytedeco_edgellm_action_Alpamayo1ActionRunner_allocate__Ljava_lang_String_2Ljava_lang_String_2Lorg_bytedeco_javacpp_Pointer_2Lorg_bytedeco_edgellm_runtime_KVCacheManager_00024Config_2IILorg_bytedeco_javacpp_FloatPointer_2Z",
    "Java_org_bytedeco_edgellm_action_Alpamayo1ActionRunner_allocate__Lorg_bytedeco_javacpp_BytePointer_2Lorg_bytedeco_javacpp_BytePointer_2Lorg_bytedeco_javacpp_Pointer_2Lorg_bytedeco_edgellm_runtime_KVCacheManager_00024Config_2IILorg_bytedeco_javacpp_FloatPointer_2",
):
    FIXES[_n] = [
        _KV_PAIR_DECL,
        (r', adapter6, \(bool\)arg7\)', r', kvCacheScales6, (bool)arg7)'),
        (r', adapter6\)', r', kvCacheScales6)'),
    ]

# 无法一比一翻译、且不在推理主路径上的函数: 打桩为显式抛异常。
#   preprocess 的第二个参数在 C++ 是 std::vector<std::vector<int32_t>>&
#   (既是入参也是出参), Java 侧只有一维 IntPointer: 既无法表达每行的边界,
#   也无法把 C++ 侧重建后的二维结构写回 Java。硬转只会静默丢数据, 因此
#   按项目既有策略(见 stub_broken_jni.py)换成明确抛 UnsupportedOperationException。
STUB_FUNCTIONS = {
    "Java_org_bytedeco_edgellm_action_Alpamayo1ActionRunner_preprocess",
}

SAFE_BATCH_GUARD = """
    // 部署安全检查: 引擎按 maxBatchSize 分配 KV page 表, 超容量请求会在
    // validateRequestConfig 报错后继续进入 CUDA kernel 并触发 SIGSEGV。
    if ((jint)ptr0->requests.size() > ptr->maxBatchSize()) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),
            "request batch exceeds engine maxBatchSize");
        return 0;
    }
"""

# 在 ptr1 (response) 指针校验之后插入 batch 检查
HANDLE_REQUEST_PREFIXES = (
    "Java_org_bytedeco_edgellm_runtime_LLMInferenceRuntime_handleRequest__",
)

# 旧版编译失败时被打成桩、但当前依赖已修好的函数: 从 javacpp_backup 恢复真实实现
RESTORE_FROM_BACKUP = (
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationRequest_streamChannels__Lorg_bytedeco_javacpp_Pointer_2",
    "Java_org_bytedeco_edgellm_runtime_LLMGenerationRequest_00024Request_stopStrings__Lorg_bytedeco_javacpp_BytePointer_2",
)


def function_spans(text):
    for m in re.finditer(r"^JNIEXPORT .*? JNICALL (\w+)\(", text, re.M):
        i = text.find("{", m.end())
        if i < 0:
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    yield m.group(1), m.start(), j + 1
                    break
            j += 1


for name in sys.argv[1:]:
    p = Path(name)
    if not p.exists():
        continue
    text = p.read_text(encoding="utf-8")
    new = text

    # 类索引按生成批次可能变化; 从 classNames 数组里读出 BytePointer 的真实下标
    m = re.search(r"static const char\* const JavaCPP_classNames\[\] = \{(.*?)\};", text, re.S)
    if not m:
        m = re.search(r"static const char\* JavaCPP_classNames\[\d+\] = \{(.*?)\};", text, re.S)
    byte_index = None
    if m:
        names = re.findall(r'"([^"]+)"', m.group(1))
        if "org/bytedeco/javacpp/BytePointer" in names:
            byte_index = names.index("org/bytedeco/javacpp/BytePointer")
    fixes = FIXES
    if byte_index is not None:
        fixes = {k: [(pat, repl.replace("__BYTEPOINTER_INDEX__", str(byte_index)))
                     for pat, repl in v] for k, v in FIXES.items()}
    else:
        print(f"!! {p.name}: 找不到 BytePointer 类索引, 跳过索引修正")
        fixes = {k: v for k, v in FIXES.items()
                 if "__BYTEPOINTER_INDEX__" not in " ".join(r for _, r in v)}

    # 从后往前替换, 避免偏移失效
    for fname, start, end in sorted(function_spans(text), key=lambda x: -x[1]):
        body = text[start:end]
        fixed = body
        if fname in STUB_FUNCTIONS:
            head = body[:body.find("{")].rstrip()
            fixed = (head + " {\n"
                     '    env->ThrowNew(env->FindClass("java/lang/UnsupportedOperationException"),\n'
                     f'        "JavaCPP binding not supported by this build: {fname}");\n'
                     "    return 0;\n"
                     "}")
            new = new[:start] + fixed + new[end:]
            print(f"++ 打桩 {p.name}: {fname}")
            continue
        applicable = []
        for key, entries in fixes.items():
            if key.startswith("_") and key[1:] in fname:
                applicable.extend(entries)
        applicable.extend(fixes.get(fname, []))
        for pat, repl in applicable:
            fixed = re.sub(pat, repl, fixed, flags=re.M)
        if fname.startswith(HANDLE_REQUEST_PREFIXES) and "ptr0->requests.size()" not in fixed:
            marker = "    jlong position1 = arg1 == NULL ? 0 : env->GetLongField(arg1, JavaCPP_positionFID);"
            if marker in fixed:
                fixed = fixed.replace(marker, SAFE_BATCH_GUARD + marker, 1)
        if fixed != body:
            new = new[:start] + fixed + new[end:]
            print(f"++ 修正 {p.name}: {fname}")

    # 当前 JavaCPP 解析没有生成 canUseCtmDecode 的 JNI 入口, 但 Java 胶水层仍声明了它。
    # 在 attentionCompactSupport 之前补入与 canUseXqaDecode 同构的真实实现。
    if p.name == "jniKernels.cpp":
        # 上游 JIT/NVRTC 静态库在当前构建配置下未提供 getPluginJitNvrtcMajorVersion 定义。
        # 直接调用会留下未解析 C++ 符号, 运行时 dlopen 触发 symbol lookup error 并终止 JVM。
        # 这里改成直接 dlopen NVRTC SONAME 并调用真实的 nvrtcVersion(), 返回真实 major。
        marker_jit = "JNIEXPORT jint JNICALL Java_org_bytedeco_edgellm_global_Kernels_getPluginJitNvrtcMajorVersion(JNIEnv* env, jclass cls) {"
        replacement_jit = (
            "JNIEXPORT jint JNICALL Java_org_bytedeco_edgellm_global_Kernels_getPluginJitNvrtcMajorVersion(JNIEnv* env, jclass cls) {\n"
            "    void* handle = dlopen(\"libnvrtc.so.13\", RTLD_LAZY | RTLD_LOCAL);\n"
            "    if (handle == NULL) {\n"
            "        env->ThrowNew(env->FindClass(\"java/lang/UnsatisfiedLinkError\"), dlerror());\n"
            "        return 0;\n"
            "    }\n"
            "    int major = 0;\n"
            "    int minor = 0;\n"
            "    int (*versionFn)(int*, int*) = (int (*)(int*, int*))dlsym(handle, \"nvrtcVersion\");\n"
            "    if (versionFn == NULL || versionFn(&major, &minor) != 0 || major <= 0) {\n"
            "        env->ThrowNew(env->FindClass(\"java/lang/UnsatisfiedLinkError\"), \"nvrtcVersion failed\");\n"
            "        return 0;\n"
            "    }\n"
            "    dlclose(handle);\n"
            "    return (jint)major;\n"
            "}\n"
        )
        if marker_jit in new and "versionFn(&major, &minor)" not in new:
            jit_start = new.index(marker_jit)
            depth = 0
            jit_end = -1
            for pos in range(new.index("{", jit_start), len(new)):
                if new[pos] == "{":
                    depth += 1
                elif new[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        jit_end = pos + 1
                        break
            if jit_end < 0:
                raise RuntimeError(f"无法定位 {p.name} 中 getPluginJitNvrtcMajorVersion 的函数末尾")
            new = new[:jit_start] + replacement_jit + new[jit_end:]
            print(f"++ 修复 NVRTC 版本入口的未解析符号: {p.name}")
        marker = "JNIEXPORT jobject JNICALL Java_org_bytedeco_edgellm_global_Kernels_attentionCompactSupport(JNIEnv* env, jclass cls, jobject arg0) {"
        if "Java_org_bytedeco_edgellm_global_Kernels_canUseCtmDecode" not in new and marker in new:
            ctm_impl = (
                "JNIEXPORT jboolean JNICALL Java_org_bytedeco_edgellm_global_Kernels_canUseCtmDecode(JNIEnv* env, jclass cls, jobject arg0) {\n"
                "    trt_edgellm::AttentionLayerTraits* ptr0 = arg0 == NULL ? NULL : (trt_edgellm::AttentionLayerTraits*)jlong_to_ptr(env->GetLongField(arg0, JavaCPP_addressFID));\n"
                "    if (ptr0 == NULL) {\n"
                "        env->ThrowNew(JavaCPP_getClass(env, 7), \"Pointer address of argument 0 is NULL.\");\n"
                "        return 0;\n"
                "    }\n"
                "    jlong position0 = arg0 == NULL ? 0 : env->GetLongField(arg0, JavaCPP_positionFID);\n"
                "    ptr0 += position0;\n"
                "    bool rval = (bool)trt_edgellm::canUseCtmDecode(*(const trt_edgellm::AttentionLayerTraits*)ptr0);\n"
                "    return (jboolean)rval;\n"
                "}\n"
            )
            if new.count("JNIEXPORT jboolean JNICALL Java_org_bytedeco_edgellm_global_Kernels_canUseCtmDecode(") == 0:
                new = new.replace(marker, ctm_impl + marker, 1)
                print(f"++ 补充缺失的 JNI 实现: {p.name}: canUseCtmDecode")

    # 最后从备份恢复已知误打的桩 (必须在所有基于原始偏移的替换之后)
    backup = p.parent.parent / "javacpp_backup" / p.name
    if backup.exists():
        bak = backup.read_text(encoding="utf-8")
        spans_new = {n: (s, e) for n, s, e in function_spans(new)}
        for n, s, e in function_spans(bak):
            if n not in RESTORE_FROM_BACKUP or n not in spans_new:
                continue
            ns, ne = spans_new[n]
            if "UnsupportedOperationException" in new[ns:ne] and "UnsupportedOperationException" not in bak[s:e]:
                new = new[:ns] + bak[s:e] + new[ne:]
                print(f"++ 恢复真实 JNI 实现: {p.name}: {n}")

        # 恢复出来的函数体可能包含已知类型翻译错误, 再跑一遍 FIXES
        for fname, start, end in sorted(function_spans(new), key=lambda x: -x[1]):
            body = new[start:end]
            fixed = body
            applicable = []
            for key, entries in fixes.items():
                if key.startswith("_") and key[1:] in fname:
                    applicable.extend(entries)
            applicable.extend(fixes.get(fname, []))
            for pat, repl in applicable:
                fixed = re.sub(pat, repl, fixed)
            if fixed != body:
                new = new[:start] + fixed + new[end:]


    # JavaCPP 用 calloc(1, sizeof(DeploymentOptions)) 分配含 std::string 的 C++ 结构体,
    # 使 std::string 内部 _M_p 指针为 NULL, 违反 libstdc++ SSO 不变量。
    # 在按值拷贝进 LLMInferenceRuntime 构造函数或赋空字符串时触发 SIGSEGV。
    # 改为调用真正的 C++ 构造函数 / 析构函数。
    if p.name == "jniRuntime.cpp":
        alloc_old = "calloc(1, sizeof(trt_edgellm::rt::DeploymentOptions))"
        if alloc_old in new:
            new = new.replace(alloc_old, "new trt_edgellm::rt::DeploymentOptions()")
            print(f"++ DeploymentOptions: calloc -> C++ new: {p.name}")

        # deallocate 是 JavaCPP_initPointer 注册的清理回调, JavaCPP 常规释放会逐字段
        # delete[] std::string 的内部缓冲区, 对 SSO 内联内存是未定义行为; 改为 delete。
        import re as _re
        dealloc_pat = _re.compile(
            r'(void JavaCPP_org_bytedeco_edgellm_runtime_DeploymentOptions_deallocate\(void\* ptr\) \{)([\s\S]*?)(\n\})', _re.M)
        def _fix_dealloc(m):
            if 'delete static_cast' in m.group(2):
                return m.group(0)
            return (m.group(1) +
                '\n    if (ptr == NULL) return;\n'
                '    delete static_cast<trt_edgellm::rt::DeploymentOptions*>(ptr);' +
                m.group(3))
        new, nd = dealloc_pat.subn(_fix_dealloc, new)
        if nd:
            print(f"++ DeploymentOptions: deallocate -> C++ delete: {p.name}")
    if new != text:
        p.write_text(new, encoding="utf-8")
