#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""针对本项目 JavaCPP 生成缺陷的精确修补 (在 qualify/复用修复器之后运行)。

修的问题:
  1. 关键字与宏被当类型: EDGELLM_COUNTER_RNG_HD / EDGELLM_RNG_HD 是 __host__ __device__ 宏,
     在 host 编译下展开为空 -> 直接删掉。
  2. 枚举强转: nvinfer1::ILogger::Severity 需要 static_cast。
  3. void 表达式: `new void(expr)` -> 无法编译, 用 decltype 推导。
  4. 按引用返回但生成成指针解引用: `*(const T*)ptr` 传参给 `const T&` 形参的多余解引用。
  5. `void*` 解引用: `*(const void*)ptr0` -> 用真实类型。
  6. 右值引用成员赋值 (EdgeLLMLogger 单例): 改为拷贝地址。
用法: python3 scripts/fix_jni_cpp.py <jni .cpp> [...]
"""
import os
import re
import sys


def fix_macros(text):
    # int rval = (int)EDGELLM_COUNTER_RNG_HD;  -> 该宏在 host 下为空: 常量取 0
    text = text.replace("int rval = (int)EDGELLM_COUNTER_RNG_HD;", "int rval = 0;")
    text = text.replace("int rval = (int)EDGELLM_RNG_HD;", "int rval = 0;")
    return text


def fix_severity(text):
    # ptr->log(arg0, ptr1) 其中 arg0 是 jint, 形参是 ILogger::Severity
    text = re.sub(r"ptr->log\(arg0, ", "ptr->log((nvinfer1::ILogger::Severity)arg0, ", text)
    return text


def fix_logger_assign(text):
    # gLogger 是引用且 EdgeLLMLogger 的 operator= 被删除: setter 直接置空操作;
    # getter 取地址即可。
    text = re.sub(r"[\w:]*gLogger = \*ptr0;", "(void)ptr0;", text)
    text = text.replace(
        "rptr = &trt_edgellm::gLogger;",
        "rptr = (trt_edgellm::logger::EdgeLLMLogger*)&trt_edgellm::gLogger;")
    return text


def fix_opaque_deref(text):
    # 形参是 opaque (Pointer -> const void*), 但函数要 const T&:
    #   *const_cast<void*>((const void*)ptrN) -> *(const T*)ptrN 由真实类型决定
    # 这里只处理 "解引用 void*" 的形式, 改为按字节解引用 (调用处只传地址)。
    text = text.replace("*const_cast<void*>((const void*)ptr0)", "*(const char*)ptr0")
    text = text.replace("*const_cast<void*>(const void*)ptr0", "*(const char*)ptr0")
    return text


def fix_unique_ptr_from_fn(text):
    # UniquePtrAdapter<T> radapter(std::unique_ptr<T, D> expr);
    #   -> 先 auto __up = expr; 再用裸指针构造
    def repl(m):
        t, expr = m.group(1), m.group(2)
        return (f"auto __up = {expr}; {t}* rptr = __up.get(); "
                f"UniquePtrAdapter< {t} > radapter(rptr, 0, nullptr);")
    text = re.sub(r"UniquePtrAdapter<\s*(\w+)\s*>\s*radapter\((std::unique_ptr<[^;]+?)\);", repl, text)
    return text


def fix_reinterpret_arg(text):
    # 传参给具体指针类型形参时, 用 reinterpret_cast
    text = text.replace("trt_edgellm::setNonBlockingAuxStreams(ptr0, (const void*)ptr1, *ptr2);",
                        "trt_edgellm::setNonBlockingAuxStreams((nvinfer1::IExecutionContext*)ptr0, "
                        "(const nvinfer1::ICudaEngine*)ptr1, *ptr2);")
    return text


def fix_void_new(text):
    # rptr = new void(expr); -> 用类型推导, 且不重复声明 rptr
    counter = [0]

    def repl(m):
        expr = m.group(1)
        counter[0] += 1
        n = counter[0]
        return f"auto __voidv{n} = ({expr}); rptr = (void*)&__voidv{n};"

    text = re.sub(r"rptr = new void\((.*?)\);", repl, text, flags=re.S)
    return text
def fix_void_deref(text):
    # *(const void*)ptrN  -> *(const char*)ptrN (尺寸 1, 仅用于取地址/传递)
    text = re.sub(r"\*\(const void\*\)(ptr\d+|\w+)\)", r"*(const char*)\1)", text)
    text = re.sub(r"\*\(const void\*\)(ptr\d+|\w+)", r"*(const char*)\1", text)
    return text


def fix_ref_deref_to_value(text):
    # `(const T*)ptrK` 传参给 `const T&` 形参时会生成 `*(const T*)ptrK`, 本身没错;
    # 但 `(T*)ptrK` 用于 `T` 形参 (按值) 时才是错的。这里处理已观测到的:
    # `*(const trt_edgellm::rt::Tensor*)ptr7` -> `*ptr7` 等只在形参为引用时正确, 保留。
    return text


def fix_unique_ptr_adapter(text):
    # UniquePtrAdapter<T> radapter(std::unique_ptr<T, D>); -> 先取裸指针
    def repl(m):
        t, expr = m.group(1), m.group(2)
        return (f"auto __up = {expr}; {t}* rptr = __up.get(); "
                f"UniquePtrAdapter< {t} > radapter(rptr, 0, nullptr);")
    text = re.sub(r"UniquePtrAdapter<\s*(\w+)\s*>\s*radapter\((std::unique_ptr<[^;]+?)\);", repl, text)
    return text


def fix_restrict_const_ref(text):
    # `(const T*)ptrN, const&` 形式的 `const T const` 重复
    text = text.replace("const const ", "const ")
    return text


def fix_trt_opaque(text):
    # TRT 类型 (Dims / ICudaEngine / IRuntime / IExecutionContext) 未生成 Java 类,
    # 参数被降级成 char, 这里按具体原生调用精确还原成正确的 C++ 类型。
    pairs = [
        ("trt_edgellm::dimsToString(*(const char*)ptr0)",
         "trt_edgellm::dimsToString(*(const nvinfer1::Dims*)ptr0)"),
        ("trt_edgellm::dimsEqual(*(const char*)ptr0, *const_cast<void*>(const void*)ptr1)",
         "trt_edgellm::dimsEqual(*(const nvinfer1::Dims*)ptr0, *(const nvinfer1::Dims*)ptr1)"),
        ("trt_edgellm::printEngineInfo((const void*)ptr0, arg1)",
         "trt_edgellm::printEngineInfo((const nvinfer1::ICudaEngine*)ptr0, arg1)"),
        ("trt_edgellm::engineHasOutputTensor((const void*)ptr0, ptr1)",
         "trt_edgellm::engineHasOutputTensor((const nvinfer1::ICudaEngine*)ptr0, ptr1)"),
        ("trt_edgellm::engineHasOutputTensor((const void*)ptr0, (const char*)ptr1)",
         "trt_edgellm::engineHasOutputTensor((const nvinfer1::ICudaEngine*)ptr0, (const char*)ptr1)"),
        ("trt_edgellm::isEngineInput((const nvinfer1::ICudaEngine*)ptr0, (std::basic_string< char >&)adapter1)",
         "trt_edgellm::isEngineInput(*(const nvinfer1::ICudaEngine*)ptr0, (char const*)ptr1)"),
        ("trt_edgellm::hasDynamicDims(*(const char*)ptr0)",
         "trt_edgellm::hasDynamicDims(*(const nvinfer1::Dims*)ptr0)"),
        ("trt_edgellm::isEngineInput(*(const char*)ptr0, (std::basic_string< char >&)adapter1)",
         "trt_edgellm::isEngineInput(*(const nvinfer1::ICudaEngine*)ptr0, (std::basic_string< char >&)adapter1)"),
        ("trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, (const std::filesystem::path&)*(const signed char*)ptr1)",
         "trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const std::filesystem::path*)ptr1)"),
        ("trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const signed char*)ptr1)",
         "trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const std::filesystem::path*)ptr1)"),
        ("trt_edgellm::deserializeCudaEngineFromFile(*ptr0, *(const signed char*)ptr1)",
         "trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const std::filesystem::path*)ptr1)"),
    ]
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def fix_sampler_deref(text):
    # 形参为引用/指针时, 生成代码多了或少了解引用
    text = text.replace("*reinterpret_cast<const trt_edgellm::rt::Tensor*>(ptr7)",
                        "reinterpret_cast<const trt_edgellm::rt::Tensor*>(ptr7)")
    text = text.replace("*reinterpret_cast<const trt_edgellm::SamplingRow*>(ptr2)",
                        "reinterpret_cast<const trt_edgellm::SamplingRow*>(ptr2)")
    text = text.replace("*reinterpret_cast<const trt_edgellm::PenaltyPathView*>(ptr3)",
                        "reinterpret_cast<const trt_edgellm::PenaltyPathView*>(ptr3)")
    return text


def fix_optional_tensor(text):
    # OptionalInputTensor / OptionalOutputTensor 由 scripts/autofix_jni.py 按编译器
    # 报出的目标类型精确重建 (见该脚本的 "could not convert" 分支)。
    return text


def fix_optional_output(text):
    # OptionalOutputTensor
    text = text.replace(
        "trt_edgellm::selectAllTopK(*(const trt_edgellm::rt::Tensor*)ptr0, arg1, *ptr2, arg3, *ptr4, (cudaStream_t)ptr5);",
        "trt_edgellm::selectAllTopK(*(const trt_edgellm::rt::Tensor*)ptr0, "
        "trt_edgellm::rt::OptionalOutputTensor(std::reference_wrapper<trt_edgellm::rt::Tensor>(*(trt_edgellm::rt::Tensor*)jlong_to_ptr(arg1))), "
        "*ptr2, arg3, *ptr4, (cudaStream_t)ptr5);")
    return text


def fix_unique_ptr_adapter_ctor(text):
    # UniquePtrAdapter<void> 的析构对 void 非法 (default_delete<void>)。
    # 这两个函数返回全局插件句柄 / 引擎句柄: 直接交出裸指针, 生命周期由调用方管理。
    text = text.replace(
        "UniquePtrAdapter< void > radapter(trt_edgellm::loadEdgellmPluginLib());",
        "auto __up0 = trt_edgellm::loadEdgellmPluginLib();")
    text = text.replace(
        "UniquePtrAdapter< void > radapter(trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const std::filesystem::path*)ptr1));",
        "auto __up2 = trt_edgellm::deserializeCudaEngineFromFile(*(nvinfer1::IRuntime*)ptr0, *(const std::filesystem::path*)ptr1);")
    text = text.replace(
        "rptr = radapter;\n    jlong rcapacity = (jlong)radapter.size;\n    void* rowner = radapter.owner;\n    void (*deallocator)(void*) = rowner != NULL ? &UniquePtrAdapter< void >::deallocate : 0;",
        "rptr = __up0.get();\n    jlong rcapacity = 0;\n    void* rowner = NULL;\n    void (*deallocator)(void*) = 0;")
    text = text.replace(
        "rptr = radapter;\n        jlong rcapacity = (jlong)radapter.size;\n        void* rowner = radapter.owner;\n        void (*deallocator)(void*) = rowner != NULL ? &UniquePtrAdapter< void >::deallocate : 0;",
        "rptr = __up2.get();\n        jlong rcapacity = 0;\n        void* rowner = NULL;\n        void (*deallocator)(void*) = 0;")
    text = text.replace(
        "UniquePtrAdapter< trt_edgellm::rt::multiStage::IStage > radapter((*ptr->ptr)(*(const trt_edgellm::rt::multiStage::StageInitContext*)ptr0));",
        "trt_edgellm::rt::multiStage::IStage* __up1 = (*ptr->ptr)(*(const trt_edgellm::rt::multiStage::StageInitContext*)ptr0); "
        "UniquePtrAdapter< trt_edgellm::rt::multiStage::IStage > radapter(__up1, 0, nullptr);")
    return text


def fix_runner_ctor(text):
    # 静态工具类 (构造函数 = delete): 不能 new, 只为持有指针而分配原始内存。
    def repl(m):
        t = m.group(1)
        return f"({t}*)calloc(1, sizeof({t}))"
    text = re.sub(r"new (trt_edgellm::[\w:]+)\(\)", repl, text)
    # 数组形式: new T[n] -> calloc(n, sizeof(T))
    text = re.sub(r"new (trt_edgellm::[\w:]+)\[(arg\d+|\(const int\)arg\d+|\d+)\]",
                  r"(\1*)calloc(\2, sizeof(\1))", text)
    return text


def fix_pointer_ref_deref(text):
    # 形参是 T const* 但生成代码解了引用: *reinterpret_cast<const T*>(ptrN) -> reinterpret_cast<const T*>(ptrN)
    text = text.replace(
        "*reinterpret_cast<const mamba_ssm::MambaReplayLayerInfo*>(ptr0)",
        "reinterpret_cast<const mamba_ssm::MambaReplayLayerInfo*>(ptr0)")
    return text


def fix_data_type_cast(text):
    # DataType 映射为 int, 但 C++ 侧需要强转 (只针对已知的 DataType 形参/赋值)
    text = re.sub(r"ptr->dataType = arg(\d+);", r"ptr->dataType = (trt_edgellm::DataType)arg\1;", text)
    text = re.sub(r"ptr->\(int\)kvDataType", r"(int)ptr->kvDataType", text)
    text = re.sub(r"int rval = ptr->dataType;", r"int rval = (int)ptr->dataType;", text)
    text = re.sub(r"int rval = \(int\)ptr->dataType;", r"int rval = (int)ptr->dataType;", text)
    text = text.replace("(bool)trt_edgellm::CuteDslLayerNormRunner::canImplement(arg0, arg1, arg2, arg3)",
                        "(bool)trt_edgellm::CuteDslLayerNormRunner::canImplement(arg0, arg1, arg2, arg3)")
    return text


def fix_shared_ptr_void(text):
    # SharedPtrAdapter<void> 会实例化 std::shared_ptr<void> (不完整类型) 而报错。
    # 返回 void* 的适配函数改用 char 并显式转回 void*。
    text = text.replace("    return SharedPtrAdapter< void >(rptr, rsize, rowner);",
                        "    return (void*)(char*)SharedPtrAdapter< char >((char*)rptr, rsize, rowner);")
    # 传参处: 多余的 SharedPtrAdapter<void>::S* 强转去掉, 由调用签名决定
    text = text.replace("(const SharedPtrAdapter<void>::S*)(", "(")
    text = text.replace("SharedPtrAdapter< void > radapter((*ptr->ptr)(",
                        "SharedPtrAdapter< void > radapter((const std::shared_ptr<void>*)(*ptr->ptr)(")
    return text


def _move_vector_into(decl, target, size_var="size0", ptr_var="ptr0"):
    """把 move-only 元素从 JNI 指针数组 move 进 vector, 避免 VectorAdapter 的拷贝构造。"""
    return (f"{decl};\n"
            f"    {target}.reserve({size_var});\n"
            f"    for (jlong i = 0; i < {size_var}; ++i) {{ {target}.push_back(std::move({ptr_var}[i])); }}")


def _heap_vector_result(expr, elem):
    """返回值是 move-only 元素的 vector 时, 在堆上构造并交由其 deallocator 管理。"""
    return (f"        std::vector< {elem} >* heapv = new std::vector< {elem} >({expr});\n"
            f"        rptr = heapv->data();\n"
            f"        jlong rcapacity = (jlong)heapv->size();\n"
            f"        void* rowner = heapv;\n"
            f"        void (*deallocator)(void*) = [](void* p) {{ delete (std::vector< {elem} >*)p; }};")


def fix_move_only_vector(text):
    """rt::Tensor / RequestLease / TreeKVCommitGroup 等 move-only 类型在 std::vector 中
    不能拷贝, JavaCPP 生成的 VectorAdapter 拷贝路径会在实例化时报 'use of deleted function'。"""
    E = "trt_edgellm::rt::Tensor"

    # 1) 赋值给成员: ptr->features = adapter0; / ptr->deepstackEmbeds = adapter0;
    for member in ("features", "deepstackEmbeds"):
        text = text.replace(
            f"    VectorAdapter< {E} > adapter0(ptr0, size0, owner0);\n"
            f"    jobject rarg = obj;\n"
            f"    ptr->{member} = adapter0;",
            f"    {_move_vector_into(f'std::vector< {E} > vec0', 'vec0')}\n"
            f"    ptr->{member} = std::move(vec0);\n"
            f"    jobject rarg = obj;")

    # 2) DeepstackBinding(std::vector<Tensor>&, Tensor&)
    text = text.replace(
        f"    VectorAdapter< {E} > adapter0(ptr0, size0, owner0);\n"
        "    trt_edgellm::rt::Tensor* ptr1",
        "    trt_edgellm::rt::Tensor* ptr1")
    text = text.replace(
        "    jthrowable exc = NULL;\n    try {\n"
        "        trt_edgellm::rt::DeepstackBinding* rptr = new trt_edgellm::rt::DeepstackBinding(adapter0, *ptr1);",
        f"    {_move_vector_into(f'std::vector< {E} > vec0', 'vec0')}\n"
        "    jthrowable exc = NULL;\n    try {\n"
        "        trt_edgellm::rt::DeepstackBinding* rptr = new trt_edgellm::rt::DeepstackBinding(vec0, *ptr1);")
    text = text.replace(
        f"    trt_edgellm::rt::Tensor* rptr0 = adapter0;\n"
        f"    jlong rsize0 = (jlong)adapter0.size;\n"
        f"    void* rowner0 = adapter0.owner;",
        f"    trt_edgellm::rt::Tensor* rptr0 = vec0.data();\n"
        f"    jlong rsize0 = (jlong)vec0.size();\n"
        f"    void* rowner0 = NULL;")

    # 3) 以 vector<Tensor> 入参的 restore* 系列
    for fn in ("restore", "restoreKVCache", "restoreResidentStates"):
        text = text.replace(
            f"    VectorAdapter< {E} > adapter0(ptr0, size0, owner0);\n"
            f"    char* ptr2",
            "    char* ptr2")
        text = text.replace(
            f"    jthrowable exc = NULL;\n    try {{\n        ptr->{fn}(adapter0,",
            f"    {_move_vector_into(f'std::vector< {E} > vec0', 'vec0')}\n"
            f"    jthrowable exc = NULL;\n    try {{\n        ptr->{fn}(vec0,")

    # 4) 返回 vector<Tensor> 的方法
    import re
    for fn in ("capture", "captureKVCache", "captureResidentStates"):
        pat = re.compile(
            r"        VectorAdapter< " + re.escape(E) + r" > radapter\(ptr->" + fn +
            r"\((.*?)\)\);\n        rptr = radapter;\n        jlong rcapacity = \(jlong\)radapter.size;\n"
            r"        void\* rowner = radapter.owner;\n"
            r"        void \(\*deallocator\)\(void\*\) = rowner != NULL \? &VectorAdapter< " + re.escape(E) + r" >::deallocate : 0;")
        text = pat.sub(lambda m: _heap_vector_result(f"ptr->{fn}({m.group(1)})", E), text)

    # 5) PleCache::commit() -> vector<RequestLease>
    L = "trt_edgellm::rt::PleCache::RequestLease"
    pat = re.compile(
        r"        VectorAdapter< " + re.escape(L) + r" > radapter\(ptr->commit\(\)\);\n"
        r"        rptr = radapter;\n        jlong rcapacity = \(jlong\)radapter.size;\n"
        r"        void\* rowner = radapter.owner;\n"
        r"        void \(\*deallocator\)\(void\*\) = rowner != NULL \? &VectorAdapter< " + re.escape(L) + r" >::deallocate : 0;")
    text = pat.sub(lambda m: _heap_vector_result("ptr->commit()", L), text)

    # 6) TreeKVCommitGroup: const vector& 只读返回
    G = "trt_edgellm::rt::HybridCacheManager::TreeKVCommitGroup"
    text = text.replace(
        f"    VectorAdapter< {G} > radapter(ptr->getTreeKVCommitGroups());\n"
        f"    rptr = radapter;\n"
        f"    jlong rcapacity = (jlong)radapter.size;\n"
        f"    void* rowner = radapter.owner;\n"
        f"    void (*deallocator)(void*) = rowner != NULL ? &VectorAdapter< {G} >::deallocate : 0;",
        f"    const std::vector< {G} >& groups = ptr->getTreeKVCommitGroups();\n"
        f"    rptr = const_cast< {G}* >(groups.data());\n"
        f"    jlong rcapacity = (jlong)groups.size();\n"
        f"    void* rowner = NULL;\n"
        f"    void (*deallocator)(void*) = 0;")

    # 7) addWeights(name, map<string, Tensor>): initializer_list 会拷贝 Tensor
    old_aw = ("ptr->addWeights(std::string((char*)adapter0), "
              "std::map<std::string, trt_edgellm::rt::Tensor>({{ std::string((char*)adapter1), trt_edgellm::rt::Tensor() }}));")
    new_aw = ("{ std::map<std::string, trt_edgellm::rt::Tensor> weights1;\n"
              "          weights1.emplace(std::string((char*)adapter1), trt_edgellm::rt::Tensor());\n"
              "          ptr->addWeights(std::string((char*)adapter0), std::move(weights1)); }")
    text = text.replace(old_aw, new_aw)

    return text


FIXERS = [fix_macros, fix_severity, fix_void_new, fix_void_deref,
          fix_unique_ptr_from_fn, fix_logger_assign, fix_opaque_deref,
          fix_trt_opaque, fix_reinterpret_arg, fix_sampler_deref,
          fix_pointer_ref_deref, fix_runner_ctor, fix_data_type_cast,
          fix_unique_ptr_adapter_ctor, fix_optional_output,
          fix_restrict_const_ref, fix_shared_ptr_void, fix_move_only_vector]


def main():
    if len(sys.argv) < 2:
        print("用法: python3 scripts/fix_jni_cpp.py <jni .cpp> [...]")
        return 1
    for path in sys.argv[1:]:
        if not os.path.exists(path):
            continue
        orig = open(path, encoding="utf-8", errors="replace").read()
        text = orig
        for fx in FIXERS:
            text = fx(text)
        if text != orig:
            open(path, "w", encoding="utf-8").write(text)
            print(f"  {os.path.basename(path)}: 已修补")
        else:
            print(f"  {os.path.basename(path)}: 无需修改")
    return 0


if __name__ == "__main__":
    sys.exit(main())
