#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给生成的 JNI C++ 代码补上命名空间限定。

JavaCPP 生成的 JNI 代码位于全局命名空间 (没有 using namespace), 写出来的
类型名必须是完整限定名, 例如 trt_edgellm::rt::Tensor 而不是 Tensor。
本脚本按 scripts/ns_type_map.tsv 的 "简单名 -> 完整 C++ 名" 映射,
只替换类型位置上的独立标识符:
  * 已经是限定名 (前面有 :: 或 .) 的不替换;
  * 变量名 / 成员名 / 字符串 / 注释不替换。
用法: python3 scripts/qualify_jni.py <jni .cpp> [...]
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "ns_type_map.tsv")

# 绝不能替换的名字: 标准库 / JNI / 关键字
RESERVED = {
    "std", "vector", "map", "set", "deque", "list", "array", "pair", "tuple",
    "optional", "variant", "unordered_map", "unordered_set", "multimap",
    "multiset", "shared_ptr", "unique_ptr", "weak_ptr", "function",
    "initializer_list", "reference_wrapper", "allocator", "size_t", "ptrdiff_t",
    "int", "long", "short", "char", "float", "double", "bool", "void",
    "const", "volatile", "unsigned", "signed", "auto", "nullptr", "true",
    "false", "string", "wstring", "complex", "nullptr_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "JNIEnv", "jobject", "jclass", "jstring", "jint", "jlong", "jbyte",
    "jboolean", "jdouble", "jfloat", "jshort", "jarray", "jsize", "jvalue",
    "jthrowable", "jweak", "jobjectArray", "jbooleanArray", "jbyteArray",
    "jcharArray", "jshortArray", "jintArray", "jlongArray", "jfloatArray",
    "jdoubleArray", "jstringArray", "JavaCPP", "Pointer", "Loader",
    "operator", "new", "delete", "this", "return", "if", "else", "for",
    "while", "switch", "case", "break", "continue", "throw", "try", "catch",
    "static", "inline", "virtual", "explicit", "constexpr", "noexcept",
    "template", "typename", "using", "namespace", "struct", "class", "enum",
    "union", "public", "private", "protected", "default", "sizeof", "decltype",
    "override", "final", "mutable", "register", "extern", "goto", "do",
    # GCC 属性关键字
    "unused", "noinline", "noreturn", "deprecated", "maybe_unused",
    "fallthrough", "warn_unused_result", "always_inline", "visibility",
    "packed", "aligned", "nothrow", "pure", "const_attribute",
    "__attribute__", "__declspec",
}


def load_map():
    m = {}
    with open(TSV, encoding="utf-8") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            name, qual = line.rstrip("\n").split("\t", 1)
            # 单字母名 (T/P/A...) 通常是模板形参, 全大写宏样式名通常是宏: 都不做限定
            if (name not in RESERVED and len(name) > 1
                    and not re.fullmatch(r"[A-Z0-9_]+", name)):
                m[name] = qual
    return m


# 需要替换的上下文: 作为类型出现 (声明/强转/模板实参/取地址等)
# 简化且安全的做法: 只替换形如 "<name>*", "<name>&", "<name> ", "<name>::",
# "(<name>)", "<name>(", "<name> const", "< <name>>" 等位置, 且前一字符不是 [\w:.>]。
TOKEN_RE = None


def qualify_text(text, nsmap):
    names = "|".join(re.escape(n) for n in sorted(nsmap, key=len, reverse=True))
    # 仅在类型位置: 前面不是标识符字符/::/. 后面是 [\W] 但不是 ( 开头作为函数调用...
    # 采用保守策略: 后面必须是 * & > , ) ] ; : 空格 const 之一, 或行尾。
    pat = re.compile(r"(?<![\w:.])(?:" + names + r")(?![\w])")
    count = 0

    def repl(m):
        nonlocal count
        name = m.group(0)
        before = text[:m.start()]
        after = text[m.end():]
        # offsetof(T, member) 的第二个参数是成员名, 不是类型
        if "offsetof(" in before:
            tail = before[before.rfind("offsetof("):]
            if "," in tail and ")" not in tail:
                return name
        # 前面是 :: 或 . 或 -> -> 已是成员/限定访问
        if before.endswith("::") or before.endswith(".") or before.endswith("->"):
            return name
        # 后面紧跟字母数字 -> 不是类型
        if after[:1].isalnum() or after[:1] == "_":
            return name
        # 后面是 '(' 时: 只替换强转 (前面是 '(' 或 '=' 或 'return' 或 '*' '&'),
        # 函数调用 (如 Tensor(...)) 不替换。
        if after.startswith("("):
            stripped = before.rstrip()
            if not (stripped.endswith(("(", "=", "return", "*", "&", ",", "!")) or stripped == ""):
                return name
        # 后面是 '::' -> 嵌套类型/静态成员访问, 不替换
        if after.startswith("::"):
            # 但若是外层类名后紧跟其嵌套类 (Outer::Inner) 且 Outer 已是限定名,
            # 说明这里需要的是完整类型路径: 只在前面不是 :: 时保留原样即可。
            return name
        # 字符串字面量里的名字 (如 "org/bytedeco/edgellm/kernels/Foo") 是 Java 类名路径, 不能改
        line_start = before.rfind("\n") + 1
        quote_count = before[line_start:].count('"') - before[line_start:].count('\\"')
        if quote_count % 2 == 1:
            return name
        count += 1
        return nsmap[name]

    return pat.sub(repl, text), count


def main():
    if len(sys.argv) < 2:
        print("用法: python3 scripts/qualify_jni.py <jni .cpp> [...]")
        return 1
    nsmap = load_map()
    for path in sys.argv[1:]:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        # 先修复 "X::<已有完整限定名>" 的重复前缀 (JavaCPP 对嵌套类型会写外层类名)
        text = re.sub(r"\b([A-Za-z_]\w*)::(trt_edgellm::[\w:]+)",
                      lambda m: m.group(2) if m.group(2).startswith("trt_edgellm::") else m.group(0),
                      text)
        text = re.sub(r"\b(nvinfer1)::(trt_edgellm::[\w:]+)",
                      lambda m: m.group(2) if m.group(2).startswith("trt_edgellm::") else m.group(0),
                      text)
        # 折叠重复前缀 (上面替换可能留下 trt_edgellm::rt::trt_edgellm::...)
        text = re.sub(r"\bnvinfer1::(?=trt_edgellm::)", "", text)
        for _ in range(3):
            text = re.sub(r"\btrt_edgellm::(?:[\w:]*::)?trt_edgellm::", "trt_edgellm::", text)
        # 只处理 #include 之后的 C++ 代码, 保护 JNI 函数名 (Java_...) 不被改写
        inc_end = 0
        for m in re.finditer(r"^#include[^\n]*\n", text, flags=re.M):
            inc_end = m.end()
        head, body = text[:inc_end], text[inc_end:]
        new_body, n = qualify_text(body, nsmap)
        new = head + new_body
        if new != text:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(new)
        print(f"  {os.path.basename(path)}: {n} 处限定")
    return 0


if __name__ == "__main__":
    sys.exit(main())
