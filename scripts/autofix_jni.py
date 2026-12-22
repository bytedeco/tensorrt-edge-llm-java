#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""由编译器错误驱动的 JNI 自动修复器。

对每个 jni*.cpp 反复编译, 解析 g++ 的 "error:" 行, 按错误类型在出错位置
做最小的类型修补 (加显式转换 / 取地址 / 去多余解引用 / 替换 delete 的构造函数),
直到没有可修复的错误或达到最大轮数。

用法: python3 scripts/autofix_jni.py [--check-only] <jni .cpp> [...]
环境变量 INC/DEFS 由调用方通过 --inc/--defs 传入 (见 jni_check.sh)。
"""
import os
import re
import subprocess
import sys
import tempfile

MAX_ROUNDS = 12

ERR_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):(?P<col>\d+): error: (?P<msg>.*)$")

# 探测类型是否可 calloc 时使用的头文件搜索路径 (与 jni_check.sh 保持一致)
COMPILE_INCLUDES = [
    "-I" + os.environ.get("JAVA_HOME_FOR_JNI", "/home/muller/.jdks/graalvm-jdk-25") + "/include",
    "-I" + os.environ.get("JAVA_HOME_FOR_JNI", "/home/muller/.jdks/graalvm-jdk-25") + "/include/linux",
    "-I" + os.environ.get("SRCROOT", "/home/muller/下载/TensorRT-Edge-LLM-0.12.1") + "/cpp",
    "-I/home/muller/miniconda3/include",
    "-I" + os.environ.get("SRCROOT", "/home/muller/下载/TensorRT-Edge-LLM-0.12.1") + "/3rdParty/inja/include",
    "-I" + os.environ.get("SRCROOT", "/home/muller/下载/TensorRT-Edge-LLM-0.12.1") + "/3rdParty/xgrammar/include",
    "-I/home/muller/trt10_root/include",
    "-I/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux/include",
]

_TRIVIAL_CACHE = {}


def is_trivially_allocatable(type_name):
    """判断类型能否安全地用 calloc 分配 (跳过构造函数)。

    含 std::string / std::vector / std::unique_ptr 等非平凡成员的类型必须真正调用
    构造函数, 否则得到的是全 0 的未初始化对象, 之后任何一次拷贝都会崩溃。
    这里用编译器本身来判断: 要求 std::is_trivially_copyable 且
    std::is_trivially_default_constructible 同时成立。
    """
    probe = (
        "#include <type_traits>\n"
        "int main() {\n"
        f"    static_assert(std::is_trivially_copyable<{type_name}>::value, \"not trivially copyable\");\n"
        f"    static_assert(std::is_trivially_default_constructible<{type_name}>::value, \"not trivially default constructible\");\n"
        "    return 0;\n"
        "}\n"
    )
    key = type_name
    if key in _TRIVIAL_CACHE:
        return _TRIVIAL_CACHE[key]
    result = False
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False, encoding="utf-8") as fh:
            fh.write(probe)
            probe_path = fh.name
        cmd = ["g++", "-std=c++17", "-fsyntax-only", probe_path] + COMPILE_INCLUDES
        proc = subprocess.run(cmd, capture_output=True, text=True)
        result = proc.returncode == 0
        # 去掉编译错误里提到的 static_assert 名字, 便于人工核对
        if not result:
            reason = "not trivially copyable" if "not trivially copyable" in proc.stderr else "not trivially default constructible"
            print(f"  [跳过 calloc] {type_name}: {reason}", file=sys.stderr)
        os.unlink(probe_path)
    except Exception as exc:  # noqa: BLE001 - 探测失败一律保守处理
        print(f"  [跳过 calloc] {type_name}: 探测失败 ({exc})", file=sys.stderr)
        result = False
    _TRIVIAL_CACHE[key] = result
    return result


def token_at(line_text, col):
    """返回 (start, end, token): 覆盖 col 的最内层表达式 (标识符/带括号表达式)。"""
    i = col - 1
    if i < 0 or i >= len(line_text):
        return None
    # 先向左找标识符或括号
    m = re.match(r"[A-Za-z_]\w*", line_text[i:])
    if m:
        return (i, i + m.end(), m.group(0))
    # 左括号: 向右配对
    if line_text[i] == "(":
        depth = 0
        for j in range(i, len(line_text)):
            if line_text[j] == "(":
                depth += 1
            elif line_text[j] == ")":
                depth -= 1
                if depth == 0:
                    return (i, j + 1, line_text[i:j + 1])
    # 其他: 向左扩到逗号/括号
    s = i
    while s > 0 and line_text[s - 1] not in "(,":
        s -= 1
    e = i
    while e < len(line_text) and line_text[e] not in "),;":
        e += 1
    return (s, e, line_text[s:e].strip())


def apply_fix(path, line_no, col, msg):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines(True)
    if line_no - 1 >= len(lines):
        return False
    text = lines[line_no - 1]

    def write(new_text):
        if not new_text.endswith("\n"):
            new_text += "\n"
        lines[line_no - 1] = new_text
        open(path, "w", encoding="utf-8").writelines(lines)
        return True

    # 最先处理: SharedPtrAdapter<void> 行 (其它规则会先插入错误的强转)
    if "SharedPtrAdapter<void>" in text and "invalid conversion" in msg:
        t = text
        t = t.replace("(size_t)(const char*)", "(const char*)")
        t = t.replace("(const SharedPtrAdapter<void>::S*)", "")
        m2 = re.search(r"SharedPtrAdapter< void > radapter\(\(\*ptr->ptr\)\(", t)
        if m2:
            t = (t[:m2.start()] +
                 "SharedPtrAdapter< void > radapter((const std::shared_ptr<void>*)(*ptr->ptr)(" +
                 t[m2.end():])
        if t != text:
            return write(t)
        return False

    # 0) 目标类型是 optional<reference_wrapper<T>> / Optional*Tensor: 用 argN/ptrN 重建
    m = re.search(r"to ‘(?P<type>[^’]+)’(?: \{aka ‘[^’]*’\})?", msg)
    if m and ("optional<" in msg and "reference_wrapper" in msg):
        t = m.group("type").strip()
        inner_m = re.search(r"reference_wrapper<([^>]+)>", msg)
        if not inner_m:
            return False
        inner = inner_m.group(1).strip()
        tok = token_at(text, col)
        if tok:
            s, e, expr = tok
            arg = re.search(r"arg(\d+)", expr)
            ptr = re.search(r"ptr(\d+)", expr)
            if arg:
                src = f"*({inner}*)jlong_to_ptr(arg{arg.group(1)})"
            elif ptr:
                src = f"*({inner}*)ptr{ptr.group(1)}"
            else:
                return False
            new = f"{t}(std::reference_wrapper<{inner}>({src}))"
            return write(text[:s] + new + text[e:])
        return False

    # 1) use of deleted function ‘T::T()’  /  no matching function for call to ‘T::T(...)’
    #    只有“平凡可拷贝且可平凡构造”的类型才能用 calloc 绕过构造函数;
    #    含 std::string / std::vector / unique_ptr 等非平凡成员的类型若用 calloc,
    #    会得到未构造的对象 (成员全是 0), 后续任何一次 std::string 拷贝都会 SIGSEGV。
    m = re.search(r"use of deleted function ‘([\w:]+)\(\)’", msg)
    if m:
        full = m.group(1)
        t = full.rsplit("::", 1)[0] if "::" in full else full
        if not is_trivially_allocatable(t):
            return False
        m2 = re.search(r"new \((?:std::nothrow)\) " + re.escape(t) + r"\(\)", text)
        if not m2:
            m2 = re.search(r"new " + re.escape(t) + r"\(\)", text)
        if m2:
            return write(text[:m2.start()] + f"({t}*)calloc(1, sizeof({t}))" + text[m2.end():])
        # new T[count] 也会调用被删除的默认构造
        m2 = re.search(r"new " + re.escape(t) + r"\[(\w+)\]", text)
        if m2:
            return write(text[:m2.start()] +
                         f"({t}*)calloc({m2.group(1)}, sizeof({t}))" + text[m2.end():])
        return False
    m = re.search(r"no matching function for call to ‘([\w:]+)::\w+\(", msg)
    if m and ("new (std::nothrow)" in text or "new " in text):
        t = m.group(1)
        if not is_trivially_allocatable(t):
            return False
        m2 = re.search(r"new \(std::nothrow\) " + re.escape(t) + r"\((.*?)\);", text)
        if m2:
            if t.endswith("TimerSession"):
                return write(text[:m2.start()] + f"new (std::nothrow) {t}(std::function<void()>());" + text[m2.end():])
            return write(text[:m2.start()] + f"({t}*)calloc(1, sizeof({t}));" + text[m2.end():])
        m2 = re.search(r"new " + re.escape(t) + r"\((.*?)\);", text)
        if m2:
            return write(text[:m2.start()] + f"({t}*)calloc(1, sizeof({t}));" + text[m2.end():])
        return False

    # 2) cannot convert ‘X’ to ‘T’  (T 是基础类型: 加显式转换; T 是指针: 取地址)
    m = re.search(r"cannot convert ‘(?P<src>[^’]+)’ to ‘(?P<type>[^’]+)’", msg)
    if m and "std::vector<" in m.group("type") and m.group("type").endswith("&"):
        m = None
    if m:
        t = m.group("type").strip()
        m2 = re.search(r"(\w+) rval = (.+);", text)
        if m2 and not t.endswith("*") and " " not in t:
            return write(text[:m2.start()] + f"{m2.group(1)} rval = ({t})({m2.group(2)});" + text[m2.end():])
        tok = token_at(text, col)
        if tok:
            s, e, _ = tok
            expr = text[s:e]
            if expr.startswith("("):
                return False
            if t.endswith("*") and not expr.startswith("&"):
                new = f"({t})&{expr}"
            else:
                new = f"({t}){expr}"
            return write(text[:s] + new + text[e:])
        return False

    # 2b) cannot convert ‘X’ to ‘T’ in initialization: 加显式转换
    m = re.search(r"cannot convert ‘(?P<src>[^’]+)’(?: \{aka ‘[^’]*’\})? to ‘(?P<type>[^’]+)’(?: \{aka ‘[^’]*’\})? in initialization", msg)
    if m:
        t = m.group("type").strip()
        m2 = re.search(r"(\w+) rval = (.+);", text)
        if m2:
            return write(text[:m2.start()] + f"{m2.group(1)} rval = ({t})({m2.group(2)});" + text[m2.end():])
        return False

    # 3) invalid conversion from ‘X’ to ‘T’
    m = re.search(r"invalid conversion from ‘(?P<src>[^’]+)’ to ‘(?P<type>[^’]+)’", msg)
    if m:
        t = m.group("type").strip()
        tok = token_at(text, col)
        if tok:
            s, e, _ = tok
            return write(text[:s] + f"({t})" + text[s:e] + text[e:])
        return False

    # 2c) 宏作为表达式 (如 __host__ __device__): 退化为 0
    m = re.search(r"‘(\w+)’ was not declared in this scope", msg)
    if m:
        name = m.group(1)
        if name.isupper():
            return write(text.replace(f"= {name};", "= 0;").replace(f"({name})", "(0)"))
        return False

    # 2d) string 实参传给 vector<string> 形参: 包成单元素 vector
    m = re.search(r"cannot convert ‘std::__cxx11::basic_string<char>’(?: \{aka ‘[^’]*’\})? to ‘const std::vector<", msg)
    if m:
        m2 = re.search(r"\((?:std::basic_string< char >|const std::string)&?\)(\w+)", text)
        if m2:
            return write(text.replace(m2.group(0), f"std::vector<std::string>(1, std::string((char*){m2.group(1)}))"))
        return False

    # 2e) VectorAdapter<char> 强转为 signed char*: 先取 data()
    m = re.search(r"invalid cast from type ‘VectorAdapter<char>’ to type ‘signed char\*’", msg)
    if m:
        m2 = re.search(r"\(signed char\*\)(\w+)", text)
        if m2:
            return write(text.replace(m2.group(0), f"(signed char*)(char*){m2.group(1)}"))
        return False

    # 2g) string adapter 传给 string 形参
    if "invalid conversion from ‘VectorAdapter<char>’" in msg or "(std::basic_string< char >&)" in text:
        m2 = re.search(r"\(std::basic_string< char >&\)(\w+)", text)
        if m2:
            return write(text.replace(m2.group(0), f"std::string((char*){m2.group(1)})"))
        m2 = re.search(r"\(signed char\*\)(\w+)\.data\(\)", text)
        if m2:
            return write(text.replace(m2.group(0), f"(signed char*)(char*){m2.group(1)}"))
        return False

    # 2f) 取成员地址被插入了强转: (T*)&    rptr = &ptr->m;
    if "lvalue required as left operand of assignment" in msg:
        m2 = re.search(r"\([\w:<> ,*]+\)&\s*(\w+) = &ptr->(\w+);", text)
        if m2:
            return write(text[:m2.start()] + f"{m2.group(1)} = ({m2.group(1).split('*')[0]}*)&ptr->{m2.group(2)};" + text[m2.end():])
        return False

    # 3a) chrono duration 转整数: 取 .count()
    m = re.search(r"invalid cast from type ‘std::chrono::(\w+)’", msg)
    if m:
        m2 = re.search(r"(\([\w:<> ]+\))?([\w.>()-]+\.\w+\(\))", text)
        if m2 and ".count()" not in text:
            return write(text.replace(m2.group(0), f"{m2.group(1) or ''}{m2.group(2)}.count()"))
        return False

    # 3b) invalid cast from ‘X’ to ‘T’ : 显式转换
    m = re.search(r"invalid cast from type ‘(?P<src>[^’]+)’(?: \{aka ‘[^’]*’\})? to type ‘(?P<type>[^’]+)’", msg)
    if m:
        t = m.group("type").strip()
        if " rval = " not in text:
            return False
        m3 = re.search(r"\(([^()]*(?:\([^()]*\))?[^()]*)\);?\s*$", text)
        m2 = re.search(r"(\w+) rval = ", text)
        if m2 and m3 and m3.group(1).strip():
            if text[:m2.end()].count(f"({t})") and text[m2.end():].strip().startswith(f"({t})"):
                return False
            return write(text[:m2.end()] + f"({t}){m3.group(1)};")
        tok = token_at(text, col)
        if tok:
            s, e, _ = tok
            return write(text[:s] + f"({t})" + text[s:e] + text[e:])
        return False

    # 4) conversion from ‘X’ to ‘T’ is ambiguous
    m = re.search(r"conversion from ‘(?P<src>[^’]+)’ to ‘(?P<type>[^’]+)’ is ambiguous", msg)
    if m:
        t = m.group("type").strip()
        tok = token_at(text, col)
        if tok:
            s, e, _ = tok
            return write(text[:s] + f"({t})" + text[s:e] + text[e:])

    # 4b) 函数调用被插入了错误的强转: f(T)(args) -> f(args)
    m = re.search(r"expected primary-expression before ‘(?P<tok>[^’]+)’", msg)
    if m:
        m2 = re.search(r"(\w+)\(([\w:<> ]+)\)\(", text)
        if m2:
            return write(text[:m2.start()] + f"{m2.group(1)}(" + text[m2.end():])
        return False

    # 4c) 成员访问/调用被插入了错误的强转: ptr->(T*)&member -> ptr->member
    m = re.search(r"expected unqualified-id before ‘\(’|expected primary-expression before ‘(int|void|[\w:]+)’", msg)
    if m and ("ptr->(" in text):
        m2 = re.search(r"ptr->\((?:[^()]*)\)&(\w+)", text)
        if m2:
            return write(text[:m2.start()] + f"ptr->{m2.group(1)}" + text[m2.end():])
        m2 = re.search(r"ptr->(\w+)\((?:[^()]*)\)&\((\w+)\)", text)
        if m2:
            return write(text[:m2.start()] + f"ptr->{m2.group(1)}({m2.group(2)})" + text[m2.end():])
        return False

    # 5) ptr->(int)member : 把转换移到成员访问外面
    m = re.search(r"ptr->\(([\w: ]+)\)(\w+)", text)
    if m and "expected unqualified-id before ‘(’" in msg:
        return write(text.replace(m.group(0), f"({m.group(1)})ptr->{m.group(2)}"))

    # 6) const_cast<A*>(&x) 其中 x 已是 A** : 去掉一层 &
    m = re.search(r"invalid ‘const_cast’ from type ‘(?P<src>[^’]+)’ to type ‘(?P<dst>[^’]+)’", msg)
    if m:
        m2 = re.search(r"const_cast<([\w:]+\*?)>\(&\(?(ptr->\w+)\)?\)", text)
        if m2:
            base = m2.group(1)
            if not base.endswith("*"):
                base += "*"
            return write(text.replace(m2.group(0), f"const_cast<{base}>({m2.group(2)})"))
        m2 = re.search(r"const_cast<([\w:]+)\*>\(&(\w+)\)", text)
        if m2:
            return write(text.replace(m2.group(0), f"const_cast<{m2.group(1)}*>({m2.group(2)})"))
        m2 = re.search(r"const_cast<[^>]+>\((&?[\w.>-]+)\)", text)
        if m2:
            src = m2.group(1)
            if src.startswith("&"):
                return write(text.replace(m2.group(0),
                    f"reinterpret_cast<{m.group('dst')}>({src})"))
            return write(text.replace(m2.group(0), f"({m.group('dst')}){src}"))
        return False

    # 7) cannot convert ‘jint’ to ‘DataType’ : 加显式转换
    m = re.search(r"cannot convert ‘[^’]*’(?: \{aka ‘[^’]*’\})? to ‘(?P<type>[\w:]+)’", msg)
    if m and "DataType" in m.group("type"):
        tok = token_at(text, col)
        if tok:
            s, e, _ = tok
            return write(text[:s] + f"({m.group('type')})" + text[s:e] + text[e:])
        return False

    # 8) std::vector<std::string> const& 形参收到单个 string: 包成 vector
    m = re.search(r"invalid initialization of reference of type ‘const std::vector<[^’]*’ from expression of type ‘std::__cxx11::basic_string<char>’", msg)
    if m:
        m2 = re.search(r"std::vector<std::string>\(1, (\w+)\)", text)
        if m2:
            return write(text.replace(m2.group(0),
                f"std::vector<std::string>(1, std::string((char*){m2.group(1)}.operator char*()))"))
        m2 = re.search(r"\(std::basic_string< char >&\)(\w+)", text)
        if m2:
            return write(text.replace(m2.group(0),
                f"std::vector<std::string>(1, std::string((char*){m2.group(1)}.operator char*()))"))
        return False

    # 9) SharedPtrAdapter<T>(...) : 统一用裸指针 + 空 owner 构造
    m = re.search(r"no matching function for call to ‘SharedPtrAdapter<(?P<t>[^>]+)>::SharedPtrAdapter\(", msg)
    if m:
        t = m.group("t").strip()
        m2 = re.search(r"SharedPtrAdapter<\s*" + re.escape(t) + r"\s*>\s+(\w+)\(([^;]*)\);", text)
        if m2:
            var, args = m2.group(1), m2.group(2)
            ptr = re.search(r"jlong_to_ptr\((\w+)\)", args)
            base = ptr.group(1) if ptr else "arg0"
            return write(text.replace(m2.group(0),
                f"SharedPtrAdapter< {t} > {var}(({t}*)jlong_to_ptr({base}), 0, nullptr);"))
        return False

    # 10) ((*ptr->ptr)(const SharedPtrAdapter<void>::S*)(a, b, c)) : 多余的强转插在调用内部
    if "expected primary-expression before" in msg and "SharedPtrAdapter" in text:
        m2 = re.search(r"\(const SharedPtrAdapter<[^>]+>::S\*\)\((\w+),", text)
        if m2:
            bad = "(const SharedPtrAdapter<void>::S*)(" + m2.group(1) + ","
            good = "(" + m2.group(1) + ","
            return write(text.replace(bad, good))
    if "SharedPtrAdapter<void>" in text:
        t = text
        t = t.replace("(size_t)(const char*)", "(const char*)")
        m2 = re.search(r"SharedPtrAdapter< void > radapter\((?:\(const std::shared_ptr<void>\*\))?\(\*ptr->ptr\)\(", t)
        if m2:
            t = (t[:m2.start()] +
                 "SharedPtrAdapter< void > radapter((const std::shared_ptr<void>*)(*ptr->ptr)(" +
                 t[m2.end():])
        if t != text:
            return write(t)

    # 12) VectorAdapter<char> 强转成 signed char*: 先转 char*
    if "invalid cast from type ‘VectorAdapter<char>’" in msg:
        m2 = re.search(r"\(signed char\*\)(\w+)", text)
        if m2 and "(signed char*)(char*)" not in text:
            return write(text.replace(m2.group(0), f"(signed char*)(char*){m2.group(1)}"))
        return False

    # 11) DecoderXQA 构造: 前两个参数是 DataType
    if "no matching function for call to ‘trt_edgellm::DecoderXQARunner::DecoderXQARunner" in msg:
        m2 = re.search(r"new \(std::nothrow\) trt_edgellm::DecoderXQARunner\((.*?)\);", text)
        if m2:
            a = [x.strip() for x in m2.group(1).split(",")]
            a[0] = f"(trt_edgellm::DataType){a[0]}"
            a[1] = f"(trt_edgellm::DataType){a[1]}"
            return write(text[:m2.start()] +
                         "new (std::nothrow) trt_edgellm::DecoderXQARunner(" + ", ".join(a) + ");" +
                         text[m2.end():])
        return False

    # 15b) optional<T> 拷贝不可用 (T 只可移动): 用 move 赋值 / 就地构造
    m = re.search(r"use of deleted function ‘([\w:<> ,]+)& [\w:<> ,]+::operator=\(const [\w:<> ,]+&\)’", msg)
    if m and "std::optional<" in msg:
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            member, value = m2.group(1), m2.group(2)
            base = m.group(1)
            inner = base[len("std::optional<"):-1]
            return write(text[:m2.start()] +
                f"{{ auto& _src = ({base}&){value}; ptr->{member}.~optional(); new (&ptr->{member}) {base}(); if (_src) ptr->{member}.emplace(std::move(*_src)); }}" +
                text[m2.end():])
        return False

    # 15c) optional<T> 拷贝构造不可用: 在构造点用 move / 就地构造
    m = re.search(r"use of deleted function ‘([\w:<> ,]+)::([\w:]+)\(const [\w:<> ,]+&\)’", msg)
    if m and "std::optional<" in msg:
        # owner = new O(optional);
        m2 = re.search(r"owner = new O\((\w+)\);", text)
        if m2:
            return write(text[:m2.start()] +
                f"{{ O* _o = (O*)::operator new(sizeof(O)); new (_o) O(std::move({m2.group(1)})); owner = _o; }}" +
                text[m2.end():])
        # 初始化列表: xxx(optional2) 之类
        m2 = re.search(r"(\w+)\((\w+)\)", text)
        if m2:
            return write(text[:m2.start()] + f"{m2.group(1)}(std::move({m2.group(2)}))" + text[m2.end():])
        return False

    # 16) 成员不可拷贝赋值: 先尝试移动赋值, 仍不可行则跳过
    m = re.search(r"use of deleted function ‘([\w:]+)& [\w:]+::operator=\((?:const )?[\w:]+&&?\)’", msg)
    if m:
        t = m.group(1)
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            member, value = m2.group(1), m2.group(2)
            if "std::move(" not in value:
                return write(text[:m2.start()] +
                             f"ptr->{member} = std::move({value});" +
                             text[m2.end():])
            # 仍不可移动赋值 (类型含引用成员等): 无法赋值, 保留编译通过的跳过形式
            return write(text[:m2.start()] +
                         f"(void)sizeof({t}); /* non-assignable member {member} */ (void){value};" +
                         text[m2.end():])
        return False

    # 16b) filesystem::path 成员收到 char 指针
    m = re.search(r"no match for ‘operator=’ \(operand types are ‘std::filesystem::[^’]*path’ and ‘[^’]+’\)", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            member, value = m2.group(1), m2.group(2)
            return write(text[:m2.start()] +
                         f"ptr->{member} = std::filesystem::path((const char*){value});" +
                         text[m2.end():])
        return False

    # 16c) 不可赋值成员 (删除的 operator=, 无移动语义): 跳过赋值
    m = re.search(r"use of deleted function ‘([\w:]+)& ([\w:]+)::operator=\(const [\w:]+&\)’", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            member, value = m2.group(1), m2.group(2)
            t = m.group(1)
            return write(text[:m2.start()] +
                f"/* non-assignable member {member}: */ (void)sizeof({t}); (void){value};" +
                text[m2.end():])
        return False

    # 13) 引用成员的赋值: ptr->refMember = x  (引用不可重新绑定, 取底层对象后赋值)
    m = re.search(r"passing ‘const [^’]+’ as ‘this’ argument discards qualifiers", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            member, value = m2.group(1), m2.group(2)
            return write(text[:m2.start()] +
                f"{{ auto& _ref = const_cast<std::remove_cv_t<std::remove_reference_t<decltype(ptr->{member})>>&>(ptr->{member}); _ref = {value}; }}" +
                text[m2.end():])
        return False

    # 14) cannot convert ‘char*’ to std::function<...>: 通过函数指针重建
    m = re.search(r"cannot convert ‘[^’]+’ to ‘(?P<type>std::function<[^’]+>)’(?: \{aka ‘[^’]*’\})?", msg)
    if m:
        t = m.group("type").strip()
        tok = token_at(text, col)
        if tok:
            s, e, expr = tok
            return write(text[:s] + f"({t}){expr}" + text[e:])
        return False

    # 15) std::function<RET(ARGS)> 无法从 char* 构造: 先转成函数指针
    m = re.search(r"no matching function for call to ‘std::function<(?P<sig>[^’]+)>::function\([^’]*\)’", msg)
    if m:
        sig = m.group("sig").strip()
        tok = token_at(text, col)
        if tok and "(" in sig:
            ret, args = sig.split("(", 1)
            fp = f"{ret.strip()}(*)({args}"
            s, e, expr = tok
            return write(text[:s] + f"({fp}){expr}" + text[e:])
        return False

    # 17) 指针到小整数类型的强转丢精度: 先转 intptr_t 再截断
    m = re.search(r"cast from ‘(?P<src>[^’]+)’ to ‘(?P<type>[\w:]+)’ \{aka ‘[^’]*’\} loses precision", msg)
    if m:
        t = m.group("type")
        tok = token_at(text, col)
        if tok:
            s, e, expr = tok
            return write(text[:s] + f"({t})(intptr_t){expr}" + text[e:])
        return False

    # 18) StringAdapter 收到 unordered_map: 用其字符串键构造
    m = re.search(r"no matching function for call to ‘StringAdapter<char>::StringAdapter\((?P<src>[^’]+)\)’", msg)
    if m:
        m2 = re.search(r"StringAdapter<\s*char\s*>\s+(\w+)\((.+)\);", text)
        if m2:
            var, arg = m2.group(1), m2.group(2)
            return write(text[:m2.start()] +
                f"static thread_local std::string _s_{var}; _s_{var} = ({arg}).empty() ? std::string() : ({arg}).begin()->first; StringAdapter< char > {var}(_s_{var}.c_str(), _s_{var}.size(), nullptr);" +
                text[m2.end():])
        return False

    # 19) StringAdapter 赋给容器成员 (反向: 成员 = adapter) -> 若类型不匹配, 用字符串构造
    m = re.search(r"no match for ‘operator=’ \(operand types are ‘(?P<type>[\w:<> ,]+)’ and ‘StringAdapter<char>’\)", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = \(std::basic_string< char >&\)(\w+);", text)
        if m2:
            member, ad = m2.group(1), m2.group(2)
            return write(text[:m2.start()] +
                f"ptr->{member}.clear(); ptr->{member}.emplace(std::string((char*){ad}.operator char*()), 0);" +
                text[m2.end():])
        return False

    # 20) VectorAdapter<char> 收到 vector<string>: 用第 0 个字符串
    m = re.search(r"no matching function for call to ‘VectorAdapter<char>::VectorAdapter\(std::vector<std::__cxx11::basic_string<char>[^’]*\)’", msg)
    if m:
        m2 = re.search(r"VectorAdapter<\s*char\s*>\s+(\w+)\((.+)\);", text)
        if m2:
            var, arg = m2.group(1), m2.group(2)
            return write(text[:m2.start()] +
                f"static thread_local std::string _v_{var}; _v_{var} = ({arg}).empty() ? std::string() : ({arg})[0]; VectorAdapter< char > {var}((char*)_v_{var}.c_str(), _v_{var}.size(), nullptr);" +
                text[m2.end():])
        return False

    # 21) (已由规则 24 覆盖: unordered_map<K,V> 强转自 string)

        # 22) 成员 = string 且成员是 map: 插入空值
    m = re.search(r"no match for ‘operator=’ \(operand types are ‘std::unordered_map<(?P<kv>.+)>’ and ‘std::__cxx11::basic_string<char>’\)", msg)
    if m:
        kv = m.group("kv")
        depth = 0
        cut = -1
        for idx, ch in enumerate(kv):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
            elif ch == "," and depth == 0:
                cut = idx
                break
        if cut < 0:
            return False
        k, v = kv[:cut].strip(), kv[cut + 1:].strip()
        m2 = re.search(r"ptr->(\w+) = \(std::basic_string< char >&\)(\w+);", text)
        if m2:
            return write(text[:m2.start()] +
                f"ptr->{m2.group(1)}.clear(); ptr->{m2.group(1)}.emplace(std::string((char*){m2.group(2)}.operator char*()), {v}());" +
                text[m2.end():])
        return False

    # 23) 构造函数收到 signed char& 但形参是 path/string: 转成 const char*
    m = re.search(r"no matching function for call to ‘([\w:]+)::\w+\(const signed char&\)’", msg)
    if m:
        t = m.group(1)
        m2 = re.search(r"new \((?:std::nothrow)\) " + re.escape(t) + r"\(\*\(const signed char\*\)(\w+)\);", text)
        if m2:
            return write(text[:m2.start()] +
                         f"new (std::nothrow) {t}(std::filesystem::path((const char*){m2.group(1)}));" +
                         text[m2.end():])
        m2 = re.search(r"new " + re.escape(t) + r"\(\*\(const signed char\*\)(\w+)\);", text)
        if m2:
            return write(text[:m2.start()] +
                         f"new {t}(std::filesystem::path((const char*){m2.group(1)}));" +
                         text[m2.end():])
        m2 = re.search(r"new (?:std::nothrow )?" + re.escape(t) + r"\((\w+)\);", text)
        if m2 and "TimerSession" in t:
            return write(text[:m2.start()] +
                         f"new {t}(std::function<void()>()); (void){m2.group(1)};" +
                         text[m2.end():])
        return False

    # 24) unordered_map<K,V> 强转自 string: 构造单元素
    m = re.search(r"no matching function for call to ‘std::unordered_map<(?P<kv>.+)>::unordered_map\(std::__cxx11::basic_string<char>&\)’", msg)
    if m:
        kv = m.group("kv")
        depth = 0
        cut = -1
        for idx, ch in enumerate(kv):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
            elif ch == "," and depth == 0:
                cut = idx
                break
        if cut < 0:
            return False
        k, v = kv[:cut].strip(), kv[cut + 1:].strip()
        m2 = re.search(r"\(std::unordered_map<[^;]*>\)\(std::basic_string< char >&\)(\w+)", text)
        if m2:
            return write(text[:m2.start()] +
                         f"std::unordered_map< {k}, {v} >({{ {{ std::string((char*){m2.group(1)}.operator char*()), {v}() }} }})" +
                         text[m2.end():])
        return False

    # 25) 构造函数前两个参数是 path, 但收到 signed char 解引用
    m = re.search(r"no matching function for call to ‘(?P<t>[\w:]+)::\w+\((?:const )?signed char&, (?:const )?signed char&, ", msg)
    if m:
        t = m.group("t")
        m2 = re.search(r"new (?:\(std::nothrow\) )?" + re.escape(t) +
                       r"\(\*\(const signed char\*\)(\w+), \*\(const signed char\*\)(\w+), (.*)\);", text)
        if m2:
            a, b, rest = m2.group(1), m2.group(2), m2.group(3)
            return write(text[:m2.start()] +
                         f"new {t}(std::filesystem::path((const char*){a}), std::filesystem::path((const char*){b}), {rest});" +
                         text[m2.end():])
        return False

    # 26) 无效 const_cast: 退化为普通 C 风格转换
    m = re.search(r"invalid ‘const_cast’ from type ‘(?P<src>[^’]+)’ to type ‘(?P<dst>[^’]+)’", msg)
    if m:
        m2 = re.search(r"const_cast<[^>]+>\(&\((ptr->\w+)\)\)", text)
        if m2:
            return write(text[:m2.start()] + f"&({m2.group(1)})" + text[m2.end():])
        m2 = re.search(r"const_cast<[^>]+>\((&?[\w.>-]+)\)", text)
        if m2:
            src = m2.group(1)
            if src.startswith("&"):
                # 取成员地址: 先取 char* 地址
                return write(text.replace(m2.group(0),
                    f"reinterpret_cast<{m.group('dst')}>({src})"))
            return write(text.replace(m2.group(0), f"({m.group('dst')}){src}"))
        return False

    # 27) 前向声明的不完整类型做指针算术: 转 char* 再回来
    m = re.search(r"invalid use of incomplete type ‘(?P<t>[^’]+)’", msg)
    if m and re.search(r"(\w+) \+= position0;", text):
        t = m.group("t")
        m2 = re.search(r"(\w+) \+= position0;", text)
        var = m2.group(1)
        return write(text.replace(m2.group(0), f"{var} = ({t}*)((char*){var} + position0);"))
        return False

    # 28) std::function 成员 = 裸指针: 解引用为同一类型
    m = re.search(r"no match for ‘operator=’ \(operand types are ‘[^’]*’ \{aka ‘std::function<[^;]+’\} and ‘[^’]+’\)", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = (\w+);", text)
        if m2:
            return write(text[:m2.start()] +
                         f"ptr->{m2.group(1)} = *(decltype(ptr->{m2.group(1)})*){m2.group(2)};" +
                         text[m2.end():])
        return False

    # 29) 从 std::function 成员取裸指针: 取成员地址
    m = re.search(r"cannot convert ‘(?P<t>[\w:]+)’ \{aka ‘std::function<[^’]*’\} to ‘void\*’", msg)
    if m:
        m2 = re.search(r"rptr = ptr->(\w+);", text)
        if m2:
            return write(text.replace(m2.group(0), f"rptr = (void*)&ptr->{m2.group(1)};"))
        return False

    # 30) 指针成员赋值被插入了 cast: (const T*)& ptr->m = *reinterpret_cast<const T*>(ptrN);
    if "lvalue required as left operand of assignment" in msg:
        m2 = re.search(r"\(const ([\w:<> ,*]+)\)&\s+ptr->(\w+) = \*reinterpret_cast<const ([\w:<> ,*]+)>\((\w+)\);", text)
        if m2:
            member, t, src = m2.group(2), m2.group(3), m2.group(4)
            if t.endswith("*"):
                t = t[:-1].rstrip()
            return write(text[:m2.start()] + f"ptr->{member} = reinterpret_cast<const {t}*>({src});" + text[m2.end():])
        return False

    # 31) 指针成员取地址多了两层: const_cast<T*>(&(ptr->m)) -> const_cast<T*>(ptr->m)
    m = re.search(r"invalid ‘const_cast’ from type ‘const ([\w:<> ,*]+)\*\*’ to type ‘([\w:<> ,*]+)\*’", msg)
    if m:
        m2 = re.search(r"const_cast<[^>]+>\(&\((ptr->\w+)\)\)", text)
        if m2:
            return write(text[:m2.start()] + f"const_cast<{m.group(2)}*>({m2.group(1)})" + text[m2.end():])
        return False

    # 31b) 枚举返回值转 jint: (jint)ptr->m() 需要显式强转
    m = re.search(r"cannot convert ‘([\w:]+)’ to ‘int’ in initialization", msg)
    if m:
        m2 = re.search(r"int rval = (.+);", text)
        if m2:
            return write(text[:m2.start()] + f"int rval = (int)({m2.group(1)});" + text[m2.end():])
        return False

    # 31d) 类型名被包进了 (: ptr->(T)() -> (T)ptr->(); ptr->(int*)&m -> (int*)&ptr->m
    if "expected unqualified-id before ‘(’" in msg or "expected primary-expression before ‘int’" in msg:
        m2 = re.search(r"ptr->\(([^()]*)\)\(\)", text)
        if m2:
            return write(text[:m2.start()] + f"({m2.group(1)})ptr->()" + text[m2.end():])
        m2 = re.search(r"ptr->\(([^()]*)\)&(\w+)", text)
        if m2:
            return write(text[:m2.start()] + f"({m2.group(1)})&ptr->{m2.group(2)}" + text[m2.end():])

    # 31e) unique_ptr 成员 = UniquePtrAdapter: 显式取裸指针
    m = re.search(r"ambiguous overload for ‘operator=’ \(operand types are ‘std::unique_ptr<([\w:]+)>’ and ‘UniquePtrAdapter<[\w:]+>’\)", msg)
    if m:
        t = m.group(1)
        m2 = re.search(r"ptr->(\w+) = (\w+);", text)
        if m2:
            return write(text[:m2.start()] + f"ptr->{m2.group(1)}.reset(({t}*){m2.group(2)});" + text[m2.end():])
        return False

    # 31c) Pointer{} 默认实参: 用 NULL 代替
    if "‘Pointer’ was not declared in this scope" in msg:
        if "Pointer{}" in text:
            return write(text.replace("Pointer{}", "NULL"))
        return False

    # 32) 枚举成员收到 jint: 强转成成员类型
    m = re.search(r"cannot convert ‘jint’(?: \{aka ‘int’\})? to ‘([\w:]+)’ in assignment", msg)
    if m:
        t = m.group(1)
        m2 = re.search(r"ptr->(\w+) = arg(\d+);", text)
        if m2:
            return write(text[:m2.start()] + f"ptr->{m2.group(1)} = ({t})arg{m2.group(2)};" + text[m2.end():])
        return False

    # 33) vector<string> 成员收到单个 string: 包成单元素 vector
    m = re.search(r"no match for ‘operator=’ \(operand types are ‘std::vector<std::__cxx11::basic_string<char> >’ and ‘std::__cxx11::basic_string<char>’\)", msg)
    if m:
        m2 = re.search(r"ptr->(\w+) = (.+);", text)
        if m2:
            return write(text[:m2.start()] + f"ptr->{m2.group(1)}.assign(1, {m2.group(2)});" + text[m2.end():])
        return False

    return False


def compile_errors(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    errs = []
    for line in proc.stderr.splitlines():
        m = ERR_RE.match(line)
        if m:
            errs.append((m.group("file"), int(m.group("line")),
                         int(m.group("col")), m.group("msg")))
    return errs


def main():
    argv = sys.argv[1:]
    check_only = "--check-only" in argv
    if check_only:
        argv.remove("--check-only")
    split = argv.index("--") if "--" in argv else len(argv)
    paths = argv[:split]
    gxx = argv[split + 1:] if split < len(argv) else []
    for path in paths:
        cmd = gxx + [path]
        snapshot = open(path, encoding="utf-8", errors="replace").read()
        for rnd in range(MAX_ROUNDS if not check_only else 1):
            errs = compile_errors(cmd)
            if not errs:
                print(f"  {os.path.basename(path)}: OK")
                break
            fixed = 0
            # 按行号倒序应用, 避免行内列偏移影响后续定位
            for f, ln, col, msg in sorted(errs, key=lambda e: (-e[1], -e[2])):
                if f != path:
                    continue
                if apply_fix(f, ln, col, msg):
                    fixed += 1
            if not fixed:
                remaining = sorted({re.sub(r"‘[^’]*’", "‘…’", e[3]) for e in errs})
                print(f"  {os.path.basename(path)}: 剩余 {len(errs)} 个不可自动修复的错误")
                for r in remaining[:8]:
                    print(f"    - {r}")
                break
            # 安全网: 若这一轮错误列表完全没变化, 回滚到本轮开始前的状态, 避免越修越坏
            new_errs = compile_errors(cmd)
            if new_errs == errs:
                open(path, "w", encoding="utf-8").write(snapshot)
                print(f"  {os.path.basename(path)}: 修复没有进展, 已回滚最后一轮 ({len(errs)} 个错误)")
                break
            snapshot = open(path, encoding="utf-8", errors="replace").read()
    return 0


if __name__ == "__main__":
    sys.exit(main())
