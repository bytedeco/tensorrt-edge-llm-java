#!/usr/bin/env python3
"""后处理 JavaCPP 生成的 Java 源码:
1. 类声明行: 若 extends/implements 里含裸 C++ 模板 (<>/::), 只剥离该基类子句, 保留类声明。
2. 方法/构造声明行: 若含裸 C++ 类型 (std:: / :: / <>), 删除整条声明 (多行时删到分号)。
3. 孤立参数续行: 若上一行被删且仍有未闭合的括号, 继续删到闭合。
只处理声明行, 注释不受影响。
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                    "src/main/java/org/bytedeco/edgellm")

DECL = re.compile(r"^\s*(public|private|protected|native|static|final|@)")
CLASS_DECL = re.compile(r"^\s*.*\b(?:class|interface|enum)\s+\w+.*\{?\s*$")
CLASS_REAL = re.compile(r"\b(?:class|interface|enum)\s+\w+")
CPP_TOKENS = ("std::", "::", "<>")

changed_files = 0
removed = 0


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", "", s)
    return re.sub(r"//.*$", "", s)


def has_cpp(s):
    return any(t in strip_comments(s) for t in CPP_TOKENS)


# ---- 第零遍: 就地替换无法映射的 C++ 模板类型 ----
# JavaCPP 只在 preset 里给出了精确映射时才会把模板转成 *Pointer 访问器; 否则它把
# C++ 类型名原样抄进 .java, 例如
#     public native @StdVector std::array<float,2> kvCacheScales();
#     public native void f(@ByRef std::vector<int32_t> v);
#     public native void g(PluginJitKernel<trt_edgellm::XQAJitKey> k);
# 这些都不是合法 Java, 一个文件里只要有一处, 整个模块就编译失败。
# 第一遍的 has_cpp 处理是整条声明删除, 太粗暴 (会连方法名一起丢掉);
# 这里先把类型就地换成 Pointer, 保住方法签名, 再交给后面的流程。
_ELEM = {"int32_t": "IntPointer", "uint32_t": "IntPointer", "int64_t": "LongPointer",
         "uint64_t": "LongPointer", "float": "FloatPointer", "double": "DoublePointer",
         "uint8_t": "BytePointer", "int8_t": "BytePointer", "bool": "boolean[]",
         "std::string": "BytePointer", "char": "BytePointer"}
_TMPL = re.compile(r"std::([a-z_]+)\s*<")


def _replace_cpp_templates(s):
    """把所有 std::xxx<...> 换成 Java 可表达的类型, 括号配平以处理嵌套。"""
    hit = False
    out, i = [], 0
    while True:
        m = _TMPL.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        k, depth = m.end(), 1
        while k < len(s) and depth:
            if s[k] == "<":
                depth += 1
            elif s[k] == ">":
                depth -= 1
            k += 1
        inner = s[m.end():k - 1]
        args = [a.strip() for a in re.split(r",(?![^<]*>)", inner)]
        tpl = m.group(1)
        if tpl in ("vector", "deque", "list", "array"):
            rep = _ELEM.get(args[0], "Pointer")
        elif tpl in ("unique_ptr", "shared_ptr", "weak_ptr", "reference_wrapper",
                     "enable_shared_from_this", "optional", "unordered_map", "map"):
            rep = "Pointer"
        elif tpl in ("pair", "tuple"):
            # pair<A,B>: 必须带 @Cast 才是具体 C++ 类型, 否则 @Optional 的返回类型
            # 无法编译。用元素类型的第一段作为 cast 文本。
            rep = "@Cast(\"std::pair<" + ",".join(args) + ">\") LongPointer"
        elif tpl == "atomic":
            rep = "boolean"
        elif tpl == "numeric_limits":
            rep = "int"
        else:
            rep = _ELEM.get(inner, "Pointer")
        out.append(rep)
        i = k
        hit = True
    return "".join(out), hit


# 形如 Foo<bar::Baz> 的非 std 模板: 模板实参里带命名空间限定符, Java 泛型必然非法。
_NS_TMPL = re.compile(r"\b\w+<\s*[\w:]+(?:\s*,\s*[\w:]+)*\s*>")

for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines(True)
    out, hit = [], False
    for line in lines:
        if line.lstrip().startswith(("//", "*", "/*")):
            out.append(line)
            continue
        new, h = _replace_cpp_templates(line)
        if h and ("native" in new or "allocate" in new or re.match(r"^\s*(?:public|private|protected)\s+\w+\s*\(", new)):
            # 模板实参里仍带 :: 的, 再降一级成 Pointer
            new = _NS_TMPL.sub("Pointer", new)
            # 模板替换只作用于类型, 但嵌套模板可能把 setter 的形参截成残片,
            # 例如 `logprobs(> setter)`、`headers(char*> setter)`。
            # setter 的形参类型必须与 getter 的返回类型一致, 否则不是合法 Java。
            gm = re.match(r"^(\s*(?:@\w+(?:\([^)]*\))?\s*)*)(?:public|private|protected)\s+native\s+"
                          r"((?:@\w+(?:\([^)]*\))?\s+)*)([\w.$]+)\s+(\w+)\(\)\s*;\s*"
                          r"(?:public|private|protected)\s+native\s+\w+\s+(\w+)\(", new)
            if gm and gm.group(4) == gm.group(5):
                ret_ann = gm.group(2).strip()
                ret = gm.group(3)
                head = new[:gm.end()]
                rest = new[gm.end():]
                sm = re.match(r"([^)]*)\)\s*;", rest)
                if sm:
                    argty = re.sub(r"\b\w+\s*$", "", sm.group(1)).strip()
                    want = (ret_ann + " " if ret_ann else "") + ret
                    if argty != want:
                        new = head + want + " setter);\n"
        out.append(new)
        hit |= h
    if hit:
        p.write_text("".join(out), encoding="utf-8")


for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines(True)
    out = []
    pending = False  # 正在删除一条多行声明
    pending_depth = 0  # 待删声明里已打开但未闭合的括号数
    file_changed = False
    for line in lines:
        s = line.strip()
        is_comment = s.startswith(("*", "//", "/*"))

        if pending:
            if re.match(r"^\s*(public|private|protected)\b", line):
                # 新声明开始: 上一条残缺声明到此为止, 按正常流程处理本行
                pending = False
            else:
                file_changed = True
                removed += 1
                t = re.sub(r"@\w+(?:\([^)]*\))?", "", line)
                pending_depth += t.count("(") - t.count(")")
                if pending_depth <= 0 and ";" in line:
                    pending = False
                continue

        if is_comment:
            out.append(line)
            continue

        m = CLASS_DECL.match(line) if CLASS_REAL.search(line) else None
        if m:
            # 判断裸 C++ 类型前先剥掉注解 (@Namespace("a::b") 里的 :: 不算)
            decl_no_ann = re.sub(r"@\w+(?:\([^)]*\))?", "", line.split("{")[0])
            if has_cpp(decl_no_ann) or not re.search(r"\b(?:class|interface|enum)\s+\w+", line):
                # 保留类声明, 丢弃无法映射的模板基类/接口
                # 但要保留行首的注解 (@Namespace/@Properties/@NoOffset 等)
                prefix_m = re.match(r"^\s*((?:@\w+(?:\([^)]*\))?\s*)*)", line)
                prefix = prefix_m.group(1) if prefix_m else ""
                if prefix.strip():
                    prefix = prefix_m.group(1).rstrip() + " "
                name = re.search(r"\b(?:class|interface|enum)\s+(\w+)", line).group(1)
                # 嵌套类必须是 static, 否则其中的 static 成员会编译失败
                mod = "public static class " if re.match(r"^\s+", line) else "public class "
                out.append(prefix + mod + name + " extends Pointer {\n")
                file_changed = True
            else:
                out.append(line)
            continue

        if DECL.match(line) and has_cpp(line):
            # 纯注解行 (@Namespace/@Properties 等) 不是声明本身, 必须保留
            if not re.sub(r"@\w+(?:\([^)]*\))?", "", line).strip():
                out.append(line)
                continue
            file_changed = True
            removed += 1
            t = re.sub(r"@\w+(?:\([^)]*\))?", "", line)
            depth = t.count("(") - t.count(")")
            if depth > 0:
                pending = True
                pending_depth = depth
            elif ";" in line:
                # 该行是某条多行声明的结尾, 把前面悬挂的续行一并删除
                while out and out[-1].rstrip().endswith((",", "(")):
                    out.pop()
                    removed += 1

            continue

        out.append(line)

    # allocate 声明与它前面的构造函数头成对删除 (两者都无法映射时)
    cleaned = []
    k = 0
    while k < len(out):
        if (k + 1 < len(out)
                and re.match(r"^\s*(public|private|protected)\s+\w+\($", out[k])
                and re.match(r"^\s*private native void allocate\(", out[k + 1])):
            # 不在这里删除: 悬空的 `public X(` 头交给下面按 allocate 声明重建完整
            # 构造函数的逻辑处理。以前这里直接删掉头 + allocate, 结果是构造函数
            # 整个丢失, 而残留的头行又让文件编译不过。
            cleaned.append(out[k])
            k += 1
            continue
        cleaned.append(out[k])
        k += 1
    # 无体构造函数头: `public X(` 之后参数续行, 但在出现 `{` 之前先遇到
    # `private native void allocate(` -> 该头及其参数行全部删除
    # (allocate 本身是合法声明, 重复项由第六遍去重)
    HEAD = re.compile(r"^\s*(public|private|protected)\s+\w+\(")
    ALLOC = re.compile(r"^\s*private native void allocate\(")

    def _open_paren(t):
        # 去掉注解 (@ByRef(true) 等) 后再数括号, 只看声明的参数列表是否闭合
        t = re.sub(r"@\w+(?:\([^)]*\))?", "", t)
        return t.count("(") > t.count(")")

    def _split_top(t):
        parts, cur, depth = [], [], 0
        for c in t:
            if c in "(<[{":
                depth += 1
            elif c in ")>]}":
                depth -= 1
            if c == "," and depth == 0:
                parts.append("".join(cur))
                cur = []
            else:
                cur.append(c)
        parts.append("".join(cur))
        return parts

    def _body_args(t):
        # 取出 `{ ... }` 里 allocate(...) 的实参名
        m = re.search(r"allocate\((.*)\)\s*;", t)
        if not m:
            return []
        return [a.strip() for a in _split_top(m.group(1)) if a.strip()]

    def _decl_params(block):
        # 从 `native void allocate(` 的参数列表里取出形参名
        t = " ".join(b.strip() for b in block)
        t = re.sub(r"@\w+(?:\([^)]*\))?", "", t)
        m = re.search(r"allocate\((.*)\)", t)
        if not m:
            return []
        names = []
        for part in _split_top(m.group(1)):
            part = part.strip()
            mm = re.search(r"([A-Za-z_]\w*)\s*$", part)
            if mm:
                names.append(mm.group(1))
        return names

    pruned = []
    m = 0
    while m < len(cleaned):
        h = cleaned[m].rstrip()
        if HEAD.match(h) and _open_paren(h):
            n = m + 1
            orphan = False
            while n < len(cleaned):
                s = cleaned[n].rstrip()
                if ALLOC.match(cleaned[n]):
                    orphan = True
                    break
                if s.endswith("{") or s.endswith("); }"):
                    break
                n += 1
            if orphan:
                # 头行后面直接跟着 allocate 声明: 参数续行已经被丢掉, 只剩一个
                # 悬空的 `public X(`。不能简单删除头行 (会丢构造函数), 也不能
                # 留着 (整个文件编译不过)。按 allocate 的声明重建完整构造函数:
                #     public X(<decl 参数>) { super((Pointer)null); allocate(<形参名>); }
                hdr = cleaned[m]
                ind = re.match(r"^(\s*)", hdr).group(1)
                cm = re.match(r"^\s*(?:public|private|protected)\s+(\w+)\(", hdr)
                cname = cm.group(1) if cm else None
                decl = []
                d = n
                while d < len(cleaned) and ALLOC.match(cleaned[d]):
                    decl = [cleaned[d]]
                    while ";" not in decl[-1] and d + 1 < len(cleaned):
                        d += 1
                        decl.append(cleaned[d])
                    break
                names = _decl_params(decl)
                raw = " ".join(x.strip() for x in decl)
                plist = ""
                if "allocate(" in raw and ")" in raw:
                    plist = raw[raw.index("allocate(") + len("allocate("):raw.rindex(")")].strip()
                if cname and names and plist:
                    pruned.append(f"{ind}public {cname}({plist}) {{ super((Pointer)null); "
                                  f"allocate({', '.join(names)}); }}\n")
                    pruned.extend(decl)
                    removed += n - m
                    m = d + 1
                    continue
                removed += n - m
                m = n
                continue
            # 完整构造函数: 参数行 + 带体的一行 + 紧随其后的 allocate 声明
            k = m
            body = []
            while k < len(cleaned):
                body.append(cleaned[k])
                if "{" in cleaned[k]:
                    break
                k += 1
            bt = " ".join(b.strip() for b in body)
            args = _body_args(bt)
            if args:
                decl = []
                d = k + 1
                while d < len(cleaned) and ALLOC.match(cleaned[d]):
                    decl = [cleaned[d]]
                    while ";" not in decl[-1] and d + 1 < len(cleaned):
                        d += 1
                        decl.append(cleaned[d])
                    break
                params = _decl_params(decl) if decl else []
                if not params or len(params) < len(args):
                    # JavaCPP 在构造体里多写了声明中不存在的实参: 整条构造函数删除
                    removed += len(body)
                    m = k + 1
                    continue
        pruned.append(cleaned[m])
        m += 1
    if pruned != out:
        p.write_text("".join(pruned), encoding="utf-8")
        changed_files += 1
    elif cleaned != out:
        p.write_text("".join(cleaned), encoding="utf-8")
        changed_files += 1
    elif file_changed:
        p.write_text("".join(out), encoding="utf-8")
        changed_files += 1

# 第二遍: 补全跨包 import (JavaCPP 不会自动生成)
PKG_ROOT = ROOT
subpkgs = sorted(d.name for d in PKG_ROOT.iterdir() if d.is_dir() and d.name != "presets")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    own = p.relative_to(ROOT).parts[0] if len(p.relative_to(ROOT).parts) > 1 else ""
    anchors = [m for m in re.finditer(r"^import .*;$", text, re.M)]
    if not anchors:
        continue
    last = anchors[-1].end()
    extra = []
    # 简化: 每个包都 import 其全部类
    for sub in subpkgs:
        if sub == own:
            continue
        line = f"import org.bytedeco.edgellm.{sub}.*;"
        if line not in text:
            extra.append(line)
    # 嵌套类 import (JavaCPP 不会为 Outer.Inner 自动生成)
    for np in ROOT.rglob("*.java"):
        if np == p or "presets" in np.parts:
            continue
        txt = np.read_text(encoding="utf-8")
        for m in re.finditer(r"^\s*public static class (\w+) extends Pointer", txt, re.M):
            inner = m.group(1)
            outer_txt = np.read_text(encoding="utf-8")
            om = re.search(r"^public class (\w+) extends Pointer", outer_txt, re.M)
            if not om:
                continue
            outer = om.group(1)
            pkg = ".".join(np.relative_to(ROOT).parts[:-1])
            if not pkg.startswith("org.bytedeco"):
                pkg = "org.bytedeco.edgellm." + pkg
            line = f"import {pkg}.{outer}.{inner};"
            if line not in text:
                extra.append(line)
    # 自建 STL 标记注解
    line = "import org.bytedeco.edgellm.presets.*;"
    if line not in text:
        extra.append(line)
    # 引用了 CUDA runtime 的类型 (如 std::array<CUlaunchAttribute,N> 展开后的
    # CUlaunchAttribute): JavaCPP 只 import 自己生成的包, 不会补第三方依赖的 import。
    # cudart 的顶层类名与 edgellm 自身类名无交集, 通配 import 不会产生歧义。
    if re.search(r"\bCU\w+", text) and "import org.bytedeco.cuda.cudart.*;" not in text:
        extra.append("import org.bytedeco.cuda.cudart.*;")
    # global 包的静态成员
    if own != "global":
        line = "import static org.bytedeco.edgellm.global.Common.*;"
        if line not in text and "global.Common.*" not in text:
            extra.append(line)
    if extra:
        text = text[:last] + "\n" + "\n".join(extra) + text[last:]
        p.write_text(text, encoding="utf-8")

# 重复注解: JavaCPP 会把内层与外层 vector 的 @StdVector 各放一次, 叠成
#   @StdVector @StdVector IntPointer foo();
# 而 @StdVector 不是 @Repeatable, 整个文件编译不过 (实测 76 处)。
# 只保留一个, 语义不变。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    fixed = re.sub(r"(@StdVector)(\s+@StdVector)+", r"\1", text)
    if fixed != text:
        p.write_text(fixed, encoding="utf-8")

def _parse_const_pairs(body):
    """从常量块文本中提取 (name, value, start, end)。值表达式按括号深度扫描到顶层 , 或 ; ,
    支持 (byte)(0)、0x110000、-1 等写法, 不会把注释文字吞进来。"""
    # 先去掉 C/C++ 注释, 避免把注释里的 "X = 0" 当成常量
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), body, flags=re.S)
    pairs = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*", body):
        start = m.start()
        k = m.end()
        depth = 0
        while k < len(body):
            c = body[k]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c in ",;" and depth == 0:
                break
            k += 1
        val = body[m.end():k].strip()
        # 值必须是纯字面量 (0、(byte)(1)、0x110000、-1、1.5f ...): 不含空白, 排除注释文字
        if not val or re.search(r"\s", val) or not re.match(r"^[A-Za-z0-9_().+\-xX]*$", val):
            continue
        val = re.sub(r"[uUlL]+$", "", val)  # int 常量: 去掉整型后缀
        # 超过 int 范围的字面量: 加 L 并转成 long
        try:
            if re.match(r"^0[xX][0-9a-fA-F]+$|^\d+$", val) and int(val, 0) > 0x7FFFFFFF:
                val = val + "L"
        except ValueError:
            pass
        pairs.append((m.group(1), val, start, k))
    return pairs


# 第三遍: 常量组去重 (enum 合并后常见)。
# 以 "public static final <type>" 开头、以 ";" 结尾的块为单位, 组内同名常量只保留第一个,
# 并保证块的最后一项以分号结尾。
CONST_NAME = re.compile(r"^\s*([A-Za-z_]\w*)\s*=")
GROUP_START = re.compile(r"^\s*public static final \w+\s*$")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    out = []
    n_dup = 0
    n_fixed = 0
    file_seen = set()
    i = 0
    while i < len(lines):
        if re.match(r"^\s*(public\s+)?(static\s+)?(class|interface|enum)\s+\w+", lines[i]):
            # 新类型作用域: 常量去重只在一个类体内有效
            file_seen = set()
        if GROUP_START.match(lines[i]):
            j = i
            block = []
            while j < len(lines):
                if j > i and re.match(r"^\s*(public|private|protected)\b", lines[j]) and not re.match(r"^\s*public static final\b", lines[j]):
                    # 常量组结束: 遇到新的声明
                    break
                if j > i and not lines[j].strip():
                    # 空行: 若之后 (跳过空行/注释) 仍出现常量, 则常量组继续; 否则结束
                    k2 = j + 1
                    while k2 < len(lines) and (not lines[k2].strip() or lines[k2].strip().startswith(("//", "*", "/*"))):
                        k2 += 1
                    if k2 < len(lines) and CONST_NAME.match(lines[k2]) and "=" in lines[k2]:
                        block.append(lines[j])
                        j += 1
                        continue
                    break
                stripped = lines[j].strip()
                is_const = bool(CONST_NAME.match(lines[j])) and "=" in lines[j]
                is_comment = stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*")
                is_more_group = bool(GROUP_START.match(lines[j])) or stripped.startswith("public static final")
                if j > i and not is_const and not is_comment and not is_more_group:
                    # 既不是常量也不是注释: 常量组结束
                    break
                block.append(lines[j])
                j += 1
            # 常量组末尾混进来的文档注释属于下一条声明, 不能在重写时丢掉
            tail_comments = []
            while block and block[-1].lstrip().startswith(("/**", "/*", "*", "//")):
                tail_comments.insert(0, block.pop())
            # 跨块去重与重排统一在下面的 raw 抽取中完成
            if not any(CONST_NAME.match(l) and "=" in l for l in block):
                # 整块没有任何常量
                i = j + 1
                continue
            # 常量块可能把注释和常量混在同一行 (JavaCPP 常见: "public static final int// ... kX = 0;"),
            # 常量甚至位于 // 注释内部。因此在整块文本中按 "名字 = 值" 模式抽取常量,
            # 并把剩余注释文本转成 // 行注释。
            raw = "".join(block)
            head = re.match(r"^\s*public static final (\w+)", raw)
            # 连续的枚举会被合并成一个常量组, 各组类型可能不同 (byte/int/long):
            # 统一用 int 输出, 值本身保留 (byte)(0) 之类的强转, 始终合法。
            ctype = "int"
            body = raw[head.end():] if head else raw
            pairs = []
            spans = []
            for name, val, s, e in _parse_const_pairs(body):
                if name not in file_seen:
                    file_seen.add(name)
                    pairs.append((name, val))
                    spans.append((s, e))
                else:
                    n_dup += 1
            if any(v.endswith("L") for _, v in pairs):
                ctype = "long"
            if pairs:
                # 剩余注释文本 (去掉已抽走的常量片段)
                rest_parts = []
                prev = 0
                for s, e in spans:
                    rest_parts.append(body[prev:s])
                    prev = e
                rest_parts.append(body[prev:])
                rest = "".join(rest_parts)
                # 去掉残留的冒号/分号碎片
                rest = re.sub(r"^[\s,;:]+|[\s,;:]+$", "", rest)
                # 常量块之后的 /** 文档属于下一个声明: 截断
                rest = rest.split("/*")[0]
                comments = []
                for seg in re.split(r"//", rest):
                    seg = " ".join(seg.split()).strip(" *,;")
                    if seg and re.search(r"[A-Za-z]", seg):
                        comments.append("// " + seg)
                new_block = [f"public static final {ctype}\n"] + [c + "\n" for c in comments]
                for n, (name, val) in enumerate(pairs):
                    new_block.append(f"    {name} = {val}" + (";\n" if n == len(pairs) - 1 else ",\n"))
                if new_block != block:
                    n_fixed += 1
                out.extend(new_block)
            out.extend(tail_comments)
            # j 指向终止常量组的那一行 (下一条真实声明), 不能加 1, 否则会吞掉它
            i = j
            continue
        out.append(lines[i])
        i += 1
    if n_dup or n_fixed:
        p.write_text("".join(out), encoding="utf-8")
        removed += n_dup
    elif not "".join(lines).rstrip().endswith("}"):
        # 常量块修剪后可能把类尾一并删掉: 补回闭合大括号
        depth = sum(l.count("{") - l.count("}") for l in out)
        if depth > 0:
            out.append("}" * depth + "\n")
            p.write_text("".join(out), encoding="utf-8")

# 第三遍d: 构造函数签名冲突。
# JavaCPP 对 `X(Pointer p)` 与 `X(@StdVector Pointer v)` 生成的两个构造器在擦除
# 注解后完全同签名, javac 报"已定义构造器"。后者来自 C++ 的容器形参 (例如
# Sequence(std::vector<std::unique_ptr<PreTokenizer>>)), 语义上是数组视图,
# 这里把它改成 PointerPointer 以示区分 (与 BaseTypeMap 里的具名别名保持一致)。
_CTOR = re.compile(r"^(\s*)public (\w+)\((@\w+(?:\([^)]*\))?\s+)*(Pointer)\s+(\w+)\)\s*\{([^}]*)\}\s*$")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    changed = False
    for i, line in enumerate(lines):
        if "public " not in line or "{" not in line:
            continue
        # 该类里是否已有 X(Pointer p) 这种指针转换构造器
        cm = re.match(r"^\s*public (\w+)\(\s*Pointer\s+\w+\s*\)", line)
        if cm:
            continue
        m = re.match(r"^(\s*)public (\w+)\(([^()]*)\)\s*\{([^}]*)\}\s*$", line)
        if not m:
            continue
        cls, params, body = m.group(2), m.group(3), m.group(4)
        if not re.search(r"@StdVector\s+Pointer\s+\w+", params):
            continue
        has_ptr_ctor = any(re.match(rf"^\s*public {cls}\(\s*Pointer\s+\w+\s*\)", l) for l in lines)
        if not has_ptr_ctor:
            continue
        new_params = re.sub(r"@StdVector\s+Pointer\s+(\w+)",
                            r"@StdVector PointerPointer \1", params)
        lines[i] = f"{m.group(1)}public {cls}({new_params}) {{{body}}}\n"
        changed = True
    if changed:
        p.write_text("".join(lines), encoding="utf-8")


# 第三遍c: 同一个 Java 类里出现同名常量。
# JavaCPP 把所有 C++ enum 摊平成单个类的静态常量, 不同枚举里的同名成员
# (例如 SpecDecodeMode::kEAGLE 与 DecodingStrategyKind::kEAGLE) 会重复定义,
# 整个文件编译失败。这里按类作用域保留第一次出现的定义。
_CONST_ENTRY = re.compile(r"^\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*[,;]\s*$")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    seen, out, changed = set(), [], False
    for line in lines:
        # 只按顶层类重置: 嵌套类 (缩进的 class) 共享外层作用域里的常量名,
        # 重复常量正是在同一个外层类里产生的
        cm = re.search(r"^(\s*)(?:@\w+(?:\([^)]*\))?\s*)*(?:public\s+)?class\s+\w+", line)
        if cm and not cm.group(1):
            seen = set()
            out.append(line)
            continue
        m = _CONST_ENTRY.match(line)
        if m and not line.lstrip().startswith(("*", "//", "/**")):
            name = m.group(1)
            if name in seen:
                changed = True
                continue
            seen.add(name)
        out.append(line)
    if changed:
        p.write_text("".join(out), encoding="utf-8")


# 第三遍b: 修复游离的注释续行。JavaCPP 有时把多行注释拆开, 使以 '*' 开头的续行
# 落在块注释之外, 成为非法 Java。按块注释状态逐行跟踪, 把孤立的续行改成 // 行注释。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    out = []
    in_block = False
    changed = False
    for line in lines:
        s = line.strip()
        if not in_block and s.startswith("*"):
            out.append("//" + line.lstrip()[1:])
            changed = True
            continue
        out.append(line)
        # 更新块注释状态 (忽略字符串字面量的简化处理)
        if "/*" in line and "*/" not in line[line.index("/*") + 2:]:
            in_block = True
        if in_block and "*/" in line:
            in_block = False
    if changed:
        p.write_text("".join(out), encoding="utf-8")


# 第四遍: 删除跨包 import 中简名重复的 single-type import (保留第一个)
IMP = re.compile(r"^import ([\w.]+)\.(\w+);")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    seen = {}
    out = []
    for line in lines:
        m = IMP.match(line.strip())
        if m:
            simple = m.group(2)
            if simple in seen:
                continue
            seen[simple] = m.group(1)
        out.append(line)
    p.write_text("".join(out), encoding="utf-8")

# 第五遍: 未生成的类型引用 -> int / Pointer (JavaCPP 已把枚举转成常量)
ENUMS = ("DataType", "StateKind", "RecurrentCommitPolicy", "ContextCacheLookupPolicy",
         "ContextCacheCommitPolicy", "Rank", "OptionalInputTensor", "OptionalInputTensors",
         "RuntimeFactory", "SpecVerifyLayout", "TensorRegistry", "StepId",
         "SpecDecodeMode", "DType", "RequestId", "ResidentSlotPool", "Route", "SequenceWork",
         "StageStatus", "PortKind", "Source", "RuntimeBenchmarkOptions",
         "ExecutionPhase", "ParallelConfig", "ParallelBackendHandles", "MultimodalMetrics",
         "JumpForwardSlotStats", "OptionalOutputTensor", "milliseconds")

# 全局收集: 若某个名字在任意文件中已生成类, 则它是真实类型, 不能降级为 int。
# (只查当前文件会把跨文件的类误判成枚举, 例如 ResidentSlotPool / JumpForwardSlotStats)
DECLARED = set()
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    for m in re.finditer(r"\b(?:class|interface|enum)\s+(\w+)", p.read_text(encoding="utf-8", errors="replace")):
        DECLARED.add(m.group(1))

for p in ROOT.rglob("*.java"):
    # examples 是手写代码, 不是 JavaCPP 生成物: 其中的真实类名可能恰好与某个
    # C++ enum 同名 (例如 RuntimeBenchmarkOptions), 被降级成 int 后整段逻辑就被
    # 悄悄改坏 (int bench = new int();)。只处理生成代码。
    if "presets" in p.parts or "examples" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    for e in ENUMS:
        if e in DECLARED:
            continue
        lines = text.splitlines(True)
        for i, line in enumerate(lines):
            if line.lstrip().startswith(("import ", "package ", "//", "*")):
                continue
            lines[i] = re.sub(rf"@ByRef\s+{e}\b", "int", line)
            lines[i] = re.sub(rf"\b{e}\b(?!\s*=)", "int", lines[i])
        text = "".join(lines)
    p.write_text(text, encoding="utf-8")


def _parse_const_pairs(body):
    """从常量块文本中提取 (name, value, start, end)。值表达式按括号深度扫描到顶层 , 或 ; ,
    支持 (byte)(0)、0x110000、-1 等写法, 不会把注释文字吞进来。"""
    pairs = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*", body):
        start = m.start()
        k = m.end()
        depth = 0
        while k < len(body):
            c = body[k]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c in ",;" and depth == 0:
                break
            k += 1
        val = body[m.end():k].strip()
        # 值必须是纯字面量 (0、(byte)(1)、0x110000、-1、1.5f ...): 不含空白, 排除注释文字
        if not val or re.search(r"\s", val) or not re.match(r"^[A-Za-z0-9_().+\-xX]*$", val):
            continue
        val = re.sub(r"[uUlL]+$", "", val)  # int 常量: 去掉整型后缀
        # 超过 int 范围的字面量: 加 L 并转成 long
        try:
            if re.match(r"^0[xX][0-9a-fA-F]+$|^\d+$", val) and int(val, 0) > 0x7FFFFFFF:
                val = val + "L"
        except ValueError:
            pass
        pairs.append((m.group(1), val, start, k))
    return pairs


def _strip_annotations(t):
    out = []
    i = 0
    while i < len(t):
        if t[i] == "@":
            j = i + 1
            while j < len(t) and (t[j].isalnum() or t[j] in "_:"):
                j += 1
            if j < len(t) and t[j] == "(":
                depth = 0
                while j < len(t):
                    if t[j] == "(":
                        depth += 1
                    elif t[j] == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
            i = j
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


def _split_top(t):
    parts, cur, depth = [], [], 0
    for c in t:
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur))
    return parts


def _norm_params(params):
    params = re.sub(r"/\*.*?\*/", "", params)
    params = _strip_annotations(params)
    types = []
    for part in _split_top(params):
        part = part.strip()
        if not part:
            continue
        part = re.sub(r"\b[A-Za-z_]\w*\s*$", "", part).strip()
        types.append(re.sub(r"\s+", "", part))
    return ",".join(types)


def _looks_like_decl_head(out):
    """末尾几行里, 未闭合的那条语句是否以 Java 声明开头 (public/private/注解/类型名)。
    多行 printf 之类的方法调用语句以 `对象.方法(` 开头, 不算声明。"""
    buf = "".join(out[-6:])
    buf = re.sub(r'"(?:\\.|[^"\\])*"', '""', buf)
    buf = re.sub(r"//.*", "", buf)
    seg = re.split(r"[;{}]", buf)[-1].strip()
    if not seg:
        return False
    return bool(re.match(r"^(?:@\w+(?:\([^)]*\))?\s*)*"
                         r"(?:public|private|protected|static|final|native|abstract|\w[\w.$<>\[\], ]*\s+\w+\s*\()", seg))


def _open_call(t):
    """从末尾往前看: 最后一条语句是否还有一个未闭合的 '('。
    用于区分“被截断的声明残片”和“合法的多行调用”。"""
    t = re.sub(r'"(?:\\.|[^"\\])*"', '""', t)
    t = re.sub(r"//.*", "", t)
    # 只保留最后一个语句分隔符之后的部分
    t = re.split(r"[;{}]", t)[-1]
    return t.count("(") - t.count(")") > 0


# 第六遍: 删除重复的 native 方法声明 (支持多行; C++ 默认参数展开后常见)
DECL_START = re.compile(r"^\s*(?:@\w+(?:\([^)]*\))?\s*)*(?:public|private|protected)\s+(?:static\s+)?native\b")
METHOD_NAME = re.compile(r"\b(\w+)\s*\(")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    out = []
    seen = set()
    i = 0
    n = 0
    scope = ""
    depth = 0
    scope_stack = []
    while i < len(lines):
        line = lines[i]
        cm = re.search(r"\b(?:class|interface|enum)\s+(\w+)", line)
        if cm and not line.lstrip().startswith(("*", "//")):
            scope_stack.append(cm.group(1))
            scope = ".".join(scope_stack)
        if DECL_START.match(line):
            block = [line]
            while ";" not in block[-1] and i + 1 < len(lines):
                i += 1
                block.append(lines[i])
            text = " ".join(b.strip() for b in block)
            m = METHOD_NAME.search(text)
            params = text[text.index("(") + 1:text.rindex(")")]
            # allocate/allocateArray 是每个类的实例方法: 按类作用域区分,
            # 外层类与嵌套类的同名声明都要保留
            key = (scope if m and m.group(1) in ("allocate", "allocateArray") else "",
                   m.group(1) if m else text, _norm_params(params))
            if key in seen:
                n += 1
            else:
                seen.add(key)
                out.extend(block)
            i += 1
            continue
        # 孤儿声明头: 以 '(' 结尾且下一行又开始一个新声明
        if out and out[-1].rstrip().endswith("(") and re.match(r"^\s*(public|private|protected)\b", line):
            out.pop()
            removed += 1
        # 构造函数体里悬挂的续行参数 (上一行声明已被删除)
        # 注意: 常量组 (`kX = (T)(n),`) 也以 "," 结尾, 必须排除。
        # 只在上一条语句确实是 (被截断的) 声明时才删: 合法多行调用 (printf) 的
        # 上一行是普通语句, 虽然括号也未闭合, 但绝不能删。
        if (re.match(r"^\s+[@\w]", line) and "=" not in line
                and line.rstrip().endswith((");", "); }"))
                and out and out[-1].rstrip().endswith(("(", ","))
                and _open_call("".join(out[-4:]))
                and _looks_like_decl_head(out)):
            n += 1
            i += 1
            continue
        out.append(line)
        if not line.lstrip().startswith(("*", "//")):
            depth += line.count("{") - line.count("}")
            while len(scope_stack) > 1 and depth <= len(scope_stack) - 1:
                scope_stack.pop()
            scope = ".".join(scope_stack)
        i += 1
    if n:
        p.write_text("".join(out), encoding="utf-8")
        removed += n


# 7d. 同名类冲突 (同一 C++ 类型被多个模块 preset 解析出来):
#     顶层文件之间: 保留成员最多的那份, 删除其余。
by_name = {}
for p in sorted(ROOT.rglob("*.java")):
    if not p.exists() or "presets" in p.parts or "global" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    by_name.setdefault(p.stem, []).append((p, text))
for name, entries in by_name.items():
    if len(entries) < 2:
        continue
    entries.sort(key=lambda e: -len(e[1].splitlines()))
    for p, _ in entries[1:]:
        p.unlink()
# 文件内 import 的简名与文件自身主类同名 (如 AdmissionResult 里 import
# ContextCacheCoordinator.AdmissionResult): 删除该 import, 避免 "已在该编译单元中定义"。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "global" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    out = [l for l in lines
           if not (re.match(r"^import [\w.]+\.(\w+);", l.strip()) and re.match(r"^import [\w.]+\.(\w+);", l.strip()).group(1) == p.stem)]
    if len(out) != len(lines):
        p.write_text("".join(out), encoding="utf-8")

# 7e. Pointer.offsetAddress 是 protected: 用 public 的 getPointer(long) 代替
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = re.sub(r"\(\(Pointer\)this\)\.offsetAddress\((\w+)\)", r"getPointer(\1)", text)
    # new X((Pointer)this).getPointer(i) 已被前一步改坏: new XgetPointer(i) -> new X((Pointer)this).getPointer(i)
    new = re.sub(r"new (\w+)getPointer\(", r"new \1((Pointer)this).getPointer(", new)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 7f. 常量初始化引用自身 (JavaCPP 把 static const 定义解析成了函数调用): 用上游字面值
SELF_INIT = {
    "MAX_CODEPOINTS": "0x110000",
}
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = text
    for name, val in SELF_INIT.items():
        new = re.sub(rf"= {name}\(\);", f"= {val};", new)
    if new != text:
        p.write_text(new, encoding="utf-8")


# 7i. JavaCPP 偶发丢失嵌套类的 class 头 (枚举常量之后直接出现 "static { Loader.load(); }"):
#     根据随后的构造函数名补回 "public static class X extends Pointer {"。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    out = []
    changed = False
    for idx, line in enumerate(lines):
        if re.match(r"^\s+static \{ Loader\.load\(\); \}\s*$", line):
            prev = "".join(out[-8:])
            if not re.search(r"\b(class|interface|enum)\b[^\n{]*\{\s*$", prev):
                name = None
                for nxt in lines[idx + 1: idx + 12]:
                    m = re.search(r"public (\w+)\(Pointer p\)", nxt)
                    if m:
                        name = m.group(1)
                        break
                if name:
                    indent = re.match(r"^(\s+)", line).group(1)
                    out.append(f"{indent}public static class {name} extends Pointer {{\n")
                    changed = True
        out.append(line)
    if changed:
        p.write_text("".join(out), encoding="utf-8")

# 7a0. 基类名被退化成标量 (extends int / extends long ...): 恢复为 Pointer;#      成员类型被退化成标量后仍访问其成员 (int.Config): 去掉限定前缀。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = re.sub(r"\bextends (int|long|short|byte|boolean|float|double|char)\b", "extends Pointer", text)
    new = re.sub(r"\b(int|long|short|byte|boolean|float|double|char)\.(\w+)", r"\2", new)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 7a. C++ 标准库异常基类没有对应的 Java 类: 退化为 Pointer
STD_EXCEPTIONS = ("runtime_error", "logic_error", "invalid_argument", "out_of_range",
                  "domain_error", "length_error", "overflow_error", "range_error",
                  "underflow_error", "bad_alloc", "bad_cast", "bad_typeid",
                  "exception", "ios_base")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    orig = text
    for e in STD_EXCEPTIONS:
        text = re.sub(rf"\bextends {e}\b", "extends Pointer", text)
    # C++ 推导类型 (auto) 无法映射: 这些成员函数直接丢弃
    text = re.sub(r"^.*\bnative\b[^\n]*\bauto\b[^\n]*;\s*$", "", text, flags=re.M)
    # 标准库类型没有对应 Java 类 (std::any / mutex / time_point ...): 退化为 Pointer
    for std_type, repl in (("any", "Pointer"), ("mutex", "Pointer"), ("condition_variable", "Pointer"),
                           ("time_point", "Pointer"), ("nanoseconds", "long"),
                           ("StreamSynchronizer", "Pointer"), ("VisionGatherFn", "Pointer"),
                           ("TokenBroadcastFn", "Pointer"), ("KvAllGatherFn", "Pointer"),
                           ("SessionFactory", "Pointer"), ("BackendFactory", "Pointer"),
                           ("DecodingTokenStateContract", "int"), ("KVCacheStorageKind", "int"),
                           ("DecodingStrategyKind", "int"), ("Severity", "int"),
                           ("AllReducePathType", "int"), ("ParallelType", "int"), ("Transport", "int"),
                           ("KVLayerInfo", "Pointer")):
        # 类/接口声明行不参与替换 (否则会把类名改掉)
        # 已经真实生成的类不再退化
        if list(ROOT.rglob(std_type + ".java")):
            continue
        lines = text.splitlines(True)
        for i, line in enumerate(lines):
            if re.search(r"\b(class|interface|enum)\s+" + std_type + r"\b", line):
                continue
            line = re.sub(rf"@ByRef\s+{std_type}\b", repl, line)
            line = re.sub(rf"@ByVal\s+{std_type}\b", repl, line)
            line = re.sub(rf"\b{std_type}\b(?!\s*[=.(])", repl, line)
            # 对退化类型本身的构造调用: any(x) -> x, time_point(x) -> x
            line = re.sub(rf"\b{std_type}\(([^()]*)\)", r"\1", line)
            # 退化类型的成员/静态访问: Severity::kX -> 0
            line = re.sub(rf"\b{std_type}::\w+", "0", line)
            lines[i] = line
        text = "".join(lines)
    if text != orig:
        p.write_text(text, encoding="utf-8")

# 7b. toString() 与 java.lang.Object.toString() 冲突: 改名并保留 @Name
TOSTRING_RE = re.compile(
    r"(public native\s+(?:@\w+(?:\([^)]*\))?\s+)*)(?:@StdString\s+)?BytePointer toString\(\);")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = TOSTRING_RE.sub(lambda m: m.group(1) + '@Name("toString") BytePointer toStringNative();', text)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 7c. 非 static 的嵌套类里不能有 static 成员 (Loader.load()): 把声明改成 static
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    lines = p.read_text(encoding="utf-8").splitlines(True)
    changed = False
    for i, line in enumerate(lines):
        m = re.match(r"^(\s+)((?:@\w+(?:\([^)]*\))?\s+)*)public class (\w+) extends Pointer \{", line)
        if not m:
            continue  # 只处理嵌套类 (带缩进); 顶层类不能加 static
        # 找这个类体的结尾, 检查其中是否有 static 声明
        depth = 0
        body = []
        for j in range(i, len(lines)):
            body.append(lines[j])
            depth += lines[j].count("{") - lines[j].count("}")
            if depth <= 0 and j > i:
                break
        if any(re.match(r"\s*(static\s*\{|public static |private static |static final )", b) for b in body):
            lines[i] = m.group(1) + m.group(2) + "public static class " + m.group(3) + " extends Pointer {\n"
            changed = True
    if changed:
        p.write_text("".join(lines), encoding="utf-8")

# 7d. 缺失的类型名: 未生成类/枚举的引用退化为 int (方法) 或 Pointer (类名)
MISSING_TYPES = ("string_view", "FinishReason", "ModelType")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    orig = text
    for t in MISSING_TYPES:
        text = re.sub(rf"@ByVal\s+{t}\b", "@ByVal int", text)
        text = re.sub(rf"@ByRef\s+{t}\b", "@ByRef int", text)
        text = re.sub(rf"@Const\s+@ByRef\s+{t}\b", "@Const @ByRef int", text)
        text = re.sub(rf"(?<![\w.:]){t}(?![\w.:])", "Pointer", text)
    if text != orig:
        p.write_text(text, encoding="utf-8")

# 7e. 宏来自未包含的头文件: 用本机工具链的实际值替换 (CUDA 13.2, TensorRT 10.16)
MACRO_VALUES = {
    "CUDA_VERSION": "13200",
    "NV_TENSORRT_MAJOR": "10",
    "NV_TENSORRT_MINOR": "16",
    "NV_TENSORRT_PATCH": "1",
}
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    orig = text
    # IS_TRT_RTX 是布尔语义的常量: 宏替换后需要整体改写
    text = re.sub(r"public static final int IS_TRT_RTX = \(.*?\);",
                  "public static final boolean IS_TRT_RTX = false;", text)
    for name, val in MACRO_VALUES.items():
        text = re.sub(rf"(?<![\w.]){name}(?![\w.])", val, text)
    if text != orig:
        p.write_text(text, encoding="utf-8")

# 7f. 空宏被当成 int 常量: EDGELLM_RNG_HD 在 requestStableRng.h 里是
#     #define EDGELLM_RNG_HD __host__ __device__  (非 CUDA 编译时为空)
#     JavaCPP 把它当成可取地址的整数常量, 生成了
#        public static native @MemberGetter int EDGELLM_RNG_HD();
#     而 C++ 侧根本没有这个符号 —— 编译失败后被 stub_broken_jni.py 打桩, 于是
#     org.bytedeco.edgellm.global.Runtime 的静态初始化一执行就抛
#        UnsupportedOperationException: ... Runtime_EDGELLM_1RNG_1HD
#     结果是**任何**用到 runtime 包的代码连类都加载不了 (连 DeploymentOptions
#     的 <clinit> 都过不去)。这个宏没有任何运行时含义(纯编译期限定符), 直接内联成 0。
INLINE_MACROS = {
    "EDGELLM_RNG_HD": "0",
}
for p in ROOT.rglob("*.java"):
    text = p.read_text(encoding="utf-8")
    orig = text
    for name, val in INLINE_MACROS.items():
        # native getter 行 (各种可能写法)
        text = re.sub(
            rf"(?m)^\s*public static native [^\n]*\b{name}\(\);\s*$\n?", "", text)
        # 常量初始化行
        text = re.sub(
            rf"(?m)^(\s*public static final int {name} = ){name}\(\);",
            rf"\g<1>{val};  // 空宏, 见 postprocess 注释", text)
    if text != orig:
        p.write_text(text, encoding="utf-8")

# 7g. RequestEngine 的三参构造 (runtime, stream, EngineConfig)。
#     C++ 侧形参带默认值 EngineConfig config = {}, JavaCPP 对带默认值的形参
#     只生成"省略该实参"的重载 —— 但默认 EngineConfig 的 maxBatchSize = 1,
#     引擎按 1 条序列切分 KV page 表, 提交第二条就在 actor 线程踩坏内存
#     (SIGSEGV in DecoderRegistry::select)。这里在每次后处理时都确保 Java 侧
#     有三参 native allocate + public 构造器, 与 C++ 侧签名一一对应。
_REng = ROOT / "scheduler" / "RequestEngine.java"
if _REng.exists():
    _t = _REng.read_text(encoding="utf-8")
    _sig = "allocate(@UniquePtr LLMInferenceRuntime runtime, @Cast(\"cudaStream_t\") Pointer stream, @ByVal EngineConfig config)"
    if _sig not in _t:
        # 两参构造在部分生成结果里也会缺失, 所以用稳定的 allocate(openSession, config)
        # 声明作锚点, 保证三参构造总是出现在它前面。
        _marker = "    private native void allocate(Pointer openSession, @ByVal EngineConfig config);"
        if _marker in _t:
            _inject = (
                "    /** 三参重载 (带 EngineConfig) 是 in-flight batching 必须的:\n"
                "     *  两参重载用默认 EngineConfig{maxBatchSize=1}, 引擎按 1 条序列分配\n"
                "     *  KV page 表, 提交多条即在 actor 线程踩坏内存。 */\n"
                "    public RequestEngine(@UniquePtr LLMInferenceRuntime runtime, @Cast(\"cudaStream_t\") Pointer stream, @ByVal EngineConfig config) { super((Pointer)null); allocate(runtime, stream, config); }\n"
                "    private native void " + _sig + ";\n\n")
            _t = _t.replace(_marker, _inject + _marker, 1)
            _REng.write_text(_t, encoding="utf-8")
            print("++ 已注入 RequestEngine(runtime, stream, EngineConfig) 三参构造")

# 7h. 未映射的 C++ 模板类型被原样写进 Java 源码。
#     JavaCPP 只有在 preset 里显式映射过某个模板时才会转成 *Pointer 访问器;
#     否则它把 C++ 类型名直接抄进 .java, 例如
#         public native @StdVector std::vector<int32_t> foo();
#         public native @ByRef std::vector<int32_t> bar(...);
#         public native @StdVector std::array<float,2> baz();
#     这些都不是合法 Java, 一个文件里只要有一处, 整个模块就编译失败。
#     BaseTypeMap 里已经补了标准映射; 这里再兜一层, 处理那些仍然漏网、
#     且没有 Java 等价物的类型 (跳过而不是生成垃圾代码)。
_CPP_STL = re.compile(r"\bstd::(?:vector|array|tuple|atomic|optional|pair|unordered_map|"
                      r"unordered_set|map|set|deque|list|span|string_view)\s*<[^<>]*>")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    # 只处理"声明里出现 C++ 类型"的行, 注释行不动。
    out = []
    changed = False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("//", "*", "/*")):
            out.append(line)
            continue
        if _CPP_STL.search(line) and ("public native" in line or "private native" in line):
            # 整行去掉: 它对应的绑定没有可用的 Java 表达。
            changed = True
            continue
        out.append(line)
    if changed:
        p.write_text("".join(out), encoding="utf-8")

# 最后一遍: 嵌套类必须是 static (Java 不允许非静态内部类带 static 成员/初始化块)。
# 只匹配以空格/制表符缩进的行, 顶层类 (行首无缩进) 不受影响。
NESTED_CLASS = re.compile(
    r"(?m)^(?P<ind>[ \t]+)(?P<ann>(?:@\w+(?:\([^)]*\))?[ \t]+)*)(?P<mod>public[ \t]+)?class (?P<name>\w+) extends Pointer")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = NESTED_CLASS.sub(
        lambda m: (m.group("ind") + m.group("ann") + (m.group("mod") or "") +
                   "static class " + m.group("name") + " extends Pointer"),
        text)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 8. StreamChannel::waitPop 的形参是 std::chrono::milliseconds。
# BaseTypeMap 把它映射成 int, 于是生成的是 ptr->waitPop(arg0) ——
# jint 无法隐式转成 std::chrono::milliseconds, 编译失败后该函数会被
# stub_broken_jni.py 打桩, 结果是 Java 侧任何流式消费都抛
# "JavaCPP binding not supported by this build"。
# 这里给实参加上显式构造: 语义正是"等待 arg0 毫秒"。
# (对应的 KEEP 项已加在 stub_broken_jni.py, 以后再编译不过会直接报错而不是打桩。)
WAITPOP_RE = re.compile(
    r"(OptionalAdapter<\s*trt_edgellm::rt::StreamChunk\s*>\s*radapter\(\s*"
    r"ptr->waitPop\()arg0(\)\s*\);)")
for p in ROOT.rglob("jni*.cpp"):
    text = p.read_text(encoding="utf-8")
    new = WAITPOP_RE.sub(
        lambda m: m.group(1) + "std::chrono::milliseconds(arg0)" + m.group(2), text)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 9. 最后的兜底: 悬空的构造函数头。
#    前面各遍按顺序处理时, 某遍可能把 `public X(` 的参数续行删掉, 使得它紧跟着
#    下一条 `private native void allocate(...)`。这里在全部规则跑完之后统一扫描,
#    按 allocate 的声明重建完整构造函数, 保证结果与中间各遍的顺序无关。
_DECL_AFTER_ORPHAN = re.compile(
    r"(?m)^(?P<ind>[ \t]*)(?P<mod>public|private|protected)\s+(?P<name>\w+)\([^\n{]*\n"
    r"(?P<params>(?:[ \t]+[^\n{]*\n)*?)"
    r"(?P<alloc>[ \t]*private\s+native\s+void\s+allocate\([\s\S]*?\);)")
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    orig = text
    while True:
        m = _DECL_AFTER_ORPHAN.search(text)
        if not m:
            break
        ind, mod, name, alloc = m.group("ind"), m.group("mod"), m.group("name"), m.group("alloc")
        raw = " ".join(x.strip() for x in alloc.splitlines())
        plist = raw[raw.index("allocate(") + len("allocate("):raw.rindex(")")].strip()
        names = []
        for part in plist.split(","):
            part = re.sub(r"@\w+(?:\([^)]*\))?", "", part).strip()
            nm = re.search(r"([A-Za-z_]\w*)\s*$", part)
            if nm:
                names.append(nm.group(1))
        if not names:
            break
        ctor = (f"{ind}{mod} {name}({plist}) {{ super((Pointer)null); "
                f"allocate({', '.join(names)}); }}\n")
        text = text[:m.start()] + ctor + ind + alloc + text[m.end():]
    if text != orig:
        p.write_text(text, encoding="utf-8")


# 10. 同一声明上出现多个 @Cast(...): @Cast 不是可重复的批注, javac 直接报错。
#     JavaCPP 在 bool* / bool 这类映射上会同时生成 @Cast("bool*") 和 @Cast("bool"),
#     只保留离 Java 类型最近的那一个 (通常是元素类型 cast)。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    def _dedup_cast(m):
        line = m.group(0)
        casts = list(re.finditer(r'@Cast\("[^"]*"\)\s*', line))
        keep = casts[-1]                      # 保留离 Java 类型最近的 cast
        out, prev = [], 0
        for i, c in enumerate(casts[:-1]):
            out.append(line[prev:c.start()])  # 保留中间的 @StdVector 等注解
            prev = c.end()
        out.append(line[prev:])
        return "".join(out)
    new = re.sub(r'(?m)^.*@Cast\("[^"]*"\)(?:.*@Cast\("[^"]*"\))+.*$', _dedup_cast, text)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 11. 恢复被 JavaCPP 默认参数解析丢掉的手写 API。
#     StreamChannel.waitPop(std::chrono::milliseconds timeout) 的形参映射在
#     BaseTypeMap 里声明过, 但 JavaCPP 在某些情况下仍会丢掉整个方法;
#     Conversation200Benchmark 的流式消费依赖它, 缺失会直接编译失败。
_SC = ROOT / "runtime" / "StreamChannel.java"
if _SC.exists():
    _t = _SC.read_text(encoding="utf-8")
    if "waitPop(@ByVal int timeout)" not in _t:
        # tryPop 的返回注解随生成批次可能在 @Optional / @ByVal 之间切换,
        # 用两种写法都试一遍。
        for _ann in ("@Optional", "@ByVal"):
            _marker = f"    public native {_ann} StreamChunk tryPop();"
            if _marker in _t:
                _t = _t.replace(_marker, _marker + "\n\n    /** Blocking pop with timeout; returns null on timeout or terminal wake. */\n    public native @ByVal StreamChunk waitPop(@ByVal int timeout);", 1)
                _SC.write_text(_t, encoding="utf-8")
                print("++ 已恢复 StreamChannel.waitPop(int)")
                break

# 12. 空宏被 JavaCPP 误生成为 native 方法, 且该 native 在 JNI 侧无法编译
#     (宏展开为空, 没有可调用的实体)。典型: EDGELLM_COUNTER_RNG_HD 在 CPU
#     编译下 #define 为空。这些宏在 Java 侧只用作占位常量, 直接内联为 0 即可,
#     否则 global.Common.<clinit> 会抛 UnsupportedOperationException。
_EMPTY_MACROS = (
    "EDGELLM_COUNTER_RNG_HD", "EDGELLM_HOST_DEVICE", "__host__ __device__",
)
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    new = text
    for name in _EMPTY_MACROS:
        # 去掉 native 声明, 把 static final 常量的初始化改成 0
        new = re.sub(rf'^\s*public\s+static\s+native\s+@MemberGetter\s+int\s+{re.escape(name)}\(\);\s*$',
                     '', new, flags=re.M)
        new = re.sub(rf'(public\s+static\s+final\s+int\s+{re.escape(name)}\s*=\s*){re.escape(name)}\(\);',
                     r'\g<1>0;', new)
    if new != text:
        p.write_text(new, encoding="utf-8")

# 13. getter 带 @StdString @StdVector 的 BytePointer 访问器, setter 丢失注解:
#     JavaCPP 给 getter 生成 `static thread_local std::string` + VectorAdapter,
#     但 setter 若没有同样的注解会生成 `ptr->field = std::string(...)`,
#     对 vector<string> 字段编译报错 "no match for operator="。整个 JNI cpp
#     编译失败后 stub_broken_jni.py 会把 getter+setter 都打成抛异常的桩,
#     于是部署示例读不到任何输出文本。统一把注解补回 setter。
for p in ROOT.rglob("*.java"):
    if "presets" in p.parts or "examples" in p.parts:
        continue
    text = p.read_text(encoding="utf-8")
    pat = re.compile(
        r'(public native @StdString @StdVector BytePointer (\w+)\(\);'
        r'[^\n]*?\bpublic native [\w.@\[\] ]+ \2\()BytePointer( setter\);)')
    new = pat.sub(lambda m: m.group(1) + "@StdString @StdVector BytePointer" + m.group(3), text)
    if new != text:
        p.write_text(new, encoding="utf-8")
        print(f"++ 补齐 vector<string> setter 注解: {p.name}")