#!/usr/bin/env python3
"""修复 JavaCPP OptionalAdapter 对不可复制optional<T>的编译错误。

JavaCPP 生成的模板用 `optional2(optional), optional(optional2)` 复制 optional,
但 Tensor / ContextCacheRequest 等类型的 std::optional 拷贝构造被删除。
改成移动语义即可 (这些 adapter 只在 JNI 参数转换的临时对象上使用)。
"""
import sys
from pathlib import Path

changed_total = 0
for arg in sys.argv[1:]:
    p = Path(arg)
    s = p.read_text(encoding="utf-8")
    orig = s
    # 拷贝 optional -> 移动 optional (const O& 构造子)
    s = s.replace("OptionalAdapter(const O& optional) : ptr(0), size(0), owner(0), optional2(optional), optional(optional2) { }",
                  "OptionalAdapter(const O& optional) : ptr(0), size(0), owner(0), optional2(std::move(const_cast<O&>(optional))), optional(optional2) { }")
    s = s.replace("OptionalAdapter(const O* optional) : ptr(0), size(0), owner(0), optional(*(O*)optional) { }",
                  "OptionalAdapter(const O* optional) : ptr(0), size(0), owner(0), optional2(std::move(*(O*)optional)), optional(optional2) { }")
    s = s.replace("owner = new O(optional);", "owner = new O(std::move(optional));")
    s = s.replace("optional2(owner != NULL && owner != ptr ? *(O*)owner : (ptr ? O(*(T*)ptr) : O()))",
                  "optional2(owner != NULL && owner != ptr ? std::move(*(O*)owner) : (ptr ? O(*(T*)ptr) : O()))")
    if s != orig:
        p.write_text(s, encoding="utf-8")
        print(f"fixed {p.name}")
        changed_total += 1
print(f"total: {changed_total}")
