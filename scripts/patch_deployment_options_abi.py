#!/usr/bin/env python3
"""修复 JavaCPP 生成的 DeploymentOptions JNI 的 C++ ABI 不变量。

JavaCPP 默认用 calloc(1, sizeof(T)) 分配含 std::string 的 C++ 结构体,
导致 libstdc++ SSO 内部 _M_p 指针为 NULL; 按值传入 C++ 构造函数时会 SIGSEGV。

本脚本在已编译的 libjniRuntime.so 末尾追加一个新的可执行 PT_LOAD 段,
放入用真正 C++ 默认构造函数初始化 DeploymentOptions 的 allocate/deallocate
实现, 并把原 JNI 入口跳转过去。其余数千个 JNI 函数完全不变。
"""
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

so_path = Path(sys.argv[1])
data = bytearray(so_path.read_bytes())

phoff, phentsize, phnum = 64, 56, struct.unpack_from('<H', data, 56)[0]
loads = []
for k in range(phnum):
    off = phoff + k * phentsize
    vals = struct.unpack_from('<IIQQQQQQ', data, off)
    if vals[0] == 1:  # PT_LOAD
        loads.append([k, off, *vals])

# 在原有 RX 段 (.rodata 之前) 的对齐空隙中扩展出 0x1000 字节代码页:
#   .text 结束于 0x9c83b2, .fini 0x9c83b4..0x9c83c1, .rodata 起始 0x9c9000。
#   将 .fini 后的空隙 0x9c83d0..0x9c8fff 作为 trampoline, 并把 RX PT_LOAD
#   的 p_filesz/p_memsz 从 0x9013c1 扩展到 0x901420 (仍小于 0x901000 + 0x1000,
#   与下一 RW 段 0x9c9000 不重叠)。This preserves .rodata completely.
new_va = int(os.environ.get("EDGELLM_ABI_PATCH_VA", "0x9c83d0"), 0)
new_off = new_va
rx_load = next(x for x in loads if x[1] == phoff + 1*phentsize)
if rx_load[4] + rx_load[8] == 0x9c83c1:
    new_filesz = (0x9c9000 - rx_load[4])
    struct.pack_into('<Q', data, rx_load[1] + 32, new_filesz)
    struct.pack_into('<Q', data, rx_load[1] + 40, new_filesz)
# else: 已经扩展过 RX 段, 无需重复修改
new_filesz = (0x9c9000 - rx_load[4])
struct.pack_into('<Q', data, rx_load[1] + 32, new_filesz)
struct.pack_into('<Q', data, rx_load[1] + 40, new_filesz)


out = subprocess.check_output(['objdump', '-d', str(so_path)], text=True)

def addr(name):
    m = re.search(r'^\s*([0-9a-f]+) <' + re.escape(name) + r'>:', out, re.M)
    assert m, f'missing symbol {name}'
    return int(m.group(1), 16)

plt_new = addr('_Znwm@plt')
plt_del = addr('_ZdlPvm@plt')
init_ptr = addr('_ZL19JavaCPP_initPointerP7JNIEnv_P8_jobjectPKvxPvPFvS5_E')
dealloc = addr('_ZL65JavaCPP_org_bytedeco_edgellm_runtime_DeploymentOptions_deallocatePv')
alloc = addr('Java_org_bytedeco_edgellm_runtime_DeploymentOptions_allocate')

def rel32(target, next_ip):
    return struct.pack('<i', target - next_ip)

code = bytearray()
labels = {}

def emit(b):
    code.extend(b)

def call(target):
    emit(b'\xe8' + rel32(target, new_va + len(code) + 5))

def jmp(target):
    emit(b'\xe9' + rel32(target, new_va + len(code) + 5))

# ---- new_alloc(JNIEnv*, jobject) ----
labels['new_alloc'] = len(code)
emit(bytes.fromhex('55 53 48 89 f5 48 89 fb 48 83 ec 08')) # push rbp; push rbx; mov rbp,rsi; mov rbx,rdi; sub rsp,8
emit(bytes.fromhex('bf 90 01 00 00'))                 # mov edi,0x190
call(plt_new)                                         # rax = operator new(400)
ctor_call_pos = len(code) + 1
call(0)                                              # patched after ctor label known
emit(bytes.fromhex('48 89 c2 48 89 ee 48 89 df b9 01 00 00 00')) # mov rdx,rax; mov rsi,rbp; mov rdi,rbx; mov ecx,1
emit(bytes.fromhex('4c 8d 0d') + rel32(dealloc, new_va + len(code) + 4))
emit(bytes.fromhex('49 89 c0'))                       # mov r8,rax
emit(bytes.fromhex('48 83 c4 08 5b 5d'))              # add rsp,8; pop rbx; pop rbp
jmp(init_ptr)                                         # tail-call JavaCPP_initPointer

# placeholder replaced below
CTOR_CALL_IP = new_va + len(code) - 5 - 0

# ---- default constructor: rdi = storage, returns rax = rdi ----
# Matches GCC 13 -O2 inline construction of trt_edgellm::rt::DeploymentOptions
labels['ctor'] = len(code)
emit(bytes.fromhex('48 83 ec 08 53 48 89 fb'))        # sub rsp,8 (align); push rbx; mov rbx,rdi
emit(bytes.fromhex('b9 32 00 00 00 31 c0 f3 48 ab'))  # rep stosq (zero 400 bytes)
# rdi advanced to rbx+0x190; restore rdi = rbx
emit(bytes.fromhex('48 89 df'))
emit(bytes.fromhex('48 8d 43 10 48 89 43 00'))        # engineDir SSO -> buf+0x10
emit(bytes.fromhex('48 c7 43 48 01 00 00 00'))        # unordered_map bucket count = 1
emit(bytes.fromhex('48 8d 43 30 48 89 43 20'))        # multimodalEngineDir SSO
emit(bytes.fromhex('48 8d 43 70 48 89 43 40'))        # loraWeightsMap key/val? SSO
emit(bytes.fromhex('48 8d 83 e0 00 00 00 48 89 83 d0 00 00 00'))
emit(bytes.fromhex('48 8d 83 00 01 00 00 48 89 83 f0 00 00 00'))
emit(bytes.fromhex('48 8d 83 20 01 00 00 48 89 83 10 01 00 00'))
emit(bytes.fromhex('48 b8 00 00 00 00 ff ff ff ff 48 89 83 80 01 00 00'))
emit(bytes.fromhex('48 c7 43 60 00 00 80 3f 48 c7 43 68 00 00 00 00 c6 83 90 01 00 00 01'))
emit(bytes.fromhex('c7 83 b4 00 00 00 00 04 00 00'))
emit(bytes.fromhex('48 c7 83 c0 00 00 00 00 00 00 10'))
emit(bytes.fromhex('48 c7 83 30 01 00 00 01 00 00 00'))
emit(bytes.fromhex('c7 83 88 01 00 00 01 00 00 00'))
emit(bytes.fromhex('c6 83 8e 01 00 00 01'))
emit(bytes.fromhex('48 89 d8 5b 48 83 c4 08 c3'))     # mov rax,rbx; pop rbx; add rsp,8; ret


# ---- new_deallocate(void* ptr) ----
labels['new_dealloc'] = len(code)
emit(bytes.fromhex('48 85 ff 74 10 53 48 89 fb'))     # test rdi,rdi; je ret; push rbx; mov rbx,rdi
emit(bytes.fromhex('48 89 df'))                       # mov rdi,rbx
call(plt_del)                                         # operator delete(ptr)
emit(bytes.fromhex('5b c3'))                          # pop rbx; ret
# alignment nop for ret target
while len(code) % 16: emit(b'\x90')

assert len(code) <= 0x180, f'trampoline too large: {len(code)}'

# 将代码块写入文件与虚拟地址 0x9c83d0 (RX LOAD 1 已覆盖此区间)

# ---- patch trampolines at original entries ----
jmp_from = {alloc: new_va + labels['new_alloc'], dealloc: new_va + labels['new_dealloc']}
for src, dst in jmp_from.items():
    rel = dst - (src + 5)
    assert -2**31 <= rel < 2**31
    data[src:src+5] = b'\xe9' + struct.pack('<i', rel)

# ---- append new executable PT_LOAD program header ----
# Find a spare phdr slot: extend phdr table in place if there is room in the
# first LOAD segment (p_filesz 0xc6ca0 >> phdr end). We can just grow phnum by 1
# because phdr array lives inside LOAD 0 with plenty of trailing room (verify).
# 无需改动 PT_LOAD / PT_PHDR: 代码落在原有 RX 段的空闲对齐间隙中

code[ctor_call_pos:ctor_call_pos+4] = rel32(new_va + labels['ctor'], new_va + ctor_call_pos + 4)
data[new_off:new_off+len(code)] = code
so_path.write_bytes(data)
print(f'patched {so_path.name}: alloc={hex(alloc)} dealloc={hex(dealloc)} new_va={hex(new_va)} code={len(code)}')
