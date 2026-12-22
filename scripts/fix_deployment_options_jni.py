#!/usr/bin/env python3
"""Patch generated JNI for DeploymentOptions C++ constructor/destructor ABI.

JavaCPP emits calloc() for DeploymentOptions_allocate, leaving std::string
fields with null data pointers (violating libstdc++ SSO invariants). Fix by
calling new DeploymentOptions() / delete in the two JNI functions.
"""
import re, sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding='utf-8')

# 1) allocate(): replace calloc(1, 0x190) + JavaCPP_initPointer with new DeploymentOptions()
alloc_pat = re.compile(
    r'(JNIEXPORT void JNICALL Java_org_bytedeco_edgellm_runtime_DeploymentOptions_allocate\(JNIEnv\* env, jobject obj\) \{)([\s\S]*?)(\n\})',
    re.M)
def fix_alloc(m):
    body = m.group(2)
    # keep any initial null checks, replace the calloc/initPointer core
    if 'calloc' not in body:
        return m.group(0)
    new_body = (
        "\n    trt_edgellm::rt::DeploymentOptions* ptr = new trt_edgellm::rt::DeploymentOptions();\n"
        "    JavaCPP_initPointer(env, obj, ptr, sizeof(trt_edgellm::rt::DeploymentOptions), ptr,\n"
        "        JavaCPP_org_bytedeco_edgellm_runtime_DeploymentOptions_deallocate);"
    )
    return m.group(1) + new_body + m.group(3)

s2, n1 = alloc_pat.subn(fix_alloc, s)

# 2) deallocate(): replace field-by-field delete[] with delete ptr
dealloc_pat = re.compile(
    r'(void JavaCPP_org_bytedeco_edgellm_runtime_DeploymentOptions_deallocate\(void\* ptr\) \{)([\s\S]*?)(\n\})',
    re.M)
def fix_dealloc(m):
    body = m.group(2)
    if 'sizeof' in body and 'operator delete' not in body:
        return m.group(0)
    new_body = (
        "\n    if (ptr == NULL) return;\n"
        "    delete static_cast<trt_edgellm::rt::DeploymentOptions*>(ptr);"
    )
    return m.group(1) + new_body + m.group(3)

s3, n2 = dealloc_pat.subn(fix_dealloc, s2)

p.write_text(s3, encoding='utf-8')
print(f"patched {p.name}: allocate={n1} deallocate={n2}")
