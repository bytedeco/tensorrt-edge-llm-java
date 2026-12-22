#!/usr/bin/env python3
"""导出 Qwen3-VL ONNX 时绕过未安装模型的 import 错误。

上游 _export_api.py 会一次导入所有模型(Gemma4/DiffusionGemma...),
当前环境的 transformers 版本没有 Gemma4AudioConfig 等类。
我们只导出 Qwen3-VL, 用轻量 stub 填补缺失的类即可。
"""
import sys
import types

import transformers

# 上游 modeling_gemma4_audio.py 在 import 时实例化 Gemma4AudioConfig()
# 并读取一堆属性, 用一个宽容的 dummy 满足它。
class _DummyConfig:
    def __init__(self, *a, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        # 任何未定义的属性都返回一个通用默认值
        return 0

    def __call__(self, *a, **kw):
        return self


for _name in ("Gemma4AudioConfig", "Gemma4Config", "Gemma4TextConfig",
              "Gemma4VisionConfig", "DiffusionGemmaConfig"):
    if not hasattr(transformers, _name):
        setattr(transformers, _name, _DummyConfig)

# 有些模型模块从 transformers.models.<x> 导入, 也补上
for _mod_name in ("gemma4", "gemma4_audio", "diffusion_gemma"):
    _full = f"transformers.models.{_mod_name}"
    if _full not in sys.modules:
        try:
            __import__(_full)
        except ImportError:
            _mod = types.ModuleType(_full)
            sys.modules[_full] = _mod
            if not hasattr(transformers.models, _mod_name):
                setattr(transformers.models, _mod_name, _mod)
            for _name in ("Gemma4AudioConfig", "Gemma4Config", "DiffusionGemmaConfig"):
                if not hasattr(_mod, _name):
                    setattr(_mod, _name, _DummyConfig)
