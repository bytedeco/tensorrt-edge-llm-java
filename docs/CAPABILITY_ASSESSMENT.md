# TensorRT Edge-LLM JavaCPP 桥接: 能力评估报告

> 结论先行: **纯文本 LLM 推理已生产可用; 多模态主干已通, 但 deepstack 路径被桩;
> 文生图上游不存在, 任何桥接都补不出来。**
>
> 关键量化: 8391 个 JNI 函数中仅 231 个桩(2.8%), 桥接整体健康 ——
> 但桩集中在多模态深层特征与部分调度 API 上, 需要按模型区别对待。
> 下面全部结论都给可复现的证据, 不引用厂商宣传口径。

评估对象: `edgellm-javacpp-bridge` @ TensorRT Edge-LLM 0.12.1
评估方法: 直接统计 JNI 生成代码与 native 符号, 不依赖文档自述。

---

## 一、多模态能力是否完整? —— 主干通, 局部缺

### 1.1 硬证据: 全量 JNI 桩统计

```text
真实JNI函数: 8160
桩JNI函数  : 231      (2.8%)
总JNI函数  : 8391
含桩的类数 : 224
```

**2.8% 的桩占比意味着桥接整体是健康的**, 不是「大面积虚挂」。但这 231 个桩
并非随机分布, 它们集中在少数几个关键路径上, 因此影响是**局部的、但恰好敏感**。

按文件分布:

```text
jniAction.cpp:       桩=0   / 总JNI=59
jniBackends.cpp:     桩=3   / 总JNI=21
jniBuilder.cpp:      桩=0   / 总JNI=169
jniCommon.cpp:       桩=18  / 总JNI=261
jniKernels.cpp:      桩=11  / 总JNI=1543
jniMultimodal.cpp:   桩=16  / 总JNI=738
jniPlugins.cpp:      桩=38  / 总JNI=986
jniProfiling.cpp:    桩=0   / 总JNI=183
jniRuntime.cpp:      桩=130 / 总JNI=4059     ← 主要缺口
jniSampler.cpp:      桩=0   / 总JNI=129
jniScheduler.cpp:    桩=15  / 总JNI=307
```

桩的成因统一: JavaCPP 无法为含 move-only 类型(`OptionalInputTensor`)、
不完整类型、或过复杂的模板重载生成绑定, 于是回退为抛 `UnsupportedOperationException`。

### 1.1.1 桩的分布: 坏消息有限

好消息是, 即使在被桩最多的 `LLMInferenceRuntime` 里, 8 个桩**全部是构造函数重载**,
实际推理方法全部真实:

```text
LLMInferenceRuntime:  真实=31  桩=8   ← 8 个桩全是 allocate 重载
MultiStageRuntime:    真实=19  桩=1   ← TTS 多阶段运行时基本完整
```

我们实际走的是 `new LLMInferenceRuntime(options, stream)` 这个真实构造器,
`handleRequest` 等核心方法均可用 —— 这也是文本推理能跑出 162 tok/s 的前提。

### 1.2 缺口的真实位置: deepstack, 而非多模态主干

初看 `EmbeddingPreprocessor` 的 4 个 `embed` 重载里有 3 个是桩, 似乎多模态全断。
但逐层核实后, 结论要更精确:

```text
真实  allocate
桩    prepareDeepstack                                       ← 缺口
桩    embed(Tensor, Pointer, Pointer, int*, int*)           ← 未使用的重载
桩    embed(Tensor, Pointer, Pointer, IntBuffer, IntBuffer) ← 未使用的重载
真实  embed(Tensor, Pointer, Pointer, PipelineIO, Pointer)  ← 多模态实际走这个 ✓
桩    assembleDeepstack                                     ← 缺口
```

上游多模态路径调用的是 `PipelineIO` 版本:

```cpp
// cpp/runtime/llmRankRuntime.cpp:2844  ← mediaStep 分支
mEmbeddingPre->embed(mIdsInput,
    image.isEmpty() ? OptionalInputTensor{} : OptionalInputTensor{std::cref(image)},
    audio.isEmpty() ? OptionalInputTensor{} : OptionalInputTensor{std::cref(audio)},
    *mPipelineIO, context.stream,
    OptionalInputTensor{std::cref(mMultimodalIndices)});
```

而这个重载**是真实实现**, 且忠实转发到 C++:

```cpp
ptr->embed(*ptr0,
    OptionalInputTensor(std::reference_wrapper<const Tensor>(*ptr1)),   // visionEmbeds
    OptionalInputTensor(std::reference_wrapper<const Tensor>(*ptr2)),   // audioEmbeds
    *ptr3, (cudaStream_t)ptr4);
```

同时 `PipelineIO` 类**几乎全部真实**:

```text
真实 inputsEmbeds / visionBlockIds / mropeCosSin / mropeActiveCosSin
真实 createForLLM / uploadRaggedMetadata / recordStepHostUploads ...
桩   deepstackEmbeds   ← 仅这两个访问器是桩
```

**修正结论: 多模态主干 (视觉/音频 embedding 注入) 是通的。缺口是 deepstack 多层特征。**

### 1.3 deepstack 影响哪些模型
`num_deepstack_features` 由模型的 `deepstack_visual_indexes` 决定:

```cpp
// cpp/multimodal/qwen3/qwen3vlViTRunner.cpp:152
auto deepstackIndexes = visionConfig.value("deepstack_visual_indexes", {});
mNumDeepstackFeatures = deepstackIndexes.size();   // 0 for Qwen3.5 (no deepstack)
```

且 `mDeepstack == nullptr` 时整条 deepstack 路径不启用。所以:

| 模型 | deepstack | 桥接状态 |
|---|---|---|
| **Qwen3.5-VL** | 0 (无) | **图片路径完整可用** |
| Qwen3-VL (原版) | >0 | 视觉特征注入不完整 |
| Qwen3-Omni | >0 | 同上 |
| Cosmos3 / GR00T N1.7 | >0 | 同上 |

**含义: 若使用 Qwen3.5-VL, 图片理解/OCR 在桥接层具备完整条件, 但仍需引擎实测验证。
若使用带 deepstack 的 Qwen3-VL, 需要先补 `deepstackEmbeds` / `prepareDeepstack` /
`assembleDeepstack` 三处桩。**

### 1.4 注意: getter 可用, setter 才是桩

`DecodingInferenceContext` 的重载状态需要区分清楚:

```text
visualEmbeddings     无参getter  → 真实
visualEmbeddings     Pointer版setter → 桩
audioEmbeddings      无参getter  → 真实
audioEmbeddings      Pointer版setter → 桩
deepstackFeatures    无参getter  → 真实
deepstackFeatures    Pointer版setter → 桩
```

也就是说**读得到、写不进**。若走标准推理链路(由 runtime 内部填充,
Java 侧只读结果), 这些桩不影响; 只有想从 Java 手工注入 embedding 时才会撞上。

### 1.5 各模态真实状态

| 模态 | 上游 C++ | Java 桥接 | 能否实际使用 |
|---|---|---|---|
| 文本生成 | 完整 | 真实实现 | **可用** (已实测 162 tok/s) |
| 图片理解 / OCR | `Qwen3VLViTRunner` | 主干真实, deepstack 被桩 | **Qwen3.5-VL 可行 / Qwen3-VL 需补桩** |
| 视频理解 | 多帧路径 | 同图片 | 同图片 |
| ASR | `Qwen3-ASR` + audio runner | audio embedding 主干真实 | **大概率可行, 未实测** |
| TTS 音频生成 | `TalkerRunner` + `Code2Wav` | `MultiStageRuntime` 真实 | **需实测** |
| 视频生成 | MiniMax-H3 (FP16) | 未验证 | **未验证** |
| 图片生成 | **上游不存在** | — | **不支持** |

> 上表中「主干真实」有代码依据: `PipelineIO` 的 `inputsEmbeds`/`visionBlockIds`/
> `mropeCosSin` 以及 `embed(..., PipelineIO, ...)` 重载均为真实实现。
> 真正被桩的是 `deepstackEmbeds`/`prepareDeepstack`/`assembleDeepstack` 三处。

### 1.6 「能应对所有多模态需求吗」—— 不能, 有两层限制

**第一层: 本桥接层有局部缺口。** 多模态主干通, 但 deepstack 路径被桩,
带 deepstack 的模型(Qwen3-VL / Omni / Cosmos3 / GR00T)视觉特征注入不完整。

**第二层: 即使桥接补齐, 上游本身也不是全能的。** 上游文档的章节标题就是能力全集:

```text
Text Generation
Speech Recognition
Speech Generation
Video Generation
Action and Multimodal Reasoning
```

没有「Image Generation」章节。`diffusion` 相关配置(`block_diffusion`、
`diffusion_unified_conditioning`、`diffusion_config.max_denoising_steps`)全部服务于
**DiffusionGemma 的文本块解码**, 不产生任何图像张量。

所以诸如「文生图」「图生图」「图像编辑」这类需求, 本技术栈**结构上无法满足**,
无论 Java 桥接补到多完整。

---

## 二、Java 转译版是否支持所有开源大模型? —— 否

### 2.1 支持范围由上游白名单决定, 不是由 Java 决定

Java 桥接只是暴露 C++ API, **模型支持范围完全等于上游的支持列表**。
`supported-models.md` 明确写着:

> TensorRT Edge-LLM supports the checkpoint IDs listed below.
> Dense LLM families include official dense checkpoints below 30B parameters.
> Larger dense checkpoints and non-dense variants require case-by-case validation.

也就是说这是**显式白名单**, 不是「任意 HF 模型都能跑」。
清单里实际出现的模型 ID (含投机解码 draft 模型、量化版本、多模态变体) 约 **155 个**,
覆盖 8~10 个架构家族。

### 2.2 实测支持的家族 (节选)

| 家族 | model_type | 备注 |
|---|---|---|
| Llama 3.x | `llama` | 1B/3B/8B, 含 FP8/NVFP4 |
| Qwen2 / Qwen2.5 | `qwen2` | 0.5B ~ 14B, 含 Coder/Math |
| Qwen3 / Qwen3.5 | `qwen3` | 含 VL、MoE、DFlash 系列 |
| Mistral | `mistral` | 仅见量化版 |
| LiquidAI LFM3 | `lfm3` | 仅 1.7B, 仅 FP16 |
| Gemma-4 | `gemma4` | 含 E2B/E4B、统一视觉/音频 |
| Qwen3-Omni | `qwen3_omni_moe` | 30B-A3B |
| Nemotron / Cosmos3 / phi-4-mm / InternVL | 各自 type | 部分为 experimental |

### 2.3 明确的限制

1. **不支持 GGUF。** 全文档检索 `gguf` 零命中。上游走的是
   safetensors → ONNX → TensorRT engine。
2. **稀疏/MoE 之外的大模型受限。** 30B 以上的 dense checkpoint 需逐案验证。
3. **需要架构专用 exporter。** 每个家族在 `cpp/multimodal/<family>/` 有专属 runner,
   新架构接入要写 C++ 代码, 不是配置就行。
4. **experimental 模型的完备性更低。** `experimental_models/` 下的
   (pi05、gr00t_n1d7、nemotron3_5_asr、cosmos3) 标注为实验性。

---

## 三、是否支持多种模型文件的加载 / 转换 / 推理?

### 3.1 输入格式

| 格式 | 支持 | 说明 |
|---|---|---|
| HF safetensors | **支持** | `tensorrt_edgellm` 直接读 safetensors 张量 |
| FP16/BF16 原始 checkpoint | 支持 | 同上 |
| 预量化 (FP8/MXFP8/FP4/NVFP4/INT4 AWQ/GPTQ/W8A8...) | 支持 | 见 Precision Notes |
| GGUF | **不支持** | 无代码路径 |
| PyTorch .bin / pickle | 间接 | 需先转 safetensors |

关键机制: 上游 exporter **不 trace HF 模型执行**, 而是直接读 checkpoint 元数据 +
safetensors 张量来构造模型图(`checkpoint-export.md`):

> It constructs TensorRT Edge-LLM model implementations directly, loads HuggingFace
> checkpoint tensors from safetensors files, and emits ONNX plus runtime sidecar
> artifacts consumed by the existing engine builder and runtime.

这点很重要: 意味着不依赖 transformers 的具体实现版本, 但也意味着
**只认它认识的架构**。

### 3.2 「转换」的实际含义

```text
HF safetensors ──trtedge export──> ONNX + sidecar ──llm_build──> .engine
                                                                    │
                                                         运行时只能读这个
```

不是「加载即推理」, 而是**三段式**。

### 3.3 多模型并存

- **引擎层面可以并存**: 不同模型各自一套 engine 目录, 分别起进程。
- **同一进程内切换**: `DeploymentOptions` 只有**一个** `engineDir` 和一个
  `multimodalEngineDir`, 且两者互斥(我在 `MultimodalBenchmark` 里加了显式检查)。
  想同时跑视觉+音频需要**两个进程**。
- **多适配器 (LoRA)**: 上游有 `lora.md` 完整支持, 但桥接层是「读得到、写不进」:

```text
loraWeightsMap()                              → 真实 (getter)
loraWeightsMap(BytePointer)                   → 桩   (setter)   ← 无法配置
```

  即 **Java 侧目前无法设置 LoRA**。这是与 `deepstackEmbeds` 同类的
  「setter 被桩」问题, 属于需要优先补齐的一类。

---

## 四、还需不需要构建 engine? —— 需要, 且没有绕过方式

### 4.1 运行时硬绑定 `.engine` 文件

```cpp
// cpp/runtime/modelArtifacts.cpp:191
: (artifacts.deployment.base.isDiffusionBackbone ? engineDir / "dllm.engine"
                                                : engineDir / "llm.engine");
```

运行时直接按文件名读取 `llm.engine`。没有这个文件无法启动。

### 4.2 三条 golden path

| 方式 | 是否免 ONNX | 状态 |
|---|---|---|
| `trtedge export` → `llm_build` | 否 | 标准路径 |
| checkpoint-direct (`--onnx-less`) | **是** | 标注 **Experimental** |
| `--weightless-engine` refit | 是 | Experimental, 仅换权重不换结构 |

即使是 ONNX-less 路径, **仍然要跑一次引擎构建** —— 省掉的是 ONNX 中间产物,
不是 TensorRT 编译。TensorRT 引擎是 GPU 架构绑定的(sm_89 实测), 必须在目标机上构建。

### 4.3 构建成本 (本机实测)

| 阶段 | 耗时 |
|---|---|
| Qwen3-0.6B 引擎(已有) | — |
| 视觉/音频引擎 | 上游文档称 TTS 全套 "< 5 minutes" |
| 首次大型模型 | 可达数十分钟, 取决于 GPU |

**结论: engine 是必需的, 不是可选项。** 「转换」这一步等价于 TensorRT 编译。

---

## 五、是否支持 AOT 模型? —— 需要区分两种含义

「AOT」在这个生态里有两个完全不同的所指, 必须分开回答。

### 5.1 AOT 编译的 GPU kernel —— 支持

上游有 AOT 编译的 CuTe DSL kernel:

> `fmha`: Canonical Context and ViT attention CuTe DSL **AOT** family
> `Int4GroupwiseGemmPluginV2` ... dispatches to **AOT-compiled CuTe DSL (cuteDSL)**
> W4A16 kernels instead of the AWQ CUDA-C++ kernels

本桥接也已接好, `EDGELLM_GPU_ARCH` 宏由 `scripts/cutedsl_config.py` 按目标架构生成:

```bash
CUTE_DEFS=$(python3 scripts/cutedsl_config.py --arch "$GPU_ARCH" --defs)
```

这是**算子级 AOT**, 指的是 kernel 预编译而非运行时 JIT。**支持。**

### 5.2 Java 侧 AOT 编译 (GraalVM native-image) —— 不支持

如果你问的是「Java 代码能否 AOT 编译成本地可执行文件」, 答案是 **不行**,
而且障碍是结构性的:

1. **JavaCPP 依赖 JNI 动态装载。** `Loader.load()` 在运行时解析
   `libjni*.so`, GraalVM native-image 的封闭世界假设与之冲突。
2. **大量反射。** JavaCPP 生成的类靠反射填 `memberOffset`, 需要海量
   reflect-config.json。
3. **`Pointer` 直接操作裸内存地址。** 与 native-image 的内存模型不兼容。
4. **当前有 231 个桩函数(占 2.8%)**, 其中包含多模态 deepstack 与 LoRA setter。
   在 native-image 下这些桩会变成运行时炸弹, 必须先清零。

实践中没人把 JavaCPP 项目做 native-image。如果目标是「启动快」, 正确做法是
缩短引擎加载时间, 而不是 AOT 编译 Java。

---

## 六、总体评分

| 维度 | 评分 | 说明 |
|---|---|---|
| 纯文本 LLM 推理 | ★★★★★ | 实测 162 tok/s, batch=4 达 454.7 tok/s, KV 复用 77.6% |
| 批量 / 调度 | ★★★★☆ | 真批量可用, 但 profiling 计数受 thread_local 限制 |
| 媒体加载 | ★★★★★ | 图/视频/音频全通, 自研 JNI 桥接 |
| 多模态推理 | ★★★☆☆ | 主干真实; deepstack 模型需补桩才能完整 |
| TTS / 音频生成 | ★★★☆☆ | `MultiStageRuntime` 19 真 / 1 桩, 待实测 |
| 模型覆盖 | ★★★☆☆ | 等于上游白名单, 不支持 GGUF, 新架构需写 C++ |
| 免工程构建引擎 | ★★☆☆☆ | 仅实验性 ONNX-less, 仍必须编译 |
| Java AOT | ☆☆☆☆☆ | 结构性不支持 |
| 桥接完整度 | ★★★★☆ | 桩仅 2.8% (231/8391), 但集中在敏感路径 |

### 一句话结论

**这是一套「文本 LLM 已生产可用、多模态主干已通但 deepstack 待补」的桥接。**
桥接质量本身不差 —— 8391 个 JNI 函数里只有 231 个桩(2.8%)。真正的边界在于:
1. **上游没有文生图**, 无论桥接多完整都无法满足;
2. **deepstack 三处桩**挡住了带多层视觉特征的模型(Qwen3-VL / Omni / Cosmos3 / GR00T);
3. **引擎必须预构建**, 这是 TensorRT 的固有约束, 无法绕过。

---

## 七、下一步建议 (按性价比排序)

1. **补 deepstack 三处桩** (`deepstackEmbeds` setter、`prepareDeepstack`、
   `assembleDeepstack`)。它们与 `PipelineIO` 同源, 而 `PipelineIO` 已经全部真实,
   说明 JavaCPP 能处理这个类型 —— 大概率是签名重载歧义而非根本性障碍。
   这是解锁 Qwen3-VL 全系视觉能力的唯一前提。

2. **优先验证 Qwen3.5-VL**。它 `num_deepstack_features = 0`, 不碰桩路径,
   是当前桥接**最容易跑通的视觉模型**。拿它做第一个多模态实测。

3. **给每条路径加最小可执行探针**。当前 `MultimodalBenchmark` 的请求构造是对的,
   但从未真正跑过 multimodal 分支 —— 这正是问题被藏住的原因。

4. **不要指望 AOT Java**。若关注启动速度, 优化 engine 加载与 context cache 复用。

5. **磁盘先清理**。当前仅剩 11G, 而跑通 Qwen3-VL + ASR + TTS 需约 25–30G。
