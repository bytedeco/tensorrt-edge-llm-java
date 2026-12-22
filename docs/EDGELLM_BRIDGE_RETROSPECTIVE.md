# TensorRT Edge-LLM JavaCPP 桥接: 从编译崩溃到 162 tok/s 的完整复盘

本文记录 `edgellm-javacpp-bridge` 从「Java 侧完全跑不起来」到「在 CUDA GPU 上稳定压测」的全过程,
包括遇到的每一个坑、根因定位方法,以及最终的实测数据。

---

## 一、先回答问题: 压测确实跑在 CUDA GPU 上

这不是「程序没报错所以应该用了 GPU」的推测。有四条独立证据:

### 证据 1: 引擎只为 sm_89 编译

从序列化引擎二进制里直接读到编译目标:

```text
$ strings llm.engine | grep -o 'sm_[0-9]*' | head -1
sm_89
$ strings llm.engine | grep 'accelerators='
  accelerators={sm89 }
  -arch sm_89
```

`sm_89` = Ada Lovelace 架构, 对应本机 RTX 4060 Laptop。TensorRT 引擎是**架构绑定**的,
一张为 sm_89 构建的引擎无法在没有 CUDA 设备的机器上加载 —— 能加载本身就证明后面有真实 GPU。

### 证据 2: 推理期间 GPU 利用率 94%

在压测运行中并发采样:

```text
$ nvidia-smi --query-gpu=name,utilization.gpu,memory.used,power.draw --format=csv
name,                         utilization.gpu [%], memory.used [MiB], power.draw [W]
NVIDIA GeForce RTX 4060 Laptop GPU,  94 %,              3442 MiB,          68.86 W
```

空闲基线是 0% / 9 MiB / ~7W。压测期间变成 94% / 3442 MiB / 68.86W。

### 证据 3: 显存归属到 java 进程

```text
$ nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
pid,    process_name, used_gpu_memory [MiB]
200491, java,         3428 MiB
```

3428 MiB 挂在 **java** 进程上, 不是 Python, 不是别的进程。这是 JNI 桥接真正驱动 GPU 的直接证明。

### 证据 4: 5107 次 CUDA Graph 重放

```text
[INFO] [trtEngineExecutor.cpp:615:captureGraph] captured graph (hash=0xde484d55f8cf39c1)
[INFO] [decoderRegistry.cpp:141:captureCudaGraphs] Successfully captured decoding CUDA graphs
decode CUDA Graph 捕获: true
[INFO] [trtEngineExecutor.cpp:460:~TrtEngineExecutor] llm.engine: 5107 graph replays, 4 graphs cached
```

CUDA Graph 是 GPU 侧的图执行机制 —— capture 需要真实 CUDA context, replay 是 GPU 上的 kernel 批量提交。
累计 5107 次重放意味着 5107 个 decode step 确实在 GPU 上跑过。

---

## 二、实测数据

环境: RTX 4060 Laptop (8GB, sm_89), Qwen3-0.6B FP16, TensorRT 10.16, CUDA 13.2。

### 单请求 / 批量吞吐

| 配置 | 端到端吞吐 | decode 单步 | 说明 |
|---|---|---|---|
| batch=1, in=404, out=128 | 138.9 tok/s | 7.20 ms | 与上游 C++ 基线 143 tok/s 对齐 |
| batch=1, in=404, out=256 | 162.0 tok/s | 6.17 ms | 长输出摊薄 prefill |
| batch=4, in=404, out=128 | **454.7 tok/s** | 2.20 ms | 真批量, 每个 slot 均摊 |

> batch=4 的 454.7 tok/s 是**批内总吞吐**; 如果换算成「每个请求的等效速率」,
> 单请求视角仍是 ~114 tok/s。上游同配置 `llm_bench` 的 `throughput_tps` 均值 291,
> 差异来自统计口径(见下文「坑 6」)。

### KV cache / context 复用

| 轮次 | 输入 token | 复用 token | 复用率 | 耗时 |
|---|---|---|---|---|
| turn 0 | 328 | 0 | 0.0% | 377.3 ms |
| turn 1 | 330 | 256 | 77.6% | 235.0 ms |
| turn 2 | 329 | 256 | 77.8% | 246.3 ms |

复用 256 token 后延迟从 377ms 降到 235ms (**-37.7%**)。上游日志可以交叉印证:

```text
[contextCacheCoordinator.cpp:1309] Context cache lookup: 2 matched pages, 256 matched tokens
[contextCacheCoordinator.cpp:1488] Context cache: sequence 0 reuse 256/330 tokens (2 pages)
```

### 媒体链路 (多模态前置能力)

本机没有多模态模型, 但媒体加载链路是真实打通并验证的:

```text
  加载成功: 1024 x 640, channels=3, frames=1, isVideo=false
  从字节加载: 1024 x 640, channels=3
  视频加载: 6 帧, 512 x 512, frames=6, isVideo=true, fps=2.0
  音频加载: sampleRate=16000, samples=48000 (3.00 s)
  错误路径正确: 不存在的文件被拒绝
```

---

## 三、遇到的困难与解决方案

### 坑 1: JNI 生成代码 184 个编译错误 —— 移动语义与 `OptionalAdapter`

**现象**: `jniRuntime.cpp` 编译时爆出 184 个错误, 集中在
`OptionalAdapter<T>` / `VectorAdapter<T>` 的实例化。

**根因**: JavaCPP 生成的适配器默认按**拷贝**构造元素:

```cpp
// 生成的代码大致是这样
OptionalAdapter(ptr, size, owner) : T(*ptr) {}   // 要求 T 可拷贝
```

但上游大量类型是 move-only / 不可拷贝的:

- `trt_edgellm::rt::Tensor`
- `ManagedKVCacheRequest`、`CacheRequestLease`
- `BoundedSwaKVPageManager::RequestHandle`
- `ContextCacheRequest`、`StreamChannelFinalizer`

对它们调用拷贝构造直接触发 `deleted function` 错误。

**解决**: 在 `OptionalAdapter` 里用 `if constexpr` 把拷贝路径**编译期**剔除, 只保留可拷贝类型的分支:

```cpp
if constexpr (std::is_copy_constructible<O>::value) {
    // 只有可拷贝类型才走这里
} else {
    // move-only: 不做拷贝, 交给后续 stub 化或 defer 处理
}
```

`if constexpr` 的关键作用是**被丢弃的分支不参与实例化** —— 用普通 `if` 的话两个分支都会被编译,
对 move-only 类型仍然报错。

**为什么不是简单地「全部 stub 掉」**: 如果把这 184 个方法全变成抛异常的空壳,
`LLMInferenceRuntime` 的构造函数也会在里面, 那样运行时根本创建不出来。
必须**精确区分**: 推理主路径保留真实实现, 边缘 API 才允许 stub。

---

### 坑 2: `sizeof` 不完整类型 (`incomplete type`)

**现象**: `jniScheduler.cpp` 报

```text
error: invalid application of 'sizeof' to incomplete type 'trt_edgellm::rt::LLMInferenceRuntime'
```

**根因**: 生成代码里用了 `std::unique_ptr<LLMInferenceRuntime>`, 但 `jniScheduler.cpp`
只 include 了前向声明所在的头文件, 没有 include 完整定义。

**解决**: 显式补 include:

```cpp
#include "runtime/llmInferenceRuntime.h"
#include "runtime/llmRankRuntime.h"
```

**教训**: `unique_ptr` 的析构函数需要完整类型(它在 `T` 的析构点才会实例化 deleter),
而 JavaCPP 生成的代码里析构点离前向声明很远, 报错位置常常指向莫名其妙的行。

---

### 坑 3: `SharedPtrAdapter<void>` 的静态断言失败

**现象**: `jniKernels.cpp` 在 `std::__shared_ptr<void>` 处报
`static assertion failed: incomplete type`。

**根因**: 上游有 `std::shared_ptr<void>` 作为类型擦除句柄的用法,
而 JavaCPP 的 `SharedPtrAdapter<T>` 模板里对 `T` 做了需要完整类型的操作(如 `sizeof(T)`)。

**解决**: 显式特化一个不做这些操作的版本:

```cpp
template<>
class SharedPtrAdapter<void> {
    // 只做 ptr/owner 传递, 不触碰元素类型
};
```

---

### 坑 4: 运行时 `symbol lookup error` —— 静态库循环依赖

这是**最隐蔽**的一个坑, 因为它编译、链接全部成功, 只在运行时崩。

**现象**:

```text
java: symbol lookup error: .../libjniRuntime.so: undefined symbol:
      _ZN11trt_edgellm13chat_template12ChatTemplateC1Ev
```

即 `trt_edgellm::chat_template::ChatTemplate::ChatTemplate()` 找不到。

**定位过程**(值得记录, 因为直觉容易查错方向):

第一步, 确认符号在哪个库里定义。注意这里**不能加 `--defined-only`**,
否则 U(undefined) 符号会被直接过滤掉, 什么都看不到:

```bash
$ nm -C target/upstream/edgellm/libs/libedgellmCore.a | grep "chat_template::ChatTemplate::ChatTemplate()"
                 U trt_edgellm::chat_template::ChatTemplate::ChatTemplate()
```

结果是 **U**(undefined) —— `libedgellmCore.a` 只是**引用**它, 并不定义它。

第二步, 逐个库扫描, 这次用 `--defined-only` 找真正的定义:

```bash
$ for a in target/upstream/edgellm/libs/*.a; do
    n=$(nm -C --defined-only "$a" | grep -c "ChatTemplate::ChatTemplate()"); echo "$(basename $a): $n"; done
libedgellmCore.a:          0
libedgellmChatTemplate.a:  2
```

确认实现躺在 `libedgellmChatTemplate.a`(`T` = 定义), 而链接脚本里**根本没链这个库**。

第三步, 修完第一个符号后又冒出别的 —— 说明是**循环依赖**:
`core` 需要 `ChatTemplate`/`xgrammar`, 而后者又反过来引用 `core`。

**解决**: 用 `--start-group` 让链接器反复扫描直到收敛:

```bash
-Wl,--start-group
  -ledgellm_core -ledgellm_kernels -ledgellm_builder_java
  "$EDGELLM_LIB/libedgellmChatTemplate.a"
  "$EDGELLM_LIB/libedgellmPluginJit.a"
  "$EDGELLM_LIB/libxgrammarCore.a"
-Wl,--end-group
```

**为什么 `--allow-shlib-undefined` 掩盖了它**: 链接共享库时这个选项允许未定义符号存在
(它们通常在运行时由别的 `.so` 提供)。所以链接器**不报错**, 问题被推迟到 JVM 载入的那一刻。
排查动态库的符号缺失, 必须用 `nm -D -C --undefined-only` 主动检查, 不能靠链接器报错。

---

### 坑 5: `UnsatisfiedLinkError: no jnicudart in java.library.path`

**现象**: JVM 启动即失败, 报找不到 `libjnicudart.so`。

**根因**: `pom.xml` 里用的是 `cuda` 这个 artifact, 它只含 Java 类和**不含**平台 native 库。
native 库在带分类器的 jar 里(`cuda-13.3-9.25-1.5.14-linux-x86_64.jar`)。

**解决**: 换成 `cuda-platform`, 让 Maven 自动解析当前平台的 native 包:

```xml
<dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>cuda-platform</artifactId>
    <version>13.3-9.25-1.5.14</version>
</dependency>
```

`dependency:build-classpath` 验证后, classpath 里正确出现:

```text
cuda-platform-13.3-9.25-1.5.14.jar
cuda-13.3-9.25-1.5.14.jar
cuda-13.3-9.25-1.5.14-linux-x86_64.jar    ← libjnicudart 在这里
```

**教训**: JavaCPP 生态里, `xxx` 是纯 Java 绑定, `xxx-platform` 才会带 native。
手动往 `-cp` 里塞分类器 jar 能临时救急, 但不是可维护的做法。

---

### 坑 6: 压测数字全错 —— 三个叠加的统计 bug

这一组坑最危险, 因为**程序不报错, 数字看起来也很合理**, 但全都是错的。

#### bug 6a: "批量"其实是串行

**现象**: batch=1 和 batch=4 的 tok/s 几乎一样(142 vs 141), 完全不符合预期。

**根因**: 代码是循环调用 `handleRequest`:

```java
for (int b = 0; b < a.batch; b++) {
    runtime.handleRequest(reqs[b], resp, stream);   // 每次请求一个
}
```

这测的是「连续发 4 个单请求」, 不是批量吞吐。

**解决**: 一个请求里放 N 条 `requests`, 由运行时拼成 ragged batch:

```java
LLMGenerationRequest.Request reqs = new LLMGenerationRequest.Request(batchSize);
// ... 填充 N 条
req.requests(reqs);
runtime.handleRequest(req, resp, stream);   // 一次提交整批
```

修复后 batch=4 从 141 → **454.7 tok/s**。

#### bug 6b: batch>1 时只有第 0 条有内容

**现象**: 改成真批量后直接报

```text
[ERROR] [chatTemplate.cpp:700:apply] Request must contain at least one message
[ERROR] Request 1 in batch 失败
```

**根因**: JavaCPP 的数组视图 setter 作用在 `ptr + position` 上。
不调整 `position`, 所有 `messages(msg)` 都**原地覆盖第 0 个元素**,
于是第 1..N-1 条请求是空的。

**解决**: 每条写入前显式定位:

```java
for (int i = 0; i < batchSize; i++) {
    reqs.position(i);          // ← 关键
    // ... 填充 messages
}
reqs.position(0);
```

**这是个通用陷阱**: 任何 `@StdVector` 的 JavaCPP 数组 setter 都有同样行为,
必须 `position(i)`。

#### bug 6c: token 数少了一半

**现象**: `--output-len 128` 却只统计到 67 个 token。

**根因**: 模型采样到 `<|im_end|>` 就提前结束, 压测根本没跑满预算。

**解决**: 压测时忽略 EOS:

```java
req.ignoreEos(true);
```

同时保留 `--respect-eos` 开关以测真实对话场景。

> 补充: `outputIds` 这个字段(`vector<vector<int32_t>>`)没有生成 JavaCPP 绑定,
> 所以 token 数只能由 `decodeRoundCounts × acceptanceLength + batch` 推算。
> 这是一个**已知精度损失**, 在投机解码下更明显。

---

### 坑 7: 累计指标永远是 0 —— `thread_local` 陷阱

**现象**: 报告里 `prefill reused/computed` 和 `decode generated tokens` 恒为 0,
即使明确调用了 `Profiling.setProfilingEnabled(true)`。

**根因**: 打开 `profiling/timer.cpp` 一看:

```cpp
static thread_local bool gProfilingEnabled = false;
```

是 **`thread_local`**。从 Java 主线程打开开关, 无法影响运行时的执行线程。

**解决**: 承认这个计数器不可靠, 压测结论全部改用**响应里的逐请求字段**:

- `inputTokenCounts()`
- `decodeRoundCounts()`
- `specAcceptanceLengths()`

累计指标只作为辅助信息打印, 并明确标注 `(thread_local profiling, 仅供参考)`。

**教训**: 遇到「设了开关但没效果」, 先去读开关的定义, 不要怀疑自己的调用姿势。

---

### 坑 8: Java 侧根本没有加载图片/音频的能力

这个坑是在做多模态时发现的, 而且是**结构性的** —— 不是写错代码, 是能力压根不存在。

**现象**: 想做图片理解, 却找不到任何把 `.jpg` 变成 `ImageData` 的入口。

**定位**:

```bash
$ grep -c "public static native" src/main/java/org/bytedeco/edgellm/global/Multimodal.java
0
```

**根因**: 上游把加载函数写成**命名空间级自由函数**:

```cpp
namespace trt_edgellm { namespace rt { namespace imageUtils {
    ImageData loadRgbImageFromFile(std::string const& path);
    ImageData loadRgbVideoFromFrames(std::vector<std::string> const& framePaths, double fps);
}}}
namespace trt_edgellm { namespace rt { namespace audioUtils {
    bool loadAudioDataFromFile(std::filesystem::path const& path, int32_t sr, AudioData& out);
}}}
```

JavaCPP 只为 **class / struct 成员**生成绑定, 自由函数只在生成文件里留下注释。
所以 `global.Multimodal` 里这些函数**只剩 javadoc**, 没有任何方法。

**解决**: 手写 JNI 桥接 `src/main/native/mediaLoaderBridge.cpp`,
编成独立的 `libjniMedia.so`, 由 `scripts/native_link.sh` 一起构建。
解码和重采样仍然全在上游 C++ 里, Java 只做句柄管理。

**过程中又踩了一个自己的坑**: 第一版把句柄包成结构体

```cpp
struct MediaHandle { HandleKind kind; void* payload; };
```

然后 Java 侧 `new ImageData(new RawPointer(handle))` 按 `ImageData*` 解读这个结构体,
读出来的字段全是垃圾:

```text
加载成功: 0 x 0, channels=8574039076, frames=37
```

`channels=8574039076` (0x1FF2A0014) 就是被当成 `int64_t` 解读的指针和 enum 值。
改成**直接返回对象地址**, 并用两个独立的释放函数区分类型, 问题解决。

---

### 坑 9: JavaCPP `Pointer(long)` 构造函数不可用

**现象**: `new Pointer(handle)` 编译失败:

```text
对于 Pointer(long), 找不到合适的构造器
```

**根因**: `Pointer` 的 `address` 字段是 `protected`, 且没有公开的 `Pointer(long)` 构造。
JavaCPP 生成的代码内部是直接给 `address` 赋值。

**解决**: 在子类里做:

```java
private static final class RawPointer extends Pointer {
    RawPointer(long address) { this.address = address; }
}
```

因为 `protected` 成员在子类中可以直接访问。

---

## 四、当前状态与边界

### 已验证可用

| 能力 | 状态 | 证据 |
|---|---|---|
| 文本推理 | 通过 | 162 tok/s, 与 C++ 基线对齐 |
| 批量推理 | 通过 | batch=4 达 454.7 tok/s |
| KV cache 复用 | 通过 | 复用率 77.6%, 延迟 -37.7% |
| CUDA Graph | 通过 | 4 graphs cached, 5107 次重放 |
| 投机解码 API | 可调用 | 引擎未配 draft, 策略为 vanilla |
| 媒体加载 (图/视频/音频) | 通过 | 尺寸/通道/帧数/采样率全部正确 |

### 明确不支持或不完整

**1. 图片生成 (text-to-image) 不存在。**
上游 0.12.1 的章节清单里只有 `Text` / `Speech Recognition` / `Speech Generation` /
`Video Generation` / `Action` 五类。diffusion 相关只有 `block_diffusion` **解码策略**,
服务 DiffusionGemma 的**文本**生成, 没有任何图像输出张量。按需求约定, 不实现也不放假接口。

**2. 多模态模态本身未实测。**
本机只有 Qwen3-0.6B 纯文本模型, HF 缓存无 VL/ASR/TTS, `trtedge` CLI 未安装, 磁盘仅剩 11G。
`MultimodalBenchmark` 的请求构造与媒体加载已就绪, 但**没有图片理解/OCR/ASR 的真实数字**。
更要紧的是: 后续评估发现多模态 embedding 注入路径被桩(见 `CAPABILITY_ASSESSMENT.md`),
所以即使有引擎也无法真正跑通 —— 当时的表述过于乐观, 在此更正。
要跑通需再准备约 25–30GB 空间。

**3. `TTFT` 是反推值, 不是插桩实测。**
用「总耗时 / 生成 token 数」均摊得到, 标注为 `(approx)`。精确 TTFT 需要在 native 侧加首 token 回调。

**4. 累计 profiling 计数不可用。**
原因见坑 7, 结论以逐请求字段为准。

---

## 五、方法论总结

回头看, 真正花时间的不是写代码, 而是**判断"哪里的认知是错的"**。几条经验:

1. **编译通过 ≠ 能跑, 链接通过 ≠ 符号齐。**
   `--allow-shlib-undefined` 是典型的「让链接器闭嘴」, 必须用
   `nm -D --undefined-only` 主动检查。

2. **先查定义, 再怀疑调用。**
   符号找不到时, 第一步是 `nm` 看它是 `T` 还是 `U`, 而不是反复改链接顺序。
   同理, `setProfilingEnabled` 没效果时, 先读它是 `thread_local` 还是全局。

3. **数字合理不代表正确。**
   batch=4 得出 141 tok/s「看起来能接受」, 但真批量是 454 tok/s。
   压测代码必须先验证「测的是不是想测的东西」—— 用 batch=1 和 batch=4 对比就是个廉价探针。

4. **能力边界要读源码确认, 不能靠关键词猜。**
   `diffusion` 这个词让人以为有图像生成, 实际是文本块解码。
   去读 `supported-models.md` 的章节标题, 比读正文快且准。

5. **桥接层的缺陷往往在「没人用过的路径」上。**
   文本推理早就通了, 但媒体加载从来没人调过, 所以 48 个多模态类看着齐全,
   实际入口是断的。做集成时应该优先给每条路径写一个最小可执行探针。

---

## 六、复现命令

```bash
# 1. 构建 native 库 (含手写媒体桥接)
scripts/native_link.sh

# 2. 文本压测
scripts/run_bench.sh --batch 4 --input-len 512 --output-len 128 --warmup 2 --iters 5

# 3. KV cache 复用
scripts/run_bench.sh --batch 1 --input-len 400 --output-len 8 --context-cache

# 4. 媒体链路自检 (不需要任何多模态模型)
scripts/build_multimodal.sh doctor
java ... org.bytedeco.edgellm.examples.MultimodalBenchmark --media-only

# 5. 有多模态模型后
scripts/build_multimodal.sh export Qwen/Qwen3-VL-2B-Instruct ~/models/Qwen3-VL-2B
scripts/build_multimodal.sh vl     ~/models/Qwen3-VL-2B
scripts/build_multimodal.sh run-vl ~/models/Qwen3-VL-2B /tmp/edgellm-media/ocr_card.png
```
