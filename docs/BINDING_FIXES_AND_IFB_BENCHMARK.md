# 绑定层缺陷修复与真·在途批处理 (in-flight batching) 压测报告

- 日期：2026-12-12 / 13
- 硬件：NVIDIA GeForce RTX 4060 Laptop GPU（SM 86，8 GB）
- 模型：Qwen3-0.6B，engine 目录 `/home/muller/qwen3_0.6b_edge_engine`，引擎 `max_batch=4`
- 版本：TensorRT Edge-LLM 0.12.1 + JavaCPP 1.5.14

---

## 一、结论速览

| 指标 | 并发 1（静态单流） | 并发 6（在途批处理） | 提升 |
|---|---|---|---|
| 请求吞吐 | 1.48 req/s | **5.69 req/s** | **3.84×** |
| 输出吞吐 | 147.5 tok/s | **566.6 tok/s** | **3.84×** |
| 综合吞吐（in+out） | — | **765.5 tok/s** | — |
| 成功率 | 200/200 | **200/200** | — |
| 步内平均并发度 | 1.00 / 4 | **3.62 / 4** | 设备接近打满 |
| 在途并入次数 | 0 | **199** | IFB 生效的直接证据 |

> 两次运行的 `EngineMetrics.stepTokens` 完全一致（均为 19909），口径可比。

延迟（并发 6，200 条 × 64 tok）：

| 指标 | p50 | p90 | p99 |
|---|---|---|---|
| 单请求 E2E | 728 ms | 1389 ms | 1396 ms |
| TTFT（排队 + prefill） | 40 ms | 705 ms | 711 ms |
| 调度排队 | 22 ms | 686 ms | 691 ms |

---

## 二、修复的绑定层缺陷

本节列出全部已定位并修复的缺陷，每条都说明**根因**与**验证方式**。

### 缺陷 1（致命）：`RequestEngine` 的 `EngineConfig` 根本无法传入 → SIGSEGV

**现象**

```text
SIGSEGV in DecoderRegistry::select(this=0x...)
si_addr: 0x0000000a0000002a        // 0x0a 是 '\n', 典型堆踩踏
```

每次向 `RequestEngine.submit()` 提交第二条以上请求，actor 线程即在 `DecoderRegistry::select` 崩溃。

**根因**

上游签名带默认实参：

```cpp
RequestEngine(std::unique_ptr<LLMInferenceRuntime> runtime,
              cudaStream_t stream,
              EngineConfig config = {});      // <== 默认值
```

JavaCPP 对**带默认实参**的形参只为“省略该实参”的调用形式生成 JNI 入口。于是生成的 `jniScheduler.cpp` 里只有：

```cpp
new RequestEngine(adapter0, (cudaStream_t)ptr1);   // config 被硬编码成 {}
```

而 `EngineConfig` 的默认值是：

```cpp
int32_t maxBatchSize{1};
```

Java 侧无论怎么写 `cfg.maxBatchSize(4)` 都进不去 —— 引擎永远以 `maxBatchSize = 1` 起步。而 KV page 表与驻留槽位是按 `maxBatchSize` **一次性切分**的：

```cpp
// runtimeSession.cpp
for (int32_t slot = 0; slot < cacheManager->getConfig().maxBatchSize; ++slot)
```

只有 1 个槽，第二条序列在 step 边界被并入时就越界改写相邻堆内存 —— 表现为 `DecoderRegistry::select` 里的野指针崩溃。**这是一个“配置静默丢失”型缺陷，报错位置离根因极远。**

**修复**

在 `RequestEngine.java` 显式声明三参 `native allocate`：

```java
public RequestEngine(@UniquePtr LLMInferenceRuntime runtime,
                     @Cast("cudaStream_t") Pointer stream,
                     @ByVal EngineConfig config) {
    super((Pointer)null); allocate(runtime, stream, config);
}
private native void allocate(@UniquePtr LLMInferenceRuntime runtime,
                             @Cast("cudaStream_t") Pointer stream,
                             @ByVal EngineConfig config);
```

JavaCPP 据此生成完整签名：

```cpp
new RequestEngine(adapter0, (cudaStream_t)ptr1, *ptr2);
```

**验证**：`engine.submit()` 不再崩溃，`EngineMetrics.admittedMidFlight() = 199`。

---

### 缺陷 2：`unique_ptr` 所有权移交后 Java 侧重复析构

`RequestEngine` 的构造把 `LLMInferenceRuntime` 以 `std::unique_ptr` 接管。若 Java 侧不放手，GC 时会对 engine 正在使用的 runtime 再析构一次。

**修复**：移交后立刻 `runtime.deallocate(false)` —— 把 holder 从 GC 队列摘掉但不调析构器。

```java
engine = new RequestEngine(runtime, stream, config);
runtime.deallocate(false);   // 所有权已交给 engine 的 unique_ptr
runtime = null;
```

---

### 缺陷 3：`StreamChannel.waitPop` 因 `std::chrono` 未映射而被打桩

**现象**

```text
UnsupportedOperationException: JavaCPP binding not supported by this build:
    Java_org_bytedeco_edgellm_runtime_StreamChannel_waitPop
```

任何流式消费（逐 token 读取）立刻抛异常。

**根因**

`BaseTypeMap` 里写了 `.put(new Info("std::chrono").skip())`，于是 `waitPop(std::chrono::milliseconds)` 的实参被当成 `jint` 直接传入：

```cpp
ptr->waitPop(arg0);          // jint -> std::chrono::milliseconds 无法隐式转换
```

`std::chrono::milliseconds` 的构造函数是 **explicit** 的，编译失败后该函数被 `stub_broken_jni.py` 打成抛异常的空壳。

**修复**（两处）

1. `BaseTypeMap` 补上显式映射：

```java
.put(new Info("std::chrono::milliseconds").cast().valueTypes("int")
        .pointerTypes("@Cast(\"std::chrono::milliseconds\") int*"))
```

2. 把 `StreamChannel.waitPop/tryPop/isFinished/isCancelled` 加入 `stub_broken_jni.py` 的 `KEEP` 列表 —— 以后再编译不过会**直接报错**，而不是静默打桩。

`postprocess_generated.py` 里同时对生成的实参加上显式构造（幂等）：

```cpp
ptr->waitPop(std::chrono::milliseconds(arg0))
```

---

### 缺陷 4：空宏 `EDGELLM_RNG_HD` 被当成 int 常量 → 整个 runtime 包无法加载

**现象**

```text
ExceptionInInitializerError
Caused by: UnsupportedOperationException: JavaCPP binding not supported by this build:
    Java_org_bytedeco_edgellm_global_Runtime_EDGELLM_1RNG_1HD
    at org.bytedeco.edgellm.global.Runtime.<clinit>
    at org.bytedeco.edgellm.runtime.DeploymentOptions.<clinit>
```

连 `DeploymentOptions` 都加载不了 —— **任何**使用 runtime 包的代码全部失效。

**根因**

```cpp
#define EDGELLM_RNG_HD __host__ __device__    // 非 CUDA 编译时为空
```

JavaCPP 把它误判为可取地址的整数常量，生成了：

```java
public static native @MemberGetter int EDGELLM_RNG_HD();
public static final int EDGELLM_RNG_HD = EDGELLM_RNG_HD();
```

C++ 侧不存在这个符号 → 编译失败 → 被打桩 → 静态初始化抛异常。

**修复**：`postprocess_generated.py` 里内联成 `0`（该宏是纯编译期限定符，无运行时含义）。

---

### 缺陷 5：`outputIds`（`vector<vector<int32_t>>`）完全没有生成绑定

`LLMGenerationResponse.outputIds` 是**按 token 计数**的权威字段，但 JavaCPP 因为内层 vector 没有独立类型而**整体跳过**，连字段都不生成。

**影响**：压测无法从响应里统计输出 token 数。

**规避**：改用 `StreamChannel` 的 `StreamChunk::tokenIds`（每步的 delta token）累加，这是**更精确**的口径（含 speculative decoding 的多 token 增量）。

---

### 缺陷 6：`FinishReason` 等 scoped enum 无绑定

`StreamChunk::reason()`、`RequestEngine::shutdown(ShutdownMode)` 等接口因 scoped enum 未映射而整体缺失。

**规避**：压测不依赖 `reason()`，用 `tokenIds` 与 `finished()` 判定终止。

---

## 三、真·在途批处理是怎么实现的

### 为什么必须用 `scheduler::RequestEngine`

引擎构建时 `max_batch=4`。单次 forward 塞不进第 5 条序列 —— `llmRankRuntime::validateRequestConfig()` 会硬拒绝：

```text
Requested batch size 6 exceeds maximum supported batch size 4
```

`RequestEngine` 提供的正是打破这个限制的机制：

1. 调用方从**任意线程** `submit()`，不阻塞；
2. 引擎内一个 actor 线程独占 runtime，在**每步（step）边界**把新到的请求并入正在跑的批次，最多 `maxBatchSize` 条同时驻留；
3. 任一序列结束腾出的 slot **立即**被队列里的下一条补上 —— 不必等整批跑完。

于是对外可维持任意多条在途请求（本次 6 条），而设备侧始终按能力满载 4 路。

### 关键前置条件

```java
// 在途批处理的前提: KV 存储在加载执行器之前就按 slot 分好,
// 否则请求无法在 step 边界中途并入正在跑的批次。
options.requiresSeatedAdmission(true);

// CUDA Graph 必须在移交给 engine 之前捕获:
// 之后只有 actor 线程能碰 runtime, 而 actor 没有"首次请求前"的钩子。
boolean captured = runtime.captureDecodingCUDAGraph(stream);

EngineConfig config = new EngineConfig();
config.maxBatchSize(engineMaxBatch);      // 必须 = 引擎构建时的 batch
config.maxPendingRequests(256);
config.commandQueueCapacity(256);
```

### IFB 生效的直接证据

```text
提交/接纳     : submitted=204, completed=204, failed=0, refused=0
在途并入次数  : 199  <== 真·in-flight batching 生效
累计步内序列数: 13056 (maxBatchSize=4)
步内平均并发度: 3.62 / 4
```

`EngineMetrics.admittedMidFlight()` = 199 表示 **200 条请求里有 199 条是在会话运行期间被中途并入的**，而不是“攒满一批再发”。这是静态批处理无法产生的数字。

---

## 四、构建与打包

### 职责划分

| 环节 | 负责方 |
|---|---|
| 生成绑定 | `javacpp:parse`（`javacpp.parser.skip=true` 时跳过） |
| 修正生成缺陷 | `scripts/postprocess_generated.py`（幂等） |
| 打桩无法编译的函数 | `scripts/stub_broken_jni.py`（`KEEP` 列表保护主路径） |
| 编译链接 native | `scripts/native_link.sh` |
| 打 jar | `mvn install -Djavacpp.compiler.skip=true` |

> **注意**：`mvn install` 默认会经过 `process-classes` 重新生成 `.cpp` 并重编译全部 native 库。若已用 `native_link.sh` 构建并验证过，打 jar 时应加 `-Djavacpp.compiler.skip=true`，避免重编译冲掉已验证产物。

### jar 布局（已校验）

```text
tensorrt-edge-llm-0.12.1-1.5.14.jar                        # Java 胶水层, 0 个 .so
tensorrt-edge-llm-0.12.1-1.5.14-linux-x86_64.jar          # native 库, 平铺
  org/bytedeco/edgellm/libjniScheduler.so
  org/bytedeco/edgellm/libjniRuntime.so
  ...
```

平台信息由 classifier 表达，不再重复写进包路径（无 `linux-x86_64/` 子目录）。

### 冷启动校验

清空 `~/.javacpp/cache` 后重跑 200 条压测，一次通过：

```bash
rm -rf ~/.javacpp/cache/tensorrt-edge-llm*
java -cp "tensorrt-edge-llm-0.12.1-1.5.14.jar:\
tensorrt-edge-llm-0.12.1-1.5.14-linux-x86_64.jar:javacpp:...:cuda:..." \
  org.bytedeco.edgellm.examples.Conversation200Benchmark \
  --engine /home/muller/qwen3_0.6b_edge_engine \
  --requests 200 --concurrency 6 --max-new-tokens 64
```

> **必须同时把 native classifier jar 放进 classpath**。只放主 jar 会报
> `no jniCommon in java.library.path` —— JavaCPP 需要从 native jar 里解压 `.so` 到缓存。

---

## 五、复现命令

```bash
# 并发 1 基线
java ... Conversation200Benchmark --engine <dir> --requests 200 --concurrency 1 --max-new-tokens 64

# 并发 6 (in-flight batching)
java ... Conversation200Benchmark --engine <dir> --requests 200 --concurrency 6 --max-new-tokens 64
```

## 六、遗留项（不影响本次压测）

| 项 | 说明 |
|---|---|
| `outputIds` 绑定 | `vector<vector<int32_t>>` 需 JavaCPP 具名别名，当前用 `StreamChunk.tokenIds` 替代，口径更精确 |
| `FinishReason` / `ShutdownMode` 等 scoped enum | 未映射，`shutdown()` 走析构（上游析构即 join actor） |
| `libjniAction.so` | `jniAction.cpp` 仍有编译错误（`ActionKvBatchView` 引用成员等），action 引擎路径不可用；其余 11 个库正常 |
