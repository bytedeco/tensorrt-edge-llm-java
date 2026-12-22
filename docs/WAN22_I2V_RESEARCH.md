# 2026 文生图/图生视频模型调研与 Edge-LLM 能力边界

日期：2026-12-14

## 1. 调研结论：8GB 显存可用候选

| 模型 | 发布 | 能力 | 量化 | 显存 |
|---|---|---|---|---|
| FLUX.2 klein 4B | 2026-01 | 文生图 (DiT) | GGUF Q4_K_M 2.6GB | 6–7GB |
| FLUX 3 Klein 5.6B | 2026-10 | 文生图 | FP8 5.6GB / INT8 | 8GB 勉强 |
| Z-Image-Turbo 6B | 2025-11/2026-01 | 文生图 | FP8/Q8 | 8GB 约 30s/张 |
| Wan2.2-TI2V-5B | 2025-07（2026 量化更新） | 文+图生视频 | GGUF Q4_K_M 3.43GB | 7–8GB |
| Janus-Pro-1B | 2025-01（2026 量化） | 自回归图文生成 | GGUF Q4 1.1GB | ~3GB |

下载源：
- HF 中国镜像：`https://hf-mirror.com/<repo>`
- ModelScope：`https://www.modelscope.cn/models/<repo>`

本项目选定：**Wan2.2-TI2V-5B Q4_K_M**（QuantStack GGUF + ComfyUI-GGUF），理由：唯一同时支持文生视频/图生视频且 TensorRT-LLM VisualGen 官方列出的轻量级模型，8GB 可运行。

## 2. Edge-LLM builder 能力边界（关键）

**结论：现有 builder 无法构建 Wan/FLUX 类扩散 engine。**

- `LLMBuilder` / `VisualBuilder` / `AudioBuilder` / `ActionBuilder` / `SafetyLLMBuilder` 只是 C++ CLI 的 JNI 绑定，输入为**已导出的 ONNX 目录**，不是 HF safetensors/GGUF。
- 上游 Edge-LLM 0.12.1 支持白名单理解型 VLM（Qwen2/2.5/3-VL、Gemma4、Phi4MM、InternVL、Nemotron-Omni 等），**没有文生图输出路径**。
- 唯一视频生成相关是 MiniMax-H3 的 `TextEncoderStage → DenoiserStage → VideoDecoderStage` stage graph，是**文生视频**且无首帧图片条件，未验证。
- KV cache、投机解码、CUDA graph、guided decoding 全部是**自回归文本 decode** 路径的能力，对扩散去噪无意义。

## 3. 实际采用方案

Wan GGUF 是 ComfyUI-GGUF 格式，JavaCPP PyTorch 无法直接加载，因此构建 engine 这一步不可能。改用：

1. ComfyUI + ComfyUI-GGUF 作为推理后端（GGUF UNet + umt5 int8 文本编码 + clip_vision + Wan2.2 VAE）。
2. 纯 Java `Wan22I2VBenchmark` 通过 HTTP `/prompt` API 提交 I2V 工作流，4/8 并发，统计延迟/成功率/吞吐/显存。
3. 代码位置：`src/main/java/org/bytedeco/edgellm/examples/Wan22I2VBenchmark.java`。

## 4. 下载与构建状态（2026-12-14）

- Wan2.2-TI2V-5B-Q4_K_M.gguf 3.43GB ✅（ModelScope QuantStack）
- umt5_xxl_int8_convrot.safetensors 5.69GB ✅
- wan2.2_vae.safetensors 1.41GB ✅
- clip_vision_h.safetensors 1.26GB ✅
- ComfyUI 0.48.0 + ComfyUI-GGUF + comfy-kitchen/aimdo ✅
- Java 示例 `Wan22I2VBenchmark.java` 编译通过 ✅
- CUDA 实测：RTX 4060 Laptop 8GB，GPU 利用率峰值 81%，显存峰值 6.5GB ✅

## 5. 压测结果（真实实测，RTX 4060 Laptop 8GB）

| 配置 | 请求数 | 成功 | 总耗时 | 平均延迟 | P50 | P95 | 吞吐 | 显存 |
|---|---|---|---|---|---|---|---|---|
| 4 并发，256×256，9帧，4 steps | 8 | 8/8 | 104.44s | 42.94s | 49.17s | 55.27s | 4.596 videos/min | ~4.5GB |
| 8 并发，320×576，17帧，8 steps | 8 | 8/8 | 455.13s | 257.07s | 229.64s | 455.12s | 1.055 videos/min | ~4.5GB |

输出为真实动画 WEBP（9/17 帧，已用 PIL 验证帧数）。

注：8 并发更慢是因为 GPU 串行排队且参数提升（分辨率×帧数×steps 增加约 8 倍计算量），
说明在这张 8GB 卡上 Wan2.2-TI2V-5B Q4_K_M 的并发并不会提升吞吐，反而因显存受限导致 offload 与上下文切换开销。
建议生产使用 4 并发、低 steps（4-8）、480p 以下分辨率。

KV cache / 投机解码 / attention 插件是 Edge-LLM 自回归文本路径能力，对扩散视频生成不适用；
本压测使用 ComfyUI-GGUF 的 lowvram 动态权重加载 + FP16 attention 作为加速路径。
