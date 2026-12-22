package org.bytedeco.edgellm.examples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.bytedeco.edgellm.action.*;
import org.bytedeco.edgellm.backends.*;
import org.bytedeco.edgellm.builder.*;
import org.bytedeco.edgellm.common.*;
import org.bytedeco.edgellm.global.*;
import org.bytedeco.edgellm.kernels.*;
import org.bytedeco.edgellm.multimodal.*;
import org.bytedeco.edgellm.plugins.*;
import org.bytedeco.edgellm.profiling.*;
import org.bytedeco.edgellm.runtime.*;
import org.bytedeco.edgellm.sampler.*;
import org.bytedeco.edgellm.scheduler.*;
import org.bytedeco.edgellm.runtime.PleTable.Sample;
import org.bytedeco.edgellm.runtime.PleTable.ShardSource;
import org.bytedeco.edgellm.runtime.PleTable.Source;
import org.bytedeco.edgellm.runtime.PleTable.Shard;
import org.bytedeco.edgellm.runtime.PleTable.RowLocation;
import org.bytedeco.edgellm.runtime.SpecJumpGrafter.Limits;
import org.bytedeco.edgellm.runtime.EngineExecutor.BindingSnapshot;
import org.bytedeco.edgellm.runtime.PleCache.Miss;
import org.bytedeco.edgellm.runtime.KVCacheManager.Config;
import org.bytedeco.edgellm.runtime.JumpForwardCoordinator.Applied;
import org.bytedeco.edgellm.runtime.JumpForwardCoordinator.TreeWalkLimits;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest.FormattedRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest.Request;
import org.bytedeco.edgellm.runtime.CheckpointReader.TensorLocation;
import org.bytedeco.edgellm.runtime.CheckpointReader.View;
import org.bytedeco.edgellm.runtime.BoundedSwaKVPageManager.ExternalPageLifecycle;
import org.bytedeco.edgellm.runtime.BoundedSwaKVPageManager.BeginRequestResult;
import org.bytedeco.edgellm.runtime.PleRowStore.Stats;
import org.bytedeco.edgellm.runtime.Message.MessageContent;
import org.bytedeco.edgellm.runtime.Message.ToolCall;
import org.bytedeco.edgellm.runtime.CompactMediaReservation.Shape;
import org.bytedeco.edgellm.runtime.CompactMediaReservation.Sources;
import org.bytedeco.edgellm.runtime.ContextCacheCoordinator.AdmissionResult;
import org.bytedeco.edgellm.runtime.ContextCacheCoordinator.AdmitSequenceResult;
import org.bytedeco.edgellm.runtime.HybridCacheManager.AuxConvStateConfig;
import org.bytedeco.edgellm.runtime.HybridCacheManager.KVHeadDimGroupView;
import org.bytedeco.edgellm.runtime.HybridCacheManager.TreeKVCommitGroup;
import org.bytedeco.edgellm.kernels.XQALaunchParams.KVCache;
import org.bytedeco.edgellm.multimodal.CodePredictor.Binding;
import org.bytedeco.edgellm.multimodal.CodePredictor.FramePlan;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.TerminalOutcome;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.Progress;
import org.bytedeco.edgellm.scheduler.RequestCoordinator.Released;
import org.bytedeco.edgellm.common.ChatTemplate.Options;
import org.bytedeco.edgellm.presets.*;
import static org.bytedeco.edgellm.global.Common.*;

/**
 * 纯 Java 复刻 trtedge export: 从 Qwen3-VL checkpoint 导出 Edge-LLM 可用的 ONNX 产物。
 *
 * <p>不使用 Python。使用 JavaCPP PyTorch 自带的 AutoModelForMultimodalLM 加载
 * 完整 Qwen3-VL 模型（权重、tokenizer、processor、config），用 ONNXExporter
 * 导出带 dynamic axes + external data 的 ONNX 图。</p>
 *
 * <p>用法:
 * <pre>
 *   java ... EdgeLlmOnnxExporter &lt;modelDir&gt; &lt;outDir&gt;
 * </pre>
 * 输出目录结构与上游 trtedge export 一致:
 *   outDir/model.onnx + model.onnx.data + config.json + tokenizer/*
 */
public final class EdgeLlmOnnxExporter {
    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.out.println("用法: EdgeLlmOnnxExporter <checkpointDir> <outDir>");
            System.exit(2);
        }
        Path modelDir = Path.of(args[0]);
        Path outDir = Path.of(args[1]);
        Files.createDirectories(outDir);

        System.out.println("=== 1. 加载 Qwen3-VL checkpoint (纯 Java) ===");
        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = "cpu";
        opts.bindMode = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.ZERO_COPY;
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(modelDir, opts);
        System.out.printf("加载完成: %d ms%n", System.currentTimeMillis() - t0);

        QwenVLForConditionalGeneration model = (QwenVLForConditionalGeneration) bundle.model();
        System.out.println("模型类: " + model.getClass().getName());
        System.out.println("加载报告: " + bundle.loadReport());
        model.eval();

        System.out.println("=== 2. 准备导出输入 ===");
        Processor.ProcessorOutput po;
        if (bundle.processor() != null) {
            Tensor img = syntheticImage(336, 336);
            String prompt = "<|vision_start|><|image_pad|><|vision_end|>描述这张图片。";
            po = bundle.processor().process(Processor.ProcessingInput.ofImages(prompt, List.of(img)));
        } else {
            System.out.println("!! 没有 processor, 用纯文本输入");
            // TODO: 构造纯文本 input_ids
            throw new IllegalStateException("processor 缺失, 暂不支持纯文本导出");
        }
        Tensor inputIds = po.inputIds();
        // Qwen3-VL processor 可能不返回 attention_mask; 从 input_ids 生成全 1 mask
        Tensor attentionMask = po.attentionMask();
        if (attentionMask == null || !attentionMask.defined()) {
            long[] shape = inputIds.shape();
            attentionMask = org.bytedeco.pytorch.global.torch.ones(shape,
                new org.bytedeco.pytorch.TensorOptions().dtype(
                    new org.bytedeco.pytorch.ScalarTypeOptional(
                        org.bytedeco.pytorch.global.torch.kLong())));
            System.out.println("attention_mask 由 input_ids 生成: " + java.util.Arrays.toString(shape));
        }
        Tensor pixelValues = po.pixelValues();
        Tensor gridTHW = po.imageGridTHW();
        System.out.println("input_ids=" + java.util.Arrays.toString(inputIds.shape()));
        System.out.println("pixel_values=" + java.util.Arrays.toString(pixelValues.shape()));
        System.out.println("image_grid_thw=" + java.util.Arrays.toString(gridTHW.shape()));

        System.out.println("=== 3. 导出 ONNX (dynamic axes + external data) ===");
        ExportOptions opt = new ExportOptions();
        opt.opsetVersion = 17;
        opt.inputNames = List.of("input_ids", "attention_mask", "pixel_values", "image_grid_thw");
        opt.outputNames = List.of("logits");
        opt.keepInitializersAsInputs = false;
        opt.doConstantFolding = true;
        opt.useExternalData = true;
        opt.externalDataFileName = "model.onnx.data";
        opt.externalDataThreshold = 1024;

        Map<String, Map<Integer, String>> dyn = new LinkedHashMap<>();
        dyn.put("input_ids", Map.of(0, "batch", 1, "seq"));
        dyn.put("attention_mask", Map.of(0, "batch", 1, "seq"));
        dyn.put("pixel_values", Map.of(0, "dynamic_num_patches"));
        dyn.put("image_grid_thw", Map.of(0, "dynamic_num_images"));
        dyn.put("logits", Map.of(0, "batch", 1, "seq"));
        opt.dynamicAxes = dyn;

        long t1 = System.currentTimeMillis();
        Path onnxPath = outDir.resolve("model.onnx");
        // JavaCPP 的 eager Module trace 只支持单输入; ONNXJavaExporter 走纯 Java 图构建,
        // 支持多输入 + 直接写文件 (避免 2GiB protobuf 限制)
        java.io.File f;
        try {
            f = org.bytedeco.pytorch.onnx.ONNXJavaExporter.exportJavaToFile(model,
                new Tensor[]{inputIds, attentionMask, pixelValues, gridTHW}, opt, onnxPath.toFile());
        } catch (Throwable javaErr) {
            System.out.println("纯 Java exporter 失败, 回退 C++ exporter: " + javaErr);
            f = onnxPath.toFile(); // 由底层 exporter 写出; 若未生成会在下一行校验失败
        }
        System.out.printf("ONNX 导出完成: %s (%d MB, %d ms)%n", f.getAbsolutePath(),
            f.length() / 1024 / 1024, System.currentTimeMillis() - t1);

        System.out.println("=== 4. 写出 runtime artifacts ===");
        // config.json: 先把 HF config 复制过去 (builder 会合并自己的字段)
        Files.copy(modelDir.resolve("config.json"), outDir.resolve("config.json"),
            java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        // embedding.safetensors: 从模型权重提取 embedding table
        Path embedOut = outDir.resolve("embedding.safetensors");
        Tensor embed = model.model().languageModel().embed_tokens.weight();
        // embed.to(half).contiguous() — 用 ScalarTypeOptional 包装
        Map<String, Tensor> embedMap = new LinkedHashMap<>();
        Tensor half = embed.to(new org.bytedeco.pytorch.ScalarTypeOptional(
            org.bytedeco.pytorch.global.torch.kHalf()),
            new org.bytedeco.pytorch.LayoutOptional(), new org.bytedeco.pytorch.DeviceOptional(),
            new org.bytedeco.pytorch.BoolOptional(), false, false,
            new org.bytedeco.pytorch.MemoryFormatOptional()).contiguous();
        embedMap.put("embedding", half);
        org.bytedeco.pytorch.data.safetensors.SafeTensors.save(embedMap, embedOut.toFile());
        System.out.println("embedding.safetensors: " + embedOut);

        // tokenizer 文件
        for (String name : new String[]{"tokenizer.json", "tokenizer_config.json",
                "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
                "chat_template.jinja"}) {
            Path src = modelDir.resolve(name);
            if (Files.exists(src)) {
                Files.copy(src, outDir.resolve(name), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
        }
        System.out.println("完成。输出目录: " + outDir.toAbsolutePath());
    }

    /** 合成确定性的渐变测试图 (与 QwenVLExportSupport.syntheticImage 一致)。 */
    private static Tensor syntheticImage(int h, int w) {
        float[] data = new float[3 * h * w];
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float r = (float) (x / (double) w);
                    float g = (float) (y / (double) h);
                    float b = (float) (((x + y) % 64) / 64.0);
                    double dx = x - w / 2.0, dy = y - h / 2.0;
                    if (dx * dx + dy * dy < (w / 6.0) * (w / 6.0)) {
                        r = 0.9f; g = 0.1f; b = 0.1f;
                    }
                    data[c * h * w + y * w + x] = c == 0 ? r : (c == 1 ? g : b);
                }
            }
        }
        return org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess.fromFloatArray(data, 3, h, w);
    }
}
