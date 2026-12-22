package org.bytedeco.edgellm.examples;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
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
 * 验证 JavaCPP PyTorch 能否从 Qwen3-VL 的 config 自动重建模型结构并导出 ONNX。
 * 这是复刻 trtedge export 的第一步探针。
 */
public final class OnnxExportProbe {
    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0] : "/home/muller/models/Qwen3-VL-2B-Instruct");
        Path out = Path.of(args.length > 1 ? args[1] : "/tmp/qwen3vl_probe.onnx");

        System.out.println("=== 1. 读取 config.json ===");
        String json = Files.readString(modelDir.resolve("config.json"));
        System.out.println(json.substring(0, Math.min(600, json.length())));

        System.out.println("=== 2. 尝试 ModelStructureReconstructor ===");
        Map<String, Object> cfg = Map.of("model_type", "qwen3_vl");
        try {
            Module m = org.bytedeco.pytorch.export.ModelStructureReconstructor.reconstruct(modelDir.toFile());
            if (m == null) {
                System.out.println("reconstruct 返回 null (不支持该结构)");
            } else {
                System.out.println("reconstruct 成功: " + m);
            }
        } catch (Throwable t) {
            System.out.println("reconstruct 失败: " + t);
        }

        System.out.println("=== 3. 尝试从 HF safetensors 直接建 WeightBagModule ===");
        try {
            org.bytedeco.pytorch.data.serialize.WeightBagModule wbm =
                org.bytedeco.pytorch.data.serialize.LLMModuleBuilder.fromHuggingFace(modelDir);
            System.out.println("fromHuggingFace 成功: " + wbm);
            org.bytedeco.pytorch.data.serialize.StructureSpec spec = wbm.toStructureSpec();
            System.out.println("structure spec: " + spec);
        } catch (Throwable t) {
            System.out.println("fromHuggingFace 失败: " + t);
        }
    }
}
