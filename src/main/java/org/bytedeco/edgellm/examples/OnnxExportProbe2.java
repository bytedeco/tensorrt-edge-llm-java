package org.bytedeco.edgellm.examples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.nio.file.Path;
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

/** 尝试对重建的 Qwen3-VL 模型做 ONNX 导出。 */
public final class OnnxExportProbe2 {
    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of("/home/muller/models/Qwen3-VL-2B-Instruct");
        Module m = org.bytedeco.pytorch.export.ModelStructureReconstructor.reconstruct(modelDir.toFile());
        System.out.println("module = " + (m == null ? "null" : m.getClass().getName()));
        if (m == null) return;
        m.eval();

        // 试一个最小的 forward: 单个 token id
        try {
            TensorOptions topts = new TensorOptions()
                .dtype(new ScalarTypeOptional(torch.kLong()));
            Tensor input = torch.zeros(new long[]{1, 4}, topts);
            System.out.println("input: " + input.sizes());
            Tensor out = m.forward(input);
            System.out.println("forward 成功: " + out.sizes());
        } catch (Throwable t) {
            System.out.println("forward 失败: " + t);
        }

        try {
            ExportOptions opts = new ExportOptions().opsetVersion(17)
                .inputNames("input_ids").outputNames("logits");
            opts.useExternalData = true;
            opts.externalDataFileName = "model.onnx.data";
            opts.externalDataThreshold = 1024;
            TensorOptions topts2 = new TensorOptions()
                .dtype(new ScalarTypeOptional(torch.kLong()));
            Tensor input = torch.zeros(new long[]{1, 4}, topts2);
            java.io.File f = new java.io.File("/tmp/qwen3vl_probe.onnx");
            ONNXExporter.exportToFile(m, new Tensor[]{input}, opts, f);
            System.out.println("ONNX 导出成功: " + f + " (" + f.length() + " bytes)");
        } catch (Throwable t) {
            System.out.println("ONNX 导出失败: " + t);
            t.printStackTrace(System.out);
        }
    }
}
