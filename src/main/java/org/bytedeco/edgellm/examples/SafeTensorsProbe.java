package org.bytedeco.edgellm.examples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;

import java.io.File;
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

/** 纯 Java 验证 JavaCPP PyTorch 能读取 Qwen3-VL safetensors。 */
public final class SafeTensorsProbe {
    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0] : "/home/muller/models/Qwen3-VL-2B-Instruct/model.safetensors";
        System.out.println("加载 safetensors: " + path);
        long t0 = System.currentTimeMillis();
        List<String> names = SafeTensors.listTensors(new File(path));
        System.out.printf("张量数: %d (%d ms)%n", names.size(), System.currentTimeMillis() - t0);
        int shown = 0;
        for (String n : names) {
            if (n.contains("embed") || n.contains("layers.0.") || n.contains("vision")) {
                System.out.println("  " + n);
                if (++shown >= 20) break;
            }
        }
        long t1 = System.currentTimeMillis();
        Map<String, Tensor> tensors = SafeTensors.loadFile(new File(path));
        System.out.printf("实际加载: %d 个 (%d ms)%n", tensors.size(), System.currentTimeMillis() - t1);
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            String n = e.getKey();
            if (n.contains("embed_tokens.weight") || n.contains("q_proj.weight")) {
                Tensor t = e.getValue();
                System.out.printf("  %s sizes=%s dtype=%s%n", n, t.sizes(), t.dtype());
                if (n.contains("embed")) break;
            }
        }
        Tensor embed = tensors.get("model.embed_tokens.weight");
        if (embed != null) {
            System.out.println("embedding: sizes=" + embed.sizes() + " dtype=" + embed.dtype()
                               + " device=" + embed.device());
        }
        System.out.println("PyTorch JavaCPP 加载成功");
    }
}
