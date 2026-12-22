package org.bytedeco.edgellm.examples;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.cuda.global.cudart;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.edgellm.global.Common;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
import org.bytedeco.edgellm.runtime.LLMInferenceRuntime;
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
import org.bytedeco.cuda.cudart.*;
import org.bytedeco.edgellm.runtime.PleRowStore.RequestLease;

/**
 * 逐步诊断 LLMInferenceRuntime 构造前的各阶段, 定位崩溃点。
 *
 * <p>用法: DiagRuntime &lt;engineDir&gt; [阶段]</p>
 * <p>阶段: plugins | options | runtime</p>
 */
public final class DiagRuntime {
    public static void main(String[] argv) throws Exception {
        String engineDir = argv.length > 0 ? argv[0] : "/home/muller/qwen3_0.6b_edge_engine";
        String stage = argv.length > 1 ? argv[1] : "all";
        System.out.println("[阶段] " + stage);

        if (stage.equals("plugins") || stage.equals("all")) {
            System.out.println("[1] 加载插件...");
            Pointer plugins = Common.loadEdgellmPluginLib();
            System.out.println("[1] 完成: " + (plugins == null || plugins.isNull() ? "null" : "ok"));
            if (stage.equals("plugins")) return;
        }

        CUstream_st stream = new CUstream_st();
        int rc = cudart.cudaStreamCreate(stream);
        System.out.println("[2] cudaStreamCreate rc=" + rc);
        if (rc != 0) return;

        if (stage.equals("options") || stage.equals("all")) {
            System.out.println("[3] 构造 DeploymentOptions...");
            DeploymentOptions options = new DeploymentOptions();
            options.engineDir(new BytePointer(engineDir));
            System.out.println("[3] engineDir 回读 = [" + options.engineDir().getString() + "]");
            System.out.println("[3] multimodalEngineDir 回读 = [" + get(options) + "]");
            System.out.println("[3] checkpointDir 回读 = [" + get2(options) + "]");
            if (stage.equals("options")) return;

            System.out.println("[4] 构造 LLMInferenceRuntime...");
            LLMInferenceRuntime rt = new LLMInferenceRuntime(options, stream);
            System.out.println("[4] 完成 worldSize=" + rt.worldSize());
            rt.close();
        }

        cudart.cudaStreamDestroy(stream);
        System.out.println("全部完成");
    }

    private static String get(DeploymentOptions o) {
        try {
            BytePointer p = o.multimodalEngineDir();
            return p == null || p.isNull() ? "<null>" : p.getString();
        } catch (Throwable t) {
            return "<err " + t.getMessage() + ">";
        }
    }

    private static String get2(DeploymentOptions o) {
        try {
            BytePointer p = o.checkpointDir();
            return p == null || p.isNull() ? "<null>" : p.getString();
        } catch (Throwable t) {
            return "<err " + t.getMessage() + ">";
        }
    }
}
