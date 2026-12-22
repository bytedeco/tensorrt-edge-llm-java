package org.bytedeco.edgellm.examples;

import org.bytedeco.cuda.cudart.CUstream_st;
import org.bytedeco.cuda.global.cudart;
import org.bytedeco.javacpp.BytePointer;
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
 * 验证 DeploymentOptions 作为按值参数穿过 JNI 是否安全。
 *
 * <p>C++ 侧 {@code LLMInferenceRuntime(DeploymentOptions options, cudaStream_t)} 形参按值,
 * JNI 里是 {@code new LLMInferenceRuntime(*ptr0, (cudaStream_t)ptr1)}, 会触发一次深拷贝。
 * 这是唯一一条在进入引擎加载前就构造 std::string 拷贝的路径。</p>
 */
public final class DiagRuntimeCtor {
    public static void main(String[] argv) throws Exception {
        String engineDir = argv.length > 0 ? argv[0] : "/home/muller/qwen3_0.6b_edge_engine";
        String checkpointDir = argv.length > 1 ? argv[1] : "";

        Common.loadEdgellmPluginLib();
        CUstream_st stream = new CUstream_st();
        cudart.cudaStreamCreate(stream);

        System.out.println("[A] DeploymentOptions 按值重载");
        DeploymentOptions options = new DeploymentOptions();
        options.engineDir(new BytePointer(engineDir));
        if (!checkpointDir.isEmpty()) {
            options.checkpointDir(new BytePointer(checkpointDir));
            System.out.println("[A] checkpointDir = " + options.checkpointDir().getString());
        }
        System.out.println("[A] 传入前回读 = " + options.engineDir().getString());
        LLMInferenceRuntime rt = new LLMInferenceRuntime(options, stream);
        System.out.println("[A] ok worldSize=" + rt.worldSize());

        cudart.cudaStreamSynchronize(stream);
        rt.close();
        cudart.cudaStreamDestroy(stream);
        System.out.println("完成");
    }
}
