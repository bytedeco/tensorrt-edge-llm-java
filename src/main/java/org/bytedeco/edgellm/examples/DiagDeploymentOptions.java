package org.bytedeco.edgellm.examples;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.edgellm.runtime.DeploymentOptions;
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
import org.bytedeco.edgellm.runtime.PleRowStore.RequestLease;

/**
 * 最小诊断: 验证 DeploymentOptions 的字符串 setter/getter 往返是否完好。
 *
 * <p>JNI 里 std::string 的 setter 通过 {@code StringAdapter::operator std::basic_string&}
 * 赋值, 若生成代码有误会写坏 std::string 的内部指针, 表现为后续任意一次
 * std::string 拷贝 (例如按值传参) 时 SIGSEGV。这个程序把问题隔离在纯字符串层面。</p>
 */
public final class DiagDeploymentOptions {
    public static void main(String[] argv) {
        String dir = argv.length > 0 ? argv[0] : "/home/muller/qwen3_0.6b_edge_engine";

        DeploymentOptions o = new DeploymentOptions();
        System.out.println("构造后 engineDir 读取 = [" + safeGet(o) + "]");

        o.engineDir(new BytePointer(dir));
        System.out.println("set engineDir 后读取 = [" + safeGet(o) + "]");

        String back = safeGet(o);
        System.out.println("往返一致 = " + dir.equals(back));
        System.out.println("length 期望/实际 = " + dir.length() + " / " + back.length());

        // 再设置一次, 验证重复赋值不破坏堆
        o.engineDir(new BytePointer(dir + "_2"));
        String back2 = safeGet(o);
        System.out.println("二次设置后 = [" + back2 + "]  一致 = " + (dir + "_2").equals(back2));

        // 触发一次 std::string 按值拷贝路径 (等价于 LLMInferenceRuntime 的构造参数)
        DeploymentOptions copy = new DeploymentOptions(o);
        System.out.println("拷贝构造后 = [" + safeGet(copy) + "]");
        o.close();
        if (copy != o) {
            copy.close();
        }
    }

    private static String safeGet(DeploymentOptions o) {
        try {
            BytePointer p = o.engineDir();
            return p == null || p.isNull() ? "<null>" : p.getString();
        } catch (Throwable t) {
            return "<异常: " + t + ">";
        }
    }
}
