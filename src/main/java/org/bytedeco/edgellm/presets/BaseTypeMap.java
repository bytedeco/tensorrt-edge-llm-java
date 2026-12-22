package org.bytedeco.edgellm.presets;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.javacpp.tools.*;

/**
 * 全部模块共享的类型映射: STL、CUDA/TensorRT 句柄、公共枚举等。
 * 各模块的 preset 继承本类并补充自己的规则。
 */
public class BaseTypeMap implements InfoMapper {

    /**
     * native 库资源的包路径(相对 classpath 根)。{@code scripts/native_link.sh} 把
     * libjni*.so 平铺在这里, 不再建 linux-x86_64 之类的平台子目录。
     */
    public static final String NATIVE_RESOURCE_PATH = "org/bytedeco/edgellm";

    /**
     * 与各 preset 的 {@code @Platform(preload = ...)} 保持一致的运行时依赖清单。
     *
     * <p>顺序有讲究: 被依赖的库要排在前面 (插件依赖 nvinfer/cudart,
     * jni 库依赖插件和 cudart)。</p>
     */
    public static final String PRELOAD_LIBS =
            "cudart@.13,nvrtc@.13,nvinfer@.10,nvonnxparser@.10,"
            + "NvInfer_edgellm_plugin,edgellm_jnicudart";

    static {
        configureNativePaths();
    }

    /**
     * 让 JavaCPP 在「无平台子目录」的布局下也能找到 native 库。
     *
     * <p>背景: {@link Loader#findLibrary} 默认会把相对资源路径拼成
     * {@code /<resource>/<platform>/<lib>}。当 native 库直接平铺在
     * {@code org/bytedeco/edgellm/} 下时, 默认查找必然落空 —— 除非命中
     * Loader 里那条特判: 当 {@code platform.library.path} 与某个
     * {@code platform.preloadresource} 项**字符串完全相等**时, 它改用
     * {@code "/" + libraryPath} 作为子目录, 从而不再追加平台名。
     *
     * <p>两个属性必须同时设置, 只设其一无效(已实测):
     * <ul>
     *   <li>{@code platform.library.path} 负责触发上面那条特判,</li>
     *   <li>{@code platform.preloadresource} 负责让该路径进入候选资源列表。</li>
     * </ul>
     *
     * <p>注意不能改用 {@code platform=""} 的写法 —— 该属性是全局的, 清空后会让
     * 随包引入的 CUDA 库(仍按 linux-x86_64 布局)同样找不到。
     *
     * <p>只覆盖尚未显式设置的属性, 因此使用者仍可通过 JVM 参数自行指定布局
     * (例如改回带平台后缀的旧布局)。
     */
    public static void configureNativePaths() {
        setIfAbsent("org.bytedeco.javacpp.platform.library.path", NATIVE_RESOURCE_PATH + "/");
        setIfAbsent("org.bytedeco.javacpp.platform.preloadresource", NATIVE_RESOURCE_PATH + "/");
        // 运行时依赖必须显式 preload, 否则清过缓存的第一台机器直接起不来。
        //
        // @Platform(preload = ...) 只对「JavaCPP 自己编译出来的那一份 jar」有效:
        // Loader 只在 load(cls, ...) 里从**该类自身**的 @Platform 注解取 preload,
        // 而我们在消费方跑的是已打包的 jar, javacpp.properties 里并没有
        // platform.preload 这一项(已实测 = null)。结果是 libjniCommon.so 被解压,
        // 但它 DT_NEEDED 的 libcudart.so.13 没有被提前解压, 于是报
        //   libcudart.so.13: cannot open shared object file
        // 之前「能跑」是因为上一轮解压残留还在缓存里, 属于假阳性。
        // 这里用系统属性显式声明, 与各 preset 里的 preload 保持一致。
        setIfAbsent("org.bytedeco.javacpp.platform.preload", PRELOAD_LIBS);
        // 必须强制重载: Loader.platformProperties 是一次性缓存的,
        // 只要在本类初始化之前有任何 bytedeco 类(例如 org.bytedeco.cuda.*)
        // 触发过 Loader.loadProperties(), 缓存里就没有我们这几个属性,
        // 之后即使 setProperty 也读不到 —— 表现为 "Could not find jniCommon"。
        // 实测: 先调 CUDA 再加载 edgellm 会稳定复现, 反过来则正常。
        org.bytedeco.javacpp.Loader.loadProperties(true);
    }

    private static void setIfAbsent(String key, String value) {
        if (System.getProperty(key) == null) {
            System.setProperty(key, value);
        }
    }

    @Override public void map(InfoMap infoMap) {
        infoMap
            .put(new Info("trt_edgellm").pointerTypes("@Namespace(\"trt_edgellm\")"))
            .put(new Info("trt_edgellm::rt").pointerTypes("@Namespace(\"trt_edgellm::rt\")"))
            .put(new Info("trt_edgellm::logger").pointerTypes("@Namespace(\"trt_edgellm::logger\")"))
            // std::filesystem::path 在 C++ 里常以 const& 传参 (如 ChatTemplate::load)。
            // 只映射 pointerTypes 会让 JavaCPP 按 *value* 生成
            // `(const std::filesystem::path&)*(const signed char*)ptr0`, 把 char 当
            // path 对象 reinterpret_cast, 运行期 std::bad_alloc / SIGSEGV。
            // 加 @Cast 让 JavaCPP 在 native 侧调用 path 的 char* 构造函数。
            .put(new Info("std::filesystem::path").cast().pointerTypes("org.bytedeco.javacpp.BytePointer"))
            .put(new Info("std::size_t").cast().valueTypes("long").pointerTypes("@Cast(\"size_t\") long*", "PointerPointer"))
            // C++ 的 bool 在 JavaCPP 里值类型是 boolean, 但 boolean 是基本类型, 不能写成 boolean*。
            // 不显式映射时, 生成物会出现 @Cast("boolean") boolean* 这样的非法签名
            // (实测 LLMRankRuntime / SlotSeed / SlotStreamState / RequestRecord 共 44 处)。
            .put(new Info("bool").cast().valueTypes("boolean").pointerTypes("@Cast(\"bool\") BooleanPointer"))
            .put(new Info("std::string").annotations("@StdString").valueTypes("BytePointer", "String"))
            // 注意: InfoMap 按插入顺序匹配, 具体类型必须排在通用的 "std::vector" 之前。
            // 下面这条 vector<unique_ptr<PreTokenizer>> 的具名别名在 147 行附近定义,
            // 若排在通用规则之后就不会生效, 于是 Sequence 的构造器退化回裸 Pointer,
            // 与指针转换构造器 Sequence(Pointer) 撞签名 ("已定义构造器")。
            .put(new Info("std::vector<std::unique_ptr<trt_edgellm::tokenizer::PreTokenizer>>",
                          "std::vector<std::unique_ptr<PreTokenizer>>")
                    .pointerTypes("@Cast(\"std::vector<std::unique_ptr<trt_edgellm::tokenizer::PreTokenizer>>\") PointerPointer"))
            // vector<array<T,2>> (kvCacheScales / mVideoSchedule 等):
            // 内层 std::array 没有独立 Java 类型时, JavaCPP 会整体跳过外层 vector,
            // 于是含该形参的整个构造器/方法都不生成 (Alpamayo1ActionRunner 就是因此
            // 只剩 allocate、没有 public 构造器)。映射成扁平的 FloatPointer 二维视图。
            .put(new Info("std::vector<std::array<float,2>>",
                          "std::vector<std::array<float, 2>>",
                          "std::vector<std::array<float,2> >",
                          "std::vector<std::array<float, 2> >",
                          "std::vector<std::array<float,2ul>>",
                          "std::vector<std::array<float, 2ul> >").annotations("@StdVector")
                    .pointerTypes("FloatPointer"))
            .put(new Info("std::vector<std::array<int64_t,2>>",
                          "std::vector<std::array<int64_t, 2>>",
                          "std::vector<std::array<int64_t,2> >",
                          "std::vector<std::array<int64_t, 2> >").annotations("@StdVector")
                    .pointerTypes("LongPointer"))
            // std::array<T,N> 是固定长度数组。JavaCPP 默认把它原样抄进 Java 源码, 生成
            //    public native @StdVector std::array<float,2> kvCacheScales();
            // 这不是合法的 Java 语法, 整个文件编译不过。
            // 必须同时声明值类型和指针类型: 只写 pointerTypes 时, getter 的返回值仍会
            // 保留模板原文, 于是同一个字段在不同模块里一会儿是 FloatPointer、
            // 一会儿是 std::array<float,2>。这里两者都映射到元素类型的指针,
            // 配合 @StdVector 的长度语义即可按下标读写, 与 std::vector 用法一致。
            // 同样必须排在通用 "std::vector" 之前: InfoMap 按前缀顺序匹配。
            .put(new Info("std::array").annotations("@StdVector")
                    .valueTypes("Pointer").pointerTypes("Pointer"))
            .put(new Info("std::vector").annotations("@StdVector"))
            // 嵌套 vector (outputIds: vector<vector<int32_t>>, logprobs 同构):
            // JavaCPP 因内层 vector 没有独立类型而整体跳过, 结果是
            // LLMGenerationResponse.outputIds 连字段都不生成 —— 压测只能靠
            // decodeRoundCounts 反推生成 token 数。这里把内层声明为一个具名的
            // @StdVector 别名, 让外层可以按 "@StdVector IntPointer" 暴露成二维视图。
            .put(new Info("std::vector<int32_t>").annotations("@StdVector"))
            .put(new Info("std::unordered_map").annotations("@StdMap"))
            .put(new Info("trt_edgellm::rt::OptionalInputTensor", "OptionalInputTensor",
                          "trt_edgellm::rt::OptionalOutputTensor", "OptionalOutputTensor").pointerTypes("Pointer"))
            .put(new Info("std::optional<StreamChunk>", "std::optional<trt_edgellm::rt::StreamChunk>")
                    .pointerTypes("StreamChunk"))
            .put(new Info("std::optional").skip())
            .put(new Info("std::function").skip())
            // std::chrono::milliseconds 是 StreamChannel::waitPop 的形参。
            // 只写 "std::chrono" skip 是不够的: JavaCPP 会把 waitPop(int) 里的实参
            // 直接按 int 传, 而 C++ 侧期望的是 std::chrono::milliseconds —— 类型
            // 不匹配, 该函数编译失败后被 stub_broken_jni.py 打成抛异常的空壳,
            // 于是 Java 侧任何流式消费都立刻 UnsupportedOperationException。
            // 显式声明为 int 并标注 @Cast, 让生成的代码写成
            //   (std::chrono::milliseconds)arg0
            // (std::chrono::milliseconds 对整型是显式可构造的, 语义正好是"毫秒数")。
            // 注意: InfoMap 按插入顺序匹配, 具体类型必须排在 "std::chrono" 之前,
            // 否则被通用规则先命中并 skip, waitPop 整个方法都不会生成。
            .put(new Info("std::chrono::milliseconds").cast().valueTypes("int")
                    .pointerTypes("@Cast(\"std::chrono::milliseconds\") int*"))
            .put(new Info("std::chrono::microseconds").cast().valueTypes("long")
                    .pointerTypes("@Cast(\"std::chrono::microseconds\") long*"))
            .put(new Info("std::chrono::steady_clock").skip())
            .put(new Info("std::chrono::system_clock").skip())
            .put(new Info("std::chrono::duration").skip())
            .put(new Info("std::initializer_list").skip())
            .put(new Info("std::unique_ptr").pointerTypes("Pointer"))
            // vector<unique_ptr<T>> 生成成 "@StdVector Pointer", 与 JavaCPP 自带
            // 的指针转换构造器 (X(Pointer p)) 擦除注解后同签名, 报"已定义构造器"。
            // 给这个具体组合一个具名别名, 类型上就与裸 Pointer 区分开了。
            // 注意: 具体类型规则必须排在通用规则之前 (见上方的位置说明)。
            .put(new Info("std::shared_ptr").pointerTypes("Pointer"))
            .put(new Info("std::unordered_set").annotations("@StdSet"))
            .put(new Info("std::set").annotations("@StdSet"))
            .put(new Info("std::map").annotations("@StdMap"))
            .put(new Info("std::pair").annotations("@StdPair"))
            // 标准库异常 / 字符串视图: 没有对应的 Java 类, 退化为 Pointer
            .put(new Info("std::runtime_error", "std::logic_error", "std::invalid_argument",
                          "std::out_of_range", "std::exception").skip())
            .put(new Info("std::string_view").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("std::basic_string_view").skip())
            // 公共枚举 / 标量别名
            .put(new Info("trt_edgellm::rt::ContextCacheLookupPolicy").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("ContextCacheLookupPolicy").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("trt_edgellm::rt::ContextCacheCommitPolicy").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("ContextCacheCommitPolicy").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("cudaTextureObject_t").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("trt_edgellm::tokenizer::Rank").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("Rank").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("RankSet").annotations("@StdSet").pointerTypes("Pointer"))
            .put(new Info("RanksToToken").annotations("@StdMap").skip())
            .put(new Info("TokenToRanks").annotations("@StdMap").pointerTypes("Pointer"))
            .put(new Info("trt_edgellm::rt::DataType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("DataType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("nvinfer1::DataType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("OptionalInputTensor").pointerTypes("Pointer"))
            .put(new Info("OptionalInputTensors").pointerTypes("Pointer"))
            .put(new Info("nlohmann::json", "nlohmann::ordered_json").pointerTypes("Pointer"))
            .put(new Info("json", "ordered_json").pointerTypes("Pointer"))
            .put(new Info("StateKind").valueTypes("int").pointerTypes("IntPointer").cast())
            // CUDA / TensorRT 句柄
            .put(new Info("cudaStream_t").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("cudaEvent_t").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("cudaGraph_t").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("cudaGraphExec_t").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("cudaError_t").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("CUresult").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("nvinfer1::ICudaEngine").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IExecutionContext").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::ILogger").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IRuntime").pointerTypes("Pointer"))
            .put(new Info("IRuntime").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("nvinfer1::Dims").pointerTypes("Pointer"))
            .put(new Info("ICudaEngine").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IExecutionContext").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("Dims").pointerTypes("Pointer"))
            // C++ 类型别名 (using X = int32_t / uint64_t ...): JavaCPP 不生成类, 直接映射为标量
            .put(new Info("PageId").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("RecordId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("BlockId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("ResourceId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("SessionId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("RequestId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("SequenceId").valueTypes("long").pointerTypes("LongPointer").cast())
            .put(new Info("LayerId").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("ExpertId").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("TokenId").valueTypes("int").pointerTypes("IntPointer").cast())
            // 标准库时间类型 (profiling/timer)
            .put(new Info("time_point").skip())
            .put(new Info("nanoseconds").skip())
            .put(new Info("microseconds").skip())
            .put(new Info("milliseconds").skip())
            .put(new Info("seconds").skip())
            .put(new Info("clock").skip())
            .put(new Info("steady_clock").skip())
            .put(new Info("high_resolution_clock").skip())
            // 标准库同步原语
            .put(new Info("mutex").skip())
            .put(new Info("condition_variable").skip())
            .put(new Info("any").skip())
            .put(new Info("thread").skip())
            // NVTX 颜色常量是 constexpr auto 变量, 无法解析返回类型
            .put(new Info("nvtx_colors").skip())
            // CUDA 半精度 / 低精度向量类型: 由 org.bytedeco.cuda 提供, 此处按 short 处理
            .put(new Info("half").valueTypes("short").pointerTypes("ShortPointer").cast())
            .put(new Info("__half").valueTypes("short").pointerTypes("ShortPointer").cast())
            .put(new Info("__half2").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("__nv_bfloat16").valueTypes("short").pointerTypes("ShortPointer").cast())
            .put(new Info("__nv_bfloat162").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("__nv_fp8_e4m3").valueTypes("byte").pointerTypes("BytePointer").cast())
            .put(new Info("__nv_fp8_e5m2").valueTypes("byte").pointerTypes("BytePointer").cast())
            // TensorRT 插件接口 / 类型: 由 TensorRT 头文件提供, Java 侧只需要指针
            .put(new Info("nvinfer1::IPluginV3").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginV3OneCore").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginV3OneBuild").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginV3OneRuntime").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginCapability").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::PluginCapabilityType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("nvinfer1::PluginFieldCollection").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::DynamicPluginTensorDesc").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::DimsExprs").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IExprBuilder").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::PluginTensorDesc").pointerTypes("Pointer"))
            .put(new Info("IPluginV3").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginV3OneCore").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginV3OneBuild").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginV3OneRuntime").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginCapability").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("PluginCapabilityType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("PluginFieldCollection").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("DynamicPluginTensorDesc").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("DimsExprs").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IExprBuilder").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("PluginTensorDesc").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("PluginJitProgram").pointerTypes("Pointer"))
            .put(new Info("cudaDeviceProp").pointerTypes("Pointer"))
            .put(new Info("CuteDslFMHAMaskType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("EDGELLM_PLUGIN_EXPORT").skip())
            // 其余 TensorRT 插件接口 / 枚举
            .put(new Info("nvinfer1::IPluginCreatorV3One").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginResourceContext").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::IPluginV3OneBuildV2").pointerTypes("Pointer"))
            .put(new Info("nvinfer1::TensorRTPhase").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("nvinfer1::ActivationType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("IPluginCreatorV3One").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginResourceContext").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("IPluginV3OneBuildV2").valueTypes("Pointer").pointerTypes("Pointer").cast())
            .put(new Info("TensorRTPhase").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("ActivationType").valueTypes("int").pointerTypes("IntPointer").cast())
            .put(new Info("CUlibrary").valueTypes("Pointer").pointerTypes("Pointer").cast())
            ;
    }
}
