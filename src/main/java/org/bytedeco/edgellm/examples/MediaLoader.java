package org.bytedeco.edgellm.examples;

import org.bytedeco.edgellm.presets.BaseTypeMap;
import org.bytedeco.edgellm.runtime.AudioData;
import org.bytedeco.edgellm.runtime.ImageData;
import org.bytedeco.javacpp.Pointer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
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
 * 多模态输入的加载入口: 把磁盘上的图片 / 视频帧 / 音频变成运行时需要的
 * {@link ImageData} 与 {@link AudioData}。
 *
 * <p><b>为什么这是手写的:</b> 上游把这些加载函数写成命名空间级自由函数
 * ({@code trt_edgellm::rt::imageUtils::loadRgbImageFromFile} 等), JavaCPP 只为
 * class / struct 成员生成绑定, 所以生成的
 * {@code org.bytedeco.edgellm.global.Multimodal} 里它们只剩注释, Java 侧无法
 * 直接调用。这里通过 {@code src/main/native/mediaLoaderBridge.cpp} 提供的 JNI
 * 桥接来补上, 实际解码与重采样仍然全部由上游 C++ 完成 (图片走 stb/内部解码,
 * 音频走 miniaudio), Java 侧不做任何像素或采样处理。
 *
 * <p>返回的对象持有 native 内存, 必须显式 {@link #close()} 或用 try-with-resources。
 */
@org.bytedeco.javacpp.annotation.Properties(
    value = @org.bytedeco.javacpp.annotation.Platform(link = "jniMedia"))
public final class MediaLoader {

    private static final String MEDIA_LIBRARY = "jniMedia";

    static {
        // native 库由 BaseTypeMap 的父类初始化时注入的
        // org.bytedeco.javacpp.platform.library.path / preloadresource 定位,
        // 但本类不是 preset 的子类, 静态初始化顺序不保证它已执行, 所以这里显式
        // 调用一次 (setIfAbsent 语义, 幂等)。
        BaseTypeMap.configureNativePaths();

        // 用 JavaCPP 的 Loader 而非 System.loadLibrary:
        //   System.loadLibrary 只认 java.library.path, 拿不到打包进 jar 的
        //   org/bytedeco/edgellm/libjniMedia.so。
        //
        // 关键: 必须走 Loader.findLibrary 而不是 Loader.findResources。
        //   findResources(cls, name) 只按「类所在包」相对查找, 即
        //   org/bytedeco/edgellm/examples/libjniMedia.so, 不会应用
        //   platform.library.path / preloadresource;
        //   findLibrary(cls, ClassProperties, name) 才会按完整规则拼出
        //   /<library.path>/libjniMedia.so (见 BaseTypeMap 的注释)。
        //
        // ClassProperties 要先由 Loader.loadProperties() 构造: 后者会把
        // 系统属性里的 org.bytedeco.javacpp.platform.* 覆盖项合并进来,
        // 直接用 new ClassProperties(null) 会 NPE。
        java.util.Properties base = org.bytedeco.javacpp.Loader.loadProperties();
        org.bytedeco.javacpp.ClassProperties props =
                org.bytedeco.javacpp.Loader.loadProperties(MediaLoader.class, base, true);
        java.net.URL[] urls = org.bytedeco.javacpp.Loader.findLibrary(MediaLoader.class, props, MEDIA_LIBRARY);
        if (urls == null || urls.length == 0) {
            throw new UnsatisfiedLinkError("找不到 native 库 " + MEDIA_LIBRARY
                    + " (期望位于 " + BaseTypeMap.NATIVE_RESOURCE_PATH + "/"
                    + System.mapLibraryName(MEDIA_LIBRARY) + ")");
        }
        org.bytedeco.javacpp.Loader.loadLibrary(MediaLoader.class, urls, MEDIA_LIBRARY);
    }

    private MediaLoader() {
        // 工具类
    }

    /**
     * 一次性持有的 native 媒体对象。
     *
     * <p>{@code Freeable} 的子类分别包装 {@link ImageData} / {@link AudioData},
     * 便于调用方按需取用, 同时在 {@link #close()} 时把 native 内存还回去。
     */
    public abstract static class Freeable implements AutoCloseable {
        private long handle;

        Freeable(long handle) {
            if (handle == 0L) {
                throw new IllegalStateException("native 媒体句柄为 0, 加载失败");
            }
            this.handle = handle;
        }

        final long handle() {
            if (handle == 0L) {
                throw new IllegalStateException("媒体句柄已被释放");
            }
            return handle;
        }

        /** 按具体类型释放 native 对象。 */
        abstract void releaseNative(long handle);

        @Override
        public final void close() {
            if (handle != 0L) {
                releaseNative(handle);
                handle = 0L;
            }
        }
    }

    /** 图片 / 视频帧。{@link #image()} 是直接映射到 native 对象的视图。 */
    public static final class Image extends Freeable {
        private final ImageData image;

        Image(long handle) {
            super(handle);
            // ImageData(Pointer) 是「包装已有 native 对象」的构造函数
            this.image = new ImageData(new RawPointer(handle));
        }

        @Override
        void releaseNative(long handle) {
            nativeFreeImage(handle);
        }

        public ImageData image() {
            return image;
        }

        public long width() { return image.width(); }
        public long height() { return image.height(); }
        public long channels() { return image.channels(); }
        public long frames() { return image.frames(); }
        public boolean isVideo() { return image.isVideo(); }
        public double fps() { return image.fps(); }
    }

    /** 音频 (单声道 FP32 PCM, 已重采样到请求的采样率)。 */
    public static final class Audio extends Freeable {
        private final AudioData audio;

        Audio(long handle) {
            super(handle);
            this.audio = new AudioData(new RawPointer(handle));
        }

        @Override
        void releaseNative(long handle) {
            nativeFreeAudio(handle);
        }

        public AudioData audio() {
            return audio;
        }

        public int sampleRate() {
            return audio.sampleRate();
        }
    }

    // ------------------------------------------------------------------
    // native 句柄 -> Pointer 的包装
    // ------------------------------------------------------------------

    /**
     * 把一个裸 native 地址包装成 {@link Pointer}。
     *
     * <p>{@code Pointer.address} 是 protected, 所以只能在 {@link Pointer} 的子类里赋值;
     * 这也是 JavaCPP 生成代码内部包装已有 native 对象时采用的方式
     * (对应生成类里的 {@code SomeType(Pointer p) { super(p); }} 配合直接改 address)。
     */
    private static final class RawPointer extends Pointer {
        RawPointer(long address) {
            // 不调用任何 allocate: 内存由 C++ 侧 new 出来, 生命周期由 MediaLoader 管
            this.address = address;
        }
    }

    // ------------------------------------------------------------------
    // 图片
    // ------------------------------------------------------------------

    /** 从图片文件 (jpg/png/bmp 等) 加载 RGB 数据。 */
    public static Image loadImage(Path path) {
        requireExists(path, "图片");
        return new Image(loadImageFromFile(path.toAbsolutePath().toString()));
    }

    /** 从内存中的编码字节加载图片。 */
    public static Image loadImage(byte[] encoded) {
        if (encoded == null || encoded.length == 0) {
            throw new IllegalArgumentException("图片字节为空");
        }
        return new Image(loadImageFromBytes(encoded));
    }

    /** 读取文件后按字节加载, 便于在调用方已持有字节时复用。 */
    public static Image loadImageFromFileBytes(Path path) throws IOException {
        requireExists(path, "图片");
        return loadImage(Files.readAllBytes(path));
    }

    // ------------------------------------------------------------------
    // 视频 (以等尺寸帧序列表示)
    // ------------------------------------------------------------------

    /**
     * 把一组等尺寸的帧文件堆叠成 4D {@code [T, H, W, C]} 的 ImageData。
     * 运行时用它来构造视频输入的时间轴 (MRoPE 时间戳来自 {@code fps})。
     */
    public static Image loadVideo(List<Path> framePaths, double fps) {
        if (framePaths == null || framePaths.isEmpty()) {
            throw new IllegalArgumentException("视频帧列表为空");
        }
        String[] paths = new String[framePaths.size()];
        for (int i = 0; i < paths.length; i++) {
            Path frame = framePaths.get(i);
            requireExists(frame, "视频帧");
            paths[i] = frame.toAbsolutePath().toString();
        }
        return new Image(loadVideoFromFrames(paths, fps));
    }

    /** 解压一个目录下按文件名排序的全部图片作为视频帧。 */
    public static Image loadVideoFromDirectory(Path dir, double fps) throws IOException {
        if (!Files.isDirectory(dir)) {
            throw new IllegalArgumentException("不是目录: " + dir);
        }
        List<Path> frames;
        try (var stream = Files.list(dir)) {
            frames = stream
                    .filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString().toLowerCase();
                        return name.endsWith(".jpg") || name.endsWith(".jpeg")
                                || name.endsWith(".png") || name.endsWith(".bmp");
                    })
                    .sorted()
                    .toList();
        }
        if (frames.isEmpty()) {
            throw new IllegalArgumentException("目录中没有可用的帧图片: " + dir);
        }
        return loadVideo(frames, fps);
    }

    // ------------------------------------------------------------------
    // 音频
    // ------------------------------------------------------------------

    /**
     * 从音频文件 (wav/mp3/flac) 加载单声道 FP32 PCM。
     *
     * @param targetSampleRate 目标采样率, 例如 ASR 常用 16000
     */
    public static Audio loadAudio(Path path, int targetSampleRate) {
        requireExists(path, "音频");
        return new Audio(loadAudioFromFile(path.toAbsolutePath().toString(), targetSampleRate));
    }

    private static void requireExists(Path path, String what) {
        if (path == null) {
            throw new IllegalArgumentException(what + "路径为 null");
        }
        if (!Files.isRegularFile(path)) {
            throw new IllegalArgumentException(what + "文件不存在: " + path);
        }
    }

    // ------------------------------------------------------------------
    // native 方法 (实现见 src/main/native/mediaLoaderBridge.cpp)
    // ------------------------------------------------------------------

    private static native long loadImageFromFile(String path);

    private static native long loadImageFromBytes(byte[] data);

    private static native long loadVideoFromFrames(String[] framePaths, double fps);

    private static native long loadAudioFromFile(String path, int targetSampleRate);

    private static native void nativeFreeImage(long handle);

    private static native void nativeFreeAudio(long handle);
}
