package org.bytedeco.edgellm.examples;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

import javax.imageio.ImageIO;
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
 * 多模态压测的自检与素材生成。
 *
 * <p>它做两件事, 都不依赖任何外部素材:
 * <ul>
 *   <li>合成一张带文字块的测试图 (用于图片理解 / OCR 压测) 和一张多帧序列 (视频理解);</li>
 *   <li>合成一段正弦扫频的 WAV (用于 ASR / 音频链路压测), 并验证
 *       {@link MediaLoader} 能把它解码成 PCM。</li>
 * </ul>
 *
 * <p>之所以自己生成素材: 本机没有多模态模型可跑, 但媒体加载链路
 * (JNI 桥接 + 上游解码器) 是真实存在的, 应该被独立验证, 否则等到有模型时
 * 才发现这条路径本来就是断的。
 */
public final class MultimodalSmoke {

    public static void main(String[] argv) throws Exception {
        Path work = Path.of(argv.length > 0 ? argv[0] : "/tmp/edgellm-media");
        Files.createDirectories(work);

        System.out.println("---- 媒体加载链路自检 ----");
        System.out.println("工作目录: " + work.toAbsolutePath());

        // 1. 图片: 合成 + 加载
        Path png = work.resolve("ocr_card.png");
        writeTestImage(png, 1024, 640);
        System.out.printf("生成测试图: %s (%,d bytes)%n", png.getFileName(), Files.size(png));

        try (MediaLoader.Image img = MediaLoader.loadImage(png)) {
            System.out.printf("  加载成功: %d x %d, channels=%d, frames=%d, isVideo=%b%n", img.width(), img.height(), img.channels(), img.frames(), img.isVideo());
            if (img.width() != 1024 || img.height() != 640) {
                throw new IllegalStateException("图片尺寸与源文件不一致");
            }
            if (img.channels() != 3) {
                throw new IllegalStateException("期望 RGB 三通道, 实际 " + img.channels());
            }
        }

        // 2. 字节流加载 (与文件加载等价的另一条入口)
        byte[] encoded = Files.readAllBytes(png);
        try (MediaLoader.Image img = MediaLoader.loadImage(encoded)) {
            System.out.printf("  从字节加载: %d x %d, channels=%d%n", img.width(), img.height(), img.channels());
        }

        // 3. 视频: 6 帧等尺寸序列
        Path framesDir = work.resolve("frames");
        Files.createDirectories(framesDir);
        int frameCount = 6;
        for (int i = 0; i < frameCount; i++) {
            writeTestImage(framesDir.resolve(String.format("frame_%02d.png", i)), 512, 512, i);
        }
        try (MediaLoader.Image video = MediaLoader.loadVideoFromDirectory(framesDir, 2.0)) {
            System.out.printf("  视频加载: %d 帧, %d x %d, frames=%d, isVideo=%b, fps=%.1f%n", frameCount, video.width(), video.height(), video.frames(), video.isVideo(), video.fps());
            if (video.frames() != frameCount) {
                throw new IllegalStateException("期望 " + frameCount + " 帧, 实际 " + video.frames());
            }
            if (!video.isVideo()) {
                throw new IllegalStateException("多帧输入应被标记为视频");
            }
        }

        // 4. 音频: 合成 3 秒 16kHz WAV, 再走 media loader 解码
        Path wav = work.resolve("tone.wav");
        writeToneWav(wav, 3.0, 16000);
        System.out.printf("生成测试音频: %s (%,d bytes)%n", wav.getFileName(), Files.size(wav));

        try (MediaLoader.Audio audio = MediaLoader.loadAudio(wav, 16000)) {
            long samples = audioSampleCount(audio);
            System.out.printf("  音频加载: sampleRate=%d, samples=%d (%.2f s)%n", audio.sampleRate(), samples, (double)samples / (double)audio.sampleRate());
            if (audio.sampleRate() != 16000) {
                throw new IllegalStateException("期望 16kHz, 实际 " + audio.sampleRate());
            }
            long expected = (long) (3.0 * 16000);
            if (Math.abs(samples - expected) > expected / 10) {
                throw new IllegalStateException(
                        "采样点数偏离过大: 期望约 " + expected + ", 实际 " + samples);
            }
        }

        // 5. 错误路径: 不存在的文件必须报错而不是静默返回空数据
        try (MediaLoader.Image ignored = MediaLoader.loadImage(work.resolve("does-not-exist.png"))) {
            throw new IllegalStateException("加载不存在的文件时应当抛异常");
        } catch (IllegalArgumentException expected) {
            System.out.println("  错误路径正确: 不存在的文件被拒绝 -> " + expected.getMessage());
        }

        System.out.println();
        System.out.println("媒体加载链路自检全部通过");
        System.out.println("说明: 图片/视频/音频的解码与重采样均由上游 C++ 完成, Java 侧只做句柄管理。");
    }

    /** 读取 PCM 的采样点数 (单声道 FP32 或 FP16 由运行时决定, 这里只看元素数)。 */
    private static long audioSampleCount(MediaLoader.Audio audio) {
        var pcm = audio.audio().pcm();
        if (pcm == null || pcm.isNull()) {
            return 0;
        }
        var tensor = pcm.samples();
        if (tensor == null || tensor.isNull()) {
            return 0;
        }
        // Tensor::getShape() 返回 Coords, volume() 就是各维乘积 (即元素总数)
        var shape = tensor.getShape();
        return shape == null ? 0 : shape.volume();
    }

    // ------------------------------------------------------------------
    // 素材合成
    // ------------------------------------------------------------------

    private static void writeTestImage(Path path, int width, int height) throws Exception {
        writeTestImage(path, width, height, 0);
    }

    /**
     * 生成一张白底、带若干黑色「文字条」和边框的图。
     *
     * <p>不是真的文字 —— OCR 模型并不在本地, 这些图案的作用是让图片理解/OCR
     * 压测有确定的、可复现的输入尺寸与内容复杂度。
     */
    private static void writeTestImage(Path path, int width, int height, int seed) throws Exception {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        var g = image.createGraphics();
        try {
            g.setColor(java.awt.Color.WHITE);
            g.fillRect(0, 0, width, height);

            // 外边框
            g.setColor(java.awt.Color.DARK_GRAY);
            g.drawRect(4, 4, width - 9, height - 9);

            // 模拟文本行
            g.setColor(java.awt.Color.BLACK);
            int lineHeight = Math.max(6, height / 14);
            int margin = Math.max(12, width / 24);
            int y = margin + (seed % 3) * lineHeight / 2;
            int line = 0;
            while (y + lineHeight < height - margin) {
                // 每行长度不同, 制造自然的文本块分布
                int lineWidth = (int) ((width - 2L * margin) * (0.35 + 0.6 * ((line * 37 + seed * 11) % 100) / 100.0));
                g.fillRoundRect(margin, y, lineWidth, Math.max(3, lineHeight / 2), 3, 3);
                y += lineHeight;
                line++;
            }

            // 一块「图表」区域, 让画面不只是横线
            g.setColor(new java.awt.Color(60, 120, 200));
            int chartX = width / 2 + (seed % 2) * 8;
            int chartY = height / 2 - height / 6;
            int chartW = width / 3;
            int chartH = height / 3;
            for (int i = 0; i < 5; i++) {
                int barH = (chartH * (20 + (i * 17 + seed * 7) % 80)) / 100;
                g.fillRect(chartX + i * chartW / 5, chartY + chartH - barH, chartW / 7, barH);
            }
        } finally {
            g.dispose();
        }
        ImageIO.write(image, "png", path.toFile());
    }

    /** 生成一段单声道 16-bit PCM 的正弦扫频 WAV。 */
    private static void writeToneWav(Path path, double seconds, int sampleRate) throws Exception {
        int sampleCount = (int) (seconds * sampleRate);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ByteBuffer header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        int dataBytes = sampleCount * 2;

        header.put("RIFF".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(36 + dataBytes);
        header.put("WAVE".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.put("fmt ".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(16);                       // PCM fmt chunk size
        header.putShort((short) 1);              // format = PCM
        header.putShort((short) 1);              // channels = mono
        header.putInt(sampleRate);
        header.putInt(sampleRate * 2);           // byte rate
        header.putShort((short) 2);              // block align
        header.putShort((short) 16);             // bits per sample
        header.put("data".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(dataBytes);
        out.write(header.array());

        for (int i = 0; i < sampleCount; i++) {
            double t = i / (double) sampleRate;
            // 200Hz -> 800Hz 的扫频, 带淡入淡出避免爆音
            double freq = 200.0 + 600.0 * (t / seconds);
            double envelope = Math.min(1.0, Math.min(t * 20, (seconds - t) * 20));
            double value = Math.sin(2 * Math.PI * freq * t) * 0.6 * envelope;
            out.write((int) (value * Short.MAX_VALUE) & 0xFF);
            out.write(((int) (value * Short.MAX_VALUE) >> 8) & 0xFF);
        }
        Files.write(path, out.toByteArray());
    }
}
