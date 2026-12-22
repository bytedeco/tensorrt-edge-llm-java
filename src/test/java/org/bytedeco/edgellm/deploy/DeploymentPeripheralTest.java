package org.bytedeco.edgellm.deploy;

import org.bytedeco.edgellm.common.ChatTemplate;
import org.bytedeco.edgellm.examples.MediaLoader;
import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** 周边链路: 媒体加载 (无模型)、tokenizer/chat template 存在性、诊断工具。 */
class DeploymentPeripheralTest extends DeploymentTestBase {

    @Test
    void mediaLoaderRejectsMissingFiles() {
        assertThrows(IllegalArgumentException.class,
            () -> MediaLoader.loadImage(Path.of("/nonexistent/image.png")));
    }

    @Test
    void mediaLoaderAcceptsPngBytes() throws Exception {
        // 用最小合法 PNG (1x1 透明) 验证 ImageData 生命周期
        byte[] png = new byte[]{
            (byte)0x89, 'P','N','G', '\r','\n', 0x1a,'\n',
            0,0,0,13, 'I','H','D','R', 0,0,0,1, 0,0,0,1, 8,6,0,0,0,
            (byte)0x1f, 0x15, (byte)0xc4, (byte)0x89,
            0,0,0,10, 'I','D','A','T', 0x78, (byte)0x9c, 0x63, 0, 1, 0,0,5,0,1,
            (byte)0x0d, (byte)0x0a, (byte)0x2d, (byte)0xb4,
            0,0,0,0, 'I','E','N','D', (byte)0xae, 0x42, 0x60, (byte)0x82
        };
        try (MediaLoader.Image image = MediaLoader.loadImage(png)) {
            assertEquals(1, image.width());
            assertEquals(1, image.height());
        }
    }

    @Test
    void chatTemplateFileIsReadableByNative() {
        // JavaCPP ChatTemplate.load 的 filesystem::path 绑定已在 JNI 修复;
        // 这里用真实文件验证不会抛 bad_alloc。
        ChatTemplate tpl = new ChatTemplate();
        try {
            assertTrue(tpl.load(new BytePointer(ENGINE_DIR)));
        } finally {
            tpl.close();
        }
    }

    @Test
    void engineConfigFilesHaveRequiredFields() throws Exception {
        String cfg = Files.readString(Path.of(ENGINE_DIR, "config.json"));
        assertTrue(cfg.contains("num_hidden_layers"));
        assertTrue(cfg.contains("builder_config"));
    }
}
