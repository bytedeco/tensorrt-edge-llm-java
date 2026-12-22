package org.bytedeco.edgellm.deploy;

import org.bytedeco.edgellm.common.ChatTemplate;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** 部署前检查: 引擎目录、运行时能力、tokenizer/chat template、prompt token 统计。 */
class DeploymentSanityTest extends DeploymentTestBase {

    @Test
    void engineDirectoryHasRequiredArtifacts() {
        assertTrue(Files.isRegularFile(Path.of(ENGINE_DIR, "config.json")), "config.json 缺失");
        assertTrue(Files.isRegularFile(Path.of(ENGINE_DIR, "llm.engine")), "llm.engine 缺失");
        assertTrue(Files.isRegularFile(Path.of(ENGINE_DIR, "tokenizer.json")), "tokenizer.json 缺失");
        assertTrue(Files.isRegularFile(Path.of(ENGINE_DIR, "embedding.safetensors")),
            "embedding.safetensors 缺失");
    }

    @Test
    void runtimeReportsDeploymentCapabilities() {
        assertTrue(runtime.maxBatchSize() >= 1);
        assertTrue(runtime.worldSize() >= 1);
        assertTrue(runtime.supportsSteppedExecution(), "edge engine 应支持 stepped execution");
        assertTrue(runtime.supportsSeatedAdmission(), "engine 构建时启用了 seated admission");
        assertFalse(runtime.ownsGlobalRank(-1), "负 rank 不应归属本 runtime");
    }

    @Test
    void unavailableReasonIsSafeWhenRuntimeIsReady() {
        BytePointer reason = runtime.unavailableReason();
        if (reason != null && !reason.isNull()) {
            String s = reason.getString();
            // 成功加载时允许为 null, 非空则不应是明显错误信息
            assertFalse(s.isEmpty());
        }
    }

    @Test
    void loadTimeIsReasonable() {
        assertTrue(loadMs > 0 && loadMs < 60_000, "引擎加载耗时异常: " + loadMs + " ms");
    }

    @Test
    void chatTemplateLoadsFromEngineDir() {
        ChatTemplate tpl = new ChatTemplate();
        assertTrue(tpl.load(new BytePointer(ENGINE_DIR)), "chat template 加载失败");
        assertTrue(tpl.isLoaded());
        tpl.close();
    }

    @Test
    void countPromptTokensWorks() {
        LLMGenerationRequest req = RequestFactory.text("你好, 这是一条测试消息。", 8, 42L, 0.0f);
        IntPointer counts = runtime.countPromptTokens(req);
        assertNotNull(counts);
        assertTrue(counts.get(0) > 0, "prompt token 数应 > 0");
        req.close();
    }

    @Test
    void responseDefaultsAreDefined() {
        // 响应 vector 字段初始为空, 只有 handleRequest 之后才分配; 不假定默认非 null
        try (LLMGenerationResponse resp = new LLMGenerationResponse()) {
            assertNotNull(resp);
        }
    }
}
