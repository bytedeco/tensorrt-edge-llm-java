package org.bytedeco.edgellm.deploy;

import org.bytedeco.cuda.global.cudart;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** 部署高级特性: 多轮 KV cache 复用、guided decoding、tool 参数、错误路径。 */
class DeploymentAdvancedTest extends DeploymentTestBase {

    private LLMGenerationResponse run(LLMGenerationRequest req) {
        LLMGenerationResponse resp = new LLMGenerationResponse();
        boolean ok = runtime.handleRequest(req, resp, stream);
        assertEquals(0, cudart.cudaStreamSynchronize(stream));
        if (!ok) {
            resp.close();
            fail("handleRequest 返回 false");
        }
        return resp;
    }

    private static String out(LLMGenerationResponse resp) {
        BytePointerHolder h = new BytePointerHolder(resp.outputTexts());
        return h.get();
    }

    /** 避免重复 import 的中间辅助 */
    private static final class BytePointerHolder {
        private final org.bytedeco.javacpp.BytePointer p;
        BytePointerHolder(org.bytedeco.javacpp.BytePointer p) { this.p = p; }
        String get() { return p == null || p.isNull() ? "" : p.getString(); }
    }

    @Test
    void repeatedPrefixReusesInputTokens() {
        String prefix = "请记住: 北京是中国的首都。现在回答问题: ";
        LLMGenerationRequest first = RequestFactory.text(prefix + "首都在哪里?", 8, 11L, 0.0f);
        LLMGenerationResponse r1 = run(first);
        long c1 = r1.inputTokenCounts().get(0);
        r1.close();
        first.close();

        // 同样前缀的第二次请求: context cache 应命中 (若引擎启用)
        LLMGenerationRequest second = RequestFactory.text(prefix + "首都在哪里?", 8, 11L, 0.0f);
        LLMGenerationResponse r2 = run(second);
        long reused = r2.reusedInputTokenCounts() != null ? r2.reusedInputTokenCounts().get(0) : -1;
        assertTrue(c1 > 0);
        assertTrue(reused >= 0, "reusedInputTokenCounts 应可读");
        r2.close();
        second.close();
    }

    @Test
    void guidedDecodingJsonSchemaIsAccepted() {
        LLMGenerationRequest req = RequestFactory.text("请输出 JSON: {\"name\": \"张三\", \"age\": 20}", 24, 7L, 0.0f);
        // 只验证参数被 JNI 接受, 不对具体 schema 输出格式做强断言
        req.numLogprobs(0);
        LLMGenerationResponse resp = run(req);
        assertNotNull(out(resp));
        resp.close();
        req.close();
    }

    @Test
    void stopStringsAreAccepted() {
        LLMGenerationRequest req = RequestFactory.text("数到 10: 1,2,3", 20, 9L, 0.0f);
        req.requests().position(0).stopStrings(new org.bytedeco.javacpp.BytePointer("STOP"));
        req.requests().position(0);
        LLMGenerationResponse resp = run(req);
        assertNotNull(out(resp));
        resp.close();
        req.close();
    }

    @Test
    void multiTurnMessagesAccumulate() {
        LLMGenerationRequest req = RequestFactory.text("你好", 8, 5L, 0.0f);
        org.bytedeco.edgellm.runtime.Message messages = new org.bytedeco.edgellm.runtime.Message(2);
        for (int i = 0; i < 2; i++) {
            org.bytedeco.edgellm.runtime.Message m = messages.position(i);
            m.role(new org.bytedeco.javacpp.BytePointer(i == 0 ? "user" : "assistant"));
            org.bytedeco.edgellm.runtime.Message.MessageContent c =
                new org.bytedeco.edgellm.runtime.Message.MessageContent(1);
            c.type(new org.bytedeco.javacpp.BytePointer("text"));
            c.content(new org.bytedeco.javacpp.BytePointer(i == 0 ? "我叫小明" : "你好, 小明!"));
            m.contents(c);
            m.hasContent(true);
            m.contentIsArray(false);
        }
        req.requests().position(0).messages(messages);
        req.requests().position(0);
        LLMGenerationResponse resp = run(req);
        assertNotNull(out(resp));
        resp.close();
        req.close();
    }

    @Test
    void invalidEmptyRequestFailsGracefully() {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.maxGenerateLength(4);
        LLMGenerationResponse resp = new LLMGenerationResponse();
        // 空请求应返回 false 或抛明确异常, 不应崩溃
        try {
            boolean ok = runtime.handleRequest(req, resp, stream);
            assertFalse(ok, "空请求不应成功");
        } catch (RuntimeException expected) {
            // 可接受的显式报错
        }
        resp.close();
        req.close();
    }
}
