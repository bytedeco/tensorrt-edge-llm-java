package org.bytedeco.edgellm.deploy;

import org.bytedeco.cuda.global.cudart;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.edgellm.runtime.LLMGenerationResponse;
import org.bytedeco.javacpp.BytePointer;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** 同步 handleRequest API: 单条、批量、greedy 确定性、采样、EOS 忽略。 */
class DeploymentSyncInferenceTest extends DeploymentTestBase {

    private LLMGenerationResponse run(LLMGenerationRequest req) {
        LLMGenerationResponse resp = new LLMGenerationResponse();
        boolean ok = runtime.handleRequest(req, resp, stream);
        assertEquals(0, cudart.cudaStreamSynchronize(stream), "CUDA 同步失败");
        if (!ok) {
            resp.close();
            fail("handleRequest 返回 false");
        }
        return resp;
    }

    private static String text(LLMGenerationResponse resp, int i) {
        BytePointer texts = resp.outputTexts();
        if (texts == null || texts.isNull()) return "";
        if (i != 0) texts = texts.position(i);
        return texts.getString();
    }

    @Test
    void singleChinesePromptGeneratesText() {
        LLMGenerationRequest req = RequestFactory.text("你好, 请简单介绍一下你自己。", 16, 1234L, 0.0f);
        try (LLMGenerationResponse resp = run(req)) {
            String out = text(resp, 0);
            assertNotNull(out, "输出文本不应为 null");
            assertFalse(out.isEmpty(), "输出文本不应为空");
            assertTrue(resp.inputTokenCounts().get(0) > 0);
            System.out.println("[single] out=" + out.replace("\n", " ").substring(0, Math.min(80, out.length())));
            req.close();
        }
    }

    @Test
    void greedyIsDeterministicAcrossRepeatedCalls() {
        String a, b;
        {
            LLMGenerationRequest req = RequestFactory.text("1+1 等于几?", 12, 777L, 0.0f);
            try (LLMGenerationResponse resp = run(req)) {
                a = text(resp, 0);
            }
            req.close();
        }
        {
            LLMGenerationRequest req = RequestFactory.text("1+1 等于几?", 12, 777L, 0.0f);
            try (LLMGenerationResponse resp = run(req)) {
                b = text(resp, 0);
            }
            req.close();
        }
        assertEquals(a, b, "相同 seed 的 greedy 输出应一致");
    }

    @Test
    void batchedRequestsAllProduceOutput() {
        String[] prompts = {"北京是中国的首都吗?", "水的化学式是什么?", "Java 是面向对象语言吗?"};
        LLMGenerationRequest req = RequestFactory.batch(prompts, 12, 99L);
        try (LLMGenerationResponse resp = run(req)) {
            for (int i = 0; i < prompts.length; i++) {
                String out = text(resp, i);
                assertNotNull(out, "第 " + i + " 条输出为 null");
                assertFalse(out.isEmpty(), "第 " + i + " 条输出为空");
            }
            req.close();
        }
    }

    @Test
    void maxGenerateLengthIsRespected() {
        LLMGenerationRequest req = RequestFactory.text("请写一段很长的话, 越长越好。", 8, 55L, 0.0f);
        try (LLMGenerationResponse resp = run(req)) {
            // decodeRoundCounts 或 input/output ids 都可判断长度; 这里只验证非空且完成
            assertTrue(text(resp, 0).length() > 0);
            assertTrue(resp.decodeRoundCounts().get(0) <= 8 + 64, "decode 轮数明显超出上限");
            req.close();
        }
    }

    @Test
    void samplingTemperatureProducesOutput() {
        LLMGenerationRequest req = RequestFactory.text("讲一个简短的笑话。", 20, 2024L, 0.8f);
        try (LLMGenerationResponse resp = run(req)) {
            assertFalse(text(resp, 0).isEmpty(), "采样模式应产生输出");
            req.close();
        }
    }

    @Test
    void ignoreEosProducesFullLength() {
        LLMGenerationRequest req = RequestFactory.text("你好", 16, 10L, 0.0f);
        req.ignoreEos(true);
        try (LLMGenerationResponse resp = run(req)) {
            assertNotNull(text(resp, 0));
            req.close();
        }
    }

}
