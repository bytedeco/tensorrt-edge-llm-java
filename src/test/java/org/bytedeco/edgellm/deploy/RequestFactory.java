package org.bytedeco.edgellm.deploy;

import org.bytedeco.edgellm.runtime.Message;
import org.bytedeco.edgellm.runtime.LLMGenerationRequest;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.LongPointer;

/** 构造部署测试用的 LLMGenerationRequest。 */
final class RequestFactory {
    private RequestFactory() {}

    /** 单条文本请求, 用 chat template。 */
    static LLMGenerationRequest text(String prompt, int maxTokens, long seed, float temperature) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.temperature(temperature);
        req.topP(1.0f);
        req.topK(temperature == 0.0f ? 1 : 50);
        req.maxGenerateLength(maxTokens);
        req.samplingSeed(new LongPointer(1).put(seed));
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);

        LLMGenerationRequest.Request r = new LLMGenerationRequest.Request(1);
        r.position(0);
        Message m = new Message(1);
        m.position(0);
        m.role(new BytePointer("user"));
        Message.MessageContent c = new Message.MessageContent(1);
        c.position(0);
        c.type(new BytePointer("text"));
        c.content(new BytePointer(prompt));
        m.contents(c);
        m.hasContent(true);
        m.contentIsArray(false);
        r.messages(m);
        req.requests(r);
        return req;
    }

    /** 批量请求: 每条一个 prompt。 */
    static LLMGenerationRequest batch(String[] prompts, int maxTokens, long seed) {
        LLMGenerationRequest req = new LLMGenerationRequest();
        req.temperature(0.0f);
        req.topP(1.0f);
        req.topK(1);
        req.maxGenerateLength(maxTokens);
        req.samplingSeed(new LongPointer(prompts.length));
        for (int s = 0; s < prompts.length; s++) {
            req.samplingSeed().position(s).put(seed + s);
        }
        req.samplingSeed().position(0);
        req.applyChatTemplate(true);
        req.addGenerationPrompt(true);

        LLMGenerationRequest.Request reqArray = new LLMGenerationRequest.Request(prompts.length);
        for (int i = 0; i < prompts.length; i++) {
            LLMGenerationRequest.Request r = reqArray.position(i);
            Message m = new Message(1);
            m.position(0);
            m.role(new BytePointer("user"));
            Message.MessageContent c = new Message.MessageContent(1);
            c.position(0);
            c.type(new BytePointer("text"));
            c.content(new BytePointer(prompts[i]));
            m.contents(c);
            m.hasContent(true);
            m.contentIsArray(false);
            r.messages(m);
        }
        reqArray.position(0);
        req.requests(reqArray);
        return req;
    }
}
