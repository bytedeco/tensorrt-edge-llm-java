package org.bytedeco.edgellm;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;

import org.bytedeco.javacpp.Loader;
import org.junit.jupiter.api.Test;

/**
 * native 冒烟测试: 验证每个全局类能加载对应 JNI 动态库并链接成功。
 * 需要先构建 native 库, 并加上 -Dedgellm.native.tests=true 运行。
 */
class NativeLoadTest {

    private static final List<Class<?>> GLOBALS = List.of(
        org.bytedeco.edgellm.global.Common.class,
        org.bytedeco.edgellm.global.Runtime.class,
        org.bytedeco.edgellm.global.Scheduler.class,
        org.bytedeco.edgellm.global.Sampler.class,
        org.bytedeco.edgellm.global.Builder.class,
        org.bytedeco.edgellm.global.Multimodal.class,
        org.bytedeco.edgellm.global.Action.class,
        org.bytedeco.edgellm.global.Profiling.class,
        org.bytedeco.edgellm.global.Backends.class,
        org.bytedeco.edgellm.global.Kernels.class,
        org.bytedeco.edgellm.global.Plugins.class
    );

    @Test
    void allGlobalClassesLink() {
        for (Class<?> c : GLOBALS) {
            assertDoesNotThrow(() -> Loader.load(c), "加载失败: " + c.getName());
        }
    }
}
