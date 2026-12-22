/*
 * 媒体加载桥接 (手写, 非代码生成)。
 *
 * 为什么需要它:
 *   上游把 loadRgbImageFromFile / loadRgbVideoFromFrames /
 *   loadAudioDataFromFile 这些写成 **命名空间级自由函数**
 *   (trt_edgellm::rt::imageUtils 与 ::rt::audioUtils), 而 JavaCPP
 *   只对 class / struct 成员生成绑定, 所以
 *   org.bytedeco.edgellm.global.Multimodal 里这些函数只剩注释,
 *   Java 侧没有任何途径把 .jpg / .wav 变成 ImageData / AudioData。
 *   多模态示例因此必须自己提供这些入口。
 *
 * JNI 方法名固定在 org.bytedeco.edgellm.examples.MediaLoader 上,
 * 由 scripts/native_link.sh 编进 libjniMedia.so。
 */
#include <jni.h>

#include "common/tensor.h"
#include "runtime/audioUtils.h"
#include "runtime/imageUtils.h"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <new>
#include <string>
#include <vector>

namespace {

// ImageData / AudioData 都是 C++ 值类型, Java 侧用 long 持有它们的堆对象。
// 句柄直接就是对象地址 (不能包一层结构体, 否则 Java 侧按 ImageData* 解读
// 那个包装结构会读到垃圾值); 释放时按各自类型区分, 见 surface 的
// nativeFreeImage / nativeFreeAudio。

template <typename T>
jlong toHandle(T const& value) {
    auto* payload = new (std::nothrow) T(value);
    return reinterpret_cast<jlong>(payload);
}

void throwJava(JNIEnv* env, char const* what) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls != nullptr) {
        env->ThrowNew(cls, what);
    }
}

void releaseImage(jlong handle) {
    delete reinterpret_cast<trt_edgellm::rt::imageUtils::ImageData*>(handle);
}

void releaseAudio(jlong handle) {
    delete reinterpret_cast<trt_edgellm::rt::audioUtils::AudioData*>(handle);
}

// 读取 jstring 为 std::string; 返回 false 表示 JVM 已抛异常。
bool readString(JNIEnv* env, jstring value, std::string& out) {
    if (value == nullptr) {
        return false;
    }
    char const* raw = env->GetStringUTFChars(value, nullptr);
    if (raw == nullptr) {
        return false;
    }
    out.assign(raw);
    env->ReleaseStringUTFChars(value, raw);
    return true;
}

} // namespace

extern "C" {

/*
 * 从文件加载图片 -> RGB ImageData 句柄。
 *   static native long loadImageFromFile(String path);
 */
JNIEXPORT jlong JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_loadImageFromFile(
        JNIEnv* env, jclass, jstring path) {
    std::string filePath;
    if (!readString(env, path, filePath)) {
        if (env->ExceptionCheck() == JNI_FALSE) {
            throwJava(env, "图片路径为 null");
        }
        return 0;
    }
    try {
        return toHandle(trt_edgellm::rt::imageUtils::loadRgbImageFromFile(filePath));
    } catch (std::exception const& e) {
        throwJava(env, e.what());
        return 0;
    } catch (...) {
        throwJava(env, "加载图片时发生未知异常");
        return 0;
    }
}

/*
 * 从内存中的编码字节加载图片 (jpg/png 等)。
 *   static native long loadImageFromBytes(byte[] data);
 */
JNIEXPORT jlong JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_loadImageFromBytes(
        JNIEnv* env, jclass, jbyteArray data) {
    if (data == nullptr) {
        throwJava(env, "图片字节为 null");
        return 0;
    }
    jsize len = env->GetArrayLength(data);
    // 用 GetByteArrayElements 而不是 GetPrimitiveArrayCritical: 解码过程会分配内存。
    jbyte* bytes = env->GetByteArrayElements(data, nullptr);
    if (bytes == nullptr) {
        return 0;
    }
    jlong handle = 0;
    try {
        handle = toHandle(trt_edgellm::rt::imageUtils::loadRgbImageFromEncodedBytes(
                reinterpret_cast<unsigned char const*>(bytes), static_cast<size_t>(len)));
    } catch (std::exception const& e) {
        throwJava(env, e.what());
    } catch (...) {
        throwJava(env, "解码图片字节时发生未知异常");
    }
    env->ReleaseByteArrayElements(data, bytes, JNI_ABORT);
    return handle;
}

/*
 * 把若干等尺寸的帧文件堆叠成一个 4D [T, H, W, C] 的 ImageData (视频理解入口)。
 *   static native long loadVideoFromFrames(String[] framePaths, double fps);
 */
JNIEXPORT jlong JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_loadVideoFromFrames(
        JNIEnv* env, jclass, jobjectArray framePaths, jdouble fps) {
    if (framePaths == nullptr) {
        throwJava(env, "帧路径数组为 null");
        return 0;
    }
    jsize count = env->GetArrayLength(framePaths);
    std::vector<std::string> paths;
    paths.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        auto element = static_cast<jstring>(env->GetObjectArrayElement(framePaths, i));
        if (element == nullptr) {
            throwJava(env, "帧路径中存在 null 元素");
            return 0;
        }
        std::string framePath;
        bool ok = readString(env, element, framePath);
        env->DeleteLocalRef(element);
        if (!ok) {
            throwJava(env, "无法读取帧路径字符串");
            return 0;
        }
        paths.push_back(std::move(framePath));
    }
    try {
        return toHandle(trt_edgellm::rt::imageUtils::loadRgbVideoFromFrames(
                paths, static_cast<double>(fps)));
    } catch (std::exception const& e) {
        throwJava(env, e.what());
        return 0;
    } catch (...) {
        throwJava(env, "加载视频帧时发生未知异常");
        return 0;
    }
}

/*
 * 从文件加载音频 (wav/mp3/flac), 内部重采样到 targetSampleRate。
 * 上游签名是 bool + 出参, 这里映射成: 成功返回句柄, 失败抛异常。
 *   static native long loadAudioFromFile(String path, int targetSampleRate);
 */
JNIEXPORT jlong JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_loadAudioFromFile(
        JNIEnv* env, jclass, jstring path, jint targetSampleRate) {
    std::string filePath;
    if (!readString(env, path, filePath)) {
        if (env->ExceptionCheck() == JNI_FALSE) {
            throwJava(env, "音频路径为 null");
        }
        return 0;
    }
    try {
        auto audio = new (std::nothrow) trt_edgellm::rt::audioUtils::AudioData();
        if (audio == nullptr) {
            throwJava(env, "为 AudioData 分配内存失败");
            return 0;
        }
        if (!trt_edgellm::rt::audioUtils::loadAudioDataFromFile(
                    std::filesystem::path(filePath), static_cast<int32_t>(targetSampleRate), *audio)) {
            delete audio;
            throwJava(env, ("无法加载或解码音频: " + filePath).c_str());
            return 0;
        }
        return reinterpret_cast<jlong>(audio);    } catch (std::exception const& e) {
        throwJava(env, e.what());
        return 0;
    } catch (...) {
        throwJava(env, "加载音频时发生未知异常");
        return 0;
    }
}

/*
 * 释放 load* 创建的句柄。图片与音频是两个不同类型, 必须分开释放,
 * 否则 delete 的析构函数会落在错误的类型上。
 *   static native void nativeFreeImage(long handle);
 */
JNIEXPORT void JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_nativeFreeImage(
        JNIEnv*, jclass, jlong handle) {
    releaseImage(handle);
}

/*
 *   static native void nativeFreeAudio(long handle);
 */
JNIEXPORT void JNICALL Java_org_bytedeco_edgellm_examples_MediaLoader_nativeFreeAudio(
        JNIEnv*, jclass, jlong handle) {
    releaseAudio(handle);
}

} // extern "C"
