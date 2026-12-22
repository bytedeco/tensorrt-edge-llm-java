#!/usr/bin/env bash
# 将已修复的 JNI 源编译链接为 native 共享库 (libjni*.so)
# 用法: scripts/native_link.sh [--clean]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SRC=${SRC:-target/javacpp}
OUT=${OUT:-target/classes/org/bytedeco/edgellm}
# native 库直接平铺在 org/bytedeco/edgellm/ 下, 不再建平台子目录:
#   平台信息由 native jar 的 classifier (-linux-x86_64) 表达,
#   JavaCPP 默认会在资源路径后追加 "/<platform>", 因此不带平台后缀的布局
#   需要运行时配合 -Dorg.bytedeco.javacpp.platform.library.path=org/bytedeco/edgellm/
#   (以及 preloadresource 同名项, 让 findLibrary 走 libraryPath.equals(resource)
#   的特判分支, 从而不再拼接平台子目录)。这条约束由 BaseTypeMap 在
#   静态初始化时自动设置, 使用者无需手动传 JVM 参数。
EDGELLM_LIB=${EDGELLM_LIB:-target/upstream/edgellm/libs}
TRT_LIB=/home/muller/trt10_root/lib
CUDA=/home/muller/cuda-local/usr/local/cuda-13.2/targets/x86_64-linux
CUDA_LIB=$CUDA/lib
JH=$(dirname "$(dirname "$(readlink -f "$(which java)")")")
CP=$(find ~/.m2 -name "javacpp-1.5.14.jar" | head -1)
SRCROOT=/home/muller/下载/TensorRT-Edge-LLM-0.12.1
# CuTe DSL 宏按目标架构生成 (EDGELLM_GPU_ARCH 默认本机架构)
GPU_ARCH=${EDGELLM_GPU_ARCH:-$(python3 -c "import sys; sys.path.insert(0,'scripts'); from cutedsl_config import detect_arch; print(detect_arch())")}
CUTE_DEFS=$(python3 scripts/cutedsl_config.py --arch "$GPU_ARCH" --defs)
CUTE_INC=$(python3 scripts/cutedsl_config.py --arch "$GPU_ARCH" --include-dir)
DEFS="$(grep -oE '<compilerOption>-D[^<]+' pom.xml | sed 's/<compilerOption>//' | sed -E 's/-DCUTE_DSL_[^ ]*//g' | tr '\n' ' ') $CUTE_DEFS"

INC=(-I"$JH/include" -I"$JH/include/linux" -I"$CP"
     -I"$SRCROOT/cpp" -I/home/muller/miniconda3/include
     -I"$SRCROOT/3rdParty/inja/include" -I"$SRCROOT/3rdParty/xgrammar/include"
     -I/home/muller/trt10_root/include
     -I"$CUDA/include"
     -Icuda-stubs -I"$CUTE_INC")

LIBS=(-L"$OUT" -ledgellm_jnicudart
      -L"$EDGELLM_LIB" -L"$TRT_LIB" -L"$CUDA_LIB"
            # 上游把 Edge-LLM 拆成了多个静态库, 彼此之间有循环依赖
      # (core 引用 ChatTemplate/xgrammar/Builder, 后者又引用 core)。
      # 必须用 --start-group 让链接器反复扫描, 否则会出现
      # "undefined symbol: trt_edgellm::chat_template::ChatTemplate::ChatTemplate()"
      # 这类只在运行时才暴露的符号缺失。
      -Wl,--start-group
        -ledgellm_core -ledgellm_kernels -ledgellm_builder_java
        "$EDGELLM_LIB/libedgellmChatTemplate.a"
        "$EDGELLM_LIB/libedgellmApplicationSupport.a"
        "$EDGELLM_LIB/libedgellmPluginJit.a"
        "$EDGELLM_LIB/libxgrammarCore.a"
      -Wl,--end-group
      -lNvInfer_edgellm_plugin -lnvinfer -lnvinfer_plugin -lnvonnxparser
      -lcudart -lcublas -lcublasLt -lcudadevrt -lnvrtc
      # RUNPATH 只留 $ORIGIN, 一个绝对路径都不留:
      #   打包进 jar 后 JavaCPP 会把 org/bytedeco/edgellm/*.so 解压到
      #   ~/.javacpp/cache/<jar>/org/bytedeco/edgellm/ 再加载, 彼此是同目录邻居。
      #   构建机的 target/classes、target/upstream、trt10_root、cuda-local 这些
      #   绝对路径在依赖方机器上都不存在, 留着既没用又会误导排查
      #   (之前就是靠 RUNPATH 里的构建目录才误以为"能跑")。
      #   所以所有运行时依赖都必须复制到 $OUT 里平铺共存, 见文件末尾的
      #   bundle_runtime_deps()。
      # 注意 $ORIGIN 必须用单引号交给链接器, 不能让 bash 展开。
      -Wl,-rpath,'$ORIGIN'
      -Wl,--allow-shlib-undefined)

[[ "${1:-}" == "--clean" ]] && rm -rf "$OUT"
mkdir -p "$OUT"

fail=0
build_one() {
    local f=$1
    shift
    local name=$(basename "$f" .cpp)
    local so="$OUT/lib$name.so"
    # jnijavacpp.cpp 生成的公共库必须改名:
    #   JavaCPP 官方 javacpp jar 里也有一个同名的 libjnijavacpp.so,
    #   两者内容完全不同 —— 官方那份导出 324 个 Java_org_bytedeco_javacpp_*
    #   符号(JavaCPP 核心 Pointer 类要用), 我们这份导出 73 个 CUDA
    #   __fatbinwrap_* 符号(下游 libjni*.so 链接设备代码要用)。
    #   同名会在两种情况下互相顶掉: 一是 native 库平铺到同一目录后 JavaCPP
    #   按名字命中错误的那份, 二是 java.library.path 顺序不确定时随机失败。
    #   改成 edgellm_jnicudart 后两份可以共存。
    if [[ $name == jnijavacpp ]]; then
        so="$OUT/libedgellm_jnicudart.so"
    fi
    echo "==> 编译链接 $so"
    local extra=()
    if [[ $name == jniPlugins ]]; then
        # 插件库以 -fvisibility=hidden 编译, 其类 vtable 不对外导出;
        # 直接链入插件目标文件 (排除 cmake_device_link.o 避免设备链接符号重复定义)。
        local objdir=target/upstream/build/cpp/CMakeFiles/NvInfer_edgellm_plugin.dir
        if [[ -d $objdir ]]; then
            mapfile -t extra < <(find "$objdir" -name "*.o" ! -name "cmake_device_link.o")
        fi
    fi
    g++ -std=c++17 -O2 -shared -fPIC -Wno-deprecated-declarations "${INC[@]}" $DEFS \
        "$f" "${extra[@]}" "$@" -o "$so" "${LIBS[@]}" || { echo "!! 失败: $name"; fail=1; }
}
# 修正 JavaCPP 对 vector<string> setter / filesystem::path 参数的类型翻译错误
python3 scripts/fix_generated_jni.py "$SRC"/jni*.cpp

# 先单独强制把 libedgellmChatTemplate.a 中的 chatTemplate.cpp.o 链进
# libjniRuntime.so (通过 --whole-archive 仅作用于该静态库), 否则
# ChatTemplate::ChatTemplate()/load()/apply() 会在运行期 symbol lookup error。
RUNTIME_EXTRA=()
if [[ -f "$EDGELLM_LIB/libedgellmChatTemplate.a" ]]; then
    RUNTIME_EXTRA=(-Wl,--whole-archive "$EDGELLM_LIB/libedgellmChatTemplate.a" -Wl,--no-whole-archive)
fi
build_one "$SRC/jnijavacpp.cpp"
for f in "$SRC"/jni*.cpp; do
    [[ $(basename "$f") == jnijavacpp.cpp ]] && continue
    if [[ $(basename "$f" .cpp) == jniRuntime ]]; then
        build_one "$f" "${RUNTIME_EXTRA[@]}"
    else
        build_one "$f"
    fi
done

# DeploymentOptions 的 C++ SSO 不变量补丁 (见脚本说明)
python3 scripts/patch_deployment_options_abi.py "$OUT/libjniRuntime.so"
python3 scripts/verify_native_symbols.py "$OUT"



# 手写桥接: 上游的媒体加载是命名空间自由函数, JavaCPP 不生成绑定,
# 所以 libjniMedia.so 不来自 target/javacpp, 而是 src/main/native 下的源文件。
if [[ -f src/main/native/mediaLoaderBridge.cpp ]]; then
    echo "==> 编译链接 $OUT/libjniMedia.so (手写媒体桥接)"
    g++ -std=c++17 -O2 -shared -fPIC -Wno-deprecated-declarations "${INC[@]}" $DEFS \
        src/main/native/mediaLoaderBridge.cpp -o "$OUT/libjniMedia.so" "${LIBS[@]}" \
        || { echo "!! 失败: jniMedia"; fail=1; }
fi

# 插件库必须作为独立 .so 一起发布, 不能被链进 libjniPlugins.so 就算了:
#   upstream 的 loadEdgellmPluginLib() 是 dlopen 一个独立的
#   libNvInfer_edgellm_plugin.so 来取 initEdgellmPlugins 符号, 而它找库的顺序是
#   ① $EDGELLM_PLUGIN_PATH ② <本模块所在目录>/pluginName
#   ③ <本模块所在目录>/lib/pluginName ④ 裸 SONAME(靠 RUNPATH)。
#   本模块指 libjniCommon.so 等, 运行时会被 JavaCPP 解到
#   ~/.javacpp/cache/<jar>/org/bytedeco/edgellm/ —— 所以 plugin 只要也在
#   同一目录下, 候选 ② 就能直接命中, 不再依赖构建机的绝对路径。
# 复制真实文件而不是符号链接: jar 打包不保留符号链接语义, upstream 的
#   .so -> .so.1 -> .so.1.0 三级链在这里会退化成普通文件。
PLUGIN_SRC=$EDGELLM_LIB/libNvInfer_edgellm_plugin.so.1.0
if [[ -f $PLUGIN_SRC ]]; then
    echo "==> 复制 $OUT/libNvInfer_edgellm_plugin.so"
    cp -f "$PLUGIN_SRC" "$OUT/libNvInfer_edgellm_plugin.so" || { echo "!! 失败: plugin"; fail=1; }
else
    echo "!! 找不到 $PLUGIN_SRC, 插件库将缺失"
    fail=1
fi

# ---------------------------------------------------------------------------
# 把运行时依赖一并复制进来
# ---------------------------------------------------------------------------
# RUNPATH 只留 $ORIGIN 之后, libnvinfer / libnvonnxparser / libnvrtc /
# libcudart 都必须和 libjni*.so 平铺在同一目录, 否则依赖方机器上加载就断。
# 这些库在构建机上分别来自 TensorRT SDK 与 CUDA toolkit (系统里也装了一份,
# 版本未必一致), 全部按 SONAME 复制过来, 保证与链接时用的完全同一份二进制。
#
# 用 SONAME 命名(如 libnvinfer.so.10)而不是 .so.10.16.1:
#   加载器解析的是 NEEDED 里记的 SONAME, 文件名必须与之匹配。上游的多级
#   .so -> .so.1 -> .so.1.0 软链在 jar 里无法保留, 所以直接复制成 SONAME。
bundle_runtime_deps() {
    local -a wanted=(
        "$TRT_LIB/libnvinfer.so.10"
        "$TRT_LIB/libnvonnxparser.so.10"
        "$CUDA_LIB/libnvrtc.so.13"
        "$CUDA_LIB/libcudart.so.13"
    )
    local lib real
    for lib in "${wanted[@]}"; do
        if [[ ! -e $lib ]]; then
            echo "!! 缺少运行时依赖: $lib"
            fail=1
            continue
        fi
        # 软链要解引用: cp -L 保证拿到真实内容
        real=$(readlink -f "$lib")
        echo "==> 复制运行时依赖 $(basename "$lib") ($(numfmt --to=iec "$(stat -c%s "$real")"))"
        cp -Lf "$real" "$OUT/$(basename "$lib")" || { echo "!! 失败: $lib"; fail=1; }
    done
}
bundle_runtime_deps

# 所有 .so 统一收口到 $ORIGIN, 防止某个库残留构建期的绝对路径:
#   * 自己链接出来的 libjni*.so 已由 -rpath '$ORIGIN' 保证;
#   * 直接复制过来的三方库(plugin / nvinfer / nvrtc ...) 里可能带着发行方
#     写的绝对 RUNPATH, 这里一并改掉。
if command -v patchelf >/dev/null 2>&1; then
    for so in "$OUT"/*.so; do
        cur=$(patchelf --print-rpath "$so" 2>/dev/null || true)
        if [[ "$cur" != "\$ORIGIN" ]]; then
            patchelf --set-rpath '$ORIGIN' "$so" 2>/dev/null \
                && echo "==> RUNPATH -> \$ORIGIN : $(basename "$so")" \
                || { echo "!! patchelf 失败: $(basename "$so")"; fail=1; }
        fi
    done
else
    echo "!! 没有 patchelf, 复制来的三方库可能残留绝对 RUNPATH"
    fail=1
fi

[[ $fail -eq 0 ]] && echo "全部 native 库构建成功" && ls -la "$OUT"
exit $fail
