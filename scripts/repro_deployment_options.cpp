// 最小复现: 检查 DeploymentOptions 的 C++ 侧聚合初始化 + 按值拷贝是否正常。
// 编译: g++ -std=c++17 -I<edgellm>/cpp -I<trt>/include -I<cuda>/include repro.cpp
#include "runtime/config/deploymentOptions.h"

#include <cstdio>
#include <string>

int main() {
    using trt_edgellm::rt::DeploymentOptions;

    // 1) 默认构造 + 赋值字符串 (等价于 JNI setter 的效果)
    DeploymentOptions a;
    a.engineDir = "/home/muller/qwen3_0.6b_edge_engine";
    std::printf("a.engineDir = %s (len=%zu)\n", a.engineDir.c_str(), a.engineDir.size());

    // 2) 按值拷贝 (等价于 @ByVal 传参)
    DeploymentOptions b = a;
    std::printf("b.engineDir = %s (len=%zu)\n", b.engineDir.c_str(), b.engineDir.size());

    // 3) 聚合初始化 (等价于字符串重载委托构造)
    DeploymentOptions c{a.engineDir, "", {}, std::nullopt, {}, {}, "/home/muller/models/Qwen3-0.6B", {}, {},
        std::nullopt};
    std::printf("c.engineDir = %s  c.checkpointDir = %s\n", c.engineDir.c_str(), c.checkpointDir.c_str());

    // 4) sizeof 供 Java 侧对照
    std::printf("sizeof(DeploymentOptions) = %zu\n", sizeof(DeploymentOptions));
    return 0;
}
