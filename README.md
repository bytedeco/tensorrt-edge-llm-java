# TensorRT Edge-LLM JavaCPP Bridge

Generated JavaCPP glue layer and prebuilt native JNI bridge for **NVIDIA TensorRT Edge-LLM v0.12.1**, published under `org.bytedeco` as formal release **`0.12.1-1.5.14`**.

This repository mirrors the transpilation workspace structure exactly: `src/main/java/org/bytedeco/edgellm/...` maps 1:1 into the Java glue JAR, and `native-stage/org/bytedeco/edgellm/*.so` maps 1:1 into the native classifier JAR (`org/bytedeco/edgellm/*.so`, flat layout, platform expressed by classifier).

## Maven coordinates — release `0.12.1-1.5.14`

Two JARs at the same GAV coordinates:

| Artifact | Classifier | Contents |
|---|---|---|
| `org.bytedeco:tensorrt-edge-llm:0.12.1-1.5.14` | *(none)* | Java glue layer only (`.class` + metadata, no `.so`) |
| `org.bytedeco:tensorrt-edge-llm:0.12.1-1.5.14:linux-x86_64` | `linux-x86_64` | Native JNI libraries (`libjni*.so` and companion runtime libs) |

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>tensorrt-edge-llm</artifactId>
  <version>0.12.1-1.5.14</version>
</dependency>
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>tensorrt-edge-llm</artifactId>
  <version>0.12.1-1.5.14</version>
  <classifier>linux-x86_64</classifier>
</dependency>
```

### Runtime requirements

- Linux x86_64, CUDA 13.x, TensorRT 10.x, NVIDIA GPU (sm_89+ for the prebuilt CuTe DSL artifacts; `edgellm.gpu.arch` selects the target architecture when regenerating).
- JDK 11+ (JDK 21+ recommended; `--enable-native-access=ALL-UNNAMED` silences FFM warnings).
- Maven 3.8+ to build from source.
- Large vendor shared libraries (`libnvinfer.so.10`, `libnvrtc.so.13`) are **not** committed because they exceed GitHub's 100 MB per-file limit. Provide them from your local TensorRT / CUDA installation (`/usr/local/cuda`, TensorRT SDK) or via `org.bytedeco:cuda-platform` and `LD_LIBRARY_PATH`.
- All committed `.so` and `.jar` files are strictly under 100 MB. Native binaries are tracked with Git LFS.

## Repository layout

```
.
├── pom.xml                            # Maven dual-JAR packaging (Java glue + native classifier)
├── src/
│   ├── main/java/org/bytedeco/edgellm/  # Generated JavaCPP API (14 packages) + examples
│   ├── main/native/                   # JNI C++ sources
│   └── test/java/org/bytedeco/edgellm/ # JUnit API & benchmark tests
├── native-stage/org/bytedeco/edgellm/ # Prebuilt JNI + companion native libraries
├── cutedsl-include/                   # Baked CuTe DSL headers (per GPU architecture)
├── cuda-stubs/                        # Compatibility C/CUDA headers used during transpilation
├── scripts/                           # Header sanitizer, JavaCPP parse/fix chain, build & stress scripts
├── docs/                              # Binding notes, capability assessment, research docs
└── .github/workflows/                 # CI: mvn install + dual-JAR verification
```

## Generated API packages

`action`, `backends`, `builder`, `common`, `examples`, `global`, `kernels`, `multimodal`, `plugins`, `presets`, `profiling`, `runtime`, `sampler`, `scheduler`.

Global native constants and functions live in `org.bytedeco.edgellm.global.*`.

## Build

```bash
# Build + install both JARs into ~/.m2
mvn -B -DskipTests install

# Run unit/API tests
mvn test
```

Prebuilt binding sources and native libraries are committed, so `mvn install` requires no upstream TensorRT Edge-LLM checkout. To regenerate Java glue or rebuild JNI libraries from upstream C++ headers, see `scripts/regen.sh` and `scripts/jni_build.sh` (set `-Djavacpp.parser.skip=false` / `-Djavacpp.compiler.skip=false` and point `edgellm.source.path`, `tensorrt.*`, `cuda.*` to your local SDKs).

## Benchmarks / examples

Runnable GPU inference and stress examples are under `src/main/java/org/bytedeco/edgellm/examples/`, including `EdgeLLMAdvancedBenchmark`, `MultimodalBenchmark`, `Conversation200Benchmark`, `ChineseChatBenchmark`, and `Wan22EdgeLlmRunner`.

```bash
bash scripts/run_bench.sh /path/to/engine
```

## Known limitations

- `DeploymentOptions` and other C++ structs containing `std::string` are allocated by JavaCPP's zero-initializing allocator (`calloc`), which leaves libstdc++ SSO string pointers at `NULL`; calling C++ methods that assign/copy those strings requires an upstream C++ constructor fix rather than binary patching of JNI entry points. See `docs/BINDING_FIXES_AND_IFB_BENCHMARK.md` for details.
- Vendor TensorRT (`libnvinfer.so.10`) and NVRTC (`libnvrtc.so.13`) libraries must be supplied by the runtime environment due to the 100 MB GitHub file limit.

## License

Apache License 2.0 — see [LICENSE](LICENSE). TensorRT Edge-LLM is a trademark of NVIDIA Corporation; this project is an independent JavaCPP binding and is not affiliated with NVIDIA.
