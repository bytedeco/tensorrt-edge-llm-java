package org.bytedeco.edgellm.examples;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Wan2.2-TI2V-5B Q4_K_M 图生视频 (I2V) 顶级并发压测示例。
 *
 * <p>重要说明 (与 Edge-LLM builder 的能力边界):</p>
 * <ul>
 *   <li>Edge-LLM 0.12.1 的 LLMBuilder / VisualBuilder / AudioBuilder 只支持自回归
 *       LLM + 视觉/音频理解编码器 + TTS/action; 不支持 DiT 扩散类文生图/图生视频模型,
 *       因此 Wan2.2 不能通过本项目 builder 构建 .engine。</li>
 *   <li>Wan GGUF 是 llama.cpp/ComfyUI-GGUF 格式, JavaCPP PyTorch 无法直接加载。
 *       当前唯一能在 8GB 显存跑通 Q4_K_M 的路径是 ComfyUI + ComfyUI-GGUF。</li>
 *   <li>本示例用纯 Java HTTP 客户端驱动 ComfyUI /prompt API, 提交 I2V 工作流,
 *       4/8 并发, 统计端到端延迟、视频成功率、帧吞吐, 并采集 nvidia-smi 显存。</li>
 * </ul>
 *
 * <p>前置条件:</p>
 * <ol>
 *   <li>ComfyUI 已启动: python main.py --listen 127.0.0.1 --port 8188</li>
 *   <li>模型已放好: models/unet/wan2.2-ti2v-5b-Q4_K_M.gguf,
 *       models/text_encoders/umt5_xxl_int8_convrot.safetensors,
 *       models/clip_vision/clip_vision_h.safetensors,
 *       models/vae/wan2.2_vae.safetensors</li>
 * </ol>
 *
 * <p>用法:</p>
 * <pre>
 * java ... org.bytedeco.edgellm.examples.Wan22I2VBenchmark \
 *   --comfy http://127.0.0.1:8188 \
 *   --image /path/to/input.png \
 *   --requests 8 --concurrency 4 \
 *   --width 480 --height 832 --frames 49 --steps 20
 * </pre>
 */
public final class Wan22I2VBenchmark {

    private static final String GGUF_UNET = "wan2.2-ti2v-5b-Q4_K_M.gguf";
    private static final String TEXT_ENCODER = "umt5_xxl_int8_convrot.safetensors";
    private static final String CLIP_VISION = "clip_vision_h.safetensors";
    private static final String VAE = "wan2.2_vae.safetensors";

    private final HttpClient http;
    private final String comfyUrl;

    private Wan22I2VBenchmark(String comfyUrl) {
        this.comfyUrl = comfyUrl.endsWith("/") ? comfyUrl.substring(0, comfyUrl.length() - 1) : comfyUrl;
        this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    }

    public static void main(String[] args) throws Exception {
        Cli cli = Cli.parse(args);
        Wan22I2VBenchmark bench = new Wan22I2VBenchmark(cli.comfyUrl);

        System.out.println("=== Wan2.2-TI2V-5B Q4_K_M I2V 并发压测 ===");
        System.out.println("ComfyUI: " + cli.comfyUrl);
        System.out.println("并发=" + cli.concurrency + " 请求数=" + cli.requests
                + " 分辨率=" + cli.width + "x" + cli.height + " 帧=" + cli.frames + " steps=" + cli.steps);
        System.out.println("注意: Edge-LLM builder 不支持 Wan/DiT; 本示例走 ComfyUI-GGUF 推理栈。");

        String health = bench.get("/system_stats");
        System.out.println("ComfyUI 状态: " + health.substring(0, Math.min(200, health.length())));

        byte[] imageBytes = Files.readAllBytes(Paths.get(cli.imagePath));
        String imageName = "input_" + System.nanoTime() + ".png";
        bench.uploadImage(imageName, imageBytes);

        ExecutorService pool = Executors.newFixedThreadPool(cli.concurrency);
        List<Future<Result>> futures = new ArrayList<>();
        AtomicInteger sequence = new AtomicInteger();
        long wallStart = System.nanoTime();
        for (int i = 0; i < cli.requests; i++) {
            final int reqIndex = i;
            futures.add(pool.submit((Callable<Result>) () -> {
                String prompt = cli.prompts.get(reqIndex % cli.prompts.size());
                return bench.submitAndWait(imageName, prompt, sequence.incrementAndGet(),
                        cli.width, cli.height, cli.frames, cli.steps, cli.seedBase + reqIndex);
            }));
        }

        List<Result> results = new ArrayList<>();
        for (Future<Result> f : futures) {
            try {
                results.add(f.get());
            } catch (Exception e) {
                results.add(Result.failed(e));
            }
        }
        long wallNs = System.nanoTime() - wallStart;
        pool.shutdownNow();

        printReport(results, wallNs, cli);
        bench.printVram();
    }

    private String get(String path) throws Exception {
        HttpResponse<String> r = http.send(HttpRequest.newBuilder(URI.create(comfyUrl + path))
                .timeout(Duration.ofSeconds(30)).GET().build(), HttpResponse.BodyHandlers.ofString());
        if (r.statusCode() != 200) {
            throw new IOException("GET " + path + " -> HTTP " + r.statusCode() + ": " + r.body());
        }
        return r.body();
    }

    private void uploadImage(String name, byte[] bytes) throws Exception {
        String boundary = "----WanBench" + System.nanoTime();
        byte[] head = ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\""
                + name + "\"\r\nContent-Type: image/png\r\n\r\n").getBytes(StandardCharsets.UTF_8);
        byte[] tail = ("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8);
        byte[] body = new byte[head.length + bytes.length + tail.length];
        System.arraycopy(head, 0, body, 0, head.length);
        System.arraycopy(bytes, 0, body, head.length, bytes.length);
        System.arraycopy(tail, 0, body, head.length + bytes.length, tail.length);

        HttpRequest req = HttpRequest.newBuilder(URI.create(comfyUrl + "/upload/image"))
                .timeout(Duration.ofSeconds(60))
                .header("Content-Type", "multipart/form-data; boundary=" + boundary)
                .POST(HttpRequest.BodyPublishers.ofByteArray(body)).build();
        HttpResponse<String> r = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (r.statusCode() != 200) {
            throw new IOException("upload image -> HTTP " + r.statusCode() + ": " + r.body());
        }
    }

    private Result submitAndWait(String imageName, String prompt, int seq,
                                 int width, int height, int frames, int steps, long seed) {
        long start = System.nanoTime();
        try {
            String workflow = buildWorkflow(imageName, prompt, width, height, frames, steps, seed);
            HttpRequest req = HttpRequest.newBuilder(URI.create(comfyUrl + "/prompt"))
                    .timeout(Duration.ofSeconds(60))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(workflow, StandardCharsets.UTF_8)).build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() != 200) {
                return new Result(seq, false, System.nanoTime() - start, 0,
                        "HTTP " + resp.statusCode() + ": " + resp.body());
            }
            String promptId = Json.stringField(resp.body(), "prompt_id");
            if (promptId == null || promptId.isEmpty()) {
                return new Result(seq, false, System.nanoTime() - start, 0, "no prompt_id: " + resp.body());
            }

            long deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(30);
            String historyJson;
            while (System.nanoTime() < deadline) {
                historyJson = get("/history/" + promptId);
                Map<String, Object> obj = Json.parseObject(historyJson);
                if (obj.containsKey(promptId)) {
                    List<String> videoNames = Json.findOutputGifs(obj, promptId);
                    if (!videoNames.isEmpty()) {
                        byte[] video = download("/view?filename=" + encode(videoNames.get(0)) + "&type=output");
                        return new Result(seq, true, System.nanoTime() - start, video.length,
                                "video=" + videoNames.get(0));
                    }
                }
                Thread.sleep(1000);
            }
            return new Result(seq, false, System.nanoTime() - start, 0, "timeout 30min");
        } catch (Exception e) {
            return new Result(seq, false, System.nanoTime() - start, 0, e.toString());
        }
    }

    private byte[] download(String path) throws Exception {
        HttpResponse<byte[]> r = http.send(
                HttpRequest.newBuilder(URI.create(comfyUrl + path)).timeout(Duration.ofMinutes(5)).GET().build(),
                HttpResponse.BodyHandlers.ofByteArray());
        if (r.statusCode() != 200) {
            throw new IOException("GET " + path + " -> HTTP " + r.statusCode());
        }
        return r.body();
    }

    /**
     * 构造 Wan2.2 TI2V ComfyUI 工作流。节点:
     * UnetLoaderGGUF -> ModelSamplingSD3 -> KSampler
     * CLIPVisionLoader -> CLIPVisionEncode (from LoadImage)
     * CLIPLoader(umt5) -> CLIPTextEncode
     * EmptyLatentImage (video frames via WanImageToVideo) -> VAEDecode -> SaveAnimatedWEBP
     */
    private static String buildWorkflow(String imageName, String prompt, int width, int height,
                                        int frames, int steps, long seed) {
        Map<String, Object> nodes = new LinkedHashMap<>();

        node(nodes, "1", "UnetLoaderGGUF", Map.of("unet_name", GGUF_UNET));
        node(nodes, "2", "ModelSamplingSD3", Map.of("model", ref("1", 0), "shift", 8.0));
        node(nodes, "3", "LoadImage", Map.of("image", imageName));
        node(nodes, "4", "CLIPVisionLoader", Map.of("clip_name", CLIP_VISION));
        node(nodes, "5", "CLIPVisionEncode", Map.of(
                "clip_vision", ref("4", 0), "image", ref("3", 0), "crop", "none"));
        node(nodes, "6", "CLIPLoader", Map.of("clip_name", TEXT_ENCODER, "type", "wan", "device", "default"));
        node(nodes, "7", "CLIPTextEncode", Map.of("text", prompt, "clip", ref("6", 0)));
        node(nodes, "8", "CLIPTextEncode", Map.of("text", "", "clip", ref("6", 0)));
        node(nodes, "9", "WanImageToVideo", Map.of(
                "positive", ref("7", 0), "negative", ref("8", 0), "vae", ref("12", 0),
                "start_image", ref("3", 0), "clip_vision_output", ref("5", 0),
                "width", width, "height", height, "length", frames, "batch_size", 1));
        node(nodes, "10", "KSampler", Map.of(
                "model", ref("2", 0), "seed", seed, "steps", steps, "cfg", 5.0,
                "sampler_name", "euler", "scheduler", "simple", "denoise", 1.0,
                "positive", ref("9", 0), "negative", ref("9", 1), "latent_image", ref("9", 2)));
        node(nodes, "11", "VAELoader", Map.of("vae_name", VAE));
        node(nodes, "12", "VAELoader", Map.of("vae_name", VAE));
        node(nodes, "13", "VAEDecode", Map.of("samples", ref("10", 0), "vae", ref("11", 0)));
        node(nodes, "14", "SaveAnimatedWEBP", Map.of(
                "images", ref("13", 0), "filename_prefix", "wan22_i2v_bench",
                "fps", 16, "lossless", false, "quality", 80, "method", "default"));

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("prompt", nodes);
        root.put("client_id", "wan22-i2v-benchmark-java");
        return Json.stringify(root);
    }

    private static void node(Map<String, Object> nodes, String id, String classType, Map<String, Object> inputs) {
        Map<String, Object> n = new LinkedHashMap<>();
        n.put("class_type", classType);
        n.put("inputs", inputs);
        nodes.put(id, n);
    }

    private static Object[] ref(String nodeId, int slot) {
        return new Object[]{nodeId, slot};
    }

    private static String encode(String s) {
        try {
            return java.net.URLEncoder.encode(s, StandardCharsets.UTF_8.name());
        } catch (Exception e) {
            return s;
        }
    }

    private static void printReport(List<Result> results, long wallNs, Cli cli) {
        long okCount = results.stream().filter(r -> r.success).count();
        double totalSeconds = wallNs / 1e9;
        double totalVideoSeconds = okCount * cli.frames / 16.0;

        List<Double> latencies = new ArrayList<>();
        for (Result r : results) {
            if (r.success) latencies.add(r.ns / 1e9);
        }
        Collections.sort(latencies);
        double mean = latencies.stream().mapToDouble(Double::doubleValue).average().orElse(0);
        double p50 = percentile(latencies, 0.50);
        double p95 = percentile(latencies, 0.95);

        System.out.println("\n=== 压测结果 ===");
        System.out.printf("总耗时: %.2f s%n", totalSeconds);
        System.out.printf("成功/总数: %d/%d%n", okCount, results.size());
        System.out.printf("平均延迟: %.2f s, P50: %.2f s, P95: %.2f s%n", mean, p50, p95);
        System.out.printf("视频吞吐: %.3f videos/min, 视频秒数/墙钟秒数: %.3fx%n",
                okCount * 60.0 / Math.max(totalSeconds, 0.001),
                totalVideoSeconds / Math.max(totalSeconds, 0.001));
        System.out.printf("输出总大小: %.2f MB%n",
                results.stream().filter(r -> r.success).mapToLong(r -> r.bytes).sum() / 1024.0 / 1024.0);
        for (Result r : results) {
            if (!r.success) System.out.printf("失败 #%d: %s%n", r.seq, r.error);
        }
    }

    private static double percentile(List<Double> sorted, double p) {
        if (sorted.isEmpty()) return 0;
        int idx = (int) Math.min(sorted.size() - 1, Math.ceil(sorted.size() * p) - 1);
        return sorted.get(Math.max(0, idx));
    }

    private void printVram() {
        try {
            Process p = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader")
                    .redirectErrorStream(true).start();
            String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
            System.out.println("GPU: " + out);
        } catch (Exception ignored) {
            System.out.println("GPU: nvidia-smi 不可用");
        }
    }

    private static final class Result {
        final int seq;
        final boolean success;
        final long ns;
        final long bytes;
        final String error;

        Result(int seq, boolean success, long ns, long bytes, String error) {
            this.seq = seq;
            this.success = success;
            this.ns = ns;
            this.bytes = bytes;
            this.error = error;
        }

        static Result failed(Exception e) {
            return new Result(-1, false, 0, 0, e.toString());
        }
    }

    private static final class Cli {
        String comfyUrl = "http://127.0.0.1:8188";
        String imagePath = "/home/muller/下载/20260807-151005.jpg";
        int requests = 4;
        int concurrency = 4;
        int width = 480;
        int height = 832;
        int frames = 49;
        int steps = 20;
        long seedBase = 12345;
        List<String> prompts = new ArrayList<>();

        static Cli parse(String[] args) {
            Cli c = new Cli();
            c.prompts.add("a cinematic aerial view of a mountain village at sunrise, camera slowly moving forward, 4k, highly detailed");
            c.prompts.add("slow dolly-in on a neon-lit Tokyo street at night, rain, reflections, cinematic");
            c.prompts.add(" drifting clouds over a calm lake, sunset, peaceful, 4k");
            c.prompts.add("close-up of a flower blooming in slow motion, garden background");
            for (int i = 0; i < args.length; i++) {
                switch (args[i]) {
                    case "--comfy": c.comfyUrl = args[++i]; break;
                    case "--image": c.imagePath = args[++i]; break;
                    case "--requests": c.requests = Integer.parseInt(args[++i]); break;
                    case "--concurrency": c.concurrency = Integer.parseInt(args[++i]); break;
                    case "--width": c.width = Integer.parseInt(args[++i]); break;
                    case "--height": c.height = Integer.parseInt(args[++i]); break;
                    case "--frames": c.frames = Integer.parseInt(args[++i]); break;
                    case "--steps": c.steps = Integer.parseInt(args[++i]); break;
                    case "--seed": c.seedBase = Long.parseLong(args[++i]); break;
                    case "--prompts": c.prompts = List.of(args[++i].split("\\|")); break;
                    default: throw new IllegalArgumentException("unknown option: " + args[i]);
                }
            }
            return c;
        }
    }

    /** 轻量 JSON 读写，避免引入额外依赖。 */
    private static final class Json {
        static String stringField(String json, String key) {
            String marker = "\"" + key + "\"";
            int i = json.indexOf(marker);
            if (i < 0) return null;
            i = json.indexOf(':', i + marker.length());
            if (i < 0) return null;
            i++;
            while (i < json.length() && Character.isWhitespace(json.charAt(i))) i++;
            if (i >= json.length() || json.charAt(i) != '"') return null;
            i++;
            int start = i;
            while (i < json.length() && json.charAt(i) != '"') {
                if (json.charAt(i) == '\\') i++;
                i++;
            }
            return json.substring(start, Math.min(i, json.length()));
        }

        static Map<String, Object> parseObject(String json) {
            // ComfyUI /history 返回 {promptId: {...}}, 只需提取顶层 key。
            Map<String, Object> m = new LinkedHashMap<>();
            int i = json.indexOf('{');
            if (i < 0) return m;
            i++;
            while (i < json.length()) {
                while (i < json.length() && (Character.isWhitespace(json.charAt(i)) || json.charAt(i) == ',')) i++;
                if (i >= json.length() || json.charAt(i) == '}') break;
                if (json.charAt(i) != '"') break;
                int end = json.indexOf('"', i + 1);
                String key = json.substring(i + 1, end);
                int colon = json.indexOf(':', end);
                int valueStart = colon + 1;
                while (valueStart < json.length() && Character.isWhitespace(json.charAt(valueStart))) valueStart++;
                int valueEnd = matchingBrace(json, valueStart);
                m.put(key, json.substring(valueStart, valueEnd));
                i = valueEnd + 1;
            }
            return m;
        }

        private static int matchingBrace(String s, int start) {
            int depth = 0;
            boolean inString = false;
            for (int i = start; i < s.length(); i++) {
                char c = s.charAt(i);
                if (c == '"' && (i == 0 || s.charAt(i - 1) != '\\')) inString = !inString;
                if (inString) continue;
                if (c == '{' || c == '[') depth++;
                if (c == '}' || c == ']') {
                    depth--;
                    if (depth == 0) return i + 1;
                }
            }
            return s.length();
        }

        static String findString(Map<String, Object> obj, String promptId, String... path) {
            Object v = obj.get(promptId);
            if (!(v instanceof String)) return null;
            String s = (String) v;
            for (String p : path) {
                String marker = "\"" + p + "\"";
                int i = s.indexOf(marker);
                if (i < 0) return null;
                int colon = s.indexOf(':', i + marker.length());
                int start = colon + 1;
                while (start < s.length() && Character.isWhitespace(s.charAt(start))) start++;
                if (start < s.length() && s.charAt(start) == '"') {
                    int end = s.indexOf('"', start + 1);
                    return s.substring(start + 1, end);
                }
                s = s.substring(start, matchingBrace(s, start));
            }
            return null;
        }

        static List<String> findOutputGifs(Map<String, Object> obj, String promptId) {
            List<String> out = new ArrayList<>();
            Object v = obj.get(promptId);
            if (!(v instanceof String)) return out;
            String s = (String) v;
            // ComfyUI 新版本把动画 WEBP 放在 outputs[node]["images"]; 旧版本用 "gifs"。
            // 必须从 "outputs" 后开始找，否则会误命中 prompt 数组里的字段。
            int outputs = s.indexOf("\"outputs\"");
            int i = outputs >= 0 ? s.indexOf("\"images\"", outputs) : -1;
            if (i < 0) i = s.indexOf("\"gifs\"", Math.max(0, outputs));
            if (i < 0) return out;
            i = s.indexOf('[', i);
            int end = matchingBracket(s, i);
            String arr = s.substring(i, end);
            int p = 0;
            while ((p = arr.indexOf("\"filename\"", p)) >= 0) {
                String name = stringField(arr.substring(p), "filename");
                if (name != null) out.add(name);
                p += 10;
            }
            return out;
        }

        private static int matchingBracket(String s, int start) {
            int depth = 0;
            for (int i = start; i < s.length(); i++) {
                char c = s.charAt(i);
                if (c == '[') depth++;
                if (c == ']') {
                    depth--;
                    if (depth == 0) return i + 1;
                }
            }
            return s.length();
        }

        static String stringify(Map<String, Object> root) {
            StringBuilder sb = new StringBuilder();
            sb.append('{');
            boolean first = true;
            for (Map.Entry<String, Object> e : root.entrySet()) {
                if (!first) sb.append(',');
                first = false;
                quote(sb, e.getKey()).append(':');
                writeValue(sb, e.getValue());
            }
            return sb.append('}').toString();
        }

        private static void writeValue(StringBuilder sb, Object v) {
            if (v instanceof String) {
                quote(sb, (String) v);
            } else if (v instanceof Map) {
                sb.append('{');
                boolean first = true;
                for (Map.Entry<?, ?> e : ((Map<?, ?>) v).entrySet()) {
                    if (!first) sb.append(',');
                    first = false;
                    quote(sb, String.valueOf(e.getKey())).append(':');
                    writeValue(sb, e.getValue());
                }
                sb.append('}');
            } else if (v instanceof Object[]) {
                sb.append('[');
                Object[] arr = (Object[]) v;
                for (int i = 0; i < arr.length; i++) {
                    if (i > 0) sb.append(',');
                    writeValue(sb, arr[i]);
                }
                sb.append(']');
            } else if (v instanceof Boolean || v instanceof Number) {
                sb.append(v);
            } else {
                quote(sb, String.valueOf(v));
            }
        }

        private static StringBuilder quote(StringBuilder sb, String s) {
            sb.append('"');
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                switch (c) {
                    case '"': sb.append("\\\""); break;
                    case '\\': sb.append("\\\\"); break;
                    case '\n': sb.append("\\n"); break;
                    case '\r': sb.append("\\r"); break;
                    case '\t': sb.append("\\t"); break;
                    default:
                        if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                        else sb.append(c);
                }
            }
            return sb.append('"');
        }
    }
}
