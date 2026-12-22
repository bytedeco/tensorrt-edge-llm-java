package org.bytedeco.edgellm.examples;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptional;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.data.safetensors.SafeTensorsLoader;
import org.bytedeco.pytorch.global.torch;

import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.AbstractMap;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.bytedeco.edgellm.examples.Wan22GgufEngineBuilder.loadGgufStreaming;

/**
 * Wan2.2-TI2V-5B Q4_K_M multimodal generation on the tensorrt-edge-llm Java runtime.
 *
 * <p>Chain: JavaCPP {@code data.gguf} dequantize -> JavaCPP PyTorch tensors -> {@code org.bytedeco.edgellm}
 * runtime. Weights are loaded lazily (one tensor at a time) exactly like ComfyUI's mmap-backed
 * loaders, so the 5.3 GiB UMT5 file and 1.4 GiB VAE never sit in RAM at once alongside the 9.3 GiB
 * FP16 DiT. No ComfyUI HTTP service and no standalone TensorRT builder are involved.</p>
 */
public final class Wan22EdgeLlmRunner {
    static final int LATENT = 48, TEX = 4096, TEX_LAYERS = 24, TEX_HEADS = 64, TEX_HEAD_DIM = 64;
    static final int CONVROT = 256;
    static final float EPS = 1e-6f;

    static final float[] LATENT_MEAN = {
        -0.2289f,-0.0052f,-0.1323f,-0.2339f,-0.2799f,0.0174f,0.1838f,0.1557f,-0.1382f,0.0542f,0.2813f,0.0891f,0.1570f,-0.0098f,0.0375f,-0.1825f,
        -0.2246f,-0.1207f,-0.0698f,0.5109f,0.2665f,-0.2108f,-0.2158f,0.2502f,-0.2055f,-0.0322f,0.1109f,0.1567f,-0.0729f,0.0899f,-0.2799f,-0.1230f,
        -0.0313f,-0.1649f,0.0117f,0.0723f,-0.2839f,-0.2083f,-0.0520f,0.3748f,0.0152f,0.1957f,0.1433f,-0.2944f,0.3573f,-0.0548f,-0.1681f,-0.0667f
    };
    static final float[] LATENT_STD = {
        0.4765f,1.0364f,0.4514f,1.1677f,0.5313f,0.4990f,0.4818f,0.5013f,0.8158f,1.0344f,0.5894f,1.0901f,0.6885f,0.6165f,0.8454f,0.4978f,
        0.5759f,0.3523f,0.7135f,0.6804f,0.5833f,1.4146f,0.8986f,0.5659f,0.7069f,0.5338f,0.4889f,0.4917f,0.4069f,0.4999f,0.6866f,0.4093f,
        0.5709f,0.6065f,0.6415f,0.4944f,0.5726f,1.2042f,0.5458f,1.6887f,0.3971f,1.0600f,0.3943f,0.5537f,0.5444f,0.4089f,0.7468f,0.7744f
    };

    static final Device DEVICE = new Device(torch.kCUDA(), (byte) 0); // all model layers run on GPU

    static final Path UMT5 = Path.of("/home/muller/ComfyUI/models/text_encoders/umt5_xxl_int8_convrot.safetensors");
    static final Path VAE = Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/VAE/Wan2.2_VAE.safetensors");
    static final Path GGUF = Path.of("/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf");

    /** Lazy, single-tensor safetensors accessor with an explicit cache (ComfyUI-style on-demand load). */
    static final class Lazy {
        final Path file;
        final SafeTensorsLoader loader;
        final Map<String, Tensor> cache = new HashMap<>();
        Lazy(Path file) { this.file = file; this.loader = SafeTensorsLoader.createDefault(); }
        Tensor get(String name) {
            Tensor t = cache.get(name);
            if (t == null) {
                try { t = toDev(loader.loadSingleTensor(file, name)); }
                catch (Exception e) { throw new RuntimeException("safetensors " + name + " in " + file.getFileName(), e); }
                cache.put(name, t);
            }
            return t;
        }
        void evictPrefix(String prefix) {
            cache.keySet().removeIf(k -> k.startsWith(prefix));
            freeGpu();
        }
        void release() { cache.clear(); freeGpu(); }
        boolean has(String name) {
            try { return loader.listTensors(file).contains(name); } catch (Exception e) { return false; }
        }
    }

    /** Maps GGUF CPU weights to GPU on demand, keeping only the current DiT block resident (8 GB VRAM). */
    static final class EvictingGpuWeights extends AbstractMap<String, Tensor> {
        final Map<String, Tensor> cpu;
        final Map<String, Tensor> gpu = new HashMap<>();
        int currentBlock = -1;
        EvictingGpuWeights(Map<String, Tensor> cpu) { this.cpu = cpu; }

        @Override public Tensor get(Object keyObj) {
            String key = (String) keyObj;
            int b = blockIndex(key);
            if (b >= 0 && b != currentBlock) {
                gpu.clear();
                currentBlock = b;
                freeGpu();
            }
            Tensor t = gpu.get(key);
            if (t == null) {
                t = toDev(cpu.get(key));
                gpu.put(key, t);
            }
            return t;
        }

        static int blockIndex(String k) {
            if (!k.startsWith("blocks.")) return -1;
            int start = "blocks.".length(), end = k.indexOf('.', start);
            return Integer.parseInt(k.substring(start, end));
        }

        @Override public Set<Entry<String, Tensor>> entrySet() { return Collections.emptySet(); }
        void release() { gpu.clear(); freeGpu(); }
    }

    /** Drop Java references, then let JavaCPP's deallocator return CUDA memory before the next stage. */
    static Tensor toDev(Tensor t) {
        return t.to(DEVICE, t.scalar_type());
    }

    static void freeGpu() {
        System.gc();
        System.runFinalization();
        try { Thread.sleep(300); } catch (InterruptedException ignored) { Thread.currentThread().interrupt(); }
    }

    public static void main(String[] args) throws Exception {
        boolean probe = false;
        Path out = Path.of("/home/muller/wan22-full/wan22_edgellm.png");
        int height = 256, width = 256, steps = 20;
        float cfg = 5.0f;
        String negative = "low quality, blurry, deformed, watermark, text";
        long seed = 42;
        String prompt = "two whales swimming in deep blue ocean, one giant blue whale and one sperm whale, photorealistic, underwater light rays";
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out": out = Path.of(args[++i]); break;
                case "--h": height = Integer.parseInt(args[++i]); break;
                case "--w": width = Integer.parseInt(args[++i]); break;
                case "--steps": steps = Integer.parseInt(args[++i]); break;
                case "--seed": seed = Long.parseLong(args[++i]); break;
                case "--prompt": prompt = args[++i]; break;
                case "--probe": probe = true; break;
                case "--cfg": cfg = Float.parseFloat(args[++i]); break;
                case "--negative": negative = args[++i]; break;
                case "--tok": SPM = Spm.load(UMT5); System.out.println(Arrays.toString(SPM.ids(prompt))); return;
                default: throw new IllegalArgumentException("unknown option " + args[i]);
            }
        }
        if (height % 16 != 0 || width % 16 != 0) throw new IllegalArgumentException("h/w must be divisible by 16 (VAE x16)");

        System.out.println("=== Wan2.2 edge-llm Java multimodal runner ===");
        System.out.println("chain=JavaCPP PyTorch on tensorrt-edge-llm runtime (org.bytedeco.edgellm)");
        System.out.println("gguf=" + GGUF);
        System.out.println("output=" + out + " size=" + width + "x" + height + " steps=" + steps + " seed=" + seed);

        if (!torch.cuda_is_available()) throw new IllegalStateException("CUDA device required");
        SPM = Spm.load(UMT5);
        System.out.println("device=" + DEVICE.str().getString() + " cuda=" + torch.cuda_is_available());
        long wall0 = System.nanoTime();
        long t0 = System.nanoTime();
        Tensor ids = tokenize(prompt, 512);
        Tensor text = encodeUmt5(ids);
        logStage("UMT5 INT8-ConvRot caption (lazy per-layer)", t0);
        System.out.println("text_hidden=" + Arrays.toString(text.shape()));
        System.out.printf("  TEXTCHK nan=%s meanAbs=%.6f max=%.4f%n", torch.isnan(text).any().item().toDouble() != 0, torch.abs(text.to(torch.kFloat())).mean().item().toDouble(), torch.abs(text.to(torch.kFloat())).max().item().toDouble());
        Tensor textNeg = null;
        if (cfg > 1.0f) {
            t0 = System.nanoTime();
            textNeg = encodeUmt5(tokenize(negative, 512));
            logStage("UMT5 negative prompt", t0);
        }

        t0 = System.nanoTime();
        Map<String, Tensor> gg = loadGgufStreaming(GGUF, new Wan22GgufEngineBuilder.Reporter(), n -> true);
        logStage("GGUF Q4_K_M -> FP16 streaming dequant", t0);
        Wan22GgufEngineBuilder.Wan22DiT dit = new Wan22GgufEngineBuilder.Wan22DiT(gg);
        dit.eval();
        EvictingGpuWeights gpuWeights = new EvictingGpuWeights(gg);
        dit.weights = gpuWeights; // registers CPU params only; forward reads through the GPU-streaming map

        int lh = height / 16, lw = width / 16;
        if (probe) {
            // deterministic compare against scripts/ref_wan_dit.py
            torch.manual_seed(1234);
            Tensor z = torch.randn(new long[]{1, LATENT, 1, lh, lw}).to(DEVICE, torch.kHalf());
            Tensor tp = torch.tensor(new float[]{1000.0f}).to(DEVICE, torch.kHalf());
            byte[] cbb = Files.readAllBytes(Path.of("/tmp/ref_ctx.bin"));
            org.bytedeco.javacpp.ShortPointer cb = new org.bytedeco.javacpp.ShortPointer(cbb.length / 2);
            cb.asBuffer().put(java.nio.ByteBuffer.wrap(cbb).order(java.nio.ByteOrder.LITTLE_ENDIAN).asShortBuffer());
            Tensor ctxRef = torch.from_blob(cb, new long[]{1, 512, 4096}, new long[]{4096L * 512, 4096, 1},
                    new org.bytedeco.pytorch.PointerConsumer(null), new org.bytedeco.pytorch.TensorOptions(torch.kHalf()), new org.bytedeco.pytorch.DeviceOptional()).to(DEVICE, torch.kHalf()).clone();
            Tensor vo = dit.forwardMulti(z, tp, ctxRef);
            System.out.printf("PROBE_REF out meanAbs=%.5f max=%.5f%n",
                    torch.abs(vo).mean().item().toDouble(), torch.abs(vo).max().item().toDouble());
            return;
        }
        if (false) {
            torch.manual_seed(seed);
            Tensor z = torch.randn(new long[]{1, LATENT, 1, lh, lw}).to(DEVICE, torch.kHalf());
            Tensor tp = torch.tensor(new float[]{1000.0f}).to(DEVICE, torch.kHalf());
            Tensor v1 = dit.forwardMulti(z, tp, text);
            Tensor alt = encodeUmt5(tokenize("a red sports car on a highway", 64));
            Tensor v2 = dit.forwardMulti(z, tp, alt);
            System.out.printf("PROBE v1 meanAbs=%.5f max=%.5f | v2 meanAbs=%.5f | v1-v2 max=%.5f%n",
                    torch.abs(v1).mean().item().toDouble(), torch.abs(v1).max().item().toDouble(),
                    torch.abs(v2).mean().item().toDouble(),
                    torch.abs(v1.sub(v2)).max().item().toDouble());
            return;
        }
        // Wan: flow-matching Euler over shifted sigmas sigma = shift*t / (1+(shift-1)*t), t: 1 -> 0
        float shift = 5.0f; // ComfyUI ModelSamplingSD3 shift=5.0 (successful wan22_ti2v_gguf_real workflow)
        float[] sig = new float[steps + 1];
        for (int i = 0; i <= steps; i++) {
            float tt = 1.0f - i / (float) steps;
            sig[i] = shift * tt / (1.0f + (shift - 1.0f) * tt);
        }
        t0 = System.nanoTime();
        torch.manual_seed(seed);
        Tensor latent = torch.randn(new long[]{1, LATENT, 1, lh, lw}).to(DEVICE, torch.kHalf());
        for (int step = 0; step < steps; step++) {
            Tensor t = torch.tensor(new float[]{sig[step] * 1000.0f}).to(DEVICE, torch.kHalf());
            Tensor v = dit.forwardMulti(latent, t, text);
            if (textNeg != null) {
                Tensor vu = dit.forwardMulti(latent, t, textNeg);
                v = vu.add(v.sub(vu).mul(new Scalar((double) cfg)));
            }
            System.out.printf("  step %d v nan=%s meanAbs=%.5f max=%.4f%n", step + 1, torch.isnan(v).any().item().toDouble() != 0, torch.abs(v.to(torch.kFloat())).mean().item().toDouble(), torch.abs(v.to(torch.kFloat())).max().item().toDouble());
            latent = latent.add(v.mul(new Scalar((double) (sig[step + 1] - sig[step]))));
            if ((step + 1) % 5 == 0)
                System.out.printf("  step %d/%d sigma=%.4f latent|mean|=%.4f%n", step + 1, steps, sig[step],
                        torch.abs(latent).mean().item().toDouble());
        }
        logStage("Wan2.2 DiT rectified-flow Euler denoise", t0);
        gpuWeights.release();

        // dump for cross-check against ComfyUI (text embedding + final latent, fp16 raw)
        try {
            java.nio.file.Files.write(Path.of("/tmp/java_text.bin"), tensorBytes(text));
            java.nio.file.Files.write(Path.of("/tmp/java_textneg.bin"), tensorBytes(textNeg));
            java.nio.file.Files.write(Path.of("/tmp/java_latent.bin"), tensorBytes(latent));
            System.out.println("DUMPED /tmp/java_text.bin /tmp/java_latent.bin");
        } catch (Exception e) { throw new RuntimeException(e); }
        t0 = System.nanoTime();
        Tensor rgb = decodeVae(latent);
        logStage("Wan2.2 VAE decode", t0);
        savePng(rgb, out);
        System.out.println("PNG written=" + out + " bytes=" + Files.size(out));
        System.out.println("TOTAL_MS=" + (System.nanoTime() - wall0) / 1_000_000);
        printVram();
    }

    static byte[] tensorBytes(Tensor t) {
        // dump as raw float32 (LE) regardless of input dtype
        Tensor c = t.contiguous().cpu().to(torch.kFloat());
        float[] f = new float[(int) c.numel()];
        c.data_ptr_float().get(f);
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocate(f.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        bb.asFloatBuffer().put(f);
        return bb.array();
    }

    static void logStage(String name, long startNano) {
        System.out.printf("  %s: %d ms%n", name, (System.nanoTime() - startNano) / 1_000_000);
    }

    // ------------------------------------------------------------------ tokenizer (SentencePiece from spiece_model)
    static final class Spm {
        // Native SentencePiece (org.bytedeco:sentencepiece): real unigram/Viterbi encoding,
        // replacing the previous greedy longest-match approximation.
        final org.bytedeco.sentencepiece.SentencePieceProcessor proc = new org.bytedeco.sentencepiece.SentencePieceProcessor();
        org.bytedeco.javacpp.BytePointer serialized; // keep alive for processor lifetime
        int eos = 1;

        static Spm load(Path safetensors) throws Exception {
            Spm sp = new Spm();
            try (SafeTensorsLoader loader = SafeTensorsLoader.createDefault()) {
                Tensor raw = loader.loadSingleTensor(safetensors, "spiece_model");
                long size = raw.numel();
                byte[] bytes = new byte[(int) size];
                raw.to(torch.kByte()).contiguous().data_ptr_byte().get(bytes);
                sp.serialized = new org.bytedeco.javacpp.BytePointer(bytes);
                org.bytedeco.sentencepiece.Status st = sp.proc.LoadFromSerializedProto(sp.serialized);
                if (!st.ok()) throw new IllegalStateException("SentencePiece LoadFromSerializedProto failed: " + st.ToString());
                sp.eos = sp.proc.eos_id();
                return sp;
            }
        }

        long[] ids(String text) {
            org.bytedeco.sentencepiece.IntVector v = proc.EncodeAsIds(text);
            long n = v.size();
            long[] out = new long[(int) n];
            for (long i = 0; i < n; i++) out[(int) i] = v.get(i);
            return out;
        }
    }

    static Spm SPM;

    static Tensor tokenize(String text, int maxLen) {
        // ComfyUI WanT5 tokenizer: min_length=512, pad_token=0, pad_with_end=False, has_start_token=False.
        // Tokens are padded to 512 BEFORE UMT5 encoding (not zero-padded afterwards).
        if (SPM == null) throw new IllegalStateException("tokenizer not loaded");
        long[] raw = SPM.ids(text);
        int n = Math.min(maxLen, raw.length + 1);
        long[] ids = new long[maxLen]; // pad id 0
        System.arraycopy(raw, 0, ids, 0, Math.min(n - 1, maxLen));
        if (n - 1 < maxLen) ids[Math.min(n - 1, maxLen - 1)] = SPM.eos;
        System.out.println("caption=" + text + " tokens=" + n + " first=" + Arrays.toString(Arrays.copyOf(ids, Math.min(8, n))));
        return torch.tensor(ids).reshape(1, maxLen);
    }

    // ------------------------------------------------------------------ UMT5 text encoder
    static Tensor encodeUmt5(Tensor ids) {
        Lazy st = new Lazy(UMT5);
        int L = (int) ids.shape()[1];
        ids = ids.to(DEVICE, torch.kLong());
        Tensor x = embeddingRows(st, "shared", ids); // FP32 accumulate: hidden magnitudes reach ~5e4, FP16 overflows to Inf/NaN
        Tensor hadamard = hadamard(CONVROT, DEVICE, torch.kHalf());
        Tensor rel = relativeBias(st.get("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"), L, DEVICE);
        for (int layer = 0; layer < TEX_LAYERS; layer++) {
            String p = "encoder.block." + layer + ".";
            Tensor xn = t5LayerNorm(x, st.get(p + "layer.0.layer_norm.weight"));
            Tensor q = int8Linear(xn, st, p + "layer.0.SelfAttention.q", hadamard);
            Tensor k = int8Linear(xn, st, p + "layer.0.SelfAttention.k", hadamard);
            Tensor v = int8Linear(xn, st, p + "layer.0.SelfAttention.v", hadamard);
            q = q.view(1, L, TEX_HEADS, TEX_HEAD_DIM).permute(0, 2, 1, 3);
            k = k.view(1, L, TEX_HEADS, TEX_HEAD_DIM).permute(0, 2, 1, 3);
            v = v.view(1, L, TEX_HEADS, TEX_HEAD_DIM).permute(0, 2, 1, 3);
            Tensor scores = torch.matmul(q, k.transpose(-1, -2)).add(rel);
            // key padding mask: pad_token=0 positions must not be attended (Comfy enable_attention_masks)
            Tensor padMask = ids.eq(new Scalar(0)).reshape(1, 1, 1, L).to(torch.kFloat());
            scores = scores.add(padMask.mul(new Scalar(-10000.0)));
            Tensor attn = torch.softmax(scores, -1);
            Tensor o = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(1, L, TEX);
            x = x.add(int8Linear(o, st, p + "layer.0.SelfAttention.o", hadamard));
            Tensor fn = t5LayerNorm(x, st.get(p + "layer.1.layer_norm.weight"));
            Tensor g = torch.gelu(int8Linear(fn, st, p + "layer.1.DenseReluDense.wi_0", hadamard), "tanh");
            Tensor u = int8Linear(fn, st, p + "layer.1.DenseReluDense.wi_1", hadamard);
            x = x.add(int8Linear(g.mul(u), st, p + "layer.1.DenseReluDense.wo", hadamard));
            Tensor oDebug = o;
            if (layer == 0) {
                Tensor wq = st.get(p + "layer.0.SelfAttention.q.weight");
                System.out.printf("  DBG emb |x|mean=%.4f xmax=%.4f qW.mean=%.4f scale0=%.6g%n",
                        torch.abs(x).mean().item().toDouble(), torch.abs(x).max().item().toDouble(),
                        wq.to(torch.kFloat()).mean().item().toDouble(),
                        st.get(p + "layer.0.SelfAttention.q.weight_scale").select(0, 0).item().toDouble());
                System.out.printf("  DBG xn |xn|mean=%.4f q |q|mean=%.4f attn row0sum=%.4f o |o|mean=%.4f%n",
                        torch.abs(xn).mean().item().toDouble(), torch.abs(q).mean().item().toDouble(),
                        torch.sum(attn.select(0, 0).select(0, 0).select(0, 0)).item().toDouble(),
                        torch.abs(oDebug).mean().item().toDouble());
            }
            st.evictPrefix(p);
        }
        Tensor out = t5LayerNorm(x, st.get("encoder.final_layer_norm.weight")).to(torch.kHalf());
        // zero_out_masked: pad positions contribute nothing to DiT cross-attention
        Tensor keep = ids.ne(new Scalar(0)).reshape(1, -1, 1).to(torch.kHalf());
        out = out.mul(keep);
        st.release();
        return padCaption(out);
    }

    /** Right-pad the caption to the DiT context length (512) with a zero mask, as ComfyUI's T5 mask does. */
    static Tensor padCaption(Tensor out) {
        long len = out.shape()[1];
        if (len >= 512) return out.narrow(1, 0, 512);
        return torch.pad(out, new long[]{0, 0, 0, (int) (512 - len)});
    }

    static Tensor embeddingRows(Lazy st, String name, Tensor ids) {
        Tensor q = st.get(name + ".weight");
        Tensor scale = st.get(name + ".weight_scale");
        Tensor rows = q.index_select(0, ids.reshape(-1)).to(torch.kFloat());
        Tensor sc = scale.index_select(0, ids.reshape(-1)).to(torch.kFloat()).reshape(1, -1, 1);
        rows = rows.mul(sc);
        // shared embedding table is stored ConvRot-rotated (int8.py dequantize_embedding un-rotates
        // after lookup); without this the token vectors are in the rotated basis = wrong tokens.
        long dim = rows.shape()[(int) rows.dim() - 1];
        rows = rows.reshape(-1, dim);
        long len = rows.shape()[0];
        Tensor h = hadamard(CONVROT, DEVICE, torch.kFloat());
        return rows.reshape(len, dim / (long) CONVROT, CONVROT).matmul(h).reshape(len, dim);
    }

    static Tensor t5LayerNorm(Tensor x, Tensor w) {
        Tensor xf = x.to(torch.kFloat());
        Tensor var = meanLast(xf.mul(xf), -1);
        return w.to(torch.kFloat()).mul(xf.mul(var.add(new Scalar(EPS)).rsqrt())).to(x.scalar_type());
    }

    static Tensor int8Linear(Tensor x, Lazy st, String prefix, Tensor hadamard) {
        Tensor q = st.get(prefix + ".weight");
        Tensor scale = st.get(prefix + ".weight_scale");
        Tensor w = q.to(torch.kFloat()).mul(scale.reshape(q.shape()[0], 1).to(torch.kFloat()));
        w = w.reshape(q.shape()[0], q.shape()[1] / CONVROT, CONVROT)
                .matmul(hadamard.to(torch.kFloat()).transpose(-1, -2))
                .reshape(q.shape()[0], q.shape()[1]).to(x.scalar_type());
        return torch.linear(x, w);
    }

    static Tensor hadamard(int n, Device device, org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        // comfy-kitchen _build_hadamard: Kronecker power of H4=[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]/sqrt(n).
        // NOT the Sylvester (bitCount i&j) Hadamard previously used here: with the wrong rotation basis
        // every ConvRot INT8 weight dequantized to garbage, so UMT5 produced a nonsense text embedding
        // and the DiT sampled an unconditioned texture (checkerboard pattern) for every seed/prompt.
        // H4^(\u2297k)[i][j] = product over base-4 digits of H4[di][dj]; -1 exactly for pairs
        // (0,3),(1,2),(2,1),(3,0). The matrix is symmetric, so H^T == H (matches _rotate_weight's h_t).
        float[] flat = new float[n * n];
        double norm = Math.sqrt(n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                int sign = 1, a = i, b = j;
                while (a > 0 || b > 0) {
                    int da = a % 4, db = b % 4;
                    if ((da == 0 && db == 3) || (da == 3 && db == 0) || (da == 1 && db == 2) || (da == 2 && db == 1)) sign = -sign;
                    a /= 4; b /= 4;
                }
                flat[i * n + j] = (float) (sign / norm);
            }
        }
        return torch.tensor(flat).reshape(n, n).to(device, dtype);
    }

    static Tensor relativeBias(Tensor table, int L, Device device) {
        long[] data = new long[L * L];
        for (int i = 0; i < L; i++)
            for (int j = 0; j < L; j++) {
                int d = Math.abs(i - j), bucket;
                if (d < 16) bucket = d;
                else if (d < 128) bucket = 16 + (int) (Math.log(d / 16.0) / Math.log(8.0) * 16);
                else bucket = 31;
                data[i * L + j] = bucket;
            }
        return torch.embedding(table.to(device, torch.kLong()),
                        torch.tensor(data).reshape(L, L).to(device, torch.kLong()))
                .permute(2, 0, 1).unsqueeze(0).to(torch.kFloat());
    }

    // ------------------------------------------------------------------ VAE decoder
    // Decoder3d(dim=256, dim_mult=[1,2,4,4]) -> channels 1024,1024,1024,512,256 across 4 Up blocks.
    static final int[] UP_IN = {1024, 1024, 1024, 512};
    static final int[] UP_OUT = {1024, 1024, 512, 256};
    static final boolean[] UP_TEMPORAL = {true, true, false, false}; // temperal_upsample=[False,True,True][::-1]=[True,True,False], last up_flag=False

    static Tensor decodeVae(Tensor latent) {
        Lazy w = new Lazy(VAE);
        // Wan2.2 VAE (vae2_2.WanVAE.decode): decoder(conv2(z)) directly, NO mean/std denorm.
        Tensor h = latent.to(torch.kHalf());
        h = causalConv3d(h, w.get("conv2.weight"), w.get("conv2.bias"));
        h = causalConv3d(h, w.get("decoder.conv1.weight"), w.get("decoder.conv1.bias"));
        h = resBlock(h, w, "decoder.middle.0.residual");
        h = attentionBlock(h, w, "decoder.middle.1");
        h = resBlock(h, w, "decoder.middle.2.residual");
        for (int s = 0; s < 4; s++) {
            String p = "decoder.upsamples." + s + ".upsamples.";
            Tensor skip = h;
            for (int i = 0; i < 3; i++) h = resBlock(h, w, p + i + ".residual");
            boolean upFlag = s != 3;
            if (upFlag) h = resampleUp(h, w, p + "3.resample.1");
            if (upFlag) {
                skip = dupUp(skip, UP_OUT[s], UP_TEMPORAL[s] ? 2 : 1, 2, true);
                h = h.add(skip);
            }
            System.out.printf("  vae up %d -> %s%n", s, Arrays.toString(h.shape()));
        }
        h = rmsNormChannels(h, w.get("decoder.head.0.gamma"));
        h = torch.silu(h);
        h = causalConv3d(h, w.get("decoder.head.2.weight"), w.get("decoder.head.2.bias")); // [b,12,1,H,W]
        long b = h.shape()[0], t = h.shape()[2], hh = h.shape()[3], ww = h.shape()[4];
        Tensor u = h.view(b, 3, 2, 2, t, hh, ww);              // (c r q) t h w
        u = u.permute(0, 1, 4, 5, 3, 6, 2).contiguous();       // b c t h q w r
        u = u.view(b, 3, t, hh * 2, ww * 2);
        return u.mul(new Scalar(0.5)).add(new Scalar(0.5))
                .clamp(new org.bytedeco.pytorch.ScalarOptional(new Scalar(0.0)),
                        new org.bytedeco.pytorch.ScalarOptional(new Scalar(1.0)))
                .mul(new Scalar(255)).to(torch.kByte());
    }

    /** Resample upsample2d: nearest-exact x2 followed by a 3x3 conv, per frame. */
    static Tensor resampleUp(Tensor x, Lazy w, String p) {
        long b = x.shape()[0], c = x.shape()[1], t = x.shape()[2], h = x.shape()[3], ww = x.shape()[4];
        Tensor y = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, h, ww);
        y = torch.upsample_nearest2d(y, new long[]{h * 2, ww * 2});
        y = torch.conv2d(y, w.get(p + ".weight"), new TensorOptional(w.get(p + ".bias")),
                new long[]{1, 1}, new long[]{1, 1}, new long[]{1, 1}, 1);
        return y.view(b, t, c, h * 2, ww * 2).permute(0, 2, 1, 3, 4);
    }

    /** DupUp3D: repeat channels, expand space/time, drop the first (factor_t-1) frames. */
    static Tensor dupUp(Tensor x, int outChannels, int factorT, int factorS, boolean firstChunk) {
        long b = x.shape()[0], inC = x.shape()[1], t = x.shape()[2], h = x.shape()[3], w = x.shape()[4];
        int repeats = (int) (outChannels * (long) factorT * factorS * factorS / inC);
        x = x.repeat_interleave(repeats, new org.bytedeco.pytorch.LongOptional(1), new org.bytedeco.pytorch.LongOptional());
        x = x.view(b, outChannels, factorT, factorS, factorS, t, h, w);
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous();
        x = x.view(b, outChannels, t * factorT, h * factorS, w * factorS);
        if (firstChunk && factorT > 1) x = x.narrow(2, factorT - 1, t);
        return x;
    }

    static Tensor resBlock(Tensor x, Lazy w, String p) {
        Tensor y = rmsNormChannels(x, w.get(p + ".0.gamma"));
        y = torch.silu(y);
        y = causalConv3d(y, w.get(p + ".2.weight"), w.get(p + ".2.bias"));
        y = rmsNormChannels(y, w.get(p + ".3.gamma"));
        y = torch.silu(y);
        y = causalConv3d(y, w.get(p + ".6.weight"), w.get(p + ".6.bias"));
        String sk = p + ".shortcut.weight";
        if (!w.has(sk) && p.endsWith(".residual")) {
            String alt = p.substring(0, p.length() - ".residual".length()) + ".shortcut.weight";
            if (w.has(alt)) sk = alt;
        }
        Tensor sc = w.has(sk)
                ? causalConv3d(x, w.get(sk), w.get(sk.replace(".weight", ".bias"))) : x;
        return y.add(sc);
    }

    /** VAE spatial attention: runs on a 4D [bt, c, h, w] view, standard scaled dot-product. */
    static Tensor attentionBlock(Tensor x, Lazy w, String p) {
        long[] sh = x.shape(); // b,c,t,h,w
        Tensor y = x.permute(0, 2, 1, 3, 4).reshape(sh[0] * sh[2], sh[1], sh[3], sh[4]);
        Tensor n = rmsNormChannels(y, w.get(p + ".norm.gamma").reshape(sh[1], 1, 1));
        Tensor qkv = torch.conv2d(n, w.get(p + ".to_qkv.weight"), new TensorOptional(w.get(p + ".to_qkv.bias")),
                new long[]{1, 1}, new long[]{0, 0}, new long[]{1, 1}, 1);
        TensorVector parts = qkv.chunk(3, 1);
        Tensor q = parts.get(0).reshape(parts.get(0).shape()[0], parts.get(0).shape()[1], -1);
        Tensor k = parts.get(1).reshape(parts.get(1).shape()[0], parts.get(1).shape()[1], -1);
        Tensor v = parts.get(2).reshape(parts.get(2).shape()[0], parts.get(2).shape()[1], -1);
        Tensor attn = torch.softmax(torch.matmul(q.transpose(-1, -2), k)
                .div(new Scalar(Math.sqrt(q.shape()[1]))), -1);
        Tensor o = torch.matmul(v, attn).reshape(parts.get(0).shape());
        o = torch.conv2d(o, w.get(p + ".proj.weight"), new TensorOptional(w.get(p + ".proj.bias")),
                new long[]{1, 1}, new long[]{0, 0}, new long[]{1, 1}, 1);
        return x.add(o.reshape(sh[0], sh[2], sh[1], sh[3], sh[4]).permute(0, 2, 1, 3, 4));
    }

    /** RMS_norm from the Wan VAE: F.normalize over channels * sqrt(C) * gamma. */
    static Tensor rmsNormChannels(Tensor x, Tensor gamma) {
        Tensor xf = x.to(torch.kFloat());
        long c = xf.shape()[1];
        Tensor norm = xf.mul(xf).sum(new long[]{1}).unsqueeze(1).sqrt().clamp_min(new Scalar(1e-12));
        Tensor y = xf.div(norm).mul(new Scalar(Math.sqrt((double) c)));
        long[] gshape = new long[(int) x.dim()];
        gshape[1] = c;
        for (int i = 0; i < gshape.length; i++) if (i != 1) gshape[i] = 1;
        return y.mul(gamma.to(torch.kFloat()).reshape(gshape)).to(x.scalar_type());
    }

    /** Causal 3D conv for a single frame: only the last temporal tap sees data, so truncate exactly. */
    static Tensor causalConv3d(Tensor x, Tensor weight, Tensor bias) {
        long kt = weight.shape()[2], kh = weight.shape()[3], kw = weight.shape()[4];
        if (kt > 1) return causalConv3d(x, weight.narrow(2, kt - 1, 1), bias);
        Tensor xp = torch.pad(x, new long[]{kw / 2, kw / 2, kh / 2, kh / 2, 0, 0});
        return torch.conv3d(xp, weight, new TensorOptional(bias), new long[]{1, 1, 1},
                new long[]{0, 0, 0}, new long[]{1, 1, 1}, 1);
    }

    // ------------------------------------------------------------------ helpers
    static float[] sliceFloats(Tensor t, int n) {
        Tensor f = t.reshape(-1).narrow(0, 0, n).to(torch.kFloat());
        float[] out = new float[n];
        f.data_ptr_float().get(out);
        return out;
    }

    static Tensor meanDim(Tensor x, int dim) { return x.mean(new long[]{dim}).unsqueeze(dim); }
    static Tensor meanLast(Tensor x, int dim) {
        int d = dim < 0 ? (int) x.shape().length + dim : dim;
        return meanDim(x, d);
    }

    static void savePng(Tensor rgb, Path path) throws Exception {
        long[] s = rgb.shape(); // [1,3,T,H,W]
        int h = (int) s[3], w = (int) s[4];
        byte[] plane = new byte[h * w];
        rgb = rgb.cpu();
        java.awt.image.BufferedImage img =
                new java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_INT_RGB);
        for (int c = 0; c < 3; c++) {
            rgb.select(0, 0).select(0, c).select(0, 0).contiguous().data_ptr_byte().get(plane);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int o = img.getRGB(x, y);
                    int v = plane[y * w + x] & 0xff;
                    o = c == 0 ? (o & 0xffff00) | v : c == 1 ? (o & 0xff00ff) | (v << 8) : (o & 0xffff) | (v << 16);
                    img.setRGB(x, y, o);
                }
        }
        Files.createDirectories(path.getParent());
        javax.imageio.ImageIO.write(img, "png", path.toFile());
    }

    static void printVram() {
        try {
            Process p = new ProcessBuilder("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader")
                    .redirectErrorStream(true).start();
            System.out.println("GPU_VRAM=" + new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim());
        } catch (Exception e) {
            System.out.println("GPU_VRAM=unavailable");
        }
    }
}
