package org.bytedeco.edgellm.examples;

import org.bytedeco.javacpp.Pointer;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DoubleOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptional;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGMLQuant;
import java.io.RandomAccessFile;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.Graph;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleMultiForwardFunction;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.tensorrt.global.nvinfer;
import org.bytedeco.tensorrt.global.nvonnxparser;
import org.bytedeco.tensorrt.nvinfer.Dims64;
import org.bytedeco.tensorrt.nvinfer.IBuilder;
import org.bytedeco.tensorrt.nvinfer.IBuilderConfig;
import org.bytedeco.tensorrt.nvinfer.ICudaEngine;
import org.bytedeco.tensorrt.nvinfer.IHostMemory;
import org.bytedeco.tensorrt.nvinfer.ILogger;
import org.bytedeco.tensorrt.nvinfer.INetworkDefinition;
import org.bytedeco.tensorrt.nvinfer.IOptimizationProfile;
import org.bytedeco.tensorrt.nvonnxparser.IParser;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Wan2.2-TI2V-5B: GGUF (JavaCPP {@code data.gguf.GGUFReader} 反量化)
 * -> 纯 Java DiT 前向 (对齐 ComfyUI comfy/ldm/wan/model.py)
 * -> ONNX (ONNXJavaExporter 多输入 trace, external data) / AOT (.pt2, 可选)
 * -> TensorRT .engine (nvonnxparser + nvinfer builder)。
 *
 * <p>注意: tensorrt-edge-llm 的 LLMBuilder/VisualBuilder 只支持自回归 LLM,
 * 不支持 DiT 扩散主干; 这里用同一套 TensorRT 10 JavaCPP 绑定直接走
 * ONNX -> engine 通路 (与 edge-llm builder 内部相同的 createInferBuilder +
 * IParser + buildSerializedNetwork)。</p>
 *
 * <p>用法:
 * <pre>
 * java ... Wan22GgufEngineBuilder \
 *   --gguf /home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf \
 *   --out /tmp/wan22-out [--aot] [--skip-trt] [--gpu-bench]
 * </pre>
 * 审计产物: out/wan22_dit.onnx(+.data), out/wan22_dit.engine,
 * out/wan22_report.txt (计时/显存/校验)。
 */
public final class Wan22GgufEngineBuilder {

    // Wan2.2 TI2V-5B 配置 (ComfyUI supported_models / GGUF 张量形状反推)
    static final int DIM = 3072;
    static final int FFN = 14336;
    static final int HEADS = 24;            // head_dim = 3072/24 = 128
    static final int HEAD_DIM = DIM / HEADS;
    static final int LAYERS = 30;
    static final int IN_DIM = 48; // 实测 patch_embedding.weight [3072,48,1,2,2]
    static final int OUT_DIM = 48; // head.weight [192,3072] = 48*4
    static final int FREQ_DIM = 256;
    static final int TEXT_DIM = 4096;
    static final int[] PATCH = {1, 2, 2};
    static final double EPS = 1e-6;

    private Wan22GgufEngineBuilder() { }

    // ==================================================================
    // 纯 Java Wan2.2 DiT (权重由 GGUFReader 反量化后注册为参数)
    // ==================================================================
    static final class Wan22DiT extends Module {
        Map<String, Tensor> weights; // 当前设备/精度下的一组权重引用
        final int layers;

        Wan22DiT(Map<String, Tensor> weights) { this(weights, LAYERS); }
        Wan22DiT(Map<String, Tensor> weights, int layers) {
            super("Wan22DiT");
            this.weights = weights;
            this.layers = layers;
            for (Map.Entry<String, Tensor> e : weights.entrySet()) {
                // libtorch register_parameter rejects '.' in names; keep original keys in map for forward, sanitized for ONNX initializers.
                register_parameter(e.getKey().replace('.', '_').replace('-', '_'), e.getValue(), false);
            }
        }

        Tensor w(String name) { return weights.get(name); }

        Tensor linear(Tensor x, String name) {
            Tensor wt = w(name + ".weight");
            Tensor b = w(name + ".bias");
            return b != null && b.defined()
                    ? torch.linear(x, wt, new TensorOptional(b))
                    : torch.linear(x, wt);
        }

        static Tensor layerNorm(Tensor x, Tensor weight, Tensor bias) {
            return torch.layer_norm(x, new long[]{DIM},
                    weight == null ? new TensorOptional() : new TensorOptional(weight),
                    bias == null ? new TensorOptional() : new TensorOptional(bias),
                    EPS, false);
        }

        static Tensor rmsNorm(Tensor x, Tensor weight) {
            return torch.rms_norm(x, new long[]{DIM},
                    new TensorOptional(weight), new DoubleOptional(EPS));
        }

        /** modulate 的广播版: shift + norm(x) * (1 + scale), shift/scale 为 [B,1,C]。 */
        static Tensor modulate(Tensor x, Tensor normWeight, Tensor normBias,
                               Tensor shift, Tensor scale, boolean rms) {
            Tensor n = rms ? rmsNorm(x, normWeight) : layerNorm(x, normWeight, normBias);
            Tensor onePlus = scale.add(new Scalar(1.0));
            return shift.add(n.mul(onePlus));
        }

        /** 3D RoPE (EmbedND 等价实现): freqs[T, H, pairs, 2](cos/sin 已展开时用本函数)。 */
        static Tensor applyRope(Tensor q, Tensor freqs) {
            // q: [B,L,H,D]; freqs: [1,L,1,D/2,2,2]
            long[] s = q.shape();
            long B = s[0], L = s[1], H = s[2];
            Tensor q2 = q.view(B, L, H, HEAD_DIM / 2, 2);
            Tensor e = q2.select(-1, 0);
            Tensor o = q2.select(-1, 1);
            Tensor cos = freqs.select(-1, 0).select(-1, 0);
            Tensor sin = freqs.select(-1, 1).select(-1, 0);
            Tensor re = cos.mul(e).sub(sin.mul(o));
            Tensor ro = sin.mul(e).add(cos.mul(o));
            TensorVector tv = new TensorVector();
            tv.push_back(re); tv.push_back(ro);
            return torch.stack(tv, -1).view(s);
        }

        static Tensor attn(Tensor q, Tensor k, Tensor v) {
            // 手动 SDPA (MatMul/SoftMax/MatMul), ONNX/TRT 均可直接映射, 避免 aten::scaled_dot_product_attention 未映射
            double scale = 1.0 / Math.sqrt(HEAD_DIM);
            Tensor scores = torch.matmul(q, k.transpose(-1, -2)).mul(new Scalar(scale));
            Tensor weights = torch.softmax(scores, -1);
            Tensor out = torch.matmul(weights, v); // [B,H,Lq,D]
            long[] s = q.shape();
            return out.permute(0, 2, 1, 3).contiguous().view(s[0], s[2], DIM);
        }

        Tensor projHeads(Tensor x, String prefix, boolean qkNorm) {
            Tensor q = linear(x, prefix + ".q");
            long[] s = q.shape();
            q = q.view(s[0], s[1], HEADS, HEAD_DIM);
            return q;
        }

        Tensor block(Tensor x, Tensor[] e6, Tensor freqs, Tensor context, int li) {
            String p = "blocks." + li + ".";
            // e6[i]: [B,1,C] (modulation 已加)
            // --- self attention ---
            Tensor xm = modulate(x, null, null, e6[0], e6[1], false); dbg("b"+li+".xm", xm); dbg("b"+li+".e0", e6[0]); dbg("b"+li+".e1", e6[1]); dbg("b"+li+".e2", e6[2]);
            Tensor xs = x.contiguous();
            Tensor q = rmsNorm(linear(xm, p + "self_attn.q"), w(p + "self_attn.norm_q.weight"))
                    .view(x.shape()[0], x.shape()[1], HEADS, HEAD_DIM);
            dbg("b"+li+".q_pre_rope", q); q = applyRope(q, freqs); dbg("b"+li+".q_rope", q);
            Tensor k = rmsNorm(linear(xm, p + "self_attn.k"), w(p + "self_attn.norm_k.weight"))
                    .view(x.shape()[0], x.shape()[1], HEADS, HEAD_DIM);
            k = applyRope(k, freqs); dbg("b"+li+".k_rope", k);
            Tensor v = linear(xm, p + "self_attn.v")
                    .view(x.shape()[0], x.shape()[1], HEADS, HEAD_DIM);
            // SDPA 需要 [B,H,L,D]
            dbg("b"+li+".v", v);
            Tensor y = attn(q.permute(0, 2, 1, 3).contiguous(),
                    k.permute(0, 2, 1, 3).contiguous(),
                    v.permute(0, 2, 1, 3).contiguous());
            dbg("b"+li+".attn_out", y); y = linear(y, p + "self_attn.o"); dbg("b"+li+".y_o", y);
            x = x.add(y.mul(e6[2]));
            // --- cross attention (norm3 带 affine, 见 GGUF norm3.weight/bias) ---
            Tensor xn = layerNorm(x, w(p + "norm3.weight"), w(p + "norm3.bias"));
            Tensor qc = rmsNorm(linear(xn, p + "cross_attn.q"), w(p + "cross_attn.norm_q.weight"))
                    .view(x.shape()[0], x.shape()[1], HEADS, HEAD_DIM);
            Tensor kc = rmsNorm(linear(context, p + "cross_attn.k"), w(p + "cross_attn.norm_k.weight"))
                    .view(context.shape()[0], context.shape()[1], HEADS, HEAD_DIM);
            Tensor vc = linear(context, p + "cross_attn.v")
                    .view(context.shape()[0], context.shape()[1], HEADS, HEAD_DIM);
            Tensor yc = attn(qc.permute(0, 2, 1, 3).contiguous(),
                    kc.permute(0, 2, 1, 3).contiguous(),
                    vc.permute(0, 2, 1, 3).contiguous());
            Tensor yco = linear(yc, p + "cross_attn.o"); dbg("b"+li+".cross_o", yco); dbg("b"+li+".xn", xn); dbg("b"+li+".qc", qc); dbg("b"+li+".kc", kc); dbg("b"+li+".vc", vc);
            x = x.add(yco);
            // --- ffn ---
            Tensor xf = modulate(x, null, null, e6[3], e6[4], false);
            Tensor f0 = linear(xf, p + "ffn.0");
            Tensor fg = torch.gelu(f0, "tanh");
            Tensor yf = linear(fg, p + "ffn.2");
            if (li == 0 && DEBUG) {
                for (String wn : new String[]{p+"ffn.0.weight", p+"ffn.0.bias", p+"ffn.2.weight", p+"ffn.2.bias", p+"self_attn.o.weight"})
                    { Tensor wt = w(wn); System.out.printf("WSTAT %s shape=%s meanAbs=%.6f max=%.4f%n", wn, Arrays.toString(wt.shape()), torch.abs(wt).mean().item().toDouble(), torch.abs(wt).max().item().toDouble()); }
            }
            dbg("b"+li+".xf", xf); dbg("b"+li+".ffn0", f0); dbg("b"+li+".ffn_gelu", fg); dbg("b"+li+".yf", yf); dbg("b"+li+".e5", e6[5]); dbg("b"+li+".preffn_x", x);
            return x.add(yf.mul(e6[5]));
        }

        /** host 侧算的 freqs (rotate_half 等价的 cos/sin 矩阵), 返回 [1,L,1,D/2,2,2]。 */
        Tensor ropeFreqs(int fLen, int hLen, int wLen, Tensor like) {
            int d = HEAD_DIM;
            int a0 = d - 4 * (d / 6), a1 = 2 * (d / 6), a2 = 2 * (d / 6);
            int[] axes = {a0, a1, a2};
            int L = fLen * hLen * wLen;
            int half = d / 2;
            float[] data = new float[L * half * 2 * 2];
            int idx = 0;
            for (int t = 0; t < fLen; t++)
                for (int h = 0; h < hLen; h++)
                    for (int ww = 0; ww < wLen; ww++) {
                        int[] pos = {t, h, ww};
                        int base = 0;
                        for (int ax = 0; ax < 3; ax++) {
                            int dim = axes[ax];
                            for (int i = 0; i < dim / 2; i++) {
                                double scale = dim == 2 ? 0.0
                                        : (double) i / (double) (dim / 2 - 1) * ((dim - 2.0) / dim);
                                double ang = pos[ax] * Math.pow(10000.0, -scale);
                                float c = (float) Math.cos(ang), s = (float) Math.sin(ang);
                                int o = idx + (base + i) * 4;
                                data[o] = c; data[o + 1] = -s; data[o + 2] = s; data[o + 3] = c;
                            }
                            base += dim / 2;
                        }
                        idx += half * 4;
                    }
            Tensor f = torch.tensor(data).view(1, L, 1, half, 2, 2);
            return f.to(like.device(), like.scalar_type());
        }

        /** sinusoidal_embedding_1d(freq_dim=256) host 计算。 */
        static Tensor sinusoid(Tensor t, Tensor like) {
            long B = t.numel();
            int half = FREQ_DIM / 2;
            float[] data = new float[(int) B * FREQ_DIM];
            for (long b = 0; b < B; b++) {
                double pos = t.flatten().select(0, b).item().toDouble();
                for (int i = 0; i < half; i++) {
                    double ang = pos * Math.pow(10000.0, -(double) i / (double) half);
                    data[(int) b * FREQ_DIM + i] = (float) Math.cos(ang);
                    data[(int) b * FREQ_DIM + half + i] = (float) Math.sin(ang);
                }
            }
            return torch.tensor(data).view(B, FREQ_DIM).to(like.device(), like.scalar_type());
        }

        /**
         * 单步 DiT 前向 (T2V/I2V 共用, clip_fea 由调用方拼进 context 前 257 段时走此路)。
         * x: [B,16,F,H,W] latent; t: [B] float; context: [B,Lt,4096] UMT5 输出。
         */
        static final boolean DEBUG = Boolean.getBoolean("wan.debug") || "1".equals(System.getenv("WAN_DEBUG"));
        static void dbg(String tag, Tensor t) {
            if (!DEBUG) return;
            try {
                double m = torch.nan_to_num(t).abs().mean().item().toDouble();
                double nan = t.isnan().sum().item().toDouble();
                double mx = torch.nan_to_num(t).abs().max().item().toDouble();
                System.out.println("DBG " + tag + " shape=" + Arrays.toString(t.shape()) + " meanAbs=" + m + " maxAbs=" + mx + " nan=" + nan);
            } catch (Throwable e) { System.out.println("DBGFAIL " + tag + " " + e.getMessage()); }
        }
        public Tensor forwardMulti(Tensor x, Tensor t, Tensor context) {
            long[] xs = x.shape();
            long B = xs[0];
            int gridF = (int) xs[2] / PATCH[0], gridH = (int) xs[3] / PATCH[1], gridW = (int) xs[4] / PATCH[2];
            // patch embedding: Conv3d 1x2x2/stride1x2x2 等价为 unfold-patch + MatMul
            // (Java ONNX 导出器未映射 _convolution; unfold 后 TRT 可直接映射为 Gemm)
            Tensor pw = w("patch_embedding.weight"); // [3072,48,1,2,2]
            Tensor pb = w("patch_embedding.bias");
            Tensor patchMat = pw.reshape(DIM, IN_DIM * PATCH[0] * PATCH[1] * PATCH[2]); // [3072,192]
            Tensor xu = x.unfold(2, PATCH[0], PATCH[0]).unfold(3, PATCH[1], PATCH[1]).unfold(4, PATCH[2], PATCH[2]);
            // xu: [B,48,Fg,Hg,Wg,pf,ph,pw_] -> [B,Fg*Hg*Wg,48*pf*ph*pw_]
            Tensor xp = xu.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(B, gridF * gridH * gridW, IN_DIM * 4);
            Tensor h = torch.matmul(xp, patchMat.transpose(0, 1));
            if (pb != null && pb.defined()) h = h.add(pb);
            dbg("patch", h);
            if (DEBUG) {
                for (String wn : new String[]{"text_embedding.0.weight","text_embedding.2.weight","blocks.0.self_attn.q.weight","blocks.0.self_attn.norm_q.weight","blocks.0.modulation","blocks.0.cross_attn.v.weight","blocks.0.cross_attn.norm_k.weight","time_embedding.0.weight"}) {
                    Tensor wt = w(wn); double wm = torch.nan_to_num(wt).abs().mean().item().toDouble();
                    double wx = torch.nan_to_num(wt).abs().max().item().toDouble();
                    double wn2 = wt.isnan().sum().item().toDouble();
                    System.out.println("WSTAT "+wn+" shape="+Arrays.toString(wt.shape())+" meanAbs="+wm+" maxAbs="+wx+" nan="+wn2);
                }
            }
            // time embedding
            Tensor te = sinusoid(t, h);
            // time_embedding = Sequential(Linear(freq_dim,dim), SiLU, Linear(dim,dim))
            te = linear(torch.silu(linear(te, "time_embedding.0")), "time_embedding.2");
            Tensor proj = linear(torch.silu(te), "time_projection.1"); // [B,6*C]
            proj = proj.view(B, 6, DIM);
            // text embedding: Linear -> GELU(tanh) -> Linear
            Tensor ctx = linear(torch.gelu(linear(context, "text_embedding.0"), "tanh"), "text_embedding.2");
            dbg("timeProj", proj); dbg("ctx", ctx);
            Tensor freqs = ropeFreqs(gridF, gridH, gridW, h); dbg("freqs", freqs);
            for (int li = 0; li < layers; li++) {
                Tensor mod = w("blocks." + li + ".modulation").add(proj); // [1,6,C]+[B,6,C]
                TensorVector chunks = mod.chunk(6, 1);
                Tensor[] e6 = new Tensor[6];
                for (int i = 0; i < 6; i++) e6[i] = chunks.get(i);
                h = block(h, e6, freqs, ctx, li); dbg("block"+li, h);
            }
            // head: LN(no affine) + modulation(2) + Linear(C -> 16*1*2*2=64... 实测 192=?)
            // GGUF head.head.weight 形状 [192,3072] => out_dim*prod(patch)=192 => out_dim=48?
            // Wan2.1 patch(1,2,2) out_dim=16 => 64; 192 说明此 GGUF 的 head 输出 192,
            // unpatchify 按 c=192/4=48 通道还原 (TI2V-5B latent 通道配置以权重为准)。
            int headOut = (int) w("head.head.weight").shape()[0]; // 192
            Tensor he = w("head.modulation").add(te.unsqueeze(1)); // [1,2,C]+[B,1,C]
            TensorVector hc = he.chunk(2, 1);
            Tensor hx = modulate(h, null, null, hc.get(0), hc.get(1), false);
            hx = linear(hx, "head.head"); // [B,L,192]
            // unpatchify: [B,Fg*Hg*Wg,192] -> [B,48,Fg,Hg*2,Wg*2]
            int c = headOut / (PATCH[0] * PATCH[1] * PATCH[2]);
            Tensor u = hx.view(B, gridF, gridH, gridW, PATCH[0], PATCH[1], PATCH[2], c);
            // ComfyUI: permute(0, 7, 1, 4, 2, 5, 3, 6) -> [B,c,Fg,pf,Hg,ph,Wg,pw]
            u = u.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous();
            return u.view(B, c, gridF * PATCH[0], gridH * PATCH[1], gridW * PATCH[2]);
        }

        // Module 单输入签名 (供无多输入 trace 时的检查); 实际走 forwardMulti。
        @Override public Tensor forward(Tensor input) {
            throw new UnsupportedOperationException("Wan22DiT 需 forwardMulti(x,t,context), 见 ModuleMultiForwardFunction 路径");
        }
    }


    static final class WanPacked extends Module {
        final Wan22DiT inner;
        final long nx, nctx, nt = 1;
        final long[] xShape, ctxShape;
        WanPacked(Wan22DiT inner, long[] xShape, long[] ctxShape) {
            super("WanPacked");
            this.inner = inner; this.xShape = xShape; this.ctxShape = ctxShape;
            register_module("dit", inner);
            long n1=1; for(long v:xShape) n1*=v; nx=n1;
            long n2=1; for(long v:ctxShape) n2*=v; nctx=n2;
        }
        @Override public Tensor forward(Tensor p) {
            Tensor xf = p.narrow(0, 0, nx).view(xShape);
            Tensor tf = p.narrow(0, nx, nt).view(1);
            Tensor cf = p.narrow(0, nx+nt, nctx).view(ctxShape);
            return inner.forwardMulti(xf, tf, cf);
        }
    }
    static Tensor silu(Tensor x) { return torch.silu(x); }

    // ==================================================================
    // TRT logger / builder
    // ==================================================================
    static final class TrtLogger extends ILogger {
        @Override public void log(Severity severity, String msg) {
            int ord = severity == null ? -1 : severity.ordinal();
            System.err.println("[TRT sev=" + ord + "] " + msg);
        }
    }

    static Dims64 dims(long... d) {
        Dims64 dims = new Dims64();
        dims.nbDims(d.length);
        for (int i = 0; i < d.length; i++) dims.d(i, d[i]);
        return dims;
    }

    static Path buildEngine(Path onnx, Path engineOut, long[] minX, long[] optX, long[] maxX,
                            long[] ctxShape, Reporter rep) throws Exception {
        TrtLogger logger = new TrtLogger();
        IBuilder builder = nvinfer.createInferBuilder(logger);
        if (builder == null || builder.isNull()) throw new IllegalStateException("createInferBuilder 返回空");
        int flags = nvinfer.NetworkDefinitionCreationFlag.kEXPLICIT_BATCH.value;
        INetworkDefinition network = builder.createNetworkV2(flags);
        IParser parser = nvonnxparser.createParser(network, logger);
        long t0 = System.nanoTime();
        boolean ok = parser.parseFromFile(onnx.toAbsolutePath().toString(), 2);
        if (!ok) {
            StringBuilder sb = new StringBuilder("ONNX parse 失败, errors=" + parser.getNbErrors() + "\n");
            for (int i = 0; i < parser.getNbErrors(); i++) {
                sb.append("  ").append(parser.getError(i).desc()).append("\n");
            }
            throw new IllegalStateException(sb.toString());
        }
        rep.note("onnx_parser_ms=" + (System.nanoTime() - t0) / 1_000_000);
        IBuilderConfig config = builder.createBuilderConfig();
        config.setFlag(nvinfer.BuilderFlag.kFP16);
        config.setMemoryPoolLimit(nvinfer.MemoryPoolType.kWORKSPACE, 4L << 30);
        rep.note("trt_network_inputs=" + network.getNbInputs() + " outputs=" + network.getNbOutputs());
        // packed 输入是静态维度 (2109441), 不加 optimization profile:
        // JavaCPP Dims64 在本绑定版本下多维/默认 nbDims 行为会把 profile 写成溢出值 (25771900928), 导致 build 失败。
        boolean dynamic = false;
        for (int i = 0; i < minX.length; i++) if (minX[i] != maxX[i]) dynamic = true;
        if (dynamic) {
            IOptimizationProfile profile = builder.createOptimizationProfile();
            setProfile(profile, "packed", minX, optX, maxX);
            if (!profile.isValid()) throw new IllegalStateException("optimization profile 非法");
            config.addOptimizationProfile(profile);
        } else {
            rep.note("trt_static_dims_no_profile=true dims=" + java.util.Arrays.toString(minX));
        }
        long t1 = System.nanoTime();
        IHostMemory mem = builder.buildSerializedNetwork(network, config);
        if (mem == null || mem.isNull() || mem.size() == 0)
            throw new IllegalStateException("buildSerializedNetwork 返回空 (见上方 TRT 日志)");
        rep.note("trt_build_ms=" + (System.nanoTime() - t1) / 1_000_000);
        byte[] bytes = new byte[(int) mem.size()];
        new org.bytedeco.javacpp.BytePointer(mem.data()).get(bytes);
        Files.write(engineOut, bytes);
        rep.note("engine_bytes=" + bytes.length + " engine=" + engineOut);
        // 反序列化回读校验: runtime 能否加载该 engine
        long t2 = System.nanoTime();
        var runtime = nvinfer.createInferRuntime(logger);
        ICudaEngine engine = runtime.deserializeCudaEngine(mem.data(), mem.size());
        if (engine == null || engine.isNull()) throw new IllegalStateException("engine 反序列化失败");
        int nb = engine.getNbIOTensors();
        StringBuilder io = new StringBuilder();
        for (int i = 0; i < nb; i++) {
            String name = engine.getIOTensorName(i);
            io.append(name).append(engine.getTensorIOMode(name) == nvinfer.TensorIOMode.kINPUT ? ":in " : ":out ");
        }
        rep.note("deserialize_ms=" + (System.nanoTime() - t2) / 1_000_000 + " io=[" + io + "]");
        return engineOut;
    }

    static void setProfile(IOptimizationProfile p, String name, long[] min, long[] opt, long[] max) {
        p.setDimensions(name, nvinfer.OptProfileSelector.kMIN, dims(min));
        p.setDimensions(name, nvinfer.OptProfileSelector.kOPT, dims(opt));
        p.setDimensions(name, nvinfer.OptProfileSelector.kMAX, dims(max));
    }

    // ==================================================================
    // 报告收集
    // ==================================================================
    static final class Reporter {
        final List<String> lines = new ArrayList<>();
        void note(String s) { lines.add(s); System.out.println("  " + s); }
        void write(Path p) throws Exception { Files.write(p, (String.join("\n", lines) + "\n").getBytes(java.nio.charset.StandardCharsets.UTF_8)); }
    }


    static Map<String, Tensor> loadViaGGUFReader(Path gguf, Reporter rep) throws Exception {
        Map<String, Tensor> map = new LinkedHashMap<>();
        try (GGUFReader reader = new GGUFReader(gguf.toFile())) {
            rep.note("gguf_version=" + reader.version() + " tensors=" + reader.tensorInfos().size() + " meta=" + reader.metadata());
            for (String name : reader.tensorInfos().keySet()) {
                Tensor ten = reader.loadTensor(name);
                if (!ten.scalar_type().equals(torch.kHalf())) ten = ten.to(torch.kHalf());
                map.put(name, ten.contiguous());
            }
        }
        return map;
    }


    /** 流式选择性加载: 一次只保留当前张量的 FP32 临时数组, 立刻转 FP16 Tensor 并释放临时副本/file buffer引用。
     *  全量30层约5B参数: FP32约20GiB, FP16约10GiB; 同进程再做prefix script/ONNX/TRT解析会叠加2-3份拷贝 -> 64GiB爆。
     *  本方法只加载 predicate 命中的张量 (如 blocks.0.*), 其余直接 seek 跳过, 不反量化。 */

    /** Correct Q6_K dequant: upstream GGMLQuant missed the -32 offset, used unsigned scales,
     *  and packed nibbles sequentially instead of ggml's 4x64 interleaving (verified vs ComfyUI-GGUF). */
    static float[] dequantizeCorrect(java.nio.ByteBuffer buf, int type, long n) {
        if (type != GGUFConstants.GGML_TYPE_Q6_K) return GGMLQuant.dequantize(buf, type, n);
        float[] out = new float[(int) n];
        int blocks = (int) (n / 256);
        byte[] ql = new byte[128], qh = new byte[64], sc = new byte[16];
        for (int b = 0; b < blocks; b++) {
            buf.get(ql); buf.get(qh); buf.get(sc);
            float d = GGMLQuant.halfToFloat(buf.getShort());
            int[] l = new int[256], h = new int[256];
            for (int i = 0; i < 64; i++) {
                l[i] = ql[i] & 0x0f; l[i + 64] = (ql[i] >> 4) & 0x0f;
                l[i + 128] = ql[i + 64] & 0x0f; l[i + 192] = (ql[i + 64] >> 4) & 0x0f;
            }
            for (int a = 0; a < 2; a++) for (int i = 0; i < 32; i++) {
                int by = qh[a * 32 + i] & 0xff;
                for (int k = 0; k < 4; k++) h[(a * 4 + k) * 32 + i] = (by >> (2 * k)) & 0x03;
            }
            int off = b * 256;
            for (int seg = 0; seg < 16; seg++) {
                float dl = d * sc[seg]; // signed int8 scale
                for (int j = 0; j < 16; j++) {
                    int idx = seg * 16 + j;
                    out[off + idx] = dl * (((h[idx] << 4) | l[idx]) - 32);
                }
            }
        }
        return out;
    }

    static Map<String, Tensor> loadGgufStreaming(Path gguf, Reporter rep, java.util.function.Predicate<String> keep) throws Exception {
        Map<String, Tensor> map = new LinkedHashMap<>();
        long totalElems = 0, keptElems = 0, keptBytes = 0;
        try (RandomAccessFile raf = new RandomAccessFile(gguf.toFile(), "r")) {
            byte[] magic = new byte[4]; raf.readFully(magic);
            int version = Integer.reverseBytes(raf.readInt());
            long nTensors = Long.reverseBytes(raf.readLong());
            long nKv = Long.reverseBytes(raf.readLong());
            for (long i = 0; i < nKv; i++) { readStr(raf); int t = Integer.reverseBytes(raf.readInt()); skipVal(raf, t); }
            java.util.List<Object[]> infos = new java.util.ArrayList<>((int) nTensors);
            for (long i = 0; i < nTensors; i++) {
                String name = readStr(raf);
                int nd = Integer.reverseBytes(raf.readInt());
                long[] dims = new long[nd];
                for (int d = 0; d < nd; d++) dims[d] = Long.reverseBytes(raf.readLong());
                long[] shape = new long[nd];
                for (int d = 0; d < nd; d++) shape[d] = dims[nd - 1 - d];
                int type = Integer.reverseBytes(raf.readInt());
                long off = Long.reverseBytes(raf.readLong());
                long n = 1; for (long v : shape) n *= v;
                totalElems += n;
                infos.add(new Object[]{name, shape, type, off, n});
            }
            long dataOffset = (raf.getFilePointer() + align32(raf) - 1) / align32(raf) * align32(raf);
            // align 默认32, 与 loadGgufCompat 一致 (本文件 KV 无 general.alignment)
            dataOffset = (dataOffset + 31) / 32 * 32;
            rep.note("stream_version="+version+" tensors="+nTensors+" total_params="+totalElems+" fp16_gib_est="+(totalElems*2L/1073741824.0));
            int done = 0;
            for (Object[] info : infos) {
                String name = (String) info[0];
                if (!keep.test(name)) continue;
                long[] shape = (long[]) info[1]; int type = (Integer) info[2]; long off = (Long) info[3]; long n = (Long) info[4];
                long nbytes = GGUFConstants.nbytes(type, n);
                if (nbytes > Integer.MAX_VALUE) throw new IOException("too large " + name);
                byte[] raw = new byte[(int) nbytes];
                raf.seek(dataOffset + off); raf.readFully(raw);
                ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
                float[] vals;
                if (type == GGUFConstants.GGML_TYPE_F32) { vals = new float[(int)n]; buf.asFloatBuffer().get(vals); }
                else if (type == GGUFConstants.GGML_TYPE_F16) { vals = new float[(int)n]; for(int k=0;k<n;k++) vals[k]=GGMLQuant.halfToFloat(buf.getShort()); }
                else if (type == GGUFConstants.GGML_TYPE_BF16) { vals = new float[(int)n]; for(int k=0;k<n;k++) vals[k]=Float.intBitsToFloat((buf.getShort()&0xffff)<<16); }
                else { vals = dequantizeCorrect(buf, type, n); }
                raw = null; buf = null; // 尽快释放量化原始块引用 (大FFN块约几十MB)
                Tensor fp32 = torch.tensor(vals);
                vals = null;
                if (shape.length > 0) { Tensor r = fp32.reshape(shape); if (r != fp32) fp32.close(); fp32 = r; }
                Tensor half = fp32.scalar_type().equals(torch.kHalf()) ? fp32 : fp32.to(torch.kHalf());
                if (half != fp32) fp32.close();
                map.put(name, half.contiguous());
                keptElems += n; keptBytes += n * 2L;
                if (++done % 50 == 0) { System.gc(); rep.note("stream_loaded="+done+" last="+name+" kept_fp16_gib="+(keptBytes/1073741824.0)+" heap_mb="+(Runtime.getRuntime().totalMemory()/1048576)); }
            }
            rep.note("stream_kept="+map.size()+" kept_params="+keptElems+" kept_fp16_gib="+(keptBytes/1073741824.0));
        }
        return map;
    }
    static long align32(RandomAccessFile raf) { return 32; }

    static java.util.function.Predicate<String> keepForBlocks(int maxBlocks, boolean full) {
        return name -> {
            if (full) return true;
            if (name.startsWith("patch_embedding.") || name.startsWith("time_embedding.") || name.startsWith("time_projection.") || name.startsWith("text_embedding.") || name.startsWith("head.")) return true;
            if (name.startsWith("blocks.")) {
                try { int li = Integer.parseInt(name.substring(7, name.indexOf('.', 7))); return li < maxBlocks; } catch (Exception e) { return false; }
            }
            return false;
        };
    }

    // GGUFReader upstream limits dims<=4, Wan patch_embedding.weight is 5D. Fallback reuses GGMLQuant dequantize.
    static Map<String, Tensor> loadGgufCompat(Path gguf, Reporter rep) throws Exception {
        Map<String, Tensor> map = new LinkedHashMap<>();
        try (RandomAccessFile raf = new RandomAccessFile(gguf.toFile(), "r")) {
            byte[] magic = new byte[4]; raf.readFully(magic);
            if (!"GGUF".equals(new String(magic, StandardCharsets.UTF_8))) throw new IOException("bad magic");
            int version = Integer.reverseBytes(raf.readInt());
            long nTensors = Long.reverseBytes(raf.readLong());
            long nKv = Long.reverseBytes(raf.readLong());
            rep.note("compat_gguf_version=" + version + " tensors=" + nTensors + " kv=" + nKv);
            for (long i = 0; i < nKv; i++) { readStr(raf); int t = Integer.reverseBytes(raf.readInt()); skipVal(raf, t); }
            int align = 32; // general.alignment 缺省 32 (本文件 KV 仅 architecture/file_type/quantization_version)
            // second pass info collected first
            java.util.List<Object[]> infos = new java.util.ArrayList<>();
            for (long i = 0; i < nTensors; i++) {
                String name = readStr(raf);
                int nd = Integer.reverseBytes(raf.readInt());
                long[] dims = new long[nd];
                for (int d = 0; d < nd; d++) dims[d] = Long.reverseBytes(raf.readLong());
                // reverse to torch order
                long[] shape = new long[nd];
                for (int d = 0; d < nd; d++) shape[d] = dims[nd - 1 - d];
                int type = Integer.reverseBytes(raf.readInt());
                long off = Long.reverseBytes(raf.readLong());
                infos.add(new Object[]{name, shape, type, off});
            }
            long dataOffset = (raf.getFilePointer() + align - 1) / align * align;
            rep.note("compat_data_offset=" + dataOffset + " header_end=" + raf.getFilePointer());
            for (Object[] info : infos) {
                String name = (String) info[0]; long[] shape = (long[]) info[1]; int type = (Integer) info[2]; long off = (Long) info[3];
                long n = 1; for (long v : shape) n *= v;
                long nbytes = GGUFConstants.nbytes(type, n);
                if (nbytes > Integer.MAX_VALUE) throw new IOException("too large " + name);
                byte[] raw = new byte[(int) nbytes];
                raf.seek(dataOffset + off); raf.readFully(raw);
                ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
                float[] vals;
                if (type == GGUFConstants.GGML_TYPE_F32) { vals = new float[(int)n]; buf.asFloatBuffer().get(vals); }
                else if (type == GGUFConstants.GGML_TYPE_F16) { vals = new float[(int)n]; for(int k=0;k<n;k++) vals[k]=GGMLQuant.halfToFloat(buf.getShort()); }
                else if (type == GGUFConstants.GGML_TYPE_BF16) { vals = new float[(int)n]; for(int k=0;k<n;k++) vals[k]=Float.intBitsToFloat((buf.getShort()&0xffff)<<16); }
                else { vals = dequantizeCorrect(buf, type, n); }
                Tensor ten = torch.tensor(vals);
                if (shape.length > 0) ten = ten.reshape(shape);
                // 立刻降 FP16: 5B 参数 FP32≈20GB, FP16≈10GB; 继续存 FP32 再导出会双份拷贝爆内存
                if (!ten.scalar_type().equals(torch.kHalf())) ten = ten.to(torch.kHalf());
                map.put(name, ten.contiguous());
            }
        }
        return map;
    }
    static String readStr(RandomAccessFile raf) throws Exception {
        long len = Long.reverseBytes(raf.readLong());
        byte[] b = new byte[(int) len]; raf.readFully(b); return new String(b, StandardCharsets.UTF_8);
    }
    static void skipVal(RandomAccessFile raf, int t) throws Exception {
        switch(t){
            case 7: raf.skipBytes(1); break; case 0: case 4: case 5: raf.skipBytes(4); break;
            case 1: raf.skipBytes(1); break;
            case 2: case 3: raf.skipBytes(2); break;
            case 6: raf.skipBytes(4); break;
            case 8: readStr(raf); break;
            case 9: { int et=Integer.reverseBytes(raf.readInt()); long n=Long.reverseBytes(raf.readLong()); for(long i=0;i<n;i++) skipVal(raf,et); break; }
            case 10: case 11: case 12: raf.skipBytes(8); break;
            default: throw new IOException("unknown kv type "+t);
        }
        // fix bool: GGUF bool is 1 byte but above skipped 4 for type7 if present - Wan kv only string+ints, fine
    }

    static Map<String, String> parseArgs(String[] args) {
        Map<String, String> m = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (args[i].startsWith("--")) m.put(args[i].substring(2), i + 1 < args.length && !args[i + 1].startsWith("--") ? args[++i] : "true");
            else throw new IllegalArgumentException("未知参数: " + args[i]);
        }
        return m;
    }

    public static void main(String[] args) throws Exception {
        Map<String, String> opt = parseArgs(args);
        Path gguf = Path.of(opt.getOrDefault("gguf",
                "/home/muller/models/Wan2.2-TI2V-5B-GGUF/Wan2.2-TI2V-5B-Q4_K_M.gguf"));
        Path outDir = Path.of(opt.getOrDefault("out", "/tmp/wan22-out"));
        boolean doAot = opt.containsKey("aot");
        boolean skipTrt = opt.containsKey("skip-trt");
        boolean skipOnnx = opt.containsKey("skip-onnx");
        boolean gpuBench = opt.containsKey("gpu-bench");
        Files.createDirectories(outDir);
        Reporter rep = new Reporter();
        rep.note("gguf=" + gguf + " out=" + outDir + " size=" + Files.size(gguf));

        long[] xShape = {1, IN_DIM, 1, 16, 16}; // L=64, 避免全量trace激活爆内存
        long[] ctxShape = {1, 512, TEXT_DIM};
        long packedLen0 = 1; for (long v : xShape) packedLen0 *= v; packedLen0 += 1; long _ctxLen0 = 1; for (long v : ctxShape) _ctxLen0 *= v; packedLen0 += _ctxLen0;

        // ---- TRT-only 独立进程: 不加载任何权重 (权重进程已退出后单独跑, 避免同进程叠拷贝) ----
        if (opt.containsKey("trt-only")) {
            Path onnxPath = outDir.resolve("wan22_dit.onnx");
            if (!Files.exists(onnxPath)) throw new IllegalStateException("trt-only 需已存在的 ONNX: " + onnxPath);
            buildEngine(onnxPath, outDir.resolve("wan22_dit.engine"), new long[]{packedLen0}, new long[]{packedLen0}, new long[]{packedLen0}, ctxShape, rep);
            rep.write(outDir.resolve("wan22_report.txt"));
            System.out.println("TRT-ONLY done: " + outDir.resolve("wan22_dit.engine"));
            return;
        }

        boolean full = opt.containsKey("full");
        int maxBlocks = opt.containsKey("max-blocks") ? Integer.parseInt(opt.get("max-blocks")) : 1;
        if (full) maxBlocks = LAYERS;
        if (!full && !opt.containsKey("probe") && !opt.containsKey("max-blocks"))
            rep.note("SAFE_DEFAULT=maxBlocks=1 (单块导出验证通路); 全量30层需显式 --full 且建议分进程 --skip-onnx/--trt-only");
        rep.note("mode=" + (full ? "full30" : ("blocks=" + maxBlocks)) + " full=" + full);

        // ---- 1. 流式选择性 FP16 加载 (默认不全量反量化) ----
        System.out.println("=== 1. GGUF 流式 FP16 选择性加载 " + gguf.getFileName() + " blocks=" + maxBlocks + " ===");
        long t0 = System.nanoTime();
        Map<String, Tensor> cpuWeights = loadGgufStreaming(gguf, rep, keepForBlocks(maxBlocks, full));
        rep.note("tensors_loaded=" + cpuWeights.size() + " load_ms=" + (System.nanoTime() - t0) / 1_000_000);
        rep.note("check head.weight=" + Arrays.toString(cpuWeights.get("head.head.weight").shape())
                + " patch.weight=" + Arrays.toString(cpuWeights.get("patch_embedding.weight").shape())
                + " norm3.weight=" + cpuWeights.containsKey("blocks.0.norm3.weight")
                + " time_proj.weight=" + Arrays.toString(cpuWeights.get("time_projection.1.weight").shape()));

        Wan22DiT dit = new Wan22DiT(cpuWeights, maxBlocks);
        dit.eval();
        if (opt.containsKey("probe")) {
            Tensor px = torch.zeros(new long[]{1, IN_DIM, 1, 16, 16}).normal_().to(torch.kHalf());
            Tensor pt = torch.tensor(new float[]{500.0f});
            Tensor pc = torch.zeros(new long[]{1, 8, TEXT_DIM}).normal_().mul(new Scalar(0.02)).to(torch.kHalf());
            long probeT0 = System.nanoTime();
            try {
                Tensor po = dit.forwardMulti(px, pt, pc);
                double pm = torch.abs(po).mean().item().toDouble();
                long pms = (System.nanoTime() - probeT0) / 1_000_000;
                System.out.println("PROBE_OK ms=" + pms + " out=" + Arrays.toString(po.shape()) + " |out|.mean=" + pm);
                rep.note("probe_ok_ms=" + pms + " out_shape=" + Arrays.toString(po.shape()) + " mean_abs=" + pm);
            } catch (Throwable e) {
                rep.note("probe_failed=" + String.valueOf(e.getMessage()).split("\n")[0]);
                System.out.println("PROBE_FAILED " + e);
            }
            rep.write(outDir.resolve("wan22_report.txt"));
            return;
        }

        // 示例输入 (CPU fp32)
        Tensor x = torch.zeros(xShape).normal_().to(torch.kHalf());
        Tensor t = torch.tensor(new float[]{500.0f});
        Tensor context = torch.zeros(new long[]{1, 512, TEXT_DIM}).normal_().mul(new Scalar(0.02)).to(torch.kHalf());

        ModuleMultiForwardFunction fn = new ModuleMultiForwardFunction() {
            @Override public Tensor call(Module m, TensorVector ins) {
                try { return dit.forwardMulti(ins.get(0), ins.get(1), ins.get(2)); }
                catch (Throwable e) { System.out.println("FWD_ERR: "+String.valueOf(e.getMessage()).split("\n")[0]); throw new RuntimeException(String.valueOf(e.getMessage()).split("\n")[0], e); }
            }
        };

        // ---- 2. (可选) GPU eager 单步计时 ----
        if (gpuBench) {
            long fp16Bytes = 0; for (Tensor tw : cpuWeights.values()) fp16Bytes += tw.numel() * 2L;
            rep.note("gpu_fp16_weights_gib=" + (fp16Bytes / 1073741824.0) + " (RTX4060L 8GB, 全量FP16驻留必OOM, 跳过全量GPU eager)");
            if (fp16Bytes > 7500L * 1024 * 1024) { gpuBench = false; }
        }
        if (gpuBench) {
            System.out.println("=== 2. GPU eager 单步 (forwardMulti) ===");
            try {
                Device cuda = new Device("cuda");
                Map<String, Tensor> gpuWeights = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> e : cpuWeights.entrySet())
                    gpuWeights.put(e.getKey(), e.getValue().to(cuda, torch.kHalf()));
                dit.weights = gpuWeights;
                Tensor gx = x.to(cuda, torch.kHalf());
                Tensor gt = t.to(cuda, torch.kFloat());
                Tensor gc = context.to(cuda, torch.kHalf());
                Tensor warm = dit.forwardMulti(gx, gt, gc);
                double sink = warm.flatten(0, 1).select(0, 0).item().toDouble();
                long g0 = System.nanoTime();
                Tensor gout = dit.forwardMulti(gx, gt, gc);
                double gmean = torch.abs(gout).mean().item().toDouble();
                long gms = (System.nanoTime() - g0) / 1_000_000;
                rep.note("gpu_step_ms=" + gms + " out_shape=" + Arrays.toString(gout.shape())
                        + " |out|.mean=" + gmean + " first=" + sink);
                dit.weights = cpuWeights;
            } catch (Throwable e) {
                rep.note("gpu_bench_failed=" + e);
                dit.weights = cpuWeights;
            }
        }

        Path onnxPath = outDir.resolve("wan22_dit.onnx");
        Tensor[] examples = {x, t, context};

        // ---- 3. 单输入打包 trace (trace_nn_module_multi_for_java 在当前 jni 中缺失符号, 走 script 通路) ----
        System.out.println("=== 3. packed single-input trace (script) ===");
        long packedLen = 1; for (long v : xShape) packedLen *= v;
        packedLen += 1;
        long ctxLen = 1; for (long v : ctxShape) ctxLen *= v;
        packedLen += ctxLen;
        WanPacked packed = new WanPacked(dit, xShape, ctxShape);
        Tensor packedEx = torch.cat(new TensorVector(x.flatten(), t.flatten().to(torch.kHalf()), context.flatten()));
        rep.note("packed_len=" + packedLen);
        long t1 = System.nanoTime();
        JitModule jit;
        try {
            jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(packed, new Tensor[]{packedEx}, "WanPacked");
        } catch (Throwable e) {
            Throwable c = e; while (c != null) { System.out.println("TRACE_CAUSE: " + String.valueOf(c.getMessage()).split("\n")[0]); c = c.getCause(); }
            rep.note("trace_failed=" + String.valueOf(e.getMessage()).split("\n")[0]);
            rep.write(outDir.resolve("wan22_report.txt"));
            throw e;
        }
        rep.note("trace_ms=" + (System.nanoTime() - t1) / 1_000_000);
        Tensor jitOut = jit.forward(new org.bytedeco.pytorch.IValueVector(new org.bytedeco.pytorch.IValue(packedEx))).toTensor();
        Tensor eagerOut = dit.forwardMulti(x, t, context);
        double diff = torch.abs(jitOut.sub(eagerOut).nan_to_num()).max().item().toDouble();
        rep.note("jit_vs_eager_max_absdiff=" + diff + " out_shape=" + Arrays.toString(jitOut.shape()));

        // ---- 4. ONNX 导出 (external data 流式写文件, fp16) ----
        if (!skipOnnx) {
            System.out.println("=== 4. ONNX 导出 (packed, external data) ===");
            ExportOptions eo = new ExportOptions();
            eo.opsetVersion = 17;
            eo.inputNames = List.of("packed");
            eo.outputNames = List.of("velocity");
            eo.keepInitializersAsInputs = false;
            eo.doConstantFolding = true;
            eo.externalData(onnxPath.toString(), true, 1024);
            eo.forceFloat16();
            long t2 = System.nanoTime();
            // C++ 通路 (torch.onnx.export): Java 通路对本模块的 weights-map 访问产生 unk_* 断裂输入, TRT 解析失败
            try {
                org.bytedeco.pytorch.onnx.ONNXExporter.exportToFile(packed, new Tensor[]{packedEx}, eo, onnxPath.toFile());
                rep.note("onnx_cpp_export=true");
            } catch (Throwable ce) {
                rep.note("onnx_cpp_failed=" + String.valueOf(ce.getMessage()).split("\n")[0] + " fallback=java");
                var prog = ONNXJavaExporter.exportProgramToFile(packed, new Tensor[]{packedEx}, eo, onnxPath.toFile());
                rep.note("onnx_java_nodes=" + prog.getNodeCount() + " unmapped=" + prog.getUnmapped());
            }
            rep.note("onnx_ms=" + (System.nanoTime() - t2) / 1_000_000);
            rep.note("onnx_file=" + onnxPath + " onnx_bytes=" + Files.size(onnxPath));
            Path data = outDir.resolve("wan22_dit.onnx.data");
            rep.note("onnx_data_exists=" + Files.exists(data) + (Files.exists(data) ? " bytes=" + Files.size(data) : ""));
        }

        // ---- 5. AOT (.pt2) 可选: packed 单输入通路 ----
        if (doAot) {
            System.out.println("=== 5. AOTI export (.pt2, packed) ===");
            try {
                var aotOpts = new org.bytedeco.pytorch.inductor.AOTIExporter.Options();
                aotOpts.outputDir = outDir.resolve("aoti").toString();
                aotOpts.modelName = "wan22_dit";
                aotOpts.makePt2 = true;
                aotOpts.inputNames = new String[]{"packed"};
                aotOpts.outputNames = new String[]{"velocity"};
                var res = org.bytedeco.pytorch.inductor.AOTIExporter.export(packed, new Tensor[]{packedEx}, aotOpts);
                rep.note("aot_pt2=" + res.pt2Path + " so=" + res.soPath);
            } catch (Throwable e) {
                rep.note("aot_failed=" + String.valueOf(e.getMessage()).split("\n")[0]);
            }
        }

        // ---- 6. TensorRT engine: 默认不在权重进程内构建 (同进程会叠 ONNX/TRT 权重拷贝爆内存), 用 --trt-only 独立进程 ----
        if (!skipTrt && !opt.containsKey("inprocess-trt") && Files.exists(onnxPath)) {
            rep.note("trt_deferred_separate_process=true cmd=--trt-only --out " + outDir);
            System.out.println("跳过同进程TRT构建(防爆内存); 下一步独立进程: --trt-only --out " + outDir);
        }
        if (!skipTrt && opt.containsKey("inprocess-trt") && Files.exists(onnxPath)) {
            System.out.println("=== 6. TensorRT build (.engine) ===");
            Path enginePath = outDir.resolve("wan22_dit.engine");
            buildEngine(onnxPath, enginePath, new long[]{packedLen}, new long[]{packedLen}, new long[]{packedLen}, ctxShape, rep);
            rep.note("engine_file=" + enginePath + " bytes=" + Files.size(enginePath));
        }

        rep.write(outDir.resolve("wan22_report.txt"));
        System.out.println("完成, 报告: " + outDir.resolve("wan22_report.txt"));
    }
}
