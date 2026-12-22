"""Deterministic reference forward of ComfyUI's WanModel on the same GGUF.

Dumps the velocity field for a fixed latent / timestep / text embedding so the
Java runner can be compared against it numerically.
"""
import os
import sys

import torch

sys.path.insert(0, "/home/muller/ComfyUI")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import comfy.ldm.wan.model as wan_model  # noqa: E402
import comfy.ops  # noqa: E402

OPS = comfy.ops.disable_weight_init

GGUF = "/home/muller/ComfyUI/models/unet/Wan2.2-TI2V-5B-Q4_K_M.gguf"
TORCH_FILE = "/tmp/ref_dit_inputs.pt"

# TI2V-5B config as reported by the Java loader.
CFG = dict(
    model_type="t2v",
    patch_size=(1, 2, 2),
    text_len=512,
    in_dim=48,
    dim=3072,
    ffn_dim=14336,
    freq_dim=256,
    text_dim=4096,
    out_dim=48,
    num_heads=24,
    num_layers=30,
    window_size=(-1, -1),
    qk_norm=True,
    cross_attn_norm=True,
    eps=1e-6,
)


def main():
    torch.manual_seed(0)
    model = wan_model.WanModel(**CFG, device="cpu", dtype=torch.float32, operations=OPS)
    state = model.state_dict()
    names = set(state.keys())

    sys.path.insert(0, "/home/muller/ComfyUI/custom_nodes/ComfyUI-GGUF")
    from dequant import dequantize, is_torch_compatible  # noqa: E402
    from gguf import GGUFReader  # from ComfyUI-GGUF deps
    reader = GGUFReader(GGUF)
    loaded, missing = 0, []
    for t in reader.tensors:
        n = t.name
        if n not in names:
            continue
        if is_torch_compatible(t):
            arr = torch.from_numpy(t.data.astype("float32").copy())
        else:
            arr = dequantize(torch.from_numpy(t.data.copy()), t.tensor_type, tuple(t.shape), dtype=torch.float32)
        w = state[n]
        if tuple(arr.shape) != tuple(w.shape):
            arr = arr.reshape(w.shape)
        state[n].copy_(arr)
        loaded += 1
    for n in names:
        if "num_batches_tracked" in n:
            continue
        if n not in {t.name for t in reader.tensors}:
            missing.append(n)
    print(f"loaded={loaded} missing={len(missing)}")
    for m in missing[:10]:
        print("  missing", m)
    model.load_state_dict(state, strict=False)
    model.eval()

    torch.manual_seed(1234)
    x = torch.randn(1, 48, 1, 16, 16)
    t = torch.tensor([1000.0])
    context = torch.randn(1, 512, 4096) * 0.5
    freqs = model.rope_encode(1, 16, 16, device=x.device, dtype=x.dtype)
    cap = {}

    def hook(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            cap[name] = o.detach()
        return f

    model.patch_embedding.register_forward_hook(hook("patch"))
    model.time_projection.register_forward_hook(hook("timeProj"))
    model.text_embedding.register_forward_hook(hook("ctx"))
    model.blocks[0].self_attn.register_forward_hook(hook("b0.selfattn_out"))
    model.blocks[0].cross_attn.register_forward_hook(hook("b0.crossattn_out"))
    model.blocks[0].ffn.register_forward_hook(hook("b0.ffn_out"))
    model.blocks[0].ffn[0].register_forward_hook(hook("b0.ffn0"))
    model.blocks[0].ffn[1].register_forward_hook(hook("b0.ffn_gelu"))
    model.blocks[0].ffn[2].register_forward_hook(hook("b0.ffn2"))
    model.blocks[0].norm2.register_forward_hook(hook("b0.norm2_out"))
    model.blocks[0].norm1.register_forward_hook(hook("b0.norm1_out"))
    model.blocks[0].norm3.register_forward_hook(hook("b0.norm3_out"))
    for i in (0, 1, 29):
        model.blocks[i].register_forward_hook(hook(f"block{i}"))
    with torch.no_grad():
        out = model.forward_orig(x, t, context, freqs=freqs)
    for k, v in cap.items():
        print(k, tuple(v.shape), "meanAbs=%.5f" % (v.float().abs().mean().item()), "max=%.4f" % v.float().abs().max().item())
    print("out", tuple(out.shape), "meanAbs", out.abs().mean().item(), "max", out.abs().max().item())

    torch.save({"x": x, "t": t, "context": context, "out": out}, TORCH_FILE)
    print("saved", TORCH_FILE)


if __name__ == "__main__":
    main()
