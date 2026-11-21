"""GLiDE-0.4B forward written out op by op from the raw weights.

The numerical contract for porting kernels/julia-cuda to GLiDE, as checks/reference.py is for
Julia-1. The encoder is the same ModernBERT layer as Julia's at other sizes; only the readout
differs:

Shapes for one [B, N] batch (d=1024, h=16 heads of 64, ff=2624, 28 layers):
  x = LN_emb(E[ids])                                    [B, N, d]  fp32
  28 x encoder layer i (layer 0 has no attn_norm):
      qkv = LN_attn(x) @ Wqkv^T                         [B, N, 3d]
      q, k = rope(q), rope(k)                           theta 160000 (global and local)
      a   = softmax(q k^T / 8 + mask_i) v               full (i % 3 == 0) or |i-j| <= 64
      x  += a @ Wo^T
      u, g = (LN_mlp(x) @ Wi^T).chunk(2)                [B, N, ff] each
      x  += (gelu(u) * g) @ Wo2^T
  logits = LN_final(x[readout row]) @ R^T               [B, 255]
  readout row: the last token before [SEP] (the final "(" of "Answer: ("), so
  only that row needs the final norm and the readout, and the last layer's
  queries, Wo and MLP are needed on that row alone.

GLiDE runs left-padded batches with positions counted from the first real token; this reference
takes the same (input_ids, padding) pair. `dtype` is the GEMM / attention operand type (bf16 as
GLiDE's runtime, f16 as julia-cuda, f32 for the exact forward); norms, RoPE and the residual
stream stay fp32 unless `stream_dtype` says otherwise (julia-cuda stores the stream in f16, so
`stream_dtype=torch.float16` rounds it after every residual add as the engine does). `stats` collects the largest |value| each layer writes, to see whether f16
storage (max 65504) is safe.
"""

import torch
import torch.nn.functional as F


class GlideReference:
    def __init__(self, sd, config, dtype=torch.bfloat16, device="cuda", stream_dtype=torch.float32):
        self.dtype, self.stream_dtype = dtype, stream_dtype
        self.d, self.heads = config["hidden_size"], config["num_attention_heads"]
        self.half_window = config["local_attention"] // 2
        self.global_every = config["global_attn_every_n_layers"]
        self.eps = config["norm_eps"]
        w = lambda k: sd[k].to(device, dtype)  # noqa: E731  GEMM operands
        f = lambda k: sd[k].to(device, torch.float32)  # noqa: E731  norms, embeddings
        p = "model."
        self.emb = f(p + "embeddings.tok_embeddings.weight")
        self.emb_norm = f(p + "embeddings.norm.weight")
        self.layers = [
            dict(
                attn_norm=f(f"{p}layers.{i}.attn_norm.weight") if i else None,
                wqkv=w(f"{p}layers.{i}.attn.Wqkv.weight"),
                wo=w(f"{p}layers.{i}.attn.Wo.weight"),
                mlp_norm=f(f"{p}layers.{i}.mlp_norm.weight"),
                wi=w(f"{p}layers.{i}.mlp.Wi.weight"),
                wo2=w(f"{p}layers.{i}.mlp.Wo.weight"),
            )
            for i in range(config["num_hidden_layers"])
        ]
        self.final_norm = f(p + "final_norm.weight")
        self.readout = w("readout.weight")
        thetas = (config.get("global_rope_theta", 160000.0), config.get("local_rope_theta", 160000.0))
        dim = self.d // self.heads
        r = torch.arange(0, dim, 2, device=device).float() / dim
        self.inv_freq = [1.0 / t**r for t in thetas]  # global, local
        self.stats = []

    def ln(self, x, weight):
        return F.layer_norm(x.float(), (self.d,), weight, None, self.eps)

    def mm(self, x, weight):
        return x.to(self.dtype) @ weight.T

    def split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.heads, -1).transpose(1, 2)  # [B, h, N, 64]

    def rope(self, x, cos, sin):
        x = x.float()
        x1, x2 = x.chunk(2, dim=-1)
        return (x * cos + torch.cat((-x2, x1), dim=-1) * sin).to(self.dtype)

    def attend(self, q, k, v, allowed):
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return a.transpose(1, 2).flatten(2)

    def _track(self, i, **tensors):
        row = {"layer": i} | {k: v.abs().max().item() for k, v in tensors.items()}
        s = tensors["stream"].abs()  # [B, N, d]: where the largest stream value sits
        flat = s.flatten(1).argmax(-1)[0].item()
        row["stream_at"] = [flat // self.d, flat % self.d]  # [token, channel] in row 0
        self.stats.append(row)

    def store(self, x):
        return x.to(self.stream_dtype).float()

    @torch.inference_mode()
    def __call__(self, input_ids, padding, track=False):
        """input_ids, padding: [B, N] (left-padded, as glide.model.left_pad) -> [B, 255] fp32."""
        b, n = input_ids.shape
        dev = input_ids.device
        self.stats = []
        keys = padding.bool()[:, None, None, :]  # [B, 1, 1, N]
        idx = torch.arange(n, device=dev)
        window = (idx[None, :] - idx[:, None]).abs() <= self.half_window
        diag = torch.eye(n, dtype=torch.bool, device=dev)  # pad rows never go fully masked
        full_mask, local_mask = keys | diag, (keys & window) | diag
        pos = (padding.long().cumsum(-1) - 1).clamp(min=0)  # [B, N]
        rot = []
        for inv in self.inv_freq:
            freqs = pos[:, :, None].float() * inv  # [B, N, 32]
            emb = torch.cat((freqs, freqs), dim=-1)[:, None]  # [B, 1, N, 64]
            rot.append((emb.cos(), emb.sin()))

        x = self.store(self.ln(self.emb[input_ids], self.emb_norm))
        for i, L in enumerate(self.layers):
            is_global = i % self.global_every == 0
            cos, sin = rot[0] if is_global else rot[1]
            h = self.ln(x, L["attn_norm"]) if L["attn_norm"] is not None else x
            qkv = self.mm(h, L["wqkv"])
            q, k, v = qkv.chunk(3, dim=-1)
            q, k, v = self.rope(self.split(q), cos, sin), self.rope(self.split(k), cos, sin), self.split(v)
            a = self.attend(q, k, v, full_mask if is_global else local_mask)
            ao = self.mm(a, L["wo"])
            x = self.store(x + ao.float())
            ug = self.mm(self.ln(x, L["mlp_norm"]), L["wi"])
            u, g = ug.chunk(2, dim=-1)
            m = F.gelu(u.float()) * g.float()
            mo = self.mm(m, L["wo2"])
            x = self.store(x + mo.float())
            if track:
                self._track(i, qkv=qkv, attn_out=ao, wi=ug, geglu=m, mlp_out=mo, stream=x)
        v = self.ln(x[:, -2], self.final_norm)  # left padding: [..., "(", [SEP]]
        return self.mm(v, self.readout).float()
