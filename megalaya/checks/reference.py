"""Julia-1 forward written out op by op from the raw weights.

This is the contract for kernels/: every fused or megakernel step must reproduce these
scores within BF16 tolerance (megalaya.checks.check). It deliberately mirrors what Julia's runtime
computes under CUDA BF16 autocast:
  - GEMMs and attention in `dtype`, FP32 accumulate
  - LayerNorm, RoPE rotation and the residual stream in FP32

Shapes for one [B, N] batch (d=384, h=6 heads of 64, ff=1152, K option markers):
  x = LN_emb(E[ids])                                    [B, N, d]  fp32
  22 x encoder layer i (layer 0 has no attn_norm):
      qkv = LN_attn(x) @ Wqkv^T                         [B, N, 3d]
      q, k = rope(q), rope(k)                           theta 160000
      a   = softmax(q k^T / 8 + mask_i) v               full (i % 3 == 0) or |i-j| <= 64
      x  += a @ Wo^T
      u, g = (LN_mlp(x) @ Wi^T).chunk(2)                [B, N, ff] each
      x  += (gelu(u) * g) @ Wo2^T
  x = LN_final(x) + type_emb[qtype]
  2 x head layer (pre-norm nn.TransformerEncoderLayer, biases, ReLU FFN of 4d, key padding mask)
      only the K marker rows of the last head layer are needed
  scores = Linear(GELU(Linear(LN(x[markers])))) -> [B, K]
"""

import torch
import torch.nn.functional as F


class Reference:
    def __init__(self, model, dtype=torch.bfloat16):
        enc = model.encoder.config
        sd = {k: v.detach() for k, v in model.state_dict().items()}
        self.dtype = dtype
        self.d, self.heads = enc.hidden_size, enc.num_attention_heads
        self.half_window = enc.local_attention // 2
        self.global_every = enc.global_attn_every_n_layers
        self.eps = enc.norm_eps
        w = lambda k: sd[k].to(dtype)  # noqa: E731  GEMM operands
        f = lambda k: sd[k].float()  # noqa: E731  norms, biases, embeddings
        p = "encoder."
        self.emb, self.emb_norm = (
            f(p + "embeddings.tok_embeddings.weight"),
            f(p + "embeddings.norm.weight"),
        )
        self.layers = [
            dict(
                attn_norm=f(f"{p}layers.{i}.attn_norm.weight") if i else None,
                wqkv=w(f"{p}layers.{i}.attn.Wqkv.weight"),
                wo=w(f"{p}layers.{i}.attn.Wo.weight"),
                mlp_norm=f(f"{p}layers.{i}.mlp_norm.weight"),
                wi=w(f"{p}layers.{i}.mlp.Wi.weight"),
                wo2=w(f"{p}layers.{i}.mlp.Wo.weight"),
            )
            for i in range(enc.num_hidden_layers)
        ]
        self.final_norm = f(p + "final_norm.weight")
        self.type_emb = f("type_emb.weight")
        self.head = []
        for j in range(len(model.head.layers) if model.head is not None else 0):
            q = f"head.layers.{j}."
            self.head.append(
                {
                    k: (w if k.endswith("weight") and "norm" not in k else f)(q + k)
                    for k in (
                        "self_attn.in_proj_weight",
                        "self_attn.in_proj_bias",
                        "self_attn.out_proj.weight",
                        "self_attn.out_proj.bias",
                        "linear1.weight",
                        "linear1.bias",
                        "linear2.weight",
                        "linear2.bias",
                        "norm1.weight",
                        "norm1.bias",
                        "norm2.weight",
                        "norm2.bias",
                    )
                }
            )
        self.scorer = [
            f("scorer.0.weight"),
            f("scorer.0.bias"),
            w("scorer.1.weight"),
            f("scorer.1.bias"),
            w("scorer.3.weight"),
            f("scorer.3.bias"),
        ]
        theta = enc.rope_parameters["full_attention"]["rope_theta"]
        dim = self.d // self.heads
        self.inv_freq = 1.0 / theta ** (
            torch.arange(0, dim, 2, device=self.emb.device).float() / dim
        )

    def ln(self, x, weight, bias=None):
        return F.layer_norm(x.float(), (self.d,), weight, bias, self.eps)

    def mm(self, x, weight, bias=None):
        y = x.to(self.dtype) @ weight.T
        return y if bias is None else y + bias.to(self.dtype)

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

    @torch.inference_mode()
    def __call__(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        b, n = input_ids.shape
        dev = input_ids.device
        keys = attention_mask.bool()[:, None, None, :]  # [B, 1, 1, N]
        idx = torch.arange(n, device=dev)
        window = (idx[None, :] - idx[:, None]).abs() <= self.half_window
        diag = torch.eye(
            n, dtype=torch.bool, device=dev
        )  # padded rows never go fully masked
        full_mask, local_mask = keys | diag, (keys & window) | diag
        freqs = idx[:, None].float() * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()

        x = self.ln(self.emb[input_ids], self.emb_norm)
        for i, L in enumerate(self.layers):
            h = self.ln(x, L["attn_norm"]) if L["attn_norm"] is not None else x
            q, k, v = self.mm(h, L["wqkv"]).chunk(3, dim=-1)
            q, k, v = (
                self.rope(self.split(q), cos, sin),
                self.rope(self.split(k), cos, sin),
                self.split(v),
            )
            mask = full_mask if i % self.global_every == 0 else local_mask
            x = x + self.mm(self.attend(q, k, v, mask), L["wo"]).float()
            u, g = self.mm(self.ln(x, L["mlp_norm"]), L["wi"]).chunk(2, dim=-1)
            x = x + self.mm(F.gelu(u) * g, L["wo2"]).float()
        x = self.ln(x, self.final_norm) + self.type_emb[qtype][:, None, :]

        for H in self.head:
            h = self.ln(x, H["norm1.weight"], H["norm1.bias"])
            q, k, v = self.mm(
                h, H["self_attn.in_proj_weight"], H["self_attn.in_proj_bias"]
            ).chunk(3, dim=-1)
            a = self.attend(self.split(q), self.split(k), self.split(v), full_mask)
            x = (
                x
                + self.mm(
                    a, H["self_attn.out_proj.weight"], H["self_attn.out_proj.bias"]
                ).float()
            )
            h = self.ln(x, H["norm2.weight"], H["norm2.bias"])
            h = F.relu(self.mm(h, H["linear1.weight"], H["linear1.bias"]))
            x = x + self.mm(h, H["linear2.weight"], H["linear2.bias"]).float()

        m = x.gather(1, marker_pos[:, :, None].expand(-1, -1, self.d))
        ln_w, ln_b, w1, b1, w2, b2 = self.scorer
        s = self.mm(F.gelu(self.mm(self.ln(m, ln_w, ln_b), w1, b1)), w2, b2)
        return s.squeeze(-1).float().masked_fill(~marker_mask, -1e4)
