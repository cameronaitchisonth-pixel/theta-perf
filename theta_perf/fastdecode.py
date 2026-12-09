"""A latent -> weights decoder specialised to one fixed network layout.

During latent refinement and latent optimisation the decoder is frozen and the only thing that changes
between steps is the latent tensor z. Theta's reference path recomputes everything else on every step:

* the conditioning (description -> ConditionEmbedder -> one AdaLN head per block),
* the position term (LAPE projection + sinusoids -> `mix`),
* and the detokenisation (GPU -> CPU copy, re-tokenising the reference state dict, per-layer argsorts,
  a deepcopy of the state dict, then one host -> device copy per tensor), all inside autograd.

`LatentDecoder` computes the constant parts once and turns detokenisation into a single gather on the
device, built by running Theta's own detokeniser on token *indices* so the layout is identical by
construction. The forward is the same arithmetic as `GPTTransformer`/`Block`, rewritten so each block
takes precomputed modulation tensors.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from theta.model.conditioning import POSITION_ENCODING_CONCAT
from theta.windowing import Window, to_state_dict


def build_index(windows: list[Window], state_dict: dict[str, torch.Tensor], tokenizer) -> dict[str, torch.Tensor]:
    """For each floating tensor, the flat indices into the (B, T, 256) decoded-token tensor it is read from."""
    T, W = windows[0].tokens.shape
    ref = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in state_dict.items()}
    probe = [Window(tokens=torch.arange(i * T * W, (i + 1) * T * W, dtype=torch.float64).view(T, W),
                    mask=w.mask, pos=w.pos) for i, w in enumerate(windows)]
    out = to_state_dict(probe, ref, tokenizer)
    idx = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.numel():
            i = out[k]
            assert torch.equal(i, i.round()) and i.max() < 2 ** 53
            idx[k] = i.long()
    return idx


class LatentDecoder(nn.Module):
    """z (B, T, 128) -> decoded tokens (B, T, 256) or a state dict, with the constant terms cached."""

    def __init__(self, model, windows: list[Window], state_dict: dict[str, torch.Tensor] | None, tokenizer,
                 device: str | torch.device, per_token_conditioning: bool = False,
                 compute_dtype: torch.dtype | None = None):
        super().__init__()
        ae = model.autoencoder
        dec = ae.decoder
        self.dec = dec
        # compute_dtype (float16/bfloat16): matmuls in half precision with the residual stream, norms and
        # modulations in fp32, i.e. the numerics of torch.autocast, but with the frozen weights cast once
        # (autocast re-casts every weight on every call, since frozen weights are not in its cast cache).
        self.cd = compute_dtype
        self.half = _half_weights(dec, compute_dtype) if compute_dtype is not None else None
        self.blocks = dec.transformer.transformer
        self.ln_f = dec.transformer.ln_f
        dtype = dec.output_layer.weight.dtype
        pos = torch.stack([w.pos for w in windows]).to(device)
        signals = {n: torch.stack([w.signals[n] for w in windows]).to(device) for n in windows[0].signals}
        if not per_token_conditioning:
            # The description signal is the same vector for every token of a window (attach_signals expands
            # it), so the AdaLN modulations are too: keep one row per window instead of T.
            assert torch.equal(signals["description"], signals["description"][:, :1].expand_as(signals["description"]))
            signals["description"] = signals["description"][:, :1]
        with torch.no_grad():
            prepared = ae._prepare_signals(signals, "decoder", pos.shape[0])
            conds = ae._conditions("decoder", prepared)
            zeros = torch.zeros(*pos.shape[:2], dec.input_layer.out_features, device=device, dtype=dtype)
            self.register_buffer("pos_term", dec.position_embedding(zeros, pos, extra=tuple(conds[POSITION_ENCODING_CONCAT])))
            cond = sum(conds["adaln"])
            mods = []
            for b in self.blocks:
                s1, c1, g1, s2, c2, g2 = b.adaln(cond)
                mods.append(torch.stack([s1, 1 + c1, g1, s2, 1 + c2, g2]))
            self.register_buffer("mods", torch.stack(mods))                     # (L, 6, B, 1|T, d)
            fs, fc = dec.transformer.final_adaln(cond)
            self.register_buffer("final_mod", torch.stack([fs, 1 + fc]))
        idx = build_index(windows, state_dict, tokenizer) if state_dict is not None else {}   # None: tokens only
        self.names = list(idx)
        self.shapes = [tuple(idx[n].shape) for n in self.names]
        self.sizes = [idx[n].numel() for n in self.names]
        self.register_buffer("flat_index", torch.cat([idx[n].reshape(-1) for n in self.names]).to(device) if idx else None)
        self.ref_dtypes = {n: state_dict[n].dtype for n in self.names}

    def tokens(self, z: torch.Tensor) -> torch.Tensor:
        if self.cd is not None:
            return self._tokens_half(z)
        dec = self.dec
        x = dec.input_layer(z.to(self.pos_term.dtype)) + self.pos_term
        for block, m in zip(self.blocks, self.mods):
            h = block.ln_1(x) * m[1] + m[0]
            x = x + m[2] * block.attn(h)
            h = block.ln_2(x) * m[4] + m[3]
            x = x + m[5] * block.mlp(h)
        x = self.ln_f(x) * self.final_mod[1] + self.final_mod[0]
        return dec.output_layer(x)

    def _tokens_half(self, z: torch.Tensor) -> torch.Tensor:
        cd, w = self.cd, self.half
        x = F.linear(z.to(cd), w["input"]) + self.pos_term
        for block, m, bw in zip(self.blocks, self.mods, w["blocks"]):
            h = block.ln_1(x) * m[1] + m[0]
            x = x + m[2] * _attention(block.attn, h.to(cd), bw["c_attn"], bw["attn_proj"])
            h = block.ln_2(x) * m[4] + m[3]
            x = x + m[5] * F.linear(F.gelu(F.linear(h.to(cd), bw["c_fc"])), bw["mlp_proj"])
        x = self.ln_f(x) * self.final_mod[1] + self.final_mod[0]
        return F.linear(x.to(cd), w["output"], w["output_bias"])

    def weights(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = tokens.reshape(-1).take(self.flat_index)
        parts = flat.split(self.sizes)
        return {n: p.view(s).to(self.ref_dtypes[n]) for n, p, s in zip(self.names, parts, self.shapes)}

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.weights(self.tokens(z))


def _attention(attn, h: torch.Tensor, w_qkv: torch.Tensor, w_proj: torch.Tensor) -> torch.Tensor:
    """theta SelfAttention.forward with explicit (pre-cast) weights."""
    B, T, C = h.shape
    q, k, v = F.linear(h, w_qkv).split(C, dim=2)
    q, k, v = (t.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2) for t in (q, k, v))
    q, k = attn.q_norm(q), attn.k_norm(k)
    y = F.scaled_dot_product_attention(q, k, v)
    return F.linear(y.transpose(1, 2).contiguous().view(B, T, C), w_proj)


_HALF_CACHE: dict = {}


def _half_weights(dec, dtype):
    key = (id(dec), dtype)
    if key not in _HALF_CACHE:
        with torch.no_grad():
            c = lambda t: t.detach().to(dtype)
            _HALF_CACHE[key] = {
                "input": c(dec.input_layer.weight), "output": c(dec.output_layer.weight),
                "output_bias": c(dec.output_layer.bias),
                "blocks": [{"c_attn": c(b.attn.c_attn.weight), "attn_proj": c(b.attn.c_proj.weight),
                            "c_fc": c(b.mlp.c_fc.weight), "mlp_proj": c(b.mlp.c_proj.weight)}
                           for b in dec.transformer.transformer]}
    return _HALF_CACHE[key]
