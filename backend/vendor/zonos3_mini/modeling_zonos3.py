"""ZONOS3-Mini text-to-speech for transformers (remote code): the release LM, the keep2_plain iSTFT decoder and the
ownmect_s2 speaker encoder in plain PyTorch.

Every part follows the ZONOS3-Mini reference implementation (github.com/Zyphra/ZONOS3-Mini, ``zonos3.reference`` and
``zonos3.tts``) op for op; the LM is vectorized (chunked gated-delta rule for prefill, grouped MoE experts), so its
logits match the reference within float tolerance. The model has no buffers: every fixed table (windows, RoPE, mel
banks, resampling kernels) is computed in forward, so transformers can load it on the meta device.

Third-party code adapted here (see NOTICE and licenses/ in the model repo):
- ``torch_chunk_gated_delta_rule`` / ``torch_recurrent_gated_delta_rule``: transformers' Qwen3-Next
  (Apache-2.0, Copyright The Qwen team, Alibaba Group and the HuggingFace Inc. team).
- The MECT-B2 speaker encoder: AntSpeaker (Apache-2.0, Copyright (c) 2026 Ant Group Co., Ltd.).
- The Kaldi fbank and the sinc resampling kernel: torchaudio (BSD-2-Clause, Copyright (c) 2017 Facebook Inc.).
"""

import bisect
import math
import re
import secrets
import threading
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import ModelOutput
from transformers.utils import logging

from .configuration_zonos3 import Zonos3MiniConfig

# Voicebox: serializes the codec's process-wide TF32 save/disable/restore.
_TF32_FLAGS_LOCK = threading.Lock()

logger = logging.get_logger(__name__)


def _param(*shape) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape), requires_grad=False)


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = _param(*shape)


# ===================================================================================================== language model


def _rms(x, weight=None, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


def full_attnres_route(sources, query, eps):
    bank = torch.stack(sources)
    keys = F.rms_norm(bank, (bank.shape[-1],), eps=eps)
    scores = (keys * query).sum(-1, dtype=torch.float32)
    weights = scores.softmax(0).to(bank.dtype)
    return (bank * weights.unsqueeze(-1)).sum(0)


def rope_interleaved(x, positions, theta):
    hd = x.shape[-1]
    frequencies = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
    angles = positions.float()[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    pairs = x.float().reshape(*x.shape[:-1], hd // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


# Adapted from transformers.models.qwen3_next.modeling_qwen3_next (Apache-2.0): q / k arrive L2-normalized,
# state [batch, heads, key, value], everything in float32.
def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + attn @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length]
    return out.transpose(1, 2).contiguous(), state


def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (1 / (query.shape[-1] ** 0.5))
    out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device)
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous(), state


@dataclass
class Zonos3MiniCache:
    """One sequence's decoding state: the position of the next row, the global layers' KV ([rows, kv heads, head dim]),
    each GDN layer's recurrent state ([1, heads, key, value], float32) and causal-conv history ([channels, kernel - 1])."""

    position: int = 0
    kv: dict = field(default_factory=dict)
    gdn_state: dict = field(default_factory=dict)
    conv_state: dict = field(default_factory=dict)


def _linear(n_in, n_out, bias=False):
    return nn.Linear(n_in, n_out, bias=bias).requires_grad_(False)


class _GDN(nn.Module):
    def __init__(self, c):
        super().__init__()
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        self.in_proj = _linear(c["dim"], 4 * inner + 2 * heads)
        self.conv = _Weight(3 * inner, 1, kernel)
        self.out_weight = _param(hd)
        self.A_log = _param(heads)
        self.dt_bias = _param(heads)
        self.wo = _linear(inner, c["dim"])


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wq = _linear(c["dim"], c["n_heads"] * c["head_dim"])
        self.wkv = _Weight(2, c["n_kv_heads"] * c["head_dim"], c["dim"])
        self.wo = _linear(c["n_heads"] * c["head_dim"], c["dim"])
        self.temp = _param(1, c["n_heads"], 1)
        self.gater = _linear(c["dim"], c["n_heads"])


class _Dense(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_in = _Weight(2, c["ffn_hidden"], c["dim"])
        self.w_out = _linear(c["ffn_hidden"], c["dim"])


class _Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        # gate_up_proj rows [0, moe_hidden) are the gate, [moe_hidden, 2 moe_hidden) the up projection
        self.gate_up_proj = _param(c["n_experts"], 2 * c["moe_hidden"], c["moe_routed_dim"])
        self.down_proj = _param(c["n_experts"], c["moe_routed_dim"], c["moe_hidden"])


class _Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router_linear = _linear(c["dim"], c["n_experts"])
        self.rmsnorm_eda = _Weight(c["dim"])
        self.balancing_biases = _param(c["n_experts"])


class _MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.experts = _Experts(c)
        self.latent_down = _linear(c["dim"], c["moe_routed_dim"])
        self.latent_up = _linear(c["moe_routed_dim"], c["dim"])
        self.router = _Router(c)


def _uses_gdn(c, layer):
    return (layer + 1) % c["gdn_period"] != 0


class _Layer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.attention_norm = _Weight(c["dim"])
        self.ffn_norm = _Weight(c["dim"])
        self.attention = _GDN(c) if _uses_gdn(c, layer) else _Attention(c)
        self.feed_forward = _Dense(c) if layer == 0 else _MoE(c)


class _MultiEmbedder(nn.Module):
    def __init__(self, c):
        super().__init__()
        audio_vocab = c["codebook_size"] + 2
        rows = [audio_vocab] * c["n_codebooks"] + [c["text_rows"]]
        self.embedders = nn.ModuleList(nn.Embedding(n, c["dim"]).requires_grad_(False) for n in rows)


class Zonos3MiniLM(nn.Module):
    """The release LM (``zonos3.reference.lm.Zonos3LM``; parameter names of ``model.pth``): rows [rows, n_codebooks + 1]
    -> softcapped logits [rows, n_codebooks, codebook_size + 2]."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.audio_vocab = c["codebook_size"] + 2
        n_sources = 2 * c["n_layers"] + 1
        self.multi_embedder = _MultiEmbedder(c)
        self.layers = nn.ModuleList(_Layer(c, layer) for layer in range(c["n_layers"]))
        self.out_norm = _Weight(c["dim"])
        self.multi_output = _linear(c["dim"], c["n_codebooks"] * self.audio_vocab)
        self.block_attnres_queries = _param(n_sources, c["dim"])
        self.speaker_projection = _linear(c["speaker_embedding_dim"], c["dim"], bias=True)
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(n + 1, c["dim"]).requires_grad_(False) for n in c["condition_bucket_counts"]
        )

    def _global_attention(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        n, nh, nkv, hd = len(x), c["n_heads"], c["n_kv_heads"], c["head_dim"]
        gate = F.linear(x, a.gater.weight).sigmoid()
        q = F.linear(x, a.wq.weight).view(n, nh, hd)
        kv = F.linear(x, a.wkv.weight.reshape(2 * nkv * hd, c["dim"]))
        k, v = kv[:, : nkv * hd].reshape(n, nkv, hd), kv[:, nkv * hd :].reshape(n, nkv, hd)
        q = _rms(q, eps=1e-6) * a.temp.abs().view(1, nh, 1)
        k = _rms(k, eps=1e-6)
        positions = torch.arange(cache.position, cache.position + n, device=x.device)
        q = rope_interleaved(q, positions, c["rope_theta"])
        k = rope_interleaved(k, positions, c["rope_theta"])
        old_k, old_v = cache.kv.get(layer, (k[:0], v[:0]))
        k, v = torch.cat((old_k, k), 0), torch.cat((old_v, v), 0)
        cache.kv[layer] = (k, v)
        rep = nh // nkv
        key = k.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        value = v.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        mask = torch.arange(len(k), device=x.device)[None, :] <= positions[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), key, value, attn_mask=mask, scale=hd**-0.5)
        out = out.transpose(0, 1)
        return F.linear((out * gate.unsqueeze(-1)).reshape(n, nh * hd), a.wo.weight)

    def _gdn(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        channels = 3 * inner
        n = len(x)
        qkv, z, aa, b = F.linear(x, a.in_proj.weight).split((3 * inner, inner, heads, heads), -1)
        history = cache.conv_state.get(layer)
        if history is None:
            history = torch.zeros(channels, kernel - 1, dtype=x.dtype, device=x.device)
        sequence = torch.cat((history, qkv.T), -1)
        # depthwise causal cross-correlation: weight[0] is the oldest row, weight[-1] the current one
        conv = F.silu(F.conv1d(sequence.unsqueeze(0), a.conv.weight, groups=channels).squeeze(0).T)
        cache.conv_state[layer] = sequence[:, -(kernel - 1) :].clone()
        q, k, v = [part.reshape(n, heads, hd).float() for part in conv.split(inner, -1)]
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias.float())
        beta = b.float().sigmoid()
        rule = torch_recurrent_gated_delta_rule if n == 1 else torch_chunk_gated_delta_rule
        out, state = rule(q[None], k[None], v[None], g[None], beta[None], initial_state=cache.gdn_state.get(layer))
        cache.gdn_state[layer] = state
        recurrent = out[0].to(x.dtype)
        # FLA's rms_norm_gated: fixed eps 1e-5, swish gate, per head
        normalized = _rms(recurrent, a.out_weight, eps=1e-5)
        gated = (normalized.float() * F.silu(z.reshape(n, heads, hd).float())).to(x.dtype).reshape(n, inner)
        return F.linear(gated, a.wo.weight)

    def _feed_forward(self, x, layer):
        c, f = self.c, self.layers[layer].feed_forward
        if layer == 0:
            hidden = c["ffn_hidden"]
            flat = F.linear(x, f.w_in.weight.reshape(2 * hidden, -1))
            return F.linear(flat[:, :hidden] * F.silu(flat[:, hidden:]), f.w_out.weight)
        logits = F.linear(_rms(x, f.router.rmsnorm_eda.weight, c["norm_eps"]), f.router.router_linear.weight)
        bias = f.router.balancing_biases.float()
        choices = torch.topk(logits.float() - bias, c["moe_topk"], -1).indices
        weights = logits.float().gather(-1, choices).softmax(-1)
        latent = F.linear(x, f.latent_down.weight)
        half = c["moe_hidden"]
        # per rank, each token's expert output weighted and rounded to the model dtype (the reference's accumulation)
        ranked = latent.new_zeros(c["moe_topk"], len(x), latent.shape[-1])
        for expert in torch.unique(choices).tolist():
            token, rank = (choices == expert).nonzero(as_tuple=True)
            gate_up = F.linear(latent[token], f.experts.gate_up_proj[expert])
            hidden = F.silu(gate_up[:, :half]) * gate_up[:, half:]
            out = F.linear(hidden, f.experts.down_proj[expert])
            ranked[rank, token] = (out.float() * weights[token, rank, None]).to(x.dtype)
        output = torch.zeros_like(latent)
        for rank in range(c["moe_topk"]):
            output = output + ranked[rank]
        return F.linear(output, f.latent_up.weight)

    def _replace_rows(self, x, lo, speaker_rows, condition_rows):
        """Speaker / condition rows (absolute positions) replace their summed embeddings."""
        if not speaker_rows and not condition_rows:
            return x
        hi = lo + len(x)
        x = x.clone()
        for row, vec in (speaker_rows or {}).items():
            if lo <= row < hi:
                w = self.speaker_projection
                projected = F.linear(vec.to(x.device, w.weight.dtype).reshape(-1), w.weight, w.bias)
                x[row - lo] = projected.to(x.dtype)
        # condition table i serves the i-th condition row (rows ascending)
        for table, row in enumerate(sorted(condition_rows or {})):
            if lo <= row < hi:
                x[row - lo] = self.condition_embeddings[table].weight[int(condition_rows[row])]
        return x

    @torch.no_grad()
    def forward(self, ids, cache, *, speaker_rows=None, condition_rows=None, logits_to_keep=0):
        """Logits of ``ids`` [rows, n_codebooks + 1] continuing ``cache`` (updated in place); ``speaker_rows``:
        absolute row -> speaker embedding, ``condition_rows``: absolute row -> bucket id; ``logits_to_keep`` > 0 keeps
        the last rows' logits only."""
        c = self.c
        weight = self.multi_output.weight
        ids = ids.to(weight.device, torch.long)
        lo = cache.position
        if lo + len(ids) > c["max_seqlen"]:
            raise ValueError(f"{lo + len(ids)} rows exceed the model context {c['max_seqlen']}")
        embedders = self.multi_embedder.embedders
        x = sum(F.embedding(ids[:, cb], embedders[cb].weight) for cb in range(c["n_codebooks"] + 1))
        x = _rms(self._replace_rows(x, lo, speaker_rows, condition_rows), eps=c["norm_eps"])
        sources = [x]
        queries = self.block_attnres_queries
        for layer in range(c["n_layers"]):
            block = self.layers[layer]
            mixed = full_attnres_route(sources, queries[2 * layer], c["norm_eps"])
            attn_in = _rms(mixed, block.attention_norm.weight, c["norm_eps"])
            if _uses_gdn(c, layer):
                sources.append(self._gdn(attn_in, layer, cache))
            else:
                sources.append(self._global_attention(attn_in, layer, cache))
            mixed = full_attnres_route(sources, queries[2 * layer + 1], c["norm_eps"])
            sources.append(self._feed_forward(_rms(mixed, block.ffn_norm.weight, c["norm_eps"]), layer))
        mixed = full_attnres_route(sources, queries[-1], c["norm_eps"])
        normalized = _rms(mixed, self.out_norm.weight, c["norm_eps"])
        if logits_to_keep > 0:
            normalized = normalized[-logits_to_keep:]
        logits = F.linear(normalized, weight).view(len(normalized), c["n_codebooks"], self.audio_vocab)
        cache.position = lo + len(ids)
        softcap = c["loss_softcap"]
        return softcap * torch.tanh(logits / softcap)


# ===================================================================================================== codec decoder


class _ConvNeXt(nn.Module):
    """Causal depthwise-conv / MLP residual block (DualCodec's ConvNeXt, left padding 6)."""

    def __init__(self, width, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)

    def forward(self, x):
        h = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.transpose(1, 2)


class _Patch(nn.Module):
    """x2 un-patch: [b, c, t] -> [b, c / 2, 2 t]."""

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c // 2, 2, t).permute(0, 1, 3, 2).reshape(b, c // 2, t * 2)


class _MossLayer(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s["d_model"]
        self.heads, self.head_dim, self.context = s["num_heads"], d // s["num_heads"], s["context_frames"]
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d, s["dim_feedforward"], bias=False),
            nn.GELU(),
            nn.Identity(),  # the training dropout
            nn.Linear(s["dim_feedforward"], d, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(d))
        self.ffn_scale = nn.Parameter(torch.empty(d))

    def attention(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        frequency = torch.exp(
            torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) * 2 / self.head_dim)
        )
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]

        def rope(z):
            zf = z.float().reshape(b, t, self.heads, self.head_dim // 2, 2)
            r, i = zf.unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        outputs = []
        # causal sliding window of `context` keys, in query blocks of 512
        for start in range(0, t, 512):
            end = min(t, start + 512)
            left = max(0, start - self.context + 1)
            qp = torch.arange(start, end, device=x.device)
            kp = torch.arange(left, end, device=x.device)
            delta = qp[:, None] - kp[None, :]
            valid = (delta >= 0) & (delta < self.context)
            width = end - left
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_(valid, 0)
            outputs.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], attn_mask=bias[:, :width]
                )
            )
        return self.attention_out(torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        x = x + self.attention_scale * self.attention(self.norm1(x))
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class _MossStage(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.input_proj = nn.Linear(s["input_dimension"], s["d_model"], bias=False)
        self.layers = nn.ModuleList(_MossLayer(s) for _ in range(s["num_layers"]))
        out = s["output_dimension"]
        self.output_proj = None if out is None else nn.Linear(s["d_model"], int(out), bias=False)

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x.transpose(1, 2)


class _Quantizer(nn.Module):
    """One RVQ codebook's decode: the code vector through the folded weight-norm 1x1 conv."""

    def __init__(self, size, dim, out):
        super().__init__()
        self.codebook = nn.Parameter(torch.empty(size, dim))
        self.out_proj = nn.Linear(dim, out)

    def forward(self, codes):  # [b, t] -> [b, out, t]
        return self.out_proj(F.embedding(codes, self.codebook)).transpose(1, 2)


class _ISTFTHead(nn.Module):
    def __init__(self, c, dim):
        super().__init__()
        self.n_ffts, self.hop = [int(n) for n in c["n_ffts"]], int(c["head_hop"])
        self.blocks = nn.Sequential(*[_ConvNeXt(dim, c["head_hidden"]) for _ in range(c["head_depth"])])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.outs = nn.ModuleList(nn.Linear(dim, n + 2) for n in self.n_ffts)
        k = int(c["fir_kernel"])
        self.mixer = nn.Conv1d(len(self.n_ffts), 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        frames = x.shape[-1]
        branches = []
        with torch.autocast(x.device.type, enabled=False):
            h = self.norm(self.blocks(x).transpose(1, 2))
            for n, lin in zip(self.n_ffts, self.outs):
                log_magnitude, phase = lin(h).float().chunk(2, dim=-1)
                magnitude = torch.exp(log_magnitude.clamp(max=math.log(100.0))).transpose(1, 2)
                phase = phase.transpose(1, 2)
                spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
                window = torch.hann_window(n, periodic=True, device=x.device)
                branches.append(
                    torch.istft(
                        spec,
                        n,
                        hop_length=self.hop,
                        win_length=n,
                        window=window,
                        center=True,
                        length=frames * self.hop,
                    )
                )
            return self.mixer(torch.stack(branches, dim=1).float())


class Zonos3MiniCodec(nn.Module):
    """The keep2_plain decoder of the dual codec (``zonos3.codec.istft_head_a_20261002.ISTFTCodec``): codes
    [batch, 10, frames] -> 44.1 kHz audio [batch, 1, 2940 frames]. The transformer stages run under bf16 autocast on
    CUDA (as the reference); the latent, the iSTFT head, the mixer and the resampler always run in float32."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        size, dim, latent = c["codebook_size"], c["codebook_dim"], c["latent_dim"]
        width = c["semantic_width"]
        self.quantizers = nn.ModuleList(
            [_Quantizer(size, dim, width)] + [_Quantizer(size, dim, latent) for _ in range(c["residual_codebooks"])]
        )
        self.semantic_head = nn.ModuleList(
            [_ConvNeXt(width, c["semantic_hidden"]) for _ in range(c["semantic_depth"])] + [nn.Linear(width, latent)]
        )
        stages = []
        for i, spec in enumerate(c["stages"]):
            if i:
                stages.append(_Patch())
            stages.append(_MossStage(spec))
        self.stages = nn.ModuleList(stages)
        self.head = _ISTFTHead(c, c["stages"][-1]["d_model"])
        self.to_external_kernel = nn.Parameter(
            torch.empty(c["resample_new"], 1, 2 * c["resample_width"] + c["resample_orig"])
        )

    def latent(self, codes):
        with torch.autocast(codes.device.type, enabled=False):
            x = self.quantizers[0](codes[:, 0])
            for block in self.semantic_head[:-1]:
                x = block(x)
            z = self.semantic_head[-1](x.transpose(1, 2)).transpose(1, 2).float()
            for i, quantizer in enumerate(self.quantizers[1:]):
                z = z + quantizer(codes[:, 1 + i])
        return z

    def resample(self, x):
        """44160 -> 44100 Hz (torchaudio's sinc resampler with the stored kernel)."""
        orig, width = self.c["resample_orig"], self.c["resample_width"]
        batch, length = x.shape[0], x.shape[-1]
        x = F.pad(x.reshape(batch, length), (width, width + orig))
        y = F.conv1d(x[:, None], self.to_external_kernel, stride=orig).transpose(1, 2).reshape(batch, -1)
        return y[:, : math.ceil(self.c["resample_new"] * length / orig)]

    @torch.no_grad()
    def forward(self, codes):
        cuda = codes.device.type == "cuda"
        with _TF32_FLAGS_LOCK:
            return self._forward(codes, cuda and torch.cuda.is_bf16_supported())

    def _forward(self, codes, bf16):
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            x = self.latent(codes.long())
            with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=bf16):
                for stage in self.stages:
                    x = stage(x)
                internal = self.head(x)
            with torch.autocast(codes.device.type, enabled=False):
                audio = self.resample(internal.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        return audio[:, None, : codes.shape[-1] * self.c["hop"]]


# ===================================================================================================== speaker encoder


class _BatchNorm(nn.Module):
    """Eval-mode BatchNorm (1d or 2d) with its running statistics as parameters (no buffers)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.running_mean = nn.Parameter(torch.empty(channels), requires_grad=False)
        self.running_var = nn.Parameter(torch.empty(channels), requires_grad=False)

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)


class _ChannelsFirstLayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None] * x + self.bias[:, None]


def _new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class _ResBlock(nn.Module):
    """AntSpeaker BasicResBlock (group divisor 1, point-wise convs, non-causal)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=0, groups=cin, bias=False)
        self.conv_pw1 = nn.Conv2d(cout, cout, 1)
        self.bn1 = _BatchNorm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=0, groups=cin, bias=False)
        self.conv_pw2 = nn.Conv2d(cout, cout, 1)
        self.bn2 = _BatchNorm(cout)
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), _BatchNorm(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv_pw1(self.conv1(F.pad(x, (1, 1, 1, 1))))))
        out = F.relu(self.bn2(self.conv_pw2(self.conv2(F.pad(out, (1, 1, 1, 1))))))
        return out + self.shortcut(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):  # [b, t, d]
        b, t, d = x.shape

        def shape(z):
            return z.view(b, t, self.heads, self.head_dim).transpose(1, 2).contiguous().view(b * self.heads, t, -1)

        q = shape(self.q_proj(x) * self.head_dim**-0.5)
        k, v = shape(self.k_proj(x)), shape(self.v_proj(x))
        out = torch.bmm(F.softmax(torch.bmm(q, k.transpose(1, 2)), dim=-1), v)
        return self.out_proj(out.view(b, self.heads, t, self.head_dim).transpose(1, 2).reshape(b, t, d))


class _TokenSMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.experts_n = experts
        self.gate = nn.Linear(dim, experts, bias=False)
        self.experts = nn.Linear(dim, dim * experts, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        x = x.view(-1, d)
        weights = F.softmax(self.gate(x), dim=1, dtype=torch.float)
        out = _new_gelu(self.experts(x)).view(-1, self.experts_n, d) * weights.unsqueeze(2)
        return out.sum(dim=1).reshape(b, t, d)


class _HybridMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.token_moe = _TokenSMoE(dim, experts)


class _FeedForward(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.intermediate_dense = _HybridMoE(dim, experts)
        self.output_dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.output_dense(_new_gelu(self.intermediate_dense.token_moe(x)))


class _TransformerLayer(nn.Module):
    """Post-norm transformer layer over channels-first input [b, d, t]."""

    def __init__(self, dim, experts):
        super().__init__()
        self.attention = _MultiHeadAttention(dim, 4)
        self.layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.feed_forward = _FeedForward(dim, experts)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.layer_norm(x + self.attention(x))
        x = self.final_layer_norm(x + self.feed_forward(x))
        return x.permute(0, 2, 1)


class _PosConv(nn.Module):
    def __init__(self, dim, kernel=113):
        super().__init__()
        self.kernel = kernel
        self.pos_conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel, padding=0, groups=dim), _BatchNorm(dim), nn.GELU(), nn.Conv1d(dim, dim, 1)
        )

    def forward(self, x):
        return self.pos_conv(F.pad(x, (self.kernel // 2, self.kernel // 2)))


class _MECTBlock(nn.Module):
    def __init__(self, cnn_num, cin, cout, fdim, hidden, stride, expansion, experts):
        super().__init__()
        self.scale_f, self.scale_t = stride
        channels, blocks = cin, []
        for i in range(cnn_num):
            blocks.append(_ResBlock(channels, cout * expansion, stride if i == 0 else (1, 1)))
            channels = cout * expansion
        self.cnn_block = nn.Sequential(*blocks)
        if expansion > 1:
            self.reduce_conv = nn.Sequential(nn.Conv2d(channels, cin * self.scale_f, 1), _BatchNorm(cin * self.scale_f))
        else:
            self.reduce_conv = nn.Identity()
        fcdims = fdim * cout // self.scale_f
        self.reduce_project = nn.Sequential(nn.Conv1d(fcdims, hidden, 1), _ChannelsFirstLayerNorm(hidden))
        self.pos_conv = _PosConv(hidden)
        self.transformer = _TransformerLayer(hidden, experts)
        self.expansion_project = nn.Sequential(nn.Conv1d(hidden, fcdims, 1))

    def forward(self, x):
        t = x.shape[-1]
        out = self.reduce_conv(self.cnn_block(x))
        b, c, f, _ = out.shape
        x2 = out.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        out = self.reduce_project(x2)
        out = self.transformer(out + self.pos_conv(out))
        out = self.expansion_project(out) + x2
        out = out.repeat_interleave(self.scale_t, -1)[..., :t] + x.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        return out.reshape(b, f, c, out.shape[-1]).permute(0, 2, 1, 3)


class _DenseWeight(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.inputs_weights = nn.Parameter(torch.empty(1, n, dim, 1))

    def forward(self, xs):
        return (F.softmax(self.inputs_weights, dim=1) * xs).sum(dim=1)


class _MECT(nn.Module):
    def __init__(self, c):
        super().__init__()
        channels, fdim = c["in_channels"], c["feat_dim"]
        self.head = nn.Sequential(nn.Conv2d(1, channels, 3, stride=1, padding=1), _BatchNorm(channels))
        for s, stage in enumerate(c["stages"]):
            blocks = []
            for cnn_num, cout, stride_f, stride_t, expansion in stage:
                blocks.append(
                    _MECTBlock(
                        cnn_num,
                        channels,
                        cout,
                        fdim,
                        c["hidden_dim"],
                        (stride_f, stride_t),
                        expansion,
                        c["num_experts"],
                    )
                )
                channels, fdim = cout, fdim // stride_f
            setattr(self, f"mect_block{s + 1}", nn.Sequential(*blocks))
        self.n_stages = len(c["stages"])
        self.dense3 = _DenseWeight(self.n_stages, c["in_channels"] * c["feat_dim"])

    def forward(self, x):
        x = self.head(x.unsqueeze(1))
        feats = []
        for s in range(self.n_stages):
            x = getattr(self, f"mect_block{s + 1}")(x)
            feats.append(x.permute(0, 2, 1, 3).reshape(x.size(0), -1, x.size(-1)).unsqueeze(1))
        return self.dense3(torch.cat(feats, dim=1))


class _ASTP(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.linear1 = nn.Conv1d(dim, bottleneck, 1)
        self.linear2 = nn.Conv1d(bottleneck, dim, 1)

    def forward(self, x):
        alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x))), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x**2), dim=2) - mean**2
        return torch.cat([mean, torch.sqrt(var.clamp(min=1e-7))], dim=1)


def sinc_resample_kernel(orig, new, lowpass_filter_width=6, rolloff=0.99):
    """torchaudio's ``sinc_interp_hann`` kernel of ``transforms.Resample`` (built in float64, stored float32):
    (kernel [new / g, 1, 2 width + orig / g], width, orig / g, new / g)."""
    g = math.gcd(int(orig), int(new))
    orig, new = int(orig) // g, int(new) // g
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float32)[:, None, None] / new + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * (base_freq / orig)
    return kernels.to(torch.float32), width, orig, new


def sinc_resample(x, orig, new):
    """``torchaudio.transforms.Resample(orig, new)(x)`` for x [channels, samples] (float32)."""
    if int(orig) == int(new):
        return x
    kernel, width, o, n = sinc_resample_kernel(orig, new)
    length = x.shape[-1]
    y = F.conv1d(F.pad(x, (width, width + o))[:, None], kernel.to(x.device), stride=o)
    y = y.transpose(1, 2).reshape(x.shape[0], -1)
    return y[..., : int(torch.ceil(torch.as_tensor(n * length / o, dtype=torch.float32)))]


def kaldi_fbank(x, sample_rate=16000.0, num_mel_bins=80, frame_length=25.0, frame_shift=10.0):
    """``torchaudio.compliance.kaldi.fbank`` of a 1-D float32 waveform with dither 0, energy floor 0, a hamming window
    and the other defaults (pre-emphasis 0.97, DC offset removed, power spectrum, log, 20 Hz .. Nyquist)."""
    device, dtype = x.device, torch.float32
    shift, size = int(sample_rate * frame_shift * 0.001), int(sample_rate * frame_length * 0.001)
    padded = 1 if size == 0 else 2 ** (size - 1).bit_length()
    if len(x) < size:
        raise ValueError(f"speaker clip too short: {len(x)} samples at {sample_rate:g} Hz (at least {size})")
    x = x.contiguous()
    frames = x.as_strided((1 + (len(x) - size) // shift, size), (shift, 1))
    frames = frames - frames.mean(dim=1).unsqueeze(1)
    previous = F.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - 0.97 * previous[:, :-1]
    window = torch.hamming_window(size, periodic=False, alpha=0.54, beta=0.46, device=device, dtype=dtype)
    frames = F.pad((frames * window.unsqueeze(0)).unsqueeze(0), (0, padded - size)).squeeze(0)
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    # mel banks
    fft_bin_width = sample_rate / padded
    mel_low, mel_high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 0.5 * sample_rate / 700.0)
    delta = (mel_high - mel_low) / (num_mel_bins + 1)
    bins = torch.arange(num_mel_bins, dtype=dtype).unsqueeze(1)
    left, center, right = mel_low + bins * delta, mel_low + (bins + 1.0) * delta, mel_low + (bins + 2.0) * delta
    mel = (1127.0 * (1.0 + fft_bin_width * torch.arange(padded / 2, dtype=dtype) / 700.0).log()).unsqueeze(0)
    banks = torch.max(
        torch.zeros(1, dtype=dtype), torch.min((mel - left) / (center - left), (right - mel) / (right - center))
    )
    banks = F.pad(banks.to(device), (0, 1), mode="constant", value=0)
    eps = torch.tensor(torch.finfo(torch.float32).eps, device=device, dtype=dtype)
    return torch.max(torch.mm(spectrum, banks.T), eps).log()


class Zonos3MiniSpeakerEncoder(nn.Module):
    """The ownmect_s2 speaker encoder (``zonos3.models.mect_speaker.MECTFbankSpeakerEmbedding``: Kaldi fbank +
    AntSpeaker VPR with the MECT-B2 backbone and ASTP pooling): waveform -> raw (unnormalized) embedding [1, 192]."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.feature_extractor = _MECT(c)
        dim = c["in_channels"] * c["feat_dim"]
        self.encoding_layers = _ASTP(dim, c["bottleneck_dim"])
        self.bn = _BatchNorm(2 * dim)
        self.linear = nn.Linear(2 * dim, c["embed_dim"], bias=False)

    def prepare_input(self, wav, sample_rate):
        """Mono (channel mean of a [channels, samples] clip), float32, resampled to 16 kHz, cut to 60 s."""
        wav = torch.as_tensor(wav)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2:
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
        else:
            raise ValueError(f"Expected mono/stereo waveform, got shape {tuple(wav.shape)}.")
        wav = wav.to(self.linear.weight.device, torch.float32)
        wav = sinc_resample(wav, int(sample_rate), int(self.c["sample_rate"]))
        return wav[..., : int(float(self.c["max_seconds"]) * int(self.c["sample_rate"]))]

    @torch.no_grad()
    def forward(self, wav, sample_rate):
        wav = self.prepare_input(wav, sample_rate)
        c = self.c
        with torch.autocast(device_type="cuda", enabled=False):
            feats = kaldi_fbank(
                wav[0].float() * float(c["waveform_scale"]),
                float(c["sample_rate"]),
                int(c["num_mel_bins"]),
                float(c["frame_length_ms"]),
                float(c["frame_shift_ms"]),
            )[None].transpose(1, 2)
            feats = feats - torch.mean(feats, -1, keepdim=True)
            pooled = self.encoding_layers(self.feature_extractor(feats))
            return self.linear(self.bn(pooled)).to(torch.float32)


# ===================================================================================================== request path

_NORMALIZER = {}
_WARNED = set()


def _warn_once(key, message):
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message)


def collapse_line_breaks(text):
    """One plain space for every whitespace run that holds a line break, tab or other non-space whitespace."""
    return re.sub(r"\s*[^\S ]\s*", " ", text)


def _text_normalizer(markup_tags):
    """zyphra_textnorm's normalizer keeping the nonverbal markup, or None (warned once) when it is not installed."""
    key = tuple(markup_tags)
    if key not in _NORMALIZER:
        try:
            import zyphra_textnorm

            _NORMALIZER[key] = zyphra_textnorm.Normalizer(list(key))
        except ImportError:
            _warn_once(
                "textnorm",
                "zyphra_textnorm is not installed: text is not normalized (only line breaks are collapsed). "
                "`pip install zyphra-textnorm` reads numbers, dates, currencies and units as the model was trained.",
            )
            _NORMALIZER[key] = None
    return _NORMALIZER[key]


def _shear_rows(codes, pad, length):
    """Delayed rows of codes [frames, n]: row r holds codebook j of frame r - j (pad outside), ``length`` rows."""
    frames, n = codes.shape
    out = torch.full((length, n), pad, dtype=torch.int32)
    for j in range(n):
        end = min(length, frames + j)
        if end > j:
            out[j:end, j] = codes[: end - j, j].to(torch.int32)
    return out


def _undelay(buffer, start, end, n, pad):
    """Undelayed frames [start, end) of the delayed rows ``buffer`` [rows, n] (int64 [end - start, n])."""
    rows = buffer[start : min(end + n - 1, len(buffer))]
    out = torch.full_like(rows, pad)
    for j in range(n):
        if len(rows) > j:
            out[: len(rows) - j, j] = rows[j:, j]
    return out[: end - start]


@dataclass
class _Sampling:
    temperature: float
    topk: int
    top_p: float
    min_p: float
    repetition_window: int
    repetition_penalty: float
    repetition_codebooks: int


def _sample_row(logits, s, history, generated, *, codebook_size, pad, stop, text_vocab, generator):
    """One sampled row [n_codebooks + 1] (int32, on the CPU) of fp32 logits [n_codebooks, vocab]: the order and ops
    of zonos3.tts.sampler.sample_tts for one request (mask, repetition penalty, temperature, top-k, top-p, min-p, one
    multinomial draw over codes + EOA + pad)."""
    C, V = logits.shape
    device = logits.device
    logits = logits.unsqueeze(0)
    token_ids = torch.arange(V, device=device).view(1, 1, V)
    invalid = (token_ids == pad) | ((token_ids >= codebook_size) & (token_ids != stop))
    logits = logits.masked_fill(invalid, float("-inf"))
    active = 0
    if s.repetition_window > 0 and s.repetition_penalty > 1.0 and s.repetition_codebooks > 0:
        active = min(s.repetition_window, generated)
    if active > 0:
        recent = history[len(history) - active :, :C].to(device=device, dtype=torch.int64).transpose(0, 1)
        valid = (recent >= 0) & (recent < codebook_size)
        valid[s.repetition_codebooks :] = False
        ids = torch.where(valid, recent, torch.full_like(recent, -1)).unsqueeze(0)
        counts = torch.zeros((1, C, V), dtype=torch.int32, device=device)
        safe = ids.clamp(min=0, max=V - 1).long()
        counts.scatter_add_(-1, safe, ((ids >= 0) & (ids < V)).to(torch.int32))
        penalties = torch.tensor([s.repetition_penalty], dtype=torch.float32, device=device).view(1, 1, 1)
        penalties = penalties.clamp(min=1.0)
        adjusted = torch.where(logits > 0, logits / penalties, logits * penalties)
        logits = torch.where(counts > 0, adjusted, logits)
    temperature = torch.tensor([s.temperature], dtype=torch.float32).to(device).view(1, 1, 1).clamp(min=1e-8)
    flat = (logits / temperature).view(C, V)
    top_k = int(torch.tensor([s.topk], dtype=torch.int32).min().item())
    if 0 < top_k < V:
        kth = torch.topk(flat, top_k, dim=-1)[0][..., -1].unsqueeze(-1)
        flat = flat.masked_fill(flat < kth, float("-inf"))
    probs = F.softmax(flat, dim=-1)
    top_p = float(torch.tensor([s.top_p], dtype=torch.float32).max().item())
    if 0.0 < top_p < 1.0:
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        mask = torch.cumsum(probs_sort, dim=-1) - probs_sort > top_p
        probs = probs.scatter(-1, probs_idx, probs_sort.masked_fill(mask, 0.0))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    min_p = float(torch.tensor([s.min_p], dtype=torch.float32).max().item())
    if min_p > 0.0:
        top = probs.max(dim=-1, keepdim=True)[0]
        probs = probs.masked_fill(probs < (min_p * top), 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    fallback = torch.zeros_like(probs)
    fallback.scatter_(-1, flat.argmax(dim=-1).unsqueeze(-1), 1.0)
    probs = torch.where((probs.sum(dim=-1) <= 0).unsqueeze(-1), fallback, probs)
    width = max(int(stop), int(pad)) + 1
    ids = torch.multinomial(probs[:, :width].contiguous(), num_samples=1, generator=generator).view(C)
    return torch.cat((ids.to(torch.int32).cpu(), torch.tensor([text_vocab], dtype=torch.int32)))


@dataclass
class _Branch:
    rows: torch.Tensor  # [rows, n_codebooks + 1] int32
    speaker: Optional[torch.Tensor] = None  # replaces row 0
    condition_start: int = -1
    condition_ids: Optional[list] = None

    def speaker_rows(self):
        return None if self.speaker is None else {0: self.speaker}

    def condition_rows(self):
        if self.condition_ids is None or self.condition_start < 0:
            return None
        return {self.condition_start + i: int(v) for i, v in enumerate(self.condition_ids)}


@dataclass
class Zonos3MiniLMOutput(ModelOutput):
    """One LM step: softcapped logits [rows, n_codebooks, codebook_size + 2] and the updated cache."""

    logits: Optional[torch.FloatTensor] = None
    cache: Optional[Zonos3MiniCache] = None


@dataclass
class Zonos3MiniSpeechOutput(ModelOutput):
    """A synthesized take: float32 mono ``waveform`` [samples] at ``sampling_rate``, the ``seed`` it was sampled
    with and its codec ``codes`` [frames, n_codebooks] (the decoded frames)."""

    waveform: Optional[torch.FloatTensor] = None
    sampling_rate: Optional[int] = None
    seed: Optional[int] = None
    codes: Optional[torch.LongTensor] = None


class Zonos3MiniPreTrainedModel(PreTrainedModel):
    config_class = Zonos3MiniConfig
    base_model_prefix = "zonos3"
    main_input_name = "input_ids"
    _keep_in_fp32_modules_strict = ["codec", "speaker_encoder", "balancing_biases"]
    _no_split_modules = ["_Layer", "_MossStage", "_MECTBlock"]

    def _init_weights(self, module):
        """Every tensor comes from the checkpoint (the converter writes them all)."""


class Zonos3MiniForTextToSpeech(Zonos3MiniPreTrainedModel):
    """ZONOS3-Mini: text (and a voice) -> 44.1 kHz speech. ``generate`` runs a whole request; ``forward`` is one LM step
    over prompt rows [rows, n_codebooks + 1] (batch size 1) with a ``Zonos3MiniCache``."""

    def __init__(self, config: Zonos3MiniConfig):
        super().__init__(config)
        self.lm = Zonos3MiniLM(config.lm)
        self.codec = Zonos3MiniCodec(config.codec)
        self.speaker_encoder = Zonos3MiniSpeakerEncoder(config.speaker_encoder)
        self._tokenizer = None
        self._voices = None
        self.post_init()

    # -- LM step -----------------------------------------------------------------------------------------------------

    def forward(self, input_ids, cache=None, speaker_rows=None, condition_rows=None, logits_to_keep=0, **kwargs):
        if input_ids.ndim == 3:
            if input_ids.shape[0] != 1:
                raise ValueError("ZONOS3-Mini runs one sequence at a time (batch size 1)")
            input_ids = input_ids[0]
        cache = Zonos3MiniCache() if cache is None else cache
        logits = self.lm(
            input_ids, cache, speaker_rows=speaker_rows, condition_rows=condition_rows, logits_to_keep=logits_to_keep
        )
        return Zonos3MiniLMOutput(logits=logits, cache=cache)

    # -- assets ------------------------------------------------------------------------------------------------------

    @property
    def tokenizer(self):
        """The SuperBPE tokenizer of the model repo (``tokenizer.json``: BOS 2, text ids, EOS 3)."""
        if self._tokenizer is None:
            from transformers import PreTrainedTokenizerFast

            self._tokenizer = PreTrainedTokenizerFast.from_pretrained(self.config._name_or_path)
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value):
        self._tokenizer = value

    def _voice_table(self):
        if self._voices is None:
            import json

            from safetensors.torch import load_file
            from transformers.utils import cached_file

            root = self.config._name_or_path
            index = json.loads(open(cached_file(root, "voices.json"), encoding="utf-8").read())
            tensors = load_file(cached_file(root, "voices.safetensors"))
            self._voices = {
                name: dict(info, codes=tensors[f"{name}.codes"], embedding=tensors[f"{name}.embedding"])
                for name, info in index.items()
            }
        return self._voices

    def voices(self):
        """The default voices: name -> {"language", "style", "gender"}."""
        return {
            name: {k: v for k, v in info.items() if k not in ("codes", "embedding")}
            for name, info in self._voice_table().items()
        }

    def voice(self, name):
        """A default voice's reference codes (int32 [frames, 10]) and speaker embedding (float32 [192])."""
        table = self._voice_table()
        match = {k.lower(): k for k in table}.get(str(name).strip().lower())
        if match is None:
            raise ValueError(f"Unknown voice {name!r}; voices: {', '.join(sorted(table))}")
        return table[match]["codes"], table[match]["embedding"]

    @torch.no_grad()
    def embed_speaker(self, waveform, sample_rate):
        """The ownmect_s2 speaker embedding (float32 [192], unnormalized) of a clip: [samples] or [channels, samples]."""
        return self.speaker_encoder(torch.as_tensor(waveform), int(sample_rate)).squeeze(0).float().cpu()

    # -- prompt ------------------------------------------------------------------------------------------------------

    def _language(self, language):
        languages = self.config.generation["languages"]
        code = str(language or "").strip().lower().replace("-", "_")
        if code not in languages:
            raise ValueError(f"Unsupported language code: {language!r}. Supported: {', '.join(languages)}.")
        return code

    def normalize_text(self, text, language="en_us", text_normalization=True):
        """Collapse line breaks, then apply the language's grammar if available; other languages pass through."""
        language = self._language(language)
        text = collapse_line_breaks(text)
        grammar = self.config.generation["languages"][language]
        if not text_normalization or grammar is None:
            return text
        normalizer = _text_normalizer(self.config.generation["markup_tags"])
        if normalizer is None:
            return text
        return normalizer.normalize(text, grammar)

    def text_rows(self, text):
        """Rows [tokens, n_codebooks + 1] of already normalized text: BOS, SuperBPE ids + 4, EOS."""
        c = self.config.lm
        ids = self.tokenizer(text)["input_ids"]
        rows = torch.full((len(ids), c["n_codebooks"] + 1), c["audio_pad_id"], dtype=torch.int32)
        rows[:, c["n_codebooks"]] = torch.tensor(ids, dtype=torch.int32)
        return rows

    def _condition_ids(self, buckets, values):
        c = self.config.lm
        names = list(c["condition_names"])
        if not names:
            return None

        def as_map(raw, what):
            if raw is None:
                return {}
            if isinstance(raw, dict):
                unknown = [str(k) for k in raw if str(k) not in names]
                if unknown:
                    raise ValueError(f"{what}: unknown condition name(s) {unknown}; expected {names}")
                return {str(k): v for k, v in raw.items()}
            raw = list(raw)
            if len(raw) != len(names):
                raise ValueError(f"{what}: expected {len(names)} entries in the order {names}")
            return dict(zip(names, raw))

        ids_by_name, values_by_name = as_map(buckets, "condition_buckets"), as_map(values, "condition_values")
        out = []
        for i, name in enumerate(names):
            n = int(c["condition_bucket_counts"][i])
            if ids_by_name.get(name) is not None:
                bucket = int(ids_by_name[name])
                if not 0 <= bucket <= n:
                    raise ValueError(f"condition_buckets[{name}] must be in [0, {n - 1}] or {n} (= unknown)")
            elif values_by_name.get(name) is not None:
                value = float(values_by_name[name])
                if not math.isfinite(value):
                    raise ValueError(f"condition_values[{name}] must be finite")
                edges = (c.get("condition_edges") or {}).get(name)
                if not edges:
                    raise ValueError(f"the checkpoint carries no edges for {name}; send condition_buckets[{name}]")
                bucket = int(bisect.bisect_right(list(edges), value))
            else:
                bucket = n
            out.append(bucket)
        return out

    def _reference_codes(self, codes):
        c = self.config.lm
        try:
            codes = torch.as_tensor(codes, dtype=torch.int32)
        except (TypeError, ValueError, RuntimeError):
            raise ValueError("speaker_reference_codes must be a non-empty [frames, codebooks] array") from None
        if codes.ndim != 2 or codes.shape[0] == 0 or codes.shape[1] != c["n_codebooks"]:
            raise ValueError("speaker_reference_codes must be a non-empty [frames, codebooks] array")
        if bool(((codes < 0) | (codes >= c["codebook_size"])).any()):
            raise ValueError(f"speaker_reference_codes must be codec ids in [0, {c['codebook_size'] - 1}]")
        return codes[: int(c["reference_max_frames"])].contiguous()

    def _embedding(self, embedding):
        vector = torch.as_tensor(embedding, dtype=torch.float32).detach().cpu().squeeze()
        if vector.ndim == 2:
            if vector.shape[0] == 0:
                raise ValueError("Speaker embedding is empty.")
            vector = vector[0] if vector.shape[0] == 1 else vector.mean(dim=0)
        dim = int(self.config.lm["speaker_embedding_dim"])
        if vector.ndim != 1 or vector.shape[-1] != dim:
            raise ValueError(f"Speaker embedding must have {dim} values, got shape {tuple(vector.shape)}.")
        return vector.contiguous()

    def build_prompt(
        self,
        text,
        *,
        speaker_embedding=None,
        speaker_reference_codes=None,
        condition_ids=None,
        silence_prefill_frames=3,
        speaker_cfg=False,
    ):
        """The conditional branch, the speaker-CFG twin (or None) and the silence prefill rows of normalized ``text``:
        ``[reference prefix | speaker row][condition rows][BOS text EOS][silence rows]``."""
        c = self.config.lm
        n, pad, text_pad = c["n_codebooks"], c["audio_pad_id"], c["text_vocab"]
        width = n + 1
        rows = self.text_rows(text)
        silence = None
        if silence_prefill_frames > 0:
            frame = torch.tensor(self.config.generation["silence_frame"], dtype=torch.int32)
            silence = torch.full((silence_prefill_frames, width), text_pad, dtype=torch.int32)
            silence[:, :n] = _shear_rows(frame[None].repeat(silence_prefill_frames, 1), pad, silence_prefill_frames)
            rows = torch.cat((rows, silence))
        cond_count = 0 if condition_ids is None else len(condition_ids)
        blank = torch.full((1, width), pad, dtype=torch.int32)
        blank[:, n] = text_pad
        if cond_count:
            rows = torch.cat((blank.repeat(cond_count, 1), rows))
        prefix = 0
        if speaker_reference_codes is not None:
            prefix = len(speaker_reference_codes) + n - 1
            delayed = torch.full((prefix, width), text_pad, dtype=torch.int32)
            delayed[:, :n] = _shear_rows(speaker_reference_codes, pad, prefix)
            rows = torch.cat((delayed, rows))
        if speaker_embedding is not None:
            rows = torch.cat((blank, rows))
        lead = prefix + (1 if speaker_embedding is not None else 0)
        cond = _Branch(rows, speaker_embedding, lead if cond_count else -1, condition_ids)
        twin = None
        if speaker_cfg:
            if speaker_embedding is not None and prefix:
                raise ValueError("Speaker CFG: a speaker embedding and a reference prefix are mutually exclusive")
            unknown = None if condition_ids is None else [int(v) for v in c["condition_bucket_counts"]]
            twin = _Branch(rows[lead:].clone(), None, 0 if cond_count else -1, unknown)
        return cond, twin, silence

    # -- generation --------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def generate_rows(self, cond, twin=None, *, cfg_scale=1.0, sampling, seed, max_new_frames):
        """The autoregressive loop of one request (zonos3.reference.synth.generate_rows): the generated rows (int32
        [n_codebooks + 1] each, the last one included) and the aligned EOS frame (None: the budget ran out)."""
        c = self.config.lm
        n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
        device = self.lm.multi_output.weight.device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        prompt = cond.rows.to(torch.int32)
        has_audio_prefix = bool((prompt[-1, :n] != pad).any())
        branches = [(cond, Zonos3MiniCache())] + ([] if twin is None else [(twin, Zonos3MiniCache())])

        def step(ids):
            return [
                self.lm(
                    branch.rows if ids is None else ids,
                    cache,
                    speaker_rows=branch.speaker_rows() if ids is None else None,
                    condition_rows=branch.condition_rows() if ids is None else None,
                    logits_to_keep=1,
                )[-1].float()
                for branch, cache in branches
            ]

        outs = step(None)
        rows, history = [], prompt[:, :n].clone()
        eos_frame, countdown, remain = -1, -1, int(max_new_frames)
        while True:
            logits = outs[0]
            if twin is not None and cfg_scale != 1.0:
                logits = outs[1] if cfg_scale == 0.0 else outs[1] + cfg_scale * (outs[0] - outs[1])
            generated = len(rows)
            row = _sample_row(
                logits,
                sampling,
                history,
                generated,
                codebook_size=c["codebook_size"],
                pad=pad,
                stop=eoa,
                text_vocab=c["text_vocab"],
                generator=generator,
            )
            if not has_audio_prefix and generated < n - 1:  # cold start: the delay triangle stays padding
                row[generated + 1 : n] = pad
            rows.append(row)
            history = torch.cat((history, row[None, :n]), dim=0)
            remain -= 1
            finished = remain <= 0
            if eos_frame < 0:
                cols = [i for i, tok in enumerate(row[:n].tolist()) if tok == eoa]
                if cols:
                    eos_frame, countdown = max(0, generated - max(cols)), n + 1
            if countdown > 0:
                countdown -= 1
                finished = finished or countdown == 0
            if finished:
                return rows, (eos_frame if eos_frame >= 0 else None)
            outs = step(row[None])

    def decode_codes(self, codes):
        """Codec codes [frames, n_codebooks] -> float32 audio [frames * 2940] at 44.1 kHz (the raw decoder output)."""
        codes = torch.as_tensor(codes, dtype=torch.int64)
        if bool(((codes < 0) | (codes >= self.config.codec["codebook_size"])).any()):
            raise ValueError("decode rows hold non-codec tokens")
        device = self.codec.to_external_kernel.device
        audio = self.codec(codes.T[None].to(device))
        if not bool(torch.isfinite(audio).all()):
            raise RuntimeError("Nonfinite codec audio")
        return audio[0, 0].float().cpu()

    def take_codes(self, rows, eos_frame, prefill_rows=None):
        """The frames a whole-take decode covers (zonos3.tts.stream.StreamDecoder, whole mode): the undelayed frames
        from the last ``overlap_frames`` silence prefill rows up to the earliest EOS candidate (int64 [frames, n];
        empty when nothing precedes EOS) and the index of the first frame."""
        c = self.config.lm
        n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
        prefill = 0 if prefill_rows is None else len(prefill_rows)
        parts = [] if prefill_rows is None else [prefill_rows[:, :n].to(torch.int64)]
        buffer = torch.cat(parts + [torch.stack([r[:n] for r in rows]).to(torch.int64)]) if rows else parts[0]
        eos = None
        for i, row in enumerate(rows):
            candidates = [] if eos_frame is None else [max(0, int(eos_frame)) + prefill]
            cols = [j for j, tok in enumerate(row[:n].tolist()) if tok == eoa]
            if cols:
                candidates.append(max(0, prefill + i - max(cols)))
            if candidates:
                eos = min(candidates) if eos is None else min(eos, *candidates)
        target = len(buffer) - (n - 1)
        if eos is not None:
            target = min(target, eos)
        start = prefill - min(int(self.config.generation["overlap_frames"]), prefill)
        if target <= prefill:
            return torch.zeros((0, n), dtype=torch.int64), start
        return _undelay(buffer, start, target, n, pad), start

    def output_stage(self, audio, headroom_db=None, fade_out_ms=0.0):
        """Decoder audio -> the served PCM: the headroom gain, the soft limiter (knee at output_limit_dbfs), the fade."""
        g = self.config.generation
        headroom = g["headroom_db"] if headroom_db is None else float(headroom_db)
        x = audio.to(torch.float32) * torch.tensor(10.0 ** (-headroom / 20.0), dtype=torch.float32)
        knee = torch.tensor(10.0 ** (float(g["output_limit_dbfs"]) / 20.0), dtype=torch.float32)
        width = torch.tensor(1.0, dtype=torch.float32) - knee
        over = x.abs() > knee
        if bool(over.any()):
            peak = x[over]
            x = x.clone()
            x[over] = torch.sign(peak) * (knee + width * torch.tanh((peak.abs() - knee) / width))
        if fade_out_ms > 0 and len(x):
            count = min(len(x), int(int(self.config.sampling_rate) * fade_out_ms / 1000.0))
            if count > 0:
                x = x.clone()
                x[-count:] *= 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, count, dtype=torch.float32)))
        return x

    @torch.no_grad()
    def generate(
        self,
        text,
        *,
        language="en_us",
        voice=None,
        speaker_mode=None,
        speaker_embedding=None,
        speaker_audio=None,
        speaker_sample_rate=None,
        speaker_reference_codes=None,
        speaker_cfg_scale=1.0,
        condition_values=None,
        condition_buckets=None,
        silence_prefill_frames=None,
        decode_context=False,
        decode_context_frames=None,
        temperature=None,
        topk=None,
        top_p=None,
        min_p=None,
        repetition_penalty=None,
        repetition_window=None,
        repetition_codebooks=None,
        max_new_frames=None,
        seed=None,
        headroom_db=None,
        fade_out_ms=0.0,
        text_normalization=True,
    ):
        """Synthesize ``text`` (one take, decoded whole) -> ``Zonos3MiniSpeechOutput``.

        Voice (one source): ``voice`` (a default voice name, see ``voices()``), ``speaker_reference_codes`` (codec codes
        [frames, 10], at most 900 frames used), ``speaker_embedding`` (192 values) or ``speaker_audio`` (a clip
        [samples] / [channels, samples] at ``speaker_sample_rate`` Hz, embedded by the speaker encoder).
        ``speaker_mode``: "reference" (the codes as a reference prefix) or "embedding" (the speaker row); None picks
        reference for codes and voices, embedding for an embedding or a clip. ``speaker_cfg_scale`` != 1 adds the
        speaker-CFG twin. ``condition_values`` / ``condition_buckets``: loudness (LUFS), fmax (Hz), speaking rate
        (UTF-8 bytes per second) as a dict or a list of 3 (None = unknown). Sampling defaults are the release's."""
        g, c = self.config.generation, self.config.lm
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if "\ue000" in text or "\ue001" in text:
            raise ValueError("This checkpoint has no phoneme tokens: remove the U+E000 / U+E001 pronunciation groups")
        language = self._language(language)
        scale = float(speaker_cfg_scale)
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("Speaker CFG scale must be finite and nonnegative")
        if speaker_mode not in (None, "reference", "embedding"):
            raise ValueError(f"speaker_mode={speaker_mode!r} is not available (supported: ['reference', 'embedding'])")
        if speaker_embedding is not None and speaker_audio is not None:
            raise ValueError("Provide either a reference audio clip or a speaker embedding, not both.")
        if voice is not None and any(
            v is not None for v in (speaker_embedding, speaker_audio, speaker_reference_codes)
        ):
            raise ValueError(
                "voice cannot be combined with speaker_embedding, speaker_audio or speaker_reference_codes"
            )
        if speaker_mode is None:
            speaker_mode = "embedding" if speaker_embedding is not None or speaker_audio is not None else "reference"
        if voice is not None:
            voice_codes, voice_embedding = self.voice(voice)
            if speaker_mode == "reference":
                speaker_reference_codes = voice_codes
            else:
                speaker_embedding = voice_embedding
        embedding = codes = None
        if speaker_mode == "reference":
            if speaker_embedding is not None:
                raise ValueError(
                    "speaker_mode=reference conditions on reference codes; use speaker_mode='embedding' for an embedding"
                )
            if speaker_audio is not None:
                raise ValueError("raw clips clone through the speaker embedding: use speaker_mode='embedding'")
        elif speaker_embedding is not None:
            embedding = self._embedding(speaker_embedding)
        elif speaker_audio is not None:
            if speaker_sample_rate is None:
                raise ValueError("speaker_audio needs speaker_sample_rate")
            embedding = self.embed_speaker(speaker_audio, speaker_sample_rate)
        if speaker_reference_codes is not None:
            codes = self._reference_codes(speaker_reference_codes)
        if scale != 1.0 and not (
            (speaker_mode == "reference" and codes is not None)
            or (speaker_mode == "embedding" and embedding is not None)
        ):
            raise ValueError(
                "Speaker CFG needs a speaker prompt: reference codes (or a voice) in reference mode, "
                "or an embedding / clip (or a voice) in embedding mode"
            )
        frames = g["silence_prefill_frames"] if silence_prefill_frames is None else silence_prefill_frames
        if (
            isinstance(frames, bool)
            or int(frames) != frames
            or not 0 <= int(frames) <= int(g["silence_prefill_max_frames"])
        ):
            raise ValueError(f"silence_prefill_frames must be 0..{g['silence_prefill_max_frames']}")
        if max_new_frames is not None and int(max_new_frames) <= 0:
            raise ValueError("max_new_frames must be positive.")
        condition_ids = self._condition_ids(condition_buckets, condition_values)
        seed = int(seed) if seed is not None else secrets.randbelow(2**31)

        def pick(value, key):
            return g[key] if value is None else value

        codebooks = int(pick(repetition_codebooks, "repetition_codebooks"))
        topk_value = int(pick(topk, "topk"))
        sampling = _Sampling(
            temperature=max(float(pick(temperature, "temperature")), 1e-6),
            topk=topk_value if topk_value >= 1 else int(c["codebook_size"]),
            top_p=min(max(float(pick(top_p, "top_p")), 0.0), 1.0),
            min_p=max(float(pick(min_p, "min_p")), 0.0),
            repetition_window=max(int(pick(repetition_window, "repetition_window")), 0),
            repetition_penalty=max(float(pick(repetition_penalty, "repetition_penalty")), 1.0),
            repetition_codebooks=c["n_codebooks"] if codebooks < 0 else min(max(codebooks, 0), c["n_codebooks"]),
        )
        normalized = self.normalize_text(text, language, text_normalization)
        cond, twin, silence = self.build_prompt(
            normalized,
            speaker_embedding=embedding,
            speaker_reference_codes=codes,
            condition_ids=condition_ids,
            silence_prefill_frames=int(frames),
            speaker_cfg=scale != 1.0,
        )
        capacity = int(c["max_seqlen"])
        prompt_len = max(len(cond.rows), 0 if twin is None else len(twin.rows))
        if prompt_len >= capacity:
            raise ValueError(f"TTS input len {prompt_len} exceeds {capacity}")
        budget = min(capacity if max_new_frames is None else int(max_new_frames), capacity - prompt_len)
        rows, eos_frame = self.generate_rows(
            cond, twin, cfg_scale=scale, sampling=sampling, seed=seed, max_new_frames=budget
        )
        take, start = self.take_codes(rows, eos_frame, silence)
        audio = torch.zeros(0, dtype=torch.float32)
        if len(take):
            context = None
            if decode_context and codes is not None:
                k = max(0, min(int(decode_context_frames or g["decode_context_frames"]), len(codes)))
                context = codes[len(codes) - k :].to(torch.int64) if k > 0 else None
            if start == 0 and context is not None:
                audio = self.decode_codes(torch.cat((context, take)))[len(context) * int(self.config.codec["hop"]) :]
            else:
                audio = self.decode_codes(take)
        waveform = self.output_stage(audio, headroom_db, float(fade_out_ms))
        return Zonos3MiniSpeechOutput(
            waveform=waveform, sampling_rate=int(self.config.sampling_rate), seed=seed, codes=take
        )
