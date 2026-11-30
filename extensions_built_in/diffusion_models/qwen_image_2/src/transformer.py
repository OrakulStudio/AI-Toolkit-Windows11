# Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen-Image 2.1 transformer, vendored from diffusers (Apache 2.0)."""

import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.utils import logging

try:
    from diffusers.utils.peft_utils import apply_lora_scale
except ImportError:

    def apply_lora_scale(scale_or_kwargs_name: str):
        def decorator(fn):
            return fn

        return decorator

from diffusers.utils.torch_utils import maybe_allow_in_graph
from diffusers.models.attention import AttentionMixin, AttentionModuleMixin
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import TimestepEmbedding
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import RMSNorm


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# Each vision-language image slot represents a 2×2 group of latent tokens.
_IMG_TOKENS_PER_SLOT = 4

# `create_block_mask` quantizes the mask to 128-token blocks.
_FLEX_BLOCK_SIZE = 128

# flex_attention is optional: `QwenImage21FlexAttnProcessor` needs it, `QwenImage21AttnProcessor` does not.
_FLEX_AVAILABLE = False
try:
    import torch.nn.attention.flex_attention as flex_attention_module
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    _FLEX_AVAILABLE = True
except ImportError:
    BlockMask = None
    flex_attention_module = None


class QwenImage21KVLayerCache:
    """Per-layer KV cache for text and condition-image prefix tokens.

    Stores K and V projections (post-RoPE) for the prefix extracted during the first denoising step. Tensor format:
    ``(batch_size, num_prefix_tokens, num_heads, head_dim)``.
    """

    def __init__(self):
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def store(self, k: torch.Tensor, v: torch.Tensor):
        self.k = k
        self.v = v

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            raise RuntimeError("KV cache has not been populated yet.")
        return self.k, self.v


class QwenImage21KVCache:
    """Container for all transformer blocks' prefix KV caches."""

    def __init__(self, num_layers: int):
        self.layer_caches = [QwenImage21KVLayerCache() for _ in range(num_layers)]

    def get_layer(self, layer_idx: int) -> QwenImage21KVLayerCache:
        return self.layer_caches[layer_idx]


def apply_rotary_emb_qwen(
    x: torch.Tensor,
    freqs_cis: torch.Tensor | tuple[torch.Tensor],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_real:
        cos, sin = freqs_cis  # [S, D]
        cos = cos[None, None]
        sin = sin[None, None]
        cos, sin = cos.to(x.device), sin.to(x.device)

        if use_real_unbind_dim == -1:
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(
                f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2."
            )

        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
        return out
    else:
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(1)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
        return x_out.type_as(x)


class QwenImage21TemporalTimesteps(nn.Module):
    r"""Sinusoidal timestep embedding. `cos` occupies the first half of the channels and `sin` the second."""

    def __init__(
        self, timestep_dim: int, max_period: int = 10000, time_factor: float = 1000.0
    ):
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = time_factor

        half = timestep_dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = self.time_factor * timestep.float()
        args = timestep[:, None] * self.freqs[None].to(timestep.device)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding.to(timestep.dtype)


class QwenImage21TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim, sample_proj_bias=False
        )

    def forward(
        self, timestep: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    r"""
    RMSNorm whose learnable weight is stored zero-centered: the effective scale is `weight + 1`, computed in fp32.
    Checkpoints therefore store `scale - 1`.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        rrms = torch.rsqrt(
            torch.mean(hidden_states**2, dim=-1, keepdim=True) + self.eps
        )
        return (hidden_states * rrms * (self.weight.float() + 1)).to(input_dtype)


class QwenImage21TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)


class QwenImage21SwiGLUFeedForward(nn.Module):
    r"""SwiGLU with the gate and up projections fused into one GEMM, the layout
    the ComfyUI checkpoints ship: `gate_up.weight` is `[gate_layer; proj]`
    concatenated on the out dim."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.gate_up = nn.Linear(hidden_size, 2 * mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(hidden_states).chunk(2, dim=-1)
        return self.out(self.activation_fn(gate) * up)


class QwenImage21AdaLayerNormContinuous(nn.Module):
    r"""
    Final adaptive norm. Scale only — this variant emits no shift, so `linear` maps to `embedding_dim` rather than `2 *
    embedding_dim`.
    """

    def __init__(
        self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6
    ):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(
            embedding_dim, eps, elementwise_affine=False, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _select_modulation_rows(scale, target_token_mask)
        return self.norm(hidden_states) * (1 + scale)


def _select_modulation_rows(
    params: torch.Tensor, target_token_mask: torch.Tensor | None
) -> torch.Tensor:
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)


def build_qwenimage21_block_causal_mask(
    image_ids: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
):
    seq_len = image_ids.shape[0]
    padded_seq_len = int(math.ceil(seq_len / _FLEX_BLOCK_SIZE) * _FLEX_BLOCK_SIZE)

    image_ids = F.pad(image_ids, (0, padded_seq_len - seq_len), value=-1)
    if encoder_hidden_states_mask is None:
        key_valid = torch.ones(
            batch_size, padded_seq_len, dtype=torch.bool, device=device
        )
    else:
        key_valid = F.pad(
            encoder_hidden_states_mask.bool(),
            (0, padded_seq_len - seq_len),
            value=False,
        )

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
        is_padding = (q_idx >= seq_len) | (kv_idx >= seq_len)
        q_image_id, kv_image_id = image_ids[q_idx], image_ids[kv_idx]
        same_image_block = (q_image_id == kv_image_id) & (q_image_id >= 0)
        allowed = ((q_idx >= kv_idx) | same_image_block) & key_valid[batch_idx, kv_idx]
        return allowed & ~is_padding

    return create_block_mask(
        mask_mod,
        B=batch_size,
        H=None,
        Q_LEN=padded_seq_len,
        KV_LEN=padded_seq_len,
        device=device,
        _compile=False,
    )


def _qwenimage21_prefix_segments(
    image_ids: torch.Tensor, prefix_len: int
) -> list[tuple[int, int, bool]]:
    prefix_ids = image_ids[:prefix_len].tolist()
    segments = []
    start = 0
    for index in range(1, prefix_len + 1):
        if index == prefix_len or prefix_ids[index] != prefix_ids[start]:
            segments.append((start, index, prefix_ids[start] < 0))
            start = index
    return segments


def _qwenimage21_prepare_qkv(
    attn: "QwenImage21Attention",
    hidden_states: torch.Tensor,
    rotary_emb: torch.Tensor | None,
    layer_cache: QwenImage21KVLayerCache | None,
    kv_cache_mode: str | None,
    cache_write_slice: slice | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))

    query = attn.norm_q(query).to(value.dtype)
    key = attn.norm_k(key).to(value.dtype)

    if rotary_emb is not None:
        query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
        key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)

    if layer_cache is not None:
        if kv_cache_mode == "extract" and cache_write_slice is not None:
            layer_cache.store(
                key[:, cache_write_slice].clone(),
                value[:, cache_write_slice].clone(),
            )
        elif kv_cache_mode == "cached":
            cached_k, cached_v = layer_cache.get()
            key = torch.cat([cached_k, key], dim=1)
            value = torch.cat([cached_v, value], dim=1)

    seq_len_q = query.shape[1]
    return query, key, value, seq_len_q


class QwenImage21FlexAttnProcessor:
    _attention_backend = None
    _parallel_config = None
    _warned_uncompiled = False

    def __init__(self):
        if not _FLEX_AVAILABLE:
            raise ImportError(
                "`QwenImage21FlexAttnProcessor` requires `torch.nn.attention.flex_attention`, which needs "
                "torch>=2.5. Use `QwenImage21AttnProcessor` instead."
            )

    def __call__(
        self,
        attn: "QwenImage21Attention",
        hidden_states: torch.Tensor,
        attention_mask: Any | None = None,
        rotary_emb: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value, seq_len_q = _qwenimage21_prepare_qkv(
            attn,
            hidden_states,
            rotary_emb,
            layer_cache,
            kv_cache_mode,
            cache_write_slice,
        )

        seq_len_kv = key.shape[1]
        if isinstance(attention_mask, BlockMask):
            if (
                not self._warned_uncompiled
                and not torch.compiler.is_compiling()
                and not hasattr(
                    flex_attention_module.flex_attention, "_torchdynamo_orig_callable"
                )
            ):
                logger.warning(
                    "`QwenImage21FlexAttnProcessor` is running an uncompiled `flex_attention`, which materializes the "
                    "full attention score matrix in fp32 and will run out of memory at high resolution. Compile the "
                    "model with `transformer.compile()`, or switch to `QwenImage21AttnProcessor`."
                )
                QwenImage21FlexAttnProcessor._warned_uncompiled = True
            pad_q = (
                int(math.ceil(seq_len_q / _FLEX_BLOCK_SIZE) * _FLEX_BLOCK_SIZE)
                - seq_len_q
            )
            pad_kv = (
                int(math.ceil(seq_len_kv / _FLEX_BLOCK_SIZE) * _FLEX_BLOCK_SIZE)
                - seq_len_kv
            )
            if pad_q:
                query = F.pad(query, (0, 0, 0, 0, 0, pad_q))
            if pad_kv:
                key = F.pad(key, (0, 0, 0, 0, 0, pad_kv))
                value = F.pad(value, (0, 0, 0, 0, 0, pad_kv))

            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                backend="flex",
                parallel_config=self._parallel_config,
            )
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        hidden_states = hidden_states[:, :seq_len_q]
        hidden_states = hidden_states.flatten(2, 3).type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class QwenImage21AttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: "QwenImage21Attention",
        hidden_states: torch.Tensor,
        attention_mask: Any | None = None,
        rotary_emb: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value, seq_len_q = _qwenimage21_prepare_qkv(
            attn,
            hidden_states,
            rotary_emb,
            layer_cache,
            kv_cache_mode,
            cache_write_slice,
        )

        if segments is None:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        else:
            prefix_len = segments[-1][1] if segments else 0
            outputs = []
            for start, end, is_text in segments:
                seg_mask = None
                if is_text:
                    seg_len = end - start
                    seg_mask = torch.cat(
                        [
                            torch.ones(
                                seg_len, start, dtype=torch.bool, device=query.device
                            ),
                            torch.tril(
                                torch.ones(
                                    seg_len,
                                    seg_len,
                                    dtype=torch.bool,
                                    device=query.device,
                                )
                            ),
                        ],
                        dim=1,
                    )[None, None]
                if key_valid is not None:
                    seg_key_valid = key_valid[:, None, None, :end]
                    seg_mask = (
                        seg_key_valid
                        if seg_mask is None
                        else (seg_mask & seg_key_valid)
                    )
                outputs.append(
                    dispatch_attention_fn(
                        query[:, start:end],
                        key[:, :end],
                        value[:, :end],
                        attn_mask=seg_mask,
                        dropout_p=0.0,
                        backend=None,
                        parallel_config=self._parallel_config,
                    )
                )
            outputs.append(
                dispatch_attention_fn(
                    query[:, prefix_len:],
                    key,
                    value,
                    attn_mask=None
                    if key_valid is None
                    else key_valid[:, None, None, :],
                    dropout_p=0.0,
                    backend=None,
                    parallel_config=self._parallel_config,
                )
            )
            hidden_states = torch.cat(outputs, dim=1)
        hidden_states = hidden_states[:, :seq_len_q]
        hidden_states = hidden_states.flatten(2, 3).type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class QwenImage21Attention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = QwenImage21AttnProcessor
    _available_processors = [QwenImage21AttnProcessor, QwenImage21FlexAttnProcessor]

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        eps: float = 1e-6,
        processor: Any | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.inner_dim = heads * dim_head
        self.use_bias = False

        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, dim, bias=False), nn.Dropout(0.0)]
        )
        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)

        self.set_processor(
            processor if processor is not None else self._default_processor_cls()
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.processor(self, hidden_states, **kwargs)


@maybe_allow_in_graph
class QwenImage21TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = QwenImage21Attention(
            dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps
        )
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = QwenImage21SwiGLUFeedForward(
            hidden_size=dim, mlp_hidden_size=dim * mlp_ratio
        )

    def _modulate(
        self,
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _select_modulation_rows(scale, target_token_mask)
        gate = _select_modulation_rows(gate, target_token_mask)
        return hidden_states * (1 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        attention_mask: Any | None = None,
        target_token_mask: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)

        img_modulated, img_gate1 = self._modulate(
            self.img_norm1(hidden_states), mod1, target_token_mask
        )
        attn_output = self.attn(
            hidden_states=img_modulated,
            attention_mask=attention_mask,
            rotary_emb=rotary_emb,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            cache_write_slice=cache_write_slice,
            segments=segments,
            key_valid=key_valid,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output

        img_modulated2, img_gate2 = self._modulate(
            self.img_norm2(hidden_states), mod2, target_token_mask
        )
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)

        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states


class QwenImage21Rope(nn.Module):
    def __init__(self, theta: int, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

        pos_index = torch.arange(8192)
        neg_index = torch.arange(1024).flip(0) * -1 - 1
        self.freqs = [
            torch.cat(
                [
                    self.rope_params(pos_index, dim, theta),
                    self.rope_params(neg_index, dim, theta),
                ],
                dim=0,
            )
            for dim in axes_dim
        ]

    def rope_params(
        self, index: torch.Tensor, dim: int, theta: int = 10000
    ) -> torch.Tensor:
        freqs = torch.outer(
            index,
            1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)),
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self,
        img_shapes: list[tuple[int, int, int]],
        image_pad_mask: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        self.freqs = [freq.to(device) for freq in self.freqs]

        frame_index, height_index, width_index = [], [], []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend(
                [
                    h
                    for h in range(-(height - height // 2), height // 2)
                    for _ in range(width)
                ]
            )
            image_width_index.extend(
                [
                    w
                    for _ in range(height)
                    for w in range(-(width - width // 2), width // 2)
                ]
            )

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        frame_index = torch.tensor(frame_index, dtype=torch.long, device=device)
        height_index = frame_index.clone()
        width_index = frame_index.clone()
        height_index[image_pad_mask] = torch.tensor(
            image_height_index, dtype=torch.long, device=device
        )
        width_index[image_pad_mask] = torch.tensor(
            image_width_index, dtype=torch.long, device=device
        )

        return torch.cat(
            [
                self.freqs[0][frame_index],
                self.freqs[1][height_index],
                self.freqs[2][width_index],
            ],
            dim=-1,
        )


class QwenImage21Transformer2DModel(
    ModelMixin,
    ConfigMixin,
    PeftAdapterMixin,
    FromOriginalModelMixin,
    CacheMixin,
    AttentionMixin,
):
    _supports_gradient_checkpointing = True
    _no_split_modules = ["QwenImage21TransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    _repeated_blocks = ["QwenImage21TransformerBlock"]
    _skip_keys = ["kv_cache"]

    @classmethod
    def get_transformer_block_names(cls):
        return ["transformer_blocks"]

    @classmethod
    def get_quantization_exclude_modules(cls):
        return [
            "img_in",
            "txt_in*",
            "txt_norm*",
            "time_text_embed*",
            "modulation*",
            "norm_out*",
            "proj_out",
        ]

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        """Accept the diffusers key layout (split `img_mlp.gate_layer`/`proj`)
        as well as the comfy one this class uses natively (fused
        `img_mlp.gate_up`). Comfy checkpoints pass straight through."""
        if not any(k.endswith(".img_mlp.gate_layer.weight") for k in state_dict):
            return state_dict

        state_dict = dict(state_dict)
        new_sd = {}
        for key, value in state_dict.items():
            if key.endswith(".img_mlp.gate_layer.weight"):
                prefix = key[: -len(".gate_layer.weight")]
                new_sd[f"{prefix}.gate_up.weight"] = torch.cat(
                    [value, state_dict[f"{prefix}.proj.weight"]], dim=0
                )
                continue
            if key.endswith(".img_mlp.proj.weight"):
                continue
            new_sd[key] = value
        return new_sd

    @classmethod
    def load_from_path(
        cls,
        model_path: str,
        config_path: str = "Qwen/Qwen-Image-2.1",
        dtype: torch.dtype = torch.bfloat16,
    ):
        if model_path.endswith(".safetensors") and os.path.isfile(model_path):
            cfg_subfolder = (
                None
                if (
                    os.path.isdir(config_path)
                    and not os.path.isdir(os.path.join(config_path, "transformer"))
                )
                else "transformer"
            )
            config = cls.load_config(config_path, subfolder=cfg_subfolder)
            model = cls.from_config(config)
            raw_sd = load_file(model_path)
            cleaned_sd = {}
            for k, v in raw_sd.items():
                if k.startswith("model.diffusion_model."):
                    k = k[len("model.diffusion_model.") :]
                elif k.startswith("diffusion_model."):
                    k = k[len("diffusion_model.") :]
                cleaned_sd[k] = v.to(dtype) if v.is_floating_point() else v
            cleaned_sd = cls.convert_state_dict_on_load(cleaned_sd)
            model.load_state_dict(cleaned_sd, strict=True, assign=True)
            model.to(dtype=dtype)
            return model

        subfolder = "transformer"
        if os.path.isdir(model_path):
            sub_dir = os.path.join(model_path, "transformer")
            if os.path.isdir(sub_dir):
                model_path = sub_dir
            subfolder = None

        model = cls.from_pretrained(
            model_path,
            subfolder=subfolder,
            torch_dtype=dtype,
        )
        for name, param in model.named_parameters():
            if param.is_meta:
                mod_name, _, attr_name = name.rpartition(".")
                parent = model.get_submodule(mod_name) if mod_name else model
                setattr(
                    parent,
                    attr_name,
                    torch.nn.Parameter(
                        torch.empty(param.shape, dtype=dtype, device="cpu"),
                        requires_grad=param.requires_grad,
                    ),
                )
        for name, buf in model.named_buffers():
            if buf.is_meta:
                mod_name, _, attr_name = name.rpartition(".")
                parent = model.get_submodule(mod_name) if mod_name else model
                parent.register_buffer(
                    attr_name,
                    torch.empty(buf.shape, dtype=buf.dtype, device="cpu"),
                    persistent=True,
                )
        return model

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: int | None = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int = 32,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        eps: float = 1e-6,
        causal_condition: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(axes_dims_rope))
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(
            embedding_dim=self.inner_dim
        )
        self.txt_in = QwenImage21TextProjection(context_in_dim, self.inner_dim, eps=eps)
        self.img_in = nn.Linear(
            in_channels * patch_size * patch_size, self.inner_dim, bias=False
        )

        # One shared modulation for every block: [mod1.scale, mod1.gate, mod2.scale, mod2.gate].
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False)
        )

        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm_out = QwenImage21AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, eps=eps
        )
        self.proj_out = nn.Linear(
            self.inner_dim, patch_size * patch_size * self.out_channels, bias=False
        )

        self.gradient_checkpointing = False

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
        block_lengths = [math.prod(shape) for shape in img_shapes]
        if sum(block_lengths) != image_positions.numel():
            raise ValueError(
                f"img_shapes accounts for {sum(block_lengths)} image tokens but image_pad_mask marks "
                f"{image_positions.numel()}."
            )

        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        block_ids = torch.repeat_interleave(
            torch.arange(len(block_lengths), device=image_pad_mask.device),
            torch.tensor(block_lengths, device=image_pad_mask.device),
        )
        image_ids[image_positions] = block_ids

        target_token_mask = torch.zeros_like(image_pad_mask)
        target_token_mask[image_positions[-block_lengths[-1] :]] = True
        return image_ids, target_token_mask

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        kv_cache: QwenImage21KVCache | None = None,
        kv_cache_mode: str | None = None,
        return_dict: bool = True,
    ) -> torch.Tensor | Transformer2DModelOutput:
        batch_size = hidden_states.shape[0]
        if kv_cache is not None and not self.config.causal_condition:
            raise ValueError(
                "kv_cache requires `causal_condition=True`. The cache is only valid because text and condition-image "
                "tokens modulate from t=0, which makes their activations independent of the denoising step."
            )
        if kv_cache is not None and kv_cache_mode not in ("extract", "cached"):
            raise ValueError(
                f"kv_cache_mode must be 'extract' or 'cached' when kv_cache is provided, got {kv_cache_mode!r}."
            )
        if kv_cache is None and kv_cache_mode is not None:
            raise ValueError(
                f"kv_cache_mode is {kv_cache_mode!r} but no kv_cache was passed to hold the prefix."
            )

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

        target_tokens = math.prod(img_shapes[0][-1])
        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(
                    batch_size, target_tokens // 4, encoder_hidden_states.shape[2]
                ),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(
            img_shapes[0], image_pad_mask, device=hidden_states.device
        )
        image_ids, target_token_mask = self.build_token_metadata(
            image_pad_mask, img_shapes[0]
        )

        timestep = timestep.to(hidden_states.dtype)
        if self.config.causal_condition:
            timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
            modulation_mask = target_token_mask
        else:
            modulation_mask = None
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)

        joint_key_valid = None
        if encoder_hidden_states_mask is not None:
            joint_key_valid = torch.ones(
                batch_size,
                image_pad_mask.shape[0],
                dtype=torch.bool,
                device=hidden_states.device,
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[
                :, vlm_text_positions
            ]

        prefix_len = int((~target_token_mask).sum())

        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
            attention_mask = (
                None if joint_key_valid is None else joint_key_valid[:, None, None, :]
            )
            cache_write_slice = None
            block_segments, block_key_valid = None, None
        else:
            processors = [block.attn.processor for block in self.transformer_blocks]
            needs_block_mask = any(
                isinstance(processor, QwenImage21FlexAttnProcessor)
                for processor in processors
            )
            attention_mask = (
                build_qwenimage21_block_causal_mask(
                    image_ids, joint_key_valid, batch_size, hidden_states.device
                )
                if needs_block_mask
                else None
            )
            block_segments = (
                None
                if all(
                    isinstance(processor, QwenImage21FlexAttnProcessor)
                    for processor in processors
                )
                else _qwenimage21_prefix_segments(image_ids, prefix_len)
            )
            cache_write_slice = (
                slice(0, prefix_len) if kv_cache_mode == "extract" else None
            )
            block_key_valid = joint_key_valid

        for index_block, block in enumerate(self.transformer_blocks):
            layer_cache = (
                kv_cache.get_layer(index_block) if kv_cache is not None else None
            )
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                joint_hidden_states = self._gradient_checkpointing_func(
                    block,
                    joint_hidden_states,
                    modulation,
                    rotary_emb,
                    attention_mask,
                    modulation_mask,
                    layer_cache,
                    kv_cache_mode,
                    cache_write_slice,
                    block_segments,
                    block_key_valid,
                )
            else:
                joint_hidden_states = block(
                    hidden_states=joint_hidden_states,
                    modulation=modulation,
                    rotary_emb=rotary_emb,
                    attention_mask=attention_mask,
                    target_token_mask=modulation_mask,
                    layer_cache=layer_cache,
                    kv_cache_mode=kv_cache_mode,
                    cache_write_slice=cache_write_slice,
                    segments=block_segments,
                    key_valid=block_key_valid,
                )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        output = self.proj_out(joint_hidden_states)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)