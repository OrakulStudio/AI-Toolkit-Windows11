"""Qwen3-VL-8B conditioning stack for Qwen-Image 2.1 (standalone, no models/v2)."""

import os
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor

try:
    from transformers import Qwen3VLForConditionalGeneration as _QwenVLModelCls
except ImportError:
    from transformers import AutoModelForImageTextToText as _QwenVLModelCls


_COMFY_PREFIXES = (
    ("model.layers.", "model.language_model.layers."),
    ("model.embed_tokens.", "model.language_model.embed_tokens."),
    ("model.norm.", "model.language_model.norm."),
)


def patch_vision_patch_embed(text_encoder: nn.Module) -> None:
    """Replace bf16 3D-conv patch embedding with an equivalent cuBLAS GEMM."""
    visual = getattr(getattr(text_encoder, "model", text_encoder), "visual", None)
    patch_embed = getattr(visual, "patch_embed", None)
    proj = getattr(patch_embed, "proj", None)
    if (
        isinstance(proj, nn.Conv3d)
        and proj.kernel_size == proj.stride
        and proj.padding == (0, 0, 0)
        and proj.dilation == (1, 1, 1)
        and proj.groups == 1
    ):

        def _gemm_forward(self, x: torch.Tensor) -> torch.Tensor:
            n = x.shape[0]
            out = F.linear(
                x.reshape(n, -1),
                self.weight.reshape(self.out_channels, -1),
                self.bias,
            )
            return out.view(n, self.out_channels, 1, 1, 1)

        proj.forward = types.MethodType(_gemm_forward, proj)


class QwenImage21TextEncoder:
    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        if not any(k.startswith("model.layers.") for k in state_dict):
            return state_dict
        converted = {}
        for key, value in state_dict.items():
            for comfy_prefix, hf_prefix in _COMFY_PREFIXES:
                if key.startswith(comfy_prefix):
                    key = hf_prefix + key[len(comfy_prefix) :]
                    break
            converted[key] = value
        return converted

    @classmethod
    def load_processor(cls, base_model_path: str):
        if os.path.isdir(base_model_path):
            proc_dir = os.path.join(base_model_path, "processor")
            if os.path.isdir(proc_dir):
                return AutoProcessor.from_pretrained(proc_dir)
            tok_dir = os.path.join(base_model_path, "tokenizer")
            if os.path.isdir(tok_dir):
                return AutoProcessor.from_pretrained(tok_dir)
            return AutoProcessor.from_pretrained(base_model_path)

        try:
            return AutoProcessor.from_pretrained(
                base_model_path, subfolder="processor"
            )
        except OSError:
            return AutoProcessor.from_pretrained(base_model_path)

    @classmethod
    def load_model(
        cls,
        te_path: str,
        config_path: str = "Qwen/Qwen-Image-2.1",
        dtype: torch.dtype = torch.bfloat16,
    ):
        if te_path.endswith(".safetensors") and os.path.isfile(te_path):
            cfg_subfolder = (
                None
                if (
                    os.path.isdir(config_path)
                    and not os.path.isdir(os.path.join(config_path, "text_encoder"))
                )
                else "text_encoder"
            )
            config = AutoConfig.from_pretrained(config_path, subfolder=cfg_subfolder)
            model = _QwenVLModelCls(config)

            sd = cls.convert_state_dict_on_load(load_file(te_path))
            cast_sd = {
                k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()
            }
            model.load_state_dict(cast_sd, strict=False, assign=True)
            if hasattr(model, "tie_weights"):
                model.tie_weights()
            model.to(dtype=dtype)
            return model

        subfolder = "text_encoder"
        if os.path.isdir(te_path):
            sub_dir = os.path.join(te_path, "text_encoder")
            if os.path.isdir(sub_dir):
                te_path = sub_dir
            subfolder = None

        try:
            return _QwenVLModelCls.from_pretrained(
                te_path,
                subfolder=subfolder,
                dtype=dtype,
            )
        except TypeError:
            return _QwenVLModelCls.from_pretrained(
                te_path,
                subfolder=subfolder,
                torch_dtype=dtype,
            )