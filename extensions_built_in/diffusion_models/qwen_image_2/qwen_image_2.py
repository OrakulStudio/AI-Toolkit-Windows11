"""Qwen-Image 2.1 for Viking Engine (ai-toolkit)."""

import os
from typing import TYPE_CHECKING, List, Optional

import huggingface_hub
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from toolkit.accelerator import unwrap_model
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.memory_management import MemoryManager
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.prompt_utils import PromptEmbeds
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.util.quantize import freeze, get_qtype, quantize, quantize_model

from .src.pipeline import (
    QwenImage21Pipeline,
    QwenImage21PromptEncoder,
    VAE_SCALE_FACTOR,
    VISION_TOKEN_PIXELS,
    pack_latents,
    pad_prompt_batch,
    prepare_condition_image,
    run_transformer,
    tensor_to_pil,
)
from .src.text_encoder import QwenImage21TextEncoder, patch_vision_patch_embed
from .src.transformer import QwenImage21Transformer2DModel
from .src.vae import AutoencoderKLQwenImage21

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO


scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": 0.9,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": 0.02,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

COMFY_REPO = "Comfy-Org/Qwen-Image-2.1"
BASE_REPO = "Qwen/Qwen-Image-2.1"

turbo_scheduler_config = {
    **scheduler_config,
    "shift": 1.0,
    "shift_terminal": None,
    "use_dynamic_shifting": False,
}

TILE_DECODE_ABOVE_PIXELS = 1024 * 1024


def _is_on_device(module: torch.nn.Module, target: torch.device) -> bool:
    dev = getattr(module, "device", None)
    if dev is None:
        param = next(module.parameters(), None)
        if param is None:
            return True
        dev = param.device
    if dev.type != target.type:
        return False
    if target.type == "cuda":
        cur_idx = torch.cuda.current_device()
        dev_idx = dev.index if dev.index is not None else cur_idx
        tgt_idx = target.index if target.index is not None else cur_idx
        return dev_idx == tgt_idx
    return True


def _drop_repeats(images):
    kept = []
    for image in images:
        if image is None:
            continue
        previous = kept[-1] if kept else None
        if (
            previous is not None
            and previous.shape == image.shape
            and torch.equal(previous, image)
        ):
            continue
        kept.append(image)
    return kept


def _to_sample_list(val, batch_size: int, fill_bool: bool = False, device=None):
    if val is None:
        empty = torch.zeros(0, dtype=torch.bool, device=device) if fill_bool else None
        return [empty for _ in range(batch_size)]
    if isinstance(val, list):
        return val
    if isinstance(val, torch.Tensor):
        if val.dim() in (2, 3):
            if val.shape[0] == batch_size:
                return [val[i] for i in range(batch_size)]
            if val.shape[0] == 1 and batch_size > 1:
                return [val[0] for _ in range(batch_size)]
        return [val]
    return [val]


class QwenImage2Model(BaseModel):
    arch = "qwen_image_2"

    def __init__(
        self,
        device,
        model_config: ModelConfig,
        dtype="bf16",
        custom_pipeline=None,
        noise_scheduler=None,
        **kwargs,
    ):
        super().__init__(
            device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs
        )
        self.is_flow_matching = True
        self.is_transformer = True
        self.use_old_lokr_format = False
        self.target_lora_modules = ["QwenImage21Transformer2DModel"]
        self.vae_scale_factor = VAE_SCALE_FACTOR
        self.prompt_encoder: Optional[QwenImage21PromptEncoder] = None

        self.encode_control_in_text_embeddings = True
        self.has_multiple_control_images = True
        self.use_raw_control_images = True

    @staticmethod
    def get_train_scheduler():
        return CustomFlowMatchEulerDiscreteScheduler(**scheduler_config)

    @property
    def is_turbo(self) -> bool:
        return bool(self.model_config.model_kwargs.get("turbo", False))

    def get_sample_scheduler(self):
        if self.is_turbo:
            return CustomFlowMatchEulerDiscreteScheduler(**turbo_scheduler_config)
        return self.get_train_scheduler()

    def get_bucket_divisibility(self):
        return VISION_TOKEN_PIXELS

    # ------------------------------------------------------------------
    # Loading (Viking Engine: CPU pre-quant + async MemoryManager)
    # ------------------------------------------------------------------
    def load_model(self):
        dtype = self.torch_dtype
        self.print_and_status_update("Loading Qwen-Image 2.1 model")
        model_path = self.model_config.name_or_path
        base_model_path = self.model_config.extras_name_or_path

        if (
            not base_model_path
            or base_model_path.endswith(".safetensors")
            or (base_model_path == model_path and not os.path.isdir(base_model_path))
        ):
            base_model_path = BASE_REPO
        elif os.path.isdir(model_path) and os.path.isdir(
            os.path.join(model_path, "text_encoder")
        ):
            base_model_path = model_path

        use_transformer_offload = (
            self.model_config.layer_offloading
            and self.model_config.layer_offloading_transformer_percent > 0
        )
        use_te_offload = (
            self.model_config.layer_offloading
            and self.model_config.layer_offloading_text_encoder_percent > 0
        )

        # 1. Transformer
        self.print_and_status_update("Loading transformer")
        transformer = QwenImage21Transformer2DModel.load_from_path(
            model_path,
            config_path=base_model_path,
            dtype=dtype,
        )

        if self.model_config.quantize:
            self.print_and_status_update(
                f"Quantizing Transformer ({self.model_config.qtype})"
            )
            quantize_model(self, transformer)
            flush()

        if self.model_config.assistant_lora_path is not None:
            self.load_training_adapter(transformer)

        if use_transformer_offload:
            self.print_and_status_update(
                f"Attaching Viking MemoryManager to Transformer ({self.model_config.layer_offloading_transformer_percent * 100:.0f}% offload)"
            )
            boundary_mods = []
            for mod_name in [
                "img_in",
                "txt_in",
                "txt_norm",
                "time_text_embed",
                "modulation",
                "norm_out",
                "proj_out",
            ]:
                mod = getattr(transformer, mod_name, None)
                if mod is not None:
                    boundary_mods.append(mod)

            MemoryManager.attach(
                transformer,
                self.device_torch,
                offload_percent=self.model_config.layer_offloading_transformer_percent,
                ignore_modules=boundary_mods,
            )
            for mod in boundary_mods:
                if hasattr(mod, "to"):
                    mod.to(self.device_torch)
        elif self.model_config.low_vram:
            self.print_and_status_update("Moving transformer to CPU")
            transformer.to("cpu")
        elif not self.low_vram:
            transformer.to(self.device_torch)

        flush()

        # 2. Text Encoder (Qwen3-VL-8B)
        self.print_and_status_update("Loading Qwen3-VL-8B text encoder")
        te_path = self.model_config.model_kwargs.get("te_path", base_model_path)
        proc_path = (
            te_path
            if (
                os.path.isdir(te_path)
                and (
                    os.path.exists(os.path.join(te_path, "preprocessor_config.json"))
                    or os.path.exists(os.path.join(te_path, "tokenizer_config.json"))
                )
            )
            else base_model_path
        )
        processor = QwenImage21TextEncoder.load_processor(proc_path)
        text_encoder = QwenImage21TextEncoder.load_model(
            te_path,
            config_path=base_model_path,
            dtype=dtype,
        )
        patch_vision_patch_embed(text_encoder)

        if self.model_config.quantize_te:
            self.print_and_status_update(
                f"Quantizing Text Encoder ({self.model_config.qtype_te})"
            )
            quantize(text_encoder, weights=get_qtype(self.model_config.qtype_te))
            freeze(text_encoder)
            flush()

        if use_te_offload:
            self.print_and_status_update(
                f"Attaching Viking MemoryManager to Qwen3-VL-8B ({self.model_config.layer_offloading_text_encoder_percent * 100:.0f}% offload)"
            )
            ignore_mods = []
            for path in [
                ("model", "language_model", "embed_tokens"),
                ("model", "embed_tokens"),
                ("language_model", "embed_tokens"),
            ]:
                obj = text_encoder
                for attr in path:
                    obj = getattr(obj, attr, None)
                    if obj is None:
                        break
                if obj is not None:
                    ignore_mods.append(obj)
                    break

            visual = getattr(getattr(text_encoder, "model", text_encoder), "visual", None)
            if visual is not None and hasattr(visual, "patch_embed"):
                ignore_mods.append(visual.patch_embed)

            MemoryManager.attach(
                text_encoder,
                self.device_torch,
                offload_percent=self.model_config.layer_offloading_text_encoder_percent,
                ignore_modules=ignore_mods,
            )
            for m in ignore_mods:
                m.to(self.device_torch)
        elif self.model_config.low_vram:
            text_encoder.to("cpu")
        else:
            text_encoder.to(self.device_torch, dtype=dtype)

        text_encoder.requires_grad_(False)
        text_encoder.eval()
        flush()

        # 3. VAE
        self.print_and_status_update("Loading VAE")
        vae_path = self.model_config.model_kwargs.get("vae_path", base_model_path)
        vae = AutoencoderKLQwenImage21.load_from_path(
            vae_path,
            config_path=base_model_path,
            dtype=dtype,
        )
        vae.requires_grad_(False)
        vae.eval()
        if self.model_config.low_vram or use_transformer_offload:
            vae.to("cpu")
        else:
            vae.to(self.device_torch)

        self.noise_scheduler = QwenImage2Model.get_train_scheduler()

        self.vae = vae
        self.text_encoder = [text_encoder]
        self.tokenizer = [processor.tokenizer]
        self.processor = processor
        self.model = transformer
        self.prompt_encoder = QwenImage21PromptEncoder(text_encoder, processor)
        self.pipeline = QwenImage21Pipeline(self)
        self.print_and_status_update("Model Loaded")

    def load_training_adapter(self, transformer: QwenImage21Transformer2DModel):
        self.print_and_status_update("Loading assistant LoRA")
        lora_path = self.model_config.assistant_lora_path
        if not os.path.exists(lora_path):
            lora_splits = lora_path.split("/")
            if len(lora_splits) != 3:
                raise ValueError(
                    f"Assistant LoRA path {lora_path} is not a valid local path or hub path."
                )
            repo_id = "/".join(lora_splits[:2])
            filename = lora_splits[2]
            try:
                lora_path = huggingface_hub.hf_hub_download(
                    repo_id=repo_id, filename=filename
                )
                self.model_config.assistant_lora_path = lora_path
            except Exception as e:
                raise ValueError(
                    f"Failed to download assistant LoRA from {lora_path}: {e}"
                )
        lora_state_dict = load_file(lora_path)
        dim_key = next(k for k in lora_state_dict if k.endswith("lora_A.weight"))
        dim = int(lora_state_dict[dim_key].shape[0])
        lora_state_dict = {
            key.replace("diffusion_model.", "transformer."): value
            for key, value in lora_state_dict.items()
        }

        network_config = NetworkConfig(
            type="lora", linear=dim, linear_alpha=dim, transformer_only=True
        )
        LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
        network = LoRASpecialNetwork(
            text_encoder=None,
            unet=transformer,
            lora_dim=network_config.linear,
            multiplier=1.0,
            alpha=network_config.linear_alpha,
            train_unet=True,
            train_text_encoder=False,
            network_config=network_config,
            network_type=network_config.type,
            transformer_only=network_config.transformer_only,
            is_transformer=True,
            target_lin_modules=self.target_lora_modules,
            is_assistant_adapter=True,
            is_ara=True,
            base_model=self,
        )
        network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
        network.force_to(self.device_torch, dtype=self.torch_dtype)
        network.eval()
        network.requires_grad_(False)
        network._update_torch_multiplier()
        network.load_weights(lora_state_dict)
        self.assistant_lora: LoRASpecialNetwork = network
        self.assistant_lora.multiplier = 1.0
        self.assistant_lora.is_active = True
        self.invert_assistant_lora = False

    # ------------------------------------------------------------------
    # VAE (RGBA, 16x spatial, 64 latent channels)
    # ------------------------------------------------------------------
    @property
    def load_rgba(self) -> bool:
        return bool(self.model_config.model_kwargs.get("rgba", False))

    def _latent_stats(self, device, dtype):
        shape = (1, self.vae.config.z_dim, 1, 1, 1)
        mean = torch.tensor(self.vae.config.latents_mean).view(shape).to(device, dtype)
        std = torch.tensor(self.vae.config.latents_std).view(shape).to(device, dtype)
        return mean, std

    def encode_images(self, image_list, device=None, dtype=None):
        device = device or self.vae_device_torch
        dtype = dtype or self.vae_torch_dtype

        was_on_cpu = self.vae.device.type == "cpu"
        if was_on_cpu:
            self.vae.to(device)
        self.vae.eval()

        try:
            images = torch.stack(
                [image.to(device, dtype=dtype) for image in image_list]
            ).to(device, dtype=dtype)
            if images.shape[1] == 3:
                images = torch.cat([images, torch.ones_like(images[:, :1])], dim=1)
            images = images.unsqueeze(2)

            latents = self.vae.encode(images).latent_dist.sample()
            mean, std = self._latent_stats(latents.device, latents.dtype)
            latents = (latents - mean) / std
            return latents.squeeze(2).to(device, dtype=dtype)
        finally:
            if was_on_cpu and (
                self.model_config.low_vram or self.model_config.layer_offloading
            ):
                self.vae.to("cpu")
                flush()

    def decode_latents(self, latents: torch.Tensor, device=None, dtype=None):
        images = self._decode_rgba(latents, device=device, dtype=dtype)
        if not self.load_rgba:
            images = images[:, :3]
        return images

    def _decode_rgba(self, latents: torch.Tensor, device=None, dtype=None):
        device = device or self.vae_device_torch
        dtype = dtype or self.vae_torch_dtype

        was_on_cpu = self.vae.device.type == "cpu"
        if was_on_cpu:
            self.vae.to(device)

        try:
            latents = latents.to(device, dtype=dtype).unsqueeze(2)
            mean, std = self._latent_stats(latents.device, latents.dtype)
            latents = latents * std + mean

            pixels = latents.shape[-2] * latents.shape[-1] * self.vae_scale_factor**2
            tiled = self.model_config.low_vram or pixels > TILE_DECODE_ABOVE_PIXELS
            if tiled:
                self.vae.enable_tiling(
                    tile_sample_min_height=1024,
                    tile_sample_min_width=1024,
                    tile_sample_stride_height=768,
                    tile_sample_stride_width=768,
                )
            try:
                images = self.vae.decode(latents).sample
            finally:
                if tiled:
                    if hasattr(self.vae, "disable_tiling"):
                        self.vae.disable_tiling()
                    else:
                        self.vae.use_tiling = False
            return images.squeeze(2).to(device, dtype=dtype)
        finally:
            if was_on_cpu and (
                self.model_config.low_vram or self.model_config.layer_offloading
            ):
                self.vae.to("cpu")
                flush()

    def decode_to_images(self, latents: torch.Tensor) -> List[Image.Image]:
        return [
            self.image_tensor_to_pil(image) for image in self.decode_latents(latents)
        ]

    @staticmethod
    def image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
        array = (image.float().clamp(-1, 1) / 2 + 0.5).permute(1, 2, 0)
        array = (array.cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(array, mode="RGBA" if array.shape[2] == 4 else "RGB")

    # ------------------------------------------------------------------
    # Reference images
    # ------------------------------------------------------------------
    @property
    def control_image_max_pixels(self) -> int:
        return int(
            self.model_config.model_kwargs.get("control_image_max_pixels", 1024 * 1024)
        )

    @property
    def match_target_res(self) -> bool:
        return bool(self.model_config.model_kwargs.get("match_target_res", True))

    @property
    def text_embedding_uses_target_size(self) -> bool:
        return self.match_target_res

    def get_text_embedding_space_version(self) -> str:
        rule = (
            "match" if self.match_target_res else f"cap{self.control_image_max_pixels}"
        )
        return f"{self.text_embedding_space_version}_ref{rule}"

    def _target_pixels(self, target_size) -> Optional[int]:
        if target_size is None:
            return None
        divisor = self.get_bucket_divisibility()
        width, height = target_size
        return int(width // divisor * divisor) * int(height // divisor * divisor)

    def _normalize_control_images(self, control_images, batch_size: int) -> List[List]:
        if control_images is None:
            return [[] for _ in range(batch_size)]
        if isinstance(control_images, torch.Tensor):
            if control_images.dim() == 5:
                control_images = [list(sample) for sample in control_images]
            elif control_images.dim() == 4:
                control_images = [[sample] for sample in control_images]
            else:
                control_images = [[control_images]]
        elif isinstance(control_images, (list, tuple)):
            if len(control_images) == 0:
                return [[] for _ in range(batch_size)]
            if any(isinstance(x, (list, tuple)) for x in control_images):
                control_images = [
                    list(x)
                    if isinstance(x, (list, tuple))
                    else ([] if x is None else [x])
                    for x in control_images
                ]
            elif len(control_images) == batch_size:
                control_images = [[] if x is None else [x] for x in control_images]
            elif batch_size == 1:
                control_images = [[x for x in control_images if x is not None]]
            else:
                raise ValueError(
                    f"got {len(control_images)} control image sets for {batch_size} prompts"
                )

        control_images = [_drop_repeats(sample) for sample in control_images]
        if len(control_images) == 1 and batch_size > 1:
            control_images = control_images * batch_size
        if len(control_images) != batch_size:
            raise ValueError(
                f"got {len(control_images)} control image sets for {batch_size} prompts"
            )
        return control_images

    def _prepare_control_images(
        self,
        control_images: List[List[torch.Tensor]],
        target_pixels: Optional[int] = None,
    ) -> List[List[torch.Tensor]]:
        match = self.match_target_res and target_pixels is not None
        budget = target_pixels if match else self.control_image_max_pixels
        prepared = []
        for sample in control_images:
            images = []
            for image in sample:
                if image.dim() == 3:
                    image = image.unsqueeze(0)
                images.append(
                    prepare_condition_image(
                        image.to(self.device_torch), budget, match=match
                    )
                )
            prepared.append(images)
        return prepared

    def encode_condition_images(self, control_images):
        if not control_images or not any(len(sample) for sample in control_images):
            return None, []

        sample_latents, shapes = [], []
        for index, sample in enumerate(control_images):
            if not sample:
                raise ValueError(
                    "every sample in a batch must contribute the same reference image "
                    "token count, got an empty sample alongside non-empty samples."
                )
            packed = []
            for image in sample:
                latent = self.encode_images(
                    [image[0].to(self.device_torch) * 2 - 1],
                    device=self.device_torch,
                    dtype=self.torch_dtype,
                )
                if index == 0:
                    shapes.append((latent.shape[2], latent.shape[3]))
                packed.append(pack_latents(latent))
            sample_latents.append(torch.cat(packed, dim=1))

        lengths = {latents.shape[1] for latents in sample_latents}
        if len(lengths) > 1:
            raise ValueError(
                "every sample in a batch must contribute the same reference image "
                f"token count, got {sorted(lengths)}."
            )
        return torch.cat(sample_latents, dim=0), shapes

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------
    def get_prompt_embeds(
        self, prompt, control_images=None, target_size=None
    ) -> PromptEmbeds:
        if isinstance(prompt, str):
            prompt = [prompt]

        use_te_offload = (
            self.model_config.layer_offloading
            and self.model_config.layer_offloading_text_encoder_percent > 0
        )
        if not use_te_offload and not _is_on_device(
            self.text_encoder[0], self.device_torch
        ):
            self.text_encoder[0].to(self.device_torch)

        images = None
        if control_images is not None:
            samples = self._prepare_control_images(
                self._normalize_control_images(control_images, len(prompt)),
                target_pixels=self._target_pixels(target_size),
            )
            images = [[tensor_to_pil(image) for image in sample] for sample in samples]

        embeds, masks, slot_masks = self.prompt_encoder.encode(
            prompt, images=images, device=self.device_torch
        )

        if not use_te_offload and self.model_config.low_vram:
            self.text_encoder[0].to("cpu")
            flush()

        cast_embeds = [embed.to(self.torch_dtype) for embed in embeds]
        cast_masks = [mask.to(torch.int64) for mask in masks]
        cast_slots = [slots.to(torch.bool) for slots in slot_masks]

        primary_embeds = (
            cast_embeds[0].unsqueeze(0)
            if cast_embeds
            else torch.zeros(
                (1, 1, 1), dtype=self.torch_dtype, device=self.device_torch
            )
        )
        pe = PromptEmbeds(primary_embeds)
        pe.sample_embeds = cast_embeds
        pe.sample_masks = cast_masks
        pe.sample_slot_masks = cast_slots
        pe.attention_mask = (
            cast_masks[0].unsqueeze(0)
            if cast_masks
            else torch.ones((1, 1), dtype=torch.int64, device=self.device_torch)
        )
        pe.image_slot_mask = (
            cast_slots[0].unsqueeze(0)
            if cast_slots
            else torch.zeros((1, 1), dtype=torch.bool, device=self.device_torch)
        )
        return pe

    def pad_prompt_embeds(self, prompt_embeds: PromptEmbeds):
        raw_embeds = getattr(prompt_embeds, "sample_embeds", None)
        if raw_embeds is None:
            raw_embeds = prompt_embeds.text_embeds
        batch_size = (
            len(raw_embeds) if isinstance(raw_embeds, list) else raw_embeds.shape[0]
        )
        embeds = _to_sample_list(raw_embeds, batch_size)
        raw_masks = getattr(prompt_embeds, "sample_masks", None)
        if raw_masks is None:
            raw_masks = prompt_embeds.attention_mask
        masks = _to_sample_list(raw_masks, batch_size)
        raw_slots = getattr(prompt_embeds, "sample_slot_masks", None)
        if raw_slots is None:
            raw_slots = getattr(prompt_embeds, "image_slot_mask", None)
        slot_masks = _to_sample_list(
            raw_slots,
            batch_size,
            fill_bool=True,
            device=self.device_torch,
        )

        fixed_masks, fixed_slots = [], []
        for e, m, s in zip(embeds, masks, slot_masks):
            seq_len = e.shape[0]
            if m is None or m.numel() != seq_len:
                m = torch.ones(seq_len, dtype=torch.long, device=self.device_torch)
            else:
                m = m.to(self.device_torch).reshape(seq_len)

            if s is None or s.numel() != seq_len:
                s = torch.zeros(seq_len, dtype=torch.bool, device=self.device_torch)
            else:
                s = s.to(self.device_torch, dtype=torch.bool).reshape(seq_len)

            fixed_masks.append(m)
            fixed_slots.append(s)

        return pad_prompt_batch(
            embeds,
            fixed_masks,
            fixed_slots,
            self.device_torch,
            self.torch_dtype,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def condition_noisy_latents(
        self, latents: torch.Tensor, batch: "DataLoaderBatchDTO"
    ):
        return latents.detach()

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,
        timestep: torch.Tensor,
        text_embeddings: PromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        use_transformer_offload = (
            self.model_config.layer_offloading
            and self.model_config.layer_offloading_transformer_percent > 0
        )
        if not use_transformer_offload and not _is_on_device(
            self.model, self.device_torch
        ):
            self.model.to(self.device_torch)

        batch_size = latent_model_input.shape[0]
        prompt_embeds, prompt_mask, slot_mask = self.pad_prompt_embeds(text_embeddings)

        condition_latents, condition_shapes = None, []
        if batch is not None and bool(slot_mask.any()):
            with torch.no_grad():
                control = batch.control_tensor_list
                if control is None:
                    control = batch.control_tensor
                target_pixels = self._target_pixels(
                    (
                        latent_model_input.shape[3] * VAE_SCALE_FACTOR,
                        latent_model_input.shape[2] * VAE_SCALE_FACTOR,
                    )
                )
                samples = self._prepare_control_images(
                    self._normalize_control_images(control, batch_size),
                    target_pixels=target_pixels,
                )
                condition_latents, condition_shapes = self.encode_condition_images(
                    samples
                )

        t = timestep.to(self.device_torch, dtype=self.torch_dtype) / 1000
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.shape[0] != batch_size:
            t = t.expand(batch_size)

        return run_transformer(
            self.transformer,
            latent_model_input.to(self.device_torch, self.torch_dtype),
            t,
            prompt_embeds,
            prompt_mask,
            slot_mask,
            condition_latents=condition_latents,
            condition_shapes=condition_shapes,
            **kwargs,
        )

    def get_loss_target(self, *args, **kwargs):
        noise = kwargs.get("noise")
        batch = kwargs.get("batch")
        return (noise - batch.latents).detach()

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return QwenImage21Pipeline(self)

    def generate_single_image(
        self,
        pipeline: QwenImage21Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: PromptEmbeds,
        unconditional_embeds: PromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        use_transformer_offload = (
            self.model_config.layer_offloading
            and self.model_config.layer_offloading_transformer_percent > 0
        )
        if not use_transformer_offload and not _is_on_device(
            self.model, self.device_torch
        ):
            self.model.to(self.device_torch)

        divisor = self.get_bucket_divisibility()
        gen_config.width = int(gen_config.width // divisor * divisor)
        gen_config.height = int(gen_config.height // divisor * divisor)

        paths = [
            path
            for path in (
                gen_config.ctrl_img,
                gen_config.ctrl_img_1,
                gen_config.ctrl_img_2,
                gen_config.ctrl_img_3,
            )
            if path is not None
        ]
        condition_images = None
        if paths:
            mode = "RGBA" if self.load_rgba else "RGB"
            tensors = [
                torch.from_numpy(
                    np.array(Image.open(path).convert(mode), dtype=np.float32) / 255.0
                )
                .permute(2, 0, 1)
                .unsqueeze(0)
                for path in paths
            ]
            condition_images = self._prepare_control_images(
                self._normalize_control_images([tensors], 1),
                target_pixels=self._target_pixels(
                    (gen_config.width, gen_config.height)
                ),
            )

        return pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            condition_images=condition_images,
        )[0]

    # ------------------------------------------------------------------
    # Saving / bookkeeping
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        transformer: QwenImage21Transformer2DModel = unwrap_model(self.model)
        if not output_path.endswith(".safetensors"):
            output_path += ".safetensors"
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sd = {
            k: v.to(save_dtype).cpu() if v.is_floating_point() else v.cpu()
            for k, v in transformer.state_dict().items()
        }
        save_file(
            sd,
            output_path,
            metadata=get_meta_for_safetensors(meta, name=self.arch),
        )

    def get_base_model_version(self):
        return self.arch

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["transformer_blocks"]

    def get_quantization_exclude_modules(self):
        return QwenImage21Transformer2DModel.get_quantization_exclude_modules()

    lora_keys_use_comfy_prefix = True