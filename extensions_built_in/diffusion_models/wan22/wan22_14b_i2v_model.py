from PIL import Image
import torch
from torchvision.transforms import functional as TF

from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.models.wan21.wan_utils import add_first_frame_conditioning
from toolkit.prompt_utils import PromptEmbeds

from .wan22_14b_model import Wan2214bModel, boundary_ratio_i2v
from .wan22_pipeline import Wan22Pipeline


def _get_module_device(module: torch.nn.Module) -> torch.device:
    dev = getattr(module, "device", None)
    if dev is not None:
        return dev
    param = next(module.parameters(), None)
    return param.device if param is not None else torch.device("cpu")


class Wan2214bI2VModel(Wan2214bModel):
    arch = "wan22_14b_i2v"
    _boundary_ratio = boundary_ratio_i2v

    def generate_single_image(
        self,
        pipeline: Wan22Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: PromptEmbeds,
        unconditional_embeds: PromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        pipeline.set_progress_bar_config(disable=False)

        num_frames = (
            (gen_config.num_frames - 1) // 4
        ) * 4 + 1  # must be divisible by 4 + 1
        gen_config.num_frames = num_frames

        height = gen_config.height
        width = gen_config.width

        if gen_config.ctrl_img is not None:
            control_img = Image.open(gen_config.ctrl_img).convert("RGB")

            d = self.get_bucket_divisibility()
            height = height // d * d
            width = width // d * d

            control_img = control_img.resize((width, height), Image.LANCZOS)

            num_channels_latents = 16
            latents = pipeline.prepare_latents(
                1,
                num_channels_latents,
                height,
                width,
                gen_config.num_frames,
                torch.float32,
                self.device_torch,
                generator,
                None,
            ).to(self.torch_dtype)

            first_frame_n1p1 = (
                TF.to_tensor(control_img)
                .unsqueeze(0)
                .to(self.device_torch, dtype=self.torch_dtype)
                * 2.0
                - 1.0
            )  # normalize to [-1, 1]

            vae_was_on_cpu = _get_module_device(self.vae).type == "cpu"
            if vae_was_on_cpu:
                self.vae.to(self.device_torch)
            try:
                gen_config.latents = add_first_frame_conditioning(
                    latent_model_input=latents,
                    first_frame=first_frame_n1p1,
                    vae=self.vae,
                )
            finally:
                if vae_was_on_cpu and (
                    self.model_config.low_vram or self.model_config.layer_offloading
                ):
                    self.vae.to("cpu")
                    flush()

        output = pipeline(
            prompt_embeds=conditional_embeds.text_embeds.to(
                self.device_torch, dtype=self.torch_dtype
            ),
            negative_prompt_embeds=unconditional_embeds.text_embeds.to(
                self.device_torch, dtype=self.torch_dtype
            ),
            height=height,
            width=width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            num_frames=gen_config.num_frames,
            generator=generator,
            return_dict=False,
            output_type="pil",
            **extra,
        )[0]

        batch_item = output[0]  # list of PIL images
        if gen_config.num_frames > 1:
            return batch_item
        return batch_item[0]

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: PromptEmbeds,
        batch: DataLoaderBatchDTO,
        **kwargs,
    ):
        # videos come in (bs, num_frames, channels, height, width)
        # images come in (bs, channels, height, width)
        with torch.no_grad():
            frames = batch.tensor
            if len(frames.shape) == 4:
                first_frames = frames
            elif len(frames.shape) == 5:
                first_frames = frames[:, 0]
            else:
                raise ValueError(f"Unknown frame shape {frames.shape}")

            first_frames = first_frames.to(self.device_torch, dtype=self.torch_dtype)
            latent_in = latent_model_input.to(
                self.device_torch, dtype=self.torch_dtype
            )

            vae_was_on_cpu = _get_module_device(self.vae).type == "cpu"
            if vae_was_on_cpu:
                self.vae.to(self.device_torch)
            try:
                conditioned_latent = add_first_frame_conditioning(
                    latent_model_input=latent_in,
                    first_frame=first_frames,
                    vae=self.vae,
                )
            finally:
                if vae_was_on_cpu and (
                    self.model_config.low_vram or self.model_config.layer_offloading
                ):
                    self.vae.to("cpu")
                    flush()

        noise_pred = self.model(
            hidden_states=conditioned_latent,
            timestep=timestep,
            encoder_hidden_states=text_embeddings.text_embeds.to(
                self.device_torch, dtype=self.torch_dtype
            ),
            return_dict=False,
            **kwargs,
        )[0]
        return noise_pred