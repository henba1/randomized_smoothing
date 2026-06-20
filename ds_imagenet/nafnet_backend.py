from __future__ import annotations

from dataclasses import dataclass

from .guided_diffusion.script_util import create_gaussian_diffusion
from .nafnet import NAFNet, NAFNetConfig


@dataclass(frozen=True)
class NAFNetArgs:
    image_size: int = 256
    in_channels: int = 3
    out_channels: int = 3

    # Architecture
    width: int = 64
    enc_blocks: tuple[int, ...] = (2, 2, 4, 8)
    middle_blocks: int = 8
    dec_blocks: tuple[int, ...] = (2, 2, 2, 2)
    expand: int = 2
    ff_expand: int = 2
    time_dim: int = 256
    dropout: float = 0.0

    # Diffusion schedule (used only for q_sample + sigma->t mapping)
    diffusion_steps: int = 1000
    noise_schedule: str = "linear"
    timestep_respacing: str | None = None
    use_kl: bool = False
    predict_xstart: bool = True
    rescale_timesteps: bool = False
    rescale_learned_sigmas: bool = False


def model_and_diffusion_defaults() -> dict:
    return NAFNetArgs().__dict__.copy()


def args_to_dict(args: object, keys) -> dict:
    return {k: getattr(args, k) for k in keys}


def create_model_and_diffusion(
    *,
    image_size: int,
    in_channels: int,
    out_channels: int,
    width: int,
    enc_blocks: tuple[int, ...],
    middle_blocks: int,
    dec_blocks: tuple[int, ...],
    expand: int,
    ff_expand: int,
    time_dim: int,
    dropout: float,
    diffusion_steps: int,
    noise_schedule: str,
    timestep_respacing: str | None,
    use_kl: bool,
    predict_xstart: bool,
    rescale_timesteps: bool,
    rescale_learned_sigmas: bool,
):
    if image_size != 256:
        raise ValueError("NAFNet backend currently targets ImageNet 256x256.")
    if in_channels != 3 or out_channels != 3:
        raise ValueError("NAFNet backend expects RGB in/out (3 channels).")

    model = NAFNet(
        cfg=NAFNetConfig(
            width=width,
            enc_blocks=enc_blocks,
            middle_blocks=middle_blocks,
            dec_blocks=dec_blocks,
            expand=expand,
            ff_expand=ff_expand,
            time_dim=time_dim,
            dropout=dropout,
        ),
        in_channels=in_channels,
        out_channels=out_channels,
    )

    diffusion = create_gaussian_diffusion(
        steps=diffusion_steps,
        learn_sigma=False,
        noise_schedule=noise_schedule,
        use_kl=use_kl,
        predict_xstart=bool(predict_xstart),
        rescale_timesteps=rescale_timesteps,
        rescale_learned_sigmas=rescale_learned_sigmas,
        timestep_respacing=timestep_respacing or "",
    )
    return model, diffusion

