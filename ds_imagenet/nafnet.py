from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize across channel dimension per spatial location.
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


def _simple_gate(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=1)
    return x1 * x2


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Sinusoidal embedding (OpenAI-style), t can be int/float tensor of shape (B,).
    """
    if t.ndim != 1:
        raise ValueError(f"Expected t to be 1-D (B,), got {tuple(t.shape)}")
    half = dim // 2
    freqs = torch.exp(
        -math.log(10_000.0) * torch.arange(start=0, end=half, device=t.device, dtype=torch.float32) / max(1, half - 1)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((t.shape[0], 1), device=t.device, dtype=emb.dtype)], dim=1)
    return emb


class NAFBlock(nn.Module):
    def __init__(self, channels: int, *, expand: int = 2, ff_expand: int = 2, time_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        c = int(channels)
        dw = c * int(expand)
        ffn = c * int(ff_expand)

        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw, dw, kernel_size=3, padding=1, groups=dw, bias=True)
        self.conv3 = nn.Conv2d(dw // 2, c, kernel_size=1, bias=True)

        # Simplified channel attention on gated features.
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw // 2, dw // 2, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.norm2 = LayerNorm2d(c)
        self.ffn1 = nn.Conv2d(c, ffn, kernel_size=1, bias=True)
        self.ffn2 = nn.Conv2d(ffn // 2, c, kernel_size=1, bias=True)

        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0 else nn.Identity()

        # Time conditioning as FiLM on the normalized activations.
        self.to_scale_shift1 = nn.Linear(time_dim, 2 * c)
        self.to_scale_shift2 = nn.Linear(time_dim, 2 * c)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # Block 1
        y = self.norm1(x)
        s1, b1 = self.to_scale_shift1(t_emb).chunk(2, dim=1)
        y = y * (1.0 + s1.view(s1.shape[0], -1, 1, 1)) + b1.view(b1.shape[0], -1, 1, 1)
        y = self.conv1(y)
        y = self.conv2(y)
        y = _simple_gate(y)
        y = y * self.ca(y)
        y = self.conv3(y)
        y = self.drop(y)
        x = x + self.beta * y

        # Block 2 (FFN)
        y = self.norm2(x)
        s2, b2 = self.to_scale_shift2(t_emb).chunk(2, dim=1)
        y = y * (1.0 + s2.view(s2.shape[0], -1, 1, 1)) + b2.view(b2.shape[0], -1, 1, 1)
        y = self.ffn1(y)
        y = _simple_gate(y)
        y = self.ffn2(y)
        y = self.drop(y)
        return x + self.gamma * y


class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, bias=True)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


@dataclass(frozen=True)
class NAFNetConfig:
    width: int = 64
    enc_blocks: tuple[int, ...] = (2, 2, 4, 8)
    middle_blocks: int = 8
    dec_blocks: tuple[int, ...] = (2, 2, 2, 2)
    expand: int = 2
    ff_expand: int = 2
    time_dim: int = 256
    dropout: float = 0.0


class NAFNet(nn.Module):
    """
    NAFNet-style image restoration model with timestep conditioning.

    Forward signature matches guided-diffusion models: (x, t, **kwargs) -> tensor.
    """

    def __init__(self, *, cfg: NAFNetConfig, in_channels: int = 3, out_channels: int = 3):
        super().__init__()
        self.cfg = cfg
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        width = int(cfg.width)
        self.intro = nn.Conv2d(self.in_channels, width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, self.out_channels, kernel_size=3, padding=1, bias=True)

        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_dim, cfg.time_dim),
            nn.SiLU(),
            nn.Linear(cfg.time_dim, cfg.time_dim),
        )

        # Encoder
        enc = []
        downs = []
        ch = width
        self.skip_channels: list[int] = []
        for i, n_blocks in enumerate(cfg.enc_blocks):
            blocks = nn.ModuleList(
                [
                    NAFBlock(ch, expand=cfg.expand, ff_expand=cfg.ff_expand, time_dim=cfg.time_dim, dropout=cfg.dropout)
                    for _ in range(int(n_blocks))
                ]
            )
            enc.append(blocks)
            self.skip_channels.append(ch)
            out_ch = ch * 2
            downs.append(Downsample(ch, out_ch))
            ch = out_ch
        self.enc = nn.ModuleList(enc)
        self.downs = nn.ModuleList(downs)

        # Middle
        self.middle = nn.ModuleList(
            [
                NAFBlock(ch, expand=cfg.expand, ff_expand=cfg.ff_expand, time_dim=cfg.time_dim, dropout=cfg.dropout)
                for _ in range(int(cfg.middle_blocks))
            ]
        )

        # Decoder
        dec = []
        ups = []
        for n_blocks, skip_ch in zip(cfg.dec_blocks, reversed(self.skip_channels), strict=True):
            ups.append(Upsample(ch, skip_ch))
            ch = skip_ch
            blocks = nn.ModuleList(
                [
                    NAFBlock(ch, expand=cfg.expand, ff_expand=cfg.ff_expand, time_dim=cfg.time_dim, dropout=cfg.dropout)
                    for _ in range(int(n_blocks))
                ]
            )
            dec.append(blocks)
        self.ups = nn.ModuleList(ups)
        self.dec = nn.ModuleList(dec)

        self._time_dim = int(cfg.time_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, **_kwargs) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"Expected t to have shape (B,), got {tuple(t.shape)}")
        if x.shape[0] != t.shape[0]:
            raise ValueError(f"Batch mismatch: x has B={x.shape[0]} but t has B={t.shape[0]}")

        t_emb = _timestep_embedding(t, self._time_dim)
        t_emb = self.time_mlp(t_emb)

        x_in = x
        x = self.intro(x)

        skips: list[torch.Tensor] = []
        for blocks, down in zip(self.enc, self.downs, strict=True):
            for blk in blocks:
                x = blk(x, t_emb)
            skips.append(x)
            x = down(x)

        for blk in self.middle:
            x = blk(x, t_emb)

        for up, blocks, skip in zip(self.ups, self.dec, reversed(skips), strict=True):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + skip
            for blk in blocks:
                x = blk(x, t_emb)

        out = self.ending(x)
        # Residual prediction is a good default for denoising.
        return x_in + out

