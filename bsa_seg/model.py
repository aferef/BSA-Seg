"""3D encoder-decoder with BSA-Seg attention at two encoder resolutions."""

import torch
from torch import Tensor, nn

from .attention import BSAM


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class _UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.up(x)


class BSA_SegNet(nn.Module):
    """Map [B, in_ch, D, H, W] to logits [B, out_ch, D, H, W].

    The default architecture uses four levels of downsampling. Every spatial
    dimension must be at least 32 and a multiple of 16.
    """

    def __init__(self, out_ch: int, in_ch: int = 1):
        super().__init__()
        if min(in_ch, out_ch) < 1:
            raise ValueError("in_ch and out_ch must be positive.")
        self.in_ch = in_ch

        # Keep module names for strict loading of checkpoints from the original code.
        self.Maxpool1 = nn.MaxPool3d(2)
        self.Maxpool2 = nn.MaxPool3d(2)
        self.Maxpool3 = nn.MaxPool3d(2)
        self.Maxpool4 = nn.MaxPool3d(2)

        self.Conv1 = _ConvBlock(in_ch, 16)
        self.Conv2 = _ConvBlock(16, 32)
        self.BSAM2 = BSAM(dim=32, n_win=4)
        self.Conv3 = _ConvBlock(32, 64)
        self.BSAM3 = BSAM(dim=64, n_win=2, qk_dim=128)
        self.Conv4 = _ConvBlock(64, 128)
        self.Conv5 = _ConvBlock(128, 256)

        self.Up5 = _UpBlock(256, 128)
        self.Up_conv5 = _ConvBlock(256, 128)
        self.Up4 = _UpBlock(128, 64)
        self.Up_conv4 = _ConvBlock(128, 64)
        self.Up3 = _UpBlock(64, 32)
        self.Up_conv3 = _ConvBlock(64, 32)
        self.Up2 = _UpBlock(32, 16)
        self.Up_conv2 = _ConvBlock(32, 16)
        self.Conv = nn.Conv3d(16, out_ch, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5 or x.shape[1] != self.in_ch:
            raise ValueError(f"BSA_SegNet expects [B, {self.in_ch}, D, H, W]; got {tuple(x.shape)}.")
        spatial = tuple(x.shape[2:])
        if x.shape[0] < 1 or any(size < 32 or size % 16 for size in spatial):
            raise ValueError(
                "BSA_SegNet requires a non-empty batch and spatial dimensions >= 32 "
                f"that are multiples of 16; got {tuple(x.shape)}."
            )

        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool1(e1))
        e2 = self.BSAM2(e2.movedim(1, -1)).movedim(-1, 1)
        e3 = self.Conv3(self.Maxpool2(e2))
        e3 = self.BSAM3(e3.movedim(1, -1)).movedim(-1, 1)
        e4 = self.Conv4(self.Maxpool3(e3))
        e5 = self.Conv5(self.Maxpool4(e4))

        d5 = self.Up_conv5(torch.cat((e4, self.Up5(e5)), dim=1))
        d4 = self.Up_conv4(torch.cat((e3, self.Up4(d5)), dim=1))
        d3 = self.Up_conv3(torch.cat((e2, self.Up3(d4)), dim=1))
        d2 = self.Up_conv2(torch.cat((e1, self.Up2(d3)), dim=1))
        return self.Conv(d2)
