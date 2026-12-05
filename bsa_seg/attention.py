"""Volumetric bi-level sparse attention for BSA-Seg.

The routing design adapts BiFormer's bi-level routing attention (Zhu et al.,
CVPR 2023). See THIRD_PARTY_NOTICES.md and LICENSES/BiFormer-MIT.txt.
"""

from warnings import warn

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _partition_volume(x: Tensor, windows_per_axis: int) -> Tensor:
    """Map [B, D, H, W, C] to [B, windows, d, h, w, C]."""
    batch, depth, height, width, channels = x.shape
    n = windows_per_axis
    x = x.reshape(batch, n, depth // n, n, height // n, n, width // n, channels)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7)
    return x.reshape(batch, n**3, depth // n, height // n, width // n, channels)


def _merge_volume(windows: Tensor, windows_per_axis: int) -> Tensor:
    """Restore spatial order after per-window processing."""
    batch, _, depth, height, width, channels = windows.shape
    n = windows_per_axis
    x = windows.reshape(batch, n, n, n, depth, height, width, channels)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7)
    return x.reshape(batch, n * depth, n * height, n * width, channels)


class _VoxelProjection(nn.Module):
    def __init__(self, channels: int, qk_channels: int):
        super().__init__()
        self.qk_channels = qk_channels
        # Preserve the qkv.qkv.* keys used by existing checkpoints.
        self.qkv = nn.Linear(channels, 2 * qk_channels + channels)

    def forward(self, windows: Tensor) -> tuple[Tensor, Tensor]:
        projected = self.qkv(windows)
        return projected[..., : self.qk_channels], projected[..., self.qk_channels :]


class _WindowRouter(nn.Module):
    def __init__(self, qk_channels: int, learnable: bool, differentiable: bool):
        super().__init__()
        self.emb = nn.Linear(qk_channels, qk_channels) if learnable else nn.Identity()
        self.differentiable = differentiable

    def forward(
        self, queries: Tensor, keys: Tensor, topk: int, scale: float, need_weights: bool
    ) -> tuple[Tensor, Tensor | None]:
        if not self.differentiable or not need_weights:
            queries, keys = queries.detach(), keys.detach()
        queries, keys = self.emb(queries), self.emb(keys)
        scores = (queries * scale) @ keys.transpose(-2, -1)
        scores, indices = scores.topk(topk, dim=-1)
        weights = scores.softmax(dim=-1) if need_weights else None
        return indices, weights


class BSAM(nn.Module):
    """Apply sparse voxel attention within routed 3D windows.

    Input and output use [B, D, H, W, C]. Each axis is divided into `n_win`
    windows. K/V features are max-pooled within each window by
    `kv_downsample_ratio`. With `auto_pad=True`, the three spatial axes are
    zero-padded on the high side and the output is cropped to the input shape.

    If `ret_attn_mask=True`, forward returns (output, routing_weights,
    window_indices, voxel_attention). Voxel attention is based on the padded
    window grid when padding is needed.
    """

    def __init__(
        self,
        dim: int,
        n_win: int,
        num_heads: int = 8,
        qk_dim: int | None = 64,
        qk_scale: float | None = None,
        kv_per_win: int | None = None,
        kv_downsample_ratio: int = 4,
        kv_downsample_kernel: int | None = None,
        kv_downsample_mode: str | None = None,
        topk: int = 6,
        param_attention: str = "qkvo",
        param_routing: bool = False,
        diff_routing: bool = False,
        soft_routing: bool = False,
        side_dwconv: int = 3,
        auto_pad: bool = False,
    ):
        super().__init__()
        qk_dim = qk_dim or dim
        if min(dim, qk_dim, num_heads) < 1 or dim % num_heads or qk_dim % num_heads:
            raise ValueError("dim and qk_dim must be positive multiples of num_heads.")
        if n_win < 1 or not 1 <= topk <= n_win**3:
            raise ValueError("n_win must be positive and topk must be in [1, n_win**3].")
        if kv_downsample_ratio < 1:
            raise ValueError("kv_downsample_ratio must be positive.")
        if side_dwconv > 0 and side_dwconv % 2 == 0:
            raise ValueError("A positive side_dwconv must be odd to preserve spatial size.")
        if param_routing and not diff_routing:
            raise ValueError("param_routing requires diff_routing=True.")
        if diff_routing and not soft_routing:
            raise ValueError("Differentiable routing requires soft_routing=True.")
        if param_attention not in ("qkv", "qkvo"):
            raise ValueError("param_attention must be 'qkv' or 'qkvo'.")
        if any(option is not None for option in (kv_per_win, kv_downsample_kernel, kv_downsample_mode)):
            warn(
                "kv_per_win, kv_downsample_kernel and kv_downsample_mode are ignored. "
                "Set kv_downsample_ratio to control max pooling.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.dim = dim
        self.n_win = n_win
        self.num_heads = num_heads
        self.qk_dim = qk_dim
        self.scale = qk_scale or qk_dim ** -0.5
        self.kv_downsample_ratio = kv_downsample_ratio
        self.topk = topk
        self.soft_routing = soft_routing
        self.auto_pad = auto_pad

        self.lepe = (
            nn.Conv3d(dim, dim, side_dwconv, padding=side_dwconv // 2, groups=dim)
            if side_dwconv > 0
            else None
        )
        self.router = _WindowRouter(qk_dim, param_routing, diff_routing)
        self.qkv = _VoxelProjection(dim, qk_dim)
        self.wo = nn.Linear(dim, dim) if param_attention == "qkvo" else nn.Identity()
        self.kv_down = nn.MaxPool3d(kv_downsample_ratio) if kv_downsample_ratio > 1 else nn.Identity()

    def _pad_volume(self, x: Tensor) -> tuple[Tensor, tuple[int, int, int]]:
        if x.ndim != 5 or x.shape[-1] != self.dim:
            raise ValueError(f"BSAM expects [B, D, H, W, {self.dim}]; got {tuple(x.shape)}.")
        spatial = (x.shape[1], x.shape[2], x.shape[3])
        if x.shape[0] < 1 or min(spatial) < 1:
            raise ValueError("BSAM requires a non-empty batch and positive spatial dimensions.")
        n = self.n_win
        minimum = n * self.kv_downsample_ratio
        pads = tuple(max(minimum, size + (-size % n)) - size for size in spatial)
        if any(pads):
            if not self.auto_pad:
                raise ValueError(
                    f"BSAM spatial dimensions must each be >= {minimum} and divisible by {n}; "
                    f"got {spatial}. Enable auto_pad to pad and crop the volume."
                )
            pad_d, pad_h, pad_w = pads
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
        return x, spatial

    def _as_heads(self, tokens: Tensor) -> Tensor:
        batch_windows, length, channels = tokens.shape
        return tokens.reshape(batch_windows, length, self.num_heads, channels // self.num_heads).transpose(1, 2)

    def forward(
        self, x: Tensor, ret_attn_mask: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor, Tensor]:
        x, original_size = self._pad_volume(x)
        queries, kv = self.qkv(_partition_volume(x, self.n_win))
        batch, n_windows, depth, height, width, _ = queries.shape

        # Route using mean features at native resolution. Pool only the K/V
        # tokens sent to the voxel attention stage.
        window_queries = queries.mean(dim=(2, 3, 4))
        window_keys = kv[..., : self.qk_dim].mean(dim=(2, 3, 4))
        indices, weights = self.router(
            window_queries, window_keys, self.topk, self.scale, self.soft_routing or ret_attn_mask
        )

        pooled = self.kv_down(kv.flatten(0, 1).movedim(-1, 1))
        pooled = pooled.movedim(1, -1).reshape(batch, n_windows, -1, self.qk_dim + self.dim)
        batch_indices = torch.arange(batch, device=kv.device)[:, None, None]
        selected = pooled[batch_indices, indices]
        if self.soft_routing:
            assert weights is not None
            selected = selected * weights[..., None, None]
        selected = selected.reshape(batch * n_windows, -1, self.qk_dim + self.dim)
        keys, values = selected.split((self.qk_dim, self.dim), dim=-1)

        token_count = depth * height * width
        q = self._as_heads(queries.reshape(batch * n_windows, token_count, self.qk_dim))
        k, v = self._as_heads(keys), self._as_heads(values)
        attention = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        windows = (attention @ v).transpose(1, 2)
        windows = windows.reshape(batch, n_windows, depth, height, width, self.dim)
        output = _merge_volume(windows, self.n_win)

        if self.lepe is not None:
            full_values = _merge_volume(kv[..., self.qk_dim :], self.n_win)
            position = self.lepe(full_values.movedim(-1, 1).contiguous()).movedim(1, -1)
            output = output + position

        output = self.wo(output)
        if tuple(output.shape[1:4]) != original_size:
            depth, height, width = original_size
            output = output[:, :depth, :height, :width, :].contiguous()
        if ret_attn_mask:
            assert weights is not None
            return output, weights, indices, attention
        return output
