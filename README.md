# BSA-Seg

Official PyTorch implementation of the BSA-Seg network, its bi-level sparse attention module (BSAM), and the Dice plus narrow-band training loss. The network pairs a 3D encoder–decoder with BSAM at two encoder resolutions.

[Paper · Neural Networks, 188, 107431 (2025)](https://doi.org/10.1016/j.neunet.2025.107431)

This release includes synthetic examples for inference and training. Reproducing the paper's results also requires the original data preprocessing, training configurations, and evaluation protocol. Task-specific inference requires a matching trained checkpoint.

## Installation

Use Python 3.10 or newer. From the repository root, install the package and run the example:

```bash
python -m pip install .
python examples/quickstart.py
```

For GPU use, select the PyTorch build for your system and run `python examples/quickstart.py --device cuda`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Use the segmentation network

```python
import torch

from bsa_seg import BSA_SegNet

model = BSA_SegNet(out_ch=2, in_ch=1).eval()
volume = torch.randn(1, 1, 32, 32, 32)

with torch.inference_mode():
    logits = model(volume)

print(logits.shape)  # torch.Size([1, 2, 32, 32, 32])
```

- Input is a floating-point tensor in `[B, in_ch, D, H, W]` order. Each of `D`, `H`, and `W` must be at least 32 and divisible by 16. Dimensions can differ across axes.
- Output is a tensor of voxel logits in `[B, out_ch, D, H, W]` order. Use the postprocessing and label mapping for your task.
- Existing plain `state_dict` checkpoints can be loaded with `model.load_state_dict(state_dict, strict=True)` using the original `in_ch` and `out_ch`. For checkpoints saved as dictionaries, pass the entry holding the model's state dict, such as `checkpoint["model"]`.
- `from BSA_Seg import BSA_SegNet` and `from BSAM import BSAM` are available for scripts using the original module names.

## Reuse BSAM in a 3D network

```python
import torch

from bsa_seg import BSAM

block = BSAM(dim=32, n_win=2, kv_downsample_ratio=4, auto_pad=True)
features = torch.randn(1, 32, 15, 24, 19)  # [B, C, D, H, W]
output = block(features.movedim(1, -1)).movedim(-1, 1)
assert output.shape == features.shape
```

`BSAM` expects `[B, D, H, W, C]` and splits each spatial axis into `n_win` windows. It routes each window to its top-scoring windows using mean query and key features. Then it attends from the original query voxels to the selected windows' max-pooled K/V tokens. A depthwise 3D convolution supplies the local positional term.

Each axis must be divisible by `n_win` and at least `n_win * kv_downsample_ratio` voxels long. With `auto_pad=True`, the block zero-pads the high side of each axis and crops the output to the original shape. Returned attention maps use the padded grid. Set `kv_downsample_ratio=1` to retain all K/V voxels. The legacy arguments `kv_per_win`, `kv_downsample_kernel`, and `kv_downsample_mode` are deprecated. `kv_downsample_ratio` controls pooling.

With `ret_attn_mask=True`, the block also returns routing weights, selected window indices, and the per-head voxel attention tensor. Keep this option off for ordinary training and inference.

## Train with DiceNBLoss

Run one optimizer step on a synthetic 3D volume:

```bash
python examples/train_step.py
```

The example accepts `--device cuda`, `--ratio`, `--erode-depth D H W`, and `--exclude-background`. In a training loop for mutually exclusive classes, pass the network logits and integer class masks directly to the loss:

```python
import torch

from bsa_seg import BSA_SegNet, DiceNBLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BSA_SegNet(in_ch=1, out_ch=2).to(device).train()
criterion = DiceNBLoss(softmax=True, to_onehot_y=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for volumes, masks in train_loader:  # Your DataLoader
    volumes, masks = volumes.to(device), masks.to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(volumes), masks)
    loss.backward()
    optimizer.step()
```

- For multiclass training, volumes use `[B, in_ch, D, H, W]` and integer masks use `[B, 1, D, H, W]`, with class indices from `0` to `out_ch - 1`. For one-hot targets, use `[B, out_ch, D, H, W]` and `to_onehot_y=False`.
- For a single-channel binary model, set `out_ch=1` and use `DiceNBLoss(sigmoid=True)` with a matching `[B, 1, D, H, W]` binary mask.
- `ratio` weights the narrow-band term and defaults to `1`. Setting it to `0` leaves the Dice term alone. `erode_depth=(1, 1, 1)` gives the default voxel radii in D, H, W order. `include_background=False` skips class 0 for multi-channel output.
- The example uses defaults from the supplied loss implementation. Use the original experiment configuration for paper-level reproduction.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation and acknowledgments

If you use BSA-Seg in your work, cite Zhou et al., *BSA-Seg: A Bi-level sparse attention network combining narrow band loss for multi-target medical image segmentation*, Neural Networks, 188, 107431, 2025. See [CITATION.cff](CITATION.cff) for the author list and DOI.

BSAM adapts the bi-level routing attention design of [BiFormer](https://github.com/rayleizhu/BiFormer) (Zhu et al., CVPR 2023) to volumetric segmentation. The encoder–decoder follows the [U-Net](https://arxiv.org/abs/1505.04597) design. `DiceNBLoss` includes code adapted from MONAI. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license and attribution details.
