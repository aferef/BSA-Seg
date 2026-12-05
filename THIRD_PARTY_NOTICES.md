# Third-party notices

## BiFormer

The routing, joint Q/K/V projection, and selected-window attention in `bsa_seg/attention.py` are adapted from BiFormer's [legacy bi-level routing attention operator](https://github.com/rayleizhu/BiFormer/blob/public_release/ops/bra_legacy.py), attributed upstream to Lei Zhu. The BSA-Seg implementation uses 3D windows, per-window max pooling of K/V voxels, and a depthwise 3D positional convolution. It also uses native PyTorch volume reshaping and batch-indexed selection of K/V windows.

The original copyright and permission notice are in [LICENSES/BiFormer-MIT.txt](LICENSES/BiFormer-MIT.txt). Cite Lei Zhu, Xinjiang Wang, Zhanghan Ke, Wayne Zhang, and Rynson W. H. Lau, [*BiFormer: Vision Transformer with Bi-Level Routing Attention*](https://openaccess.thecvf.com/content/CVPR2023/html/Zhu_BiFormer_Vision_Transformer_With_Bi-Level_Routing_Attention_CVPR_2023_paper.html), CVPR 2023.

## MONAI

Copyright (c) MONAI Consortium

The Dice component in `bsa_seg/losses.py` is adapted from [MONAI 1.0.1's DiceLoss](https://github.com/Project-MONAI/MONAI/blob/1.0.1/monai/losses/dice.py). The narrow-band term comes from BSA-Seg's `edge.py`, which credits zhouz as its original author. The extracted loss uses PyTorch directly for one-hot encoding, pooling, and reductions. See [LICENSES/MONAI-Apache-2.0.txt](LICENSES/MONAI-Apache-2.0.txt) for the Apache 2.0 license that applies to the loss module.
