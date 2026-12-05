"""Run BSA-Seg and BSAM on synthetic input without downloading weights."""

import argparse

import torch

from bsa_seg import BSAM, BSA_SegNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch installation or use --device cpu.")

    device = torch.device(args.device)
    torch.manual_seed(0)
    model = BSA_SegNet(out_ch=2, in_ch=1).to(device).eval()
    bsam = BSAM(dim=16, n_win=2, qk_dim=16, auto_pad=True).to(device).eval()

    with torch.inference_mode():
        logits = model(torch.randn(1, 1, 32, 32, 32, device=device))
        features = bsam(torch.randn(1, 7, 10, 13, 16, device=device))

    assert logits.shape == (1, 2, 32, 32, 32)
    assert features.shape == (1, 7, 10, 13, 16)
    print(f"BSA-Seg logits: {tuple(logits.shape)}")
    print(f"BSAM features:  {tuple(features.shape)}")


if __name__ == "__main__":
    main()
