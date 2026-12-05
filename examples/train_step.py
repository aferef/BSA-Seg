"""Run a BSA-Seg optimizer step with DiceNBLoss on a synthetic 3D volume."""

import argparse

import torch

from bsa_seg import BSA_SegNet, DiceNBLoss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--ratio", type=float, default=1.0, help="Weight of the narrow-band term.")
    parser.add_argument("--erode-depth", type=int, nargs=3, default=(1, 1, 1), metavar=("D", "H", "W"))
    parser.add_argument("--exclude-background", action="store_true", help="Skip class 0 in the loss.")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu.")

    device = torch.device(args.device)
    torch.manual_seed(0)
    model = BSA_SegNet(in_ch=1, out_ch=2).to(device).train()
    criterion = DiceNBLoss(
        softmax=True,
        to_onehot_y=True,
        include_background=not args.exclude_background,
        erode_depth=tuple(args.erode_depth),
        ratio=args.ratio,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    labels = torch.zeros((1, 1, 32, 32, 32), dtype=torch.long, device=device)
    labels[:, :, 8:24, 8:24, 8:24] = 1
    volumes = labels.float() + 0.25 * torch.randn_like(labels, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    logits = model(volumes)
    loss = criterion(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("The synthetic training step produced a non-finite loss.")
    loss.backward()
    optimizer.step()
    print(f"Training step completed. Dice + narrow-band loss: {loss.item():.6f}")


if __name__ == "__main__":
    main()
