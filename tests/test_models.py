import unittest

import torch
from torch.nn import functional as F

from bsa_seg import BSAM, BSA_SegNet


class BSAModelsTest(unittest.TestCase):
    def test_segmentation_preserves_rectangular_spatial_shape(self):
        model = BSA_SegNet(in_ch=2, out_ch=3).eval()
        with torch.inference_mode():
            logits = model(torch.randn(1, 2, 32, 48, 32))
        self.assertEqual(logits.shape, (1, 3, 32, 48, 32))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_segmentation_explains_invalid_input_size(self):
        model = BSA_SegNet(out_ch=2)
        with self.assertRaisesRegex(ValueError, "multiples of 16"):
            model(torch.zeros(1, 1, 32, 34, 32))

    def test_bsam_pads_and_crops_all_three_axes(self):
        block = BSAM(dim=8, n_win=2, num_heads=2, qk_dim=8, auto_pad=True).eval()
        x = torch.randn(1, 5, 9, 13, 8)
        manually_padded = F.pad(x, (0, 0, 0, 1, 0, 1, 0, 3))
        with torch.inference_mode():
            output, weights, indices, attention = block(x, ret_attn_mask=True)
            reference = block(manually_padded)[:, :5, :9, :13, :]
        torch.testing.assert_close(output, reference)
        self.assertEqual(weights.shape, (1, 8, 6))
        self.assertEqual(indices.shape, weights.shape)
        self.assertEqual(attention.shape, (8, 2, 140, 6))

    def test_bsam_soft_routing_backpropagates_to_router(self):
        block = BSAM(
            dim=8,
            n_win=2,
            num_heads=2,
            qk_dim=8,
            kv_downsample_ratio=2,
            param_routing=True,
            diff_routing=True,
            soft_routing=True,
        )
        x = torch.randn(2, 4, 6, 8, 8, requires_grad=True)
        block(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(torch.isfinite(block.router.emb.weight.grad).all().item())


if __name__ == "__main__":
    unittest.main()
