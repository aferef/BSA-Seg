import unittest

import torch
from torch.nn import functional as F

from bsa_seg import DiceNBLoss


class DiceNBLossTest(unittest.TestCase):
    def test_boundary_term_changes_gradient_on_both_sides(self):
        probabilities = torch.full((1, 1, 5, 5, 5), 0.4, requires_grad=True)
        target = torch.zeros_like(probabilities)
        target[:, :, 2, 2, 2] = 1

        dice = DiceNBLoss(ratio=0)(probabilities, target)
        combined = DiceNBLoss(ratio=0.5)(probabilities, target)
        extra = combined - dice
        expected = 0.5 * (1 - 0.4 / (1 + 1e-4) + 26 * 0.4 / (26 + 1e-4))
        torch.testing.assert_close(extra, torch.tensor(expected))

        gradient, = torch.autograd.grad(extra, probabilities)
        self.assertLess(gradient[0, 0, 2, 2, 2].item(), 0)
        self.assertGreater(gradient[0, 0, 2, 2, 3].item(), 0)
        self.assertEqual(gradient[0, 0, 0, 0, 0].item(), 0)

    def test_class_indices_and_one_hot_targets_match(self):
        logits = torch.randn(2, 3, 4, 5, 6)
        target = torch.randint(0, 3, (2, 1, 4, 5, 6))
        one_hot = F.one_hot(target[:, 0], num_classes=3).movedim(-1, 1).float()
        options = dict(softmax=True, include_background=False, batch=True, reduction="none")

        from_indices = DiceNBLoss(to_onehot_y=True, **options)(logits, target)
        from_channels = DiceNBLoss(**options)(logits, one_hot)

        self.assertEqual(from_indices.shape, (2, 1, 1, 1))
        torch.testing.assert_close(from_indices, from_channels)

    def test_rejects_target_missing_channel_dimension(self):
        criterion = DiceNBLoss(softmax=True, to_onehot_y=True)
        with self.assertRaisesRegex(ValueError, "5D"):
            criterion(torch.zeros(1, 2, 5, 5, 5), torch.zeros(1, 5, 5, 5))


if __name__ == "__main__":
    unittest.main()
