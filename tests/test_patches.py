import os
import unittest

import numpy as np
import torch

from ridgeops.device import resolve_device
from ridgeops.patches import extract_bgr_patches


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = resolve_device(os.environ.get("RIDGEOPS_DEVICE", "cpu"))

    def test_color_coordinates_and_replicated_borders(self):
        frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        origins = [(-1, -2), (4, 3), (1, 0)]
        result = extract_bgr_patches(torch.tensor(frame, device=self.device),
                                     torch.tensor(origins, device=self.device), (3, 2))
        expected = np.empty((3, 3, 2))
        for b, (x, y) in enumerate(origins):
            for i in range(3):
                for j in range(2):
                    pixel = frame[np.clip(y + i, 0, 3), np.clip(x + j, 0, 5)]
                    expected[b, i, j] = pixel @ [0.114, 0.587, 0.2989] / 255
        self.assertEqual(result.device, torch.tensor(0, device=self.device).device)
        np.testing.assert_allclose(result.cpu().numpy(), expected, atol=2e-7)
