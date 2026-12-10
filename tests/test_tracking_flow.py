import os
import unittest

import torch

from ridgeops import LinearDCF, extract_bgr_patches, resolve_device


class TrackingFlowTests(unittest.TestCase):
    def test_two_original_size_crops_with_opposite_displacements(self):
        device = resolve_device(os.environ.get("RIDGEOPS_DEVICE", "cpu"))
        rng = torch.Generator().manual_seed(187)
        tiles = torch.randint(0, 256, (2, 128, 64, 3), generator=rng, dtype=torch.uint8)
        frame = torch.cat([tiles[0], tiles[1]], dim=1).to(device)
        shifted = torch.cat([torch.roll(tiles[0], (2, -5), (0, 1)),
                             torch.roll(tiles[1], (-3, 4), (0, 1))], dim=1).to(device)
        origins = torch.tensor([[0, 0], [64, 0]], device=device)
        model = LinearDCF.fit(extract_bgr_patches(frame, origins))
        result = model.localize(extract_bgr_patches(shifted, origins), subpixel=False)
        expected = result.displacement.new_tensor([[-5, 2], [4, -3]])
        torch.testing.assert_close(result.displacement, expected, rtol=0, atol=0)
