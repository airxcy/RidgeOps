import os
import unittest

import numpy as np
import torch

from ridgeops.dcf import LinearDCF, _MatrixDFT
from ridgeops.device import resolve_device


def gaussian(height, width):
    row, col = np.indices((height, width))
    r2 = ((row - height // 2) / max(1, height // 2)) ** 2
    r2 += ((col - width // 2) / max(1, width // 2)) ** 2
    return np.exp(-3 * r2)


def shifted_rows(image):
    return np.array([np.roll(image, (-y, -x), axis=(0, 1)).ravel()
                     for y, x in np.ndindex(image.shape)])


class LinearDCFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = resolve_device(os.environ.get("RIDGEOPS_DEVICE", "cpu"))
        cls.dtype = torch.float32 if cls.device.type == "npu" else torch.float64
        cls.tol = 2e-3 if cls.device.type == "npu" else 1e-10

    def tensor(self, value):
        return torch.tensor(value, dtype=self.dtype, device=self.device)

    def assert_array_close(self, tensor, expected):
        np.testing.assert_allclose(tensor.cpu().numpy(), expected, atol=self.tol, rtol=self.tol)

    def test_full_response_agrees_with_explicit_shifted_ridge(self):
        rng = np.random.default_rng(110)
        x, z = rng.random((2, 2, 5, 6))
        training = self.tensor(x)
        model = LinearDCF.fit(training, regularization=0.3)
        result = model.localize(self.tensor(z))
        self.assertEqual(result.response.device, training.device)
        for i in range(len(x)):
            design = shifted_rows(x[i])
            coefficients = np.linalg.solve(design.T @ design + 0.3 * np.eye(design.shape[1]),
                                           design.T @ gaussian(5, 6).ravel())
            reference = (shifted_rows(z[i]) @ coefficients).reshape(5, 6)
            self.assert_array_close(result.response[i], reference)
            self.assert_array_close(result.peak[i], reference.max())

    def test_batch_shift_sign_order_and_center(self):
        rng = np.random.default_rng(111)
        x = rng.random((2, 12, 17))
        z = np.stack([np.roll(x[0], (2, -4), axis=(0, 1)), np.roll(x[1], (-3, 7), axis=(0, 1))])
        result = LinearDCF.fit(self.tensor(x), regularization=0.01).localize(self.tensor(z), subpixel=False)
        np.testing.assert_array_equal(result.displacement.cpu().numpy(), [[-4, 2], [7, -3]])

    def test_legacy_patch_geometry_float32(self):
        patches = np.random.default_rng(115).random((3, 128, 64)).astype(np.float32)
        reference = torch.tensor(patches, device=self.device)
        shifted = torch.tensor(np.roll(patches, (-9, 5), axis=(1, 2)), device=self.device)
        result = LinearDCF.fit(reference).localize(shifted, subpixel=False)
        self.assertEqual(result.response.dtype, torch.float32)
        np.testing.assert_array_equal(result.displacement.cpu().numpy(), [[5, -9]] * 3)

    def test_updates_obey_separate_ema_and_mask(self):
        rng = np.random.default_rng(112)
        x, u, z = rng.random((3, 2, 5, 9))
        model = LinearDCF.fit(self.tensor(x), regularization=0.4)
        changed = model.update(self.tensor(u), learning_rate=0.3,
                               mask=torch.tensor([True, False], device=self.device))
        response = changed.localize(self.tensor(z)).response
        label = np.fft.fft2(gaussian(5, 9))
        xf, uf, zf = np.fft.fft2(x), np.fft.fft2(u), np.fft.fft2(z)
        alpha, new_alpha = label / (abs(xf) ** 2 + 0.4), label / (abs(uf) ** 2 + 0.4)
        reference = np.fft.ifft2(zf * xf.conj() * alpha).real
        self.assert_array_close(model.localize(self.tensor(z)).response, reference)
        reference[0] = np.fft.ifft2(zf[0] * (0.7 * xf[0] + 0.3 * uf[0]).conj()
                                    * (0.7 * alpha[0] + 0.3 * new_alpha[0])).real
        self.assert_array_close(response, reference)
        self.assertIs(model.update(self.tensor(u), learning_rate=0), model)

    def test_subpixel_matches_quadratic_interpolation(self):
        rng = np.random.default_rng(113)
        x = rng.random((1, 9, 11))
        z = 0.75 * x + 0.25 * np.roll(x, 1, axis=2)
        result = LinearDCF.fit(self.tensor(x), regularization=0.3).localize(self.tensor(z))
        image = result.response[0].cpu().numpy()
        y, x = np.unravel_index(image.argmax(), image.shape)
        self.assertTrue(0 < y < 8 and 0 < x < 10)
        def offset(left, center, right):
            return (right - left) / (2 * (2 * center - left - right))
        dx = x - 5 + offset(image[y, x-1], image[y, x], image[y, x+1])
        dy = y - 4 + offset(image[y-1, x], image[y, x], image[y+1, x])
        self.assert_array_close(result.displacement, [[dx, dy]])

    def test_flat_and_empty_batches(self):
        patches = self.tensor(np.zeros((2, 5, 7)))
        model = LinearDCF.fit(patches)
        result = model.localize(patches)
        self.assert_array_close(result.peak, [0, 0])
        self.assert_array_close(result.displacement, [[-3, -2], [-3, -2]])
        empty = patches[:0]
        model = LinearDCF.fit(empty)
        self.assertEqual(model.localize(empty).displacement.shape, (0, 2))
        self.assertIs(model.update(empty), model)

    def test_real_matrix_transform_against_independent_fft(self):
        x = np.random.default_rng(114).random((3, 6, 7))
        patches = self.tensor(x)
        plan = _MatrixDFT(patches)
        spectrum = plan.forward(patches)
        reference = np.fft.fft2(x)
        self.assert_array_close(spectrum.re, reference.real)
        self.assert_array_close(spectrum.im, reference.imag)
        self.assert_array_close(plan.inverse_real(spectrum), x)

    def test_input_contract(self):
        patches = self.tensor(np.ones((2, 3, 7)))
        with self.assertRaises(ValueError):
            LinearDCF.fit(patches, regularization=0)
        with self.assertRaises(TypeError):
            LinearDCF.fit(patches.to(torch.int32))
        model = LinearDCF.fit(patches)
        with self.assertRaises(ValueError):
            model.localize(patches[:1])
        with self.assertRaises(ValueError):
            model.update(patches, mask=self.tensor([1, 0]))
