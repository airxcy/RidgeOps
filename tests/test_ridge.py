"""Regression checks against an independent augmented least-squares solver."""

import os
import unittest

import numpy as np
import torch

from ridgeops.ridge import _cann_spd_solve, ridge_fit, rolling_ridge


def reference(X, Y, alpha, intercept):
    X = X.astype(np.float64)
    Y = Y.reshape(len(X), -1).astype(np.float64)
    mx = X.mean(0) if intercept else np.zeros(X.shape[1])
    my = Y.mean(0) if intercept else np.zeros(Y.shape[1])
    regularizer = np.sqrt(alpha) * np.eye(X.shape[1])
    design = np.vstack((X - mx, regularizer))
    targets = np.vstack((Y - my, np.zeros((X.shape[1], Y.shape[1]))))
    coef = np.linalg.lstsq(design, targets, rcond=None)[0]
    return coef, my - mx @ coef


class RidgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = os.environ.get("RIDGEOPS_DEVICE", "cpu")
        if device.split(":")[0] == "npu":
            import torch_npu  # noqa: F401
        cls.device = torch.device(device)

    def setUp(self):
        random = np.random.default_rng(183)
        self.X = random.normal(size=(59, 4)).astype(np.float32)
        self.Y = random.normal(size=(59, 3)).astype(np.float32)

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device)

    def check(self, result, expected, *, rtol=5e-4, atol=1e-4):
        for got, want in zip(result, expected, strict=True):
            self.assertEqual(got.device.type, self.device.type)
            self.assertEqual(tuple(got.shape), want.shape)
            np.testing.assert_allclose(got.cpu().numpy(), want, rtol=rtol, atol=atol)

    def test_fit_with_and_without_intercept(self):
        for intercept in (True, False):
            for alpha in (0, 1.25):
                with self.subTest(intercept=intercept, alpha=alpha):
                    self.check(ridge_fit(self.tensor(self.X), self.tensor(self.Y), alpha,
                                         fit_intercept=intercept),
                               reference(self.X, self.Y, alpha, intercept))

    def test_singular_design_penalized_and_unpenalized(self):
        X = self.tensor(np.repeat(self.X[:, 0:1], 4, axis=1))
        y = self.tensor(self.Y[:, 0])
        self.check(ridge_fit(X, y, 1.5), reference(X.cpu().numpy(), self.Y[:, 0], 1.5, True))
        with self.assertRaises(ValueError):
            ridge_fit(X, y, 0)
        with self.assertRaises(ValueError):
            rolling_ridge(X, y, 4, 0)

    def test_rolling_multiple_targets_and_block_boundaries(self):
        X, Y = self.X[::2], self.Y[::2]
        window = 8
        for intercept in (False, True):
            for alpha in (0, .45):
                with self.subTest(intercept=intercept, alpha=alpha):
                    expected = [reference(X[i:i+window], Y[i:i+window], alpha, intercept)
                                for i in range(len(X) - window + 1)]
                    coef, bias = zip(*expected)
                    result = rolling_ridge(self.tensor(X), self.tensor(Y), window, alpha,
                                           fit_intercept=intercept, block_size=5)
                    self.check(result, (np.stack(coef), np.stack(bias)), rtol=2e-3, atol=6e-4)

    def test_single_full_window_and_single_row(self):
        X, Y = self.tensor(self.X), self.tensor(self.Y)
        coef, bias = rolling_ridge(X, Y, len(X), .5)
        self.check((coef[0], bias[0]), reference(self.X, self.Y, .5, True))
        coef, bias = rolling_ridge(X, Y, 1, 2)
        self.check((coef, bias), (np.zeros((len(X), X.shape[1], Y.shape[1])), self.Y))

    def test_large_feature_offsets(self):
        # Float32 represents the perturbed inputs exactly. References use the
        # very same observations and promote them to double before the solve.
        X = self.X + np.float32(2**16)
        Y = self.Y + np.float32(2**12)
        window = 11
        coef, bias = rolling_ridge(self.tensor(X), self.tensor(Y), window, .5, block_size=7)
        expected = [reference(X[i:i+window], Y[i:i+window], .5, True)
                    for i in range(len(X) - window + 1)]
        cs, bs = zip(*expected)
        self.check((coef,), (np.stack(cs),), rtol=2e-3, atol=2e-4)
        self.check((bias,), (np.stack(bs),), rtol=2e-3, atol=.3)

    def test_schur_solver_multi_rhs(self):
        # Exercise the same device arithmetic even when CANN hardware is absent.
        rng = np.random.default_rng(68)
        Z = rng.normal(size=(4, 7, 5)).astype(np.float32)
        matrix = (Z.transpose(0, 2, 1) @ Z) + np.eye(5, dtype=np.float32)
        rhs = rng.normal(size=(4, 5, 6)).astype(np.float32)
        solution = _cann_spd_solve(self.tensor(matrix), self.tensor(rhs), 0.0)
        self.check((solution,), (np.linalg.solve(matrix, rhs),))

    def test_reject_bad_inputs(self):
        X, Y = self.tensor(self.X), self.tensor(self.Y)
        for alpha in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ridge_fit(X, Y, alpha)
        for window in (0, len(X)+1, 1.5, True):
            with self.assertRaises(ValueError):
                rolling_ridge(X, Y, window)
        with self.assertRaises(ValueError):
            rolling_ridge(X, Y, 15, block_size=0)
        with self.assertRaises(ValueError):
            ridge_fit(X, Y[:-1])
        with self.assertRaises(TypeError):
            ridge_fit(X.to(torch.int32), Y.to(torch.int32))
        invalid = self.Y.copy()
        invalid[8, 1] = np.nan
        with self.assertRaises(ValueError):
            ridge_fit(X, self.tensor(invalid))


if __name__ == "__main__":
    unittest.main()
