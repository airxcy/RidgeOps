"""Run the native C ABI against the independent Python/CPU implementation."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import unittest

import torch

from ridgeops import LinearDCF, extract_bgr_patches, resolve_device, rolling_ridge


def load_library(path):
    lib = ct.CDLL(str(path.resolve()))
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    signatures = {
        "ro_ridge": [p, p, i, i, i, i, ct.c_double, i, i, p, p, p],
        "ro_extract_bgr": [p, i, i, p, i, i, i, p, p],
        "ro_dcf_create": [ct.POINTER(p), i, i, i, f, p],
        "ro_dcf_update": [p, p, f, p],
        "ro_dcf_localize": [p, p, i, p, p, p],
        "ro_dcf_destroy": [p],
    }
    for name, argtypes in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = i
    return lib


class NativeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library(library)
        cls.device = resolve_device(device_name)
        runtime = getattr(torch, cls.device.type)
        stream = runtime.current_stream(cls.device)
        cls.stream = getattr(stream, "cuda_stream" if cls.device.type == "cuda" else "npu_stream")

    def test_rolling_and_full_window(self):
        rng = torch.Generator().manual_seed(840)
        x0 = torch.randn(81, 5, generator=rng)
        y0 = torch.randn(81, 4, generator=rng)
        dtypes = [torch.float32, torch.float64] if self.device.type == "cuda" else [torch.float32]
        for dtype in dtypes:
            x, y = x0.to(self.device, dtype), y0.to(self.device, dtype)
            for window, alpha, fit in [(13, 0., 0), (18, 0.35, 1), (81, .1, 0), (1, 1e-8, 1)]:
                with self.subTest(dtype=dtype, window=window):
                    b = x.new_empty(82-window, 5, 4)
                    intercept = x.new_empty(82-window, 4)
                    self.assertEqual(self.lib.ro_ridge(x.data_ptr(), y.data_ptr(), 81, 5, 4,
                        window, alpha, fit, int(dtype == torch.float64), b.data_ptr(),
                        intercept.data_ptr(), self.stream), 0)
                    expected = rolling_ridge(x0.double(), y0.double(), window, alpha,
                                             fit_intercept=bool(fit))
                    tol = 3e-4 if dtype == torch.float32 else 1e-9
                    for got, want in zip((b, intercept), expected):
                        torch.testing.assert_close(got.cpu().double(), want, rtol=tol, atol=tol)

    def test_ridge_validation(self):
        x = torch.ones(4, 2, device=self.device)
        y = torch.ones(4, 1, device=self.device)
        b, intercept = x.new_empty(2, 1), x.new_empty(1)
        def run(alpha):
            return self.lib.ro_ridge(x.data_ptr(), y.data_ptr(), 4, 2, 1, 4, alpha, 0, 0,
                                     b.data_ptr(), intercept.data_ptr(), self.stream)
        self.assertEqual(run(-1), 1)
        self.assertEqual(run(0), 3)
        self.assertEqual(run(0.1), 0)
        y.fill_(float("nan"))
        self.assertNotEqual(run(0.1), 0)

    def test_bgr_borders(self):
        frame = torch.arange(90, dtype=torch.uint8).reshape(5, 6, 3)
        origins = torch.tensor([[-1, -2], [4, 3], [5, 2]], dtype=torch.int32)
        dframe, dorigins = frame.to(self.device), origins.to(self.device)
        patches = torch.empty(3, 4, 5, device=self.device)
        self.assertEqual(self.lib.ro_extract_bgr(dframe.data_ptr(), 5, 6, dorigins.data_ptr(),
                         3, 4, 5, patches.data_ptr(), self.stream), 0)
        torch.testing.assert_close(patches.cpu(), extract_bgr_patches(frame, origins, (4, 5)))

    def test_batched_model_lifecycle(self):
        rng = torch.Generator().manual_seed(192)
        for h, w in [(7, 8), (128, 64)]:
            model = ct.c_void_p()
            self.assertEqual(self.lib.ro_dcf_create(ct.byref(model), 2, h, w, .25, self.stream), 0)
            try:
                x = torch.rand(2, h, w, generator=rng)
                u = torch.rand(2, h, w, generator=rng)
                z = torch.stack([x[0].roll((1,-2),(0,1)), x[1].roll((-2,3),(0,1))])
                mask = torch.tensor([True, False])
                dx, du, dz = [v.to(self.device) for v in (x, u, z)]
                dm = mask.to(self.device, torch.uint8)
                response = torch.empty_like(dx)
                peak, move = dx.new_empty(2), dx.new_empty(2, 2)
                def localize():
                    return self.lib.ro_dcf_localize(model, dz.data_ptr(), 1, response.data_ptr(),
                                                    peak.data_ptr(), move.data_ptr())
                self.assertEqual(localize(), 1)
                self.assertEqual(self.lib.ro_dcf_update(model, dx.data_ptr(), 1, None), 0)
                reference = LinearDCF.fit(x.double(), regularization=.25)
                for updated in (False, True):
                    if updated:
                        self.assertEqual(self.lib.ro_dcf_update(model, du.data_ptr(), .25, dm.data_ptr()), 0)
                        reference = reference.update(u.double(), learning_rate=.25, mask=mask)
                    self.assertEqual(localize(), 0)
                    expected = reference.localize(z.double())
                    for got, want in zip((move, peak, response), expected):
                        torch.testing.assert_close(got.cpu().double(), want, atol=3e-3, rtol=5e-4)
            finally:
                self.assertEqual(self.lib.ro_dcf_destroy(model), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "npu"], required=True)
    args = parser.parse_args()
    library, device_name = args.library, args.device
    # CUDA 13 DLLs reside under bin/x64 on Windows.
    dll_dirs = []
    if os.name == "nt" and os.environ.get("CUDA_PATH"):
        cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
        for directory in [cuda_bin, cuda_bin / "x64"]:
            if directory.is_dir():
                dll_dirs.append(os.add_dll_directory(str(directory)))
    unittest.main(argv=[__file__], verbosity=2)
