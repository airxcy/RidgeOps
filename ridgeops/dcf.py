"""Batched single-channel linear DCF on floating-point grayscale patches."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import Tensor


class Localization(NamedTuple):
    displacement: Tensor  # [batch, 2], (dx, dy) in pixels
    peak: Tensor  # [batch], spatial response at the discrete maximum
    response: Tensor  # [batch, height, width], normalized inverse DFT


class _Spectrum(NamedTuple):
    re: Tensor
    im: Tensor


def _basis(length: int, ref: Tensor) -> tuple[Tensor, Tensor]:
    index = torch.arange(length, device=ref.device, dtype=ref.dtype)
    angle = (index[:, None] * index[None, :]).remainder(length) * (2 * math.pi / length)
    return angle.cos(), angle.sin()


class _MatrixDFT:
    """Separable real-valued DFT for small NPU patches, with cached basis matrices."""

    def __init__(self, patches: Tensor) -> None:
        height, width = patches.shape[-2:]
        self.cy, self.sy = _basis(height, patches)
        self.cx, self.sx = _basis(width, patches)
        self.scale = 1.0 / (height * width)

    def forward(self, values: Tensor) -> _Spectrum:
        real = self.cy @ values
        imag = -(self.sy @ values)
        return _Spectrum(real @ self.cx.T + imag @ self.sx.T,
                         imag @ self.cx.T - real @ self.sx.T)

    def inverse_real(self, spectrum: _Spectrum) -> Tensor:
        real = spectrum.re @ self.cx - spectrum.im @ self.sx
        imag = spectrum.im @ self.cx + spectrum.re @ self.sx
        return (self.cy.T @ real - self.sy.T @ imag) * self.scale


class _FFT:
    @staticmethod
    def forward(values: Tensor) -> _Spectrum:
        spectrum = torch.fft.rfft2(values)
        return _Spectrum(spectrum.real, spectrum.imag)

    def __init__(self, patches: Tensor) -> None:
        self.shape = tuple(patches.shape[-2:])

    def inverse_real(self, spectrum: _Spectrum) -> Tensor:
        return torch.fft.irfft2(torch.complex(spectrum.re, spectrum.im), s=self.shape)


def _training_sample(patches: Tensor, transform: _FFT | _MatrixDFT, label: _Spectrum,
                     regularization: float) -> tuple[_Spectrum, _Spectrum]:
    if patches.shape[0] == 0:
        shape = (0, *label.re.shape)
        xf = _Spectrum(patches.new_empty(shape), patches.new_empty(shape))
        return xf, xf
    xf = transform.forward(patches)
    power = xf.re.square() + xf.im.square() + regularization
    return xf, _Spectrum(label.re / power, label.im / power)


def _peak_offset(flat: Tensor, index: Tensor, center: Tensor, stride: int,
                 interior: Tensor) -> Tensor:
    def neighbor(offset: int) -> Tensor:
        position = (index + offset).clamp(0, flat.shape[1] - 1)
        return flat.gather(1, position[:, None]).squeeze(1)

    left, right = neighbor(-stride), neighbor(stride)
    curvature = (center - left) + (center - right)
    valid = interior & (curvature > 0)
    divisor = torch.where(valid, curvature, torch.ones_like(curvature))
    return torch.where(valid, 0.5 * (right - left) / divisor, torch.zeros_like(center))


@dataclass(frozen=True)
class LinearDCF:
    """One model per patch, in batch order. Construct with fit(); update returns a new model.

    Inputs are finite normalized grayscale patches [B,H,W] on a single device.
    The CUDA/CPU implementation uses real FFTs. NPU uses a separable DFT built
    from real matmuls in the input device's memory. Each basis has O(H²+W²)
    storage and each transformed patch costs O(HW(H+W)) on this backend.
    """

    _shape: tuple[int, ...]
    _transform: _FFT | _MatrixDFT
    _label: _Spectrum
    _xf: _Spectrum
    _alpha: _Spectrum
    regularization: float

    @classmethod
    def fit(cls, patches: Tensor, regularization: float = 1e-4) -> LinearDCF:
        """Initialize the appearance and regression spectra from aligned patches."""
        if patches.ndim != 3 or min(patches.shape[-2:]) == 0:
            raise ValueError("patches must have shape [batch, positive height, positive width]")
        if patches.device.type not in ("cpu", "cuda", "npu"):
            raise ValueError("DCF requires a CPU, CUDA or NPU tensor")
        if patches.dtype not in (torch.float32, torch.float64):
            raise TypeError("patches must have dtype float32 or float64")
        if patches.device.type == "npu" and patches.dtype != torch.float32:
            raise TypeError("NPU patches must have dtype float32")
        if not math.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be finite and positive")

        height, width = patches.shape[-2:]
        y = torch.arange(height, device=patches.device, dtype=patches.dtype) - height // 2
        x = torch.arange(width, device=patches.device, dtype=patches.dtype) - width // 2
        radius2 = ((y / max(1, height // 2)).square()[:, None]
                   + (x / max(1, width // 2)).square()[None, :])
        target = (-3.0 * radius2).exp()
        transform = _MatrixDFT(patches) if patches.device.type == "npu" else _FFT(patches)
        label = transform.forward(target)
        xf, alpha = _training_sample(patches, transform, label, regularization)
        return cls(tuple(patches.shape), transform, label, xf, alpha, regularization)

    def _check_patches(self, patches: Tensor) -> None:
        if tuple(patches.shape) != self._shape:
            raise ValueError("patch shape and batch order must match the trained model")
        if patches.device != self._xf.re.device or patches.dtype != self._xf.re.dtype:
            raise ValueError("patch dtype and device must match the trained model")

    def update(self, aligned_patches: Tensor, learning_rate: float = 0.25,
               mask: Tensor | None = None) -> LinearDCF:
        """Update both spectra separately. A boolean [batch] mask can freeze selected tracks."""
        self._check_patches(aligned_patches)
        if not math.isfinite(learning_rate) or not 0 <= learning_rate <= 1:
            raise ValueError("learning_rate must lie in [0, 1]")
        if mask is not None and (mask.shape != (self._shape[0],)
                                 or mask.dtype != torch.bool or mask.device != aligned_patches.device):
            raise ValueError("mask must be boolean [batch] on the patch device")
        if learning_rate == 0 or self._shape[0] == 0:
            return self
        xf, alpha = _training_sample(aligned_patches, self._transform, self._label, self.regularization)

        def blend(old: Tensor, new: Tensor) -> Tensor:
            mixed = new if learning_rate == 1 else old * (1 - learning_rate) + new * learning_rate
            return mixed if mask is None else torch.where(mask[:, None, None], mixed, old)

        xf = _Spectrum(blend(self._xf.re, xf.re), blend(self._xf.im, xf.im))
        alpha = _Spectrum(blend(self._alpha.re, alpha.re), blend(self._alpha.im, alpha.im))
        return LinearDCF(self._shape, self._transform, self._label, xf, alpha, self.regularization)

    def localize(self, patches: Tensor, subpixel: bool = True) -> Localization:
        """Locate each target without changing its model. Ties select the first row-major peak."""
        self._check_patches(patches)
        batch, height, width = self._shape
        if batch == 0:
            return Localization(patches.new_empty((0, 2)), patches.new_empty((0,)), patches.new_empty(self._shape))
        z = self._transform.forward(patches)
        # z * conj(appearance), followed by multiplication by the learned coefficients.
        real = z.re * self._xf.re + z.im * self._xf.im
        imag = z.im * self._xf.re - z.re * self._xf.im
        spectrum = _Spectrum(self._alpha.re * real - self._alpha.im * imag,
                             self._alpha.re * imag + self._alpha.im * real)
        response = self._transform.inverse_real(spectrum)
        flat = response.reshape(batch, -1)
        peak, index = flat.max(dim=1)
        x = index.remainder(width)
        y = index // width
        dx, dy = (x - width // 2).to(patches.dtype), (y - height // 2).to(patches.dtype)
        if subpixel:
            dx = dx + _peak_offset(flat, index, peak, 1, (x > 0) & (x < width - 1))
            dy = dy + _peak_offset(flat, index, peak, width, (y > 0) & (y < height - 1))
        return Localization(torch.stack((dx, dy), dim=1), peak, response)
