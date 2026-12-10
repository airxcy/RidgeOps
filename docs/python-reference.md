# RidgeOps Python reference

The [Python reference](../ridgeops/python/ridgeops) fits ridge regression and linear discriminative correlation filters on device tensors. It preserves the original Python API and supplies a CPU comparison for the native C ABI. All benchmark figures on this page refer to the PyTorch implementation. [Native library](../README.md)

## Install

Use Python 3.10 or later and a PyTorch build compatible with your machine. For NVIDIA, select a CUDA build from the [PyTorch installation page](https://pytorch.org/get-started/locally/). From the project directory, with the intended environment active, run:

```console
python -m pip install -e ".[test]"
```

For Ascend, first install the driver, CANN, and the matching torch and torch-npu versions on a supported Linux host. One published combination is CANN 9.2.0, torch 2.14.0 and torch-npu 2.14.0. Use the release's hardware and Python compatibility tables. Enable the installed CANN environment in the shell before starting Python. [Ascend compatibility table](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

## Rolling factor exposures

Supply an aligned, finite panel. Each row of `X` contains a day's factor returns, and the matching row of `Y` contains the returns for all assets. Every asset uses the same dates, uniform observation weights and penalty. Group assets that share an observation mask or align the data before calling. Intercepts are fitted separately and excluded from the penalty. The objective uses the **sum** of squared residuals plus `alpha` times the sum of squared slope coefficients.

```python
import torch
from ridgeops import resolve_device, ridge_fit, rolling_ridge

device = resolve_device("cuda")  # use "npu:0" on Ascend
X = torch.randn(260, 20, device=device)
Y = torch.randn(260, 3000, device=device)
B, intercept = ridge_fit(X[:252], Y[:252], alpha=1.0)
next_day = X[252] @ B + intercept

coefficients, intercepts = rolling_ridge(X, Y, window=252, alpha=1.0)
# coefficients[i] has shape [20,3000] and uses rows i through i+251.
# 260 observations produce 9 complete windows and intercepts of shape [9,3000].
```

`alpha=0` requests ordinary least squares for a numerically full-column-rank design. Positive penalties support correlated or redundant predictors. The rolling path shares work across target columns and adjacent windows. All output tensors reside on the input device. Materializing every coefficient requires storage proportional to windows × factors × targets. For a long backtest, process chunks with a window-minus-one row overlap.

## Tracking from BGR frames

The migrated core consumes independent single-channel search patches. For a BGR `uint8` frame with shape `[height,width,3]`, the crop helper reproduces the original grayscale weights and replicates edge pixels. Coordinates are top-left `(x,y)`, and the default patch size is 128 rows by 64 columns.

```python
import torch
from ridgeops import LinearDCF, extract_bgr_patches

# first_frame and next_frame are uint8 BGR tensors on the selected device.
origins = torch.tensor([[30, 50], [190, 80]], device=first_frame.device)
model = LinearDCF.fit(extract_bgr_patches(first_frame, origins))
found = model.localize(extract_bgr_patches(next_frame, origins))
next_origins = origins + found.displacement.round().to(origins.dtype)
aligned = extract_bgr_patches(next_frame, next_origins)
model = model.update(aligned, learning_rate=0.25)
```

`found.displacement` holds `(dx,dy)` per patch. The filter learns a centered Gaussian target using linear correlation. It updates the appearance spectrum and dual coefficients separately. Localization uses a normalized inverse transform, so multiplying a response by the patch area recovers the legacy cuFFT score scale. The caller controls track identity, initialization by a detector, reassociation and the decision to update after an occlusion.

CPU and CUDA use batched real FFTs and a Cholesky solver. The NPU implementation uses float32 real-valued matrix multiplications for a separable DFT and symmetric elimination for the regression solve. The DFT costs O(HW(H+W)) operations per crop and is intended for small patches. Ridge input and solver status checks synchronize scalar flags with the host. Inputs, models, coefficients and response maps stay on the chosen device.

The implementation was reconstructed from the archived `MOT_KCF_GPU/src/PD/Tracking/kcftracker.cpp` and `kcftracker.cu` in the knowledge project's `data/kcf_tx1_impl_code/` snapshot. Only the numerical tracking path and patch extraction are migrated. The original Caffe application, models, buffers and detector association are outside the library.

## Verify and time a workload

The tests select a backend explicitly and use independent numerical references. In an activated PowerShell environment:

```powershell
$env:RIDGEOPS_DEVICE = "cpu"
python -m unittest discover -s tests -v
$env:RIDGEOPS_DEVICE = "cuda"
python -m unittest discover -s tests -v
python -m ridgeops.bench --device cuda --days 272 --window 252 --factors 20 --assets 3000
```

On a configured Ascend host, use the following command with a torch-npu version that supports strict CPU fallback control:

```sh
TORCH_NPU_FALLBACK_CPU_DISABLE=1 RIDGEOPS_DEVICE=npu:0 python -m unittest discover -s tests -v
TORCH_NPU_FALLBACK_CPU_DISABLE=1 python -m ridgeops.bench --device npu:0
```

The benchmark reports synchronized wall time on a deterministic, device-resident float32 panel and compares coefficients against individual per-window refits. Timing includes result materialization. Data generation and host transfers occur outside the measured region. Use `--device cpu` for a CPU comparison on the same input.

Tested locally on 2026-12-10 with Windows, Python 3.14.3, torch 2.14.1+cu130 and an RTX 4090 (driver 610.88). On a synthetic 272-day panel with 252-day windows, 20 factors and 3,000 targets, five warmed repetitions gave these median times for all 21 fits:

| Device | Individual refits | Rolling | Maximum absolute slope difference vs. refits |
| --- | ---: | ---: | ---: |
| CPU, 4 PyTorch threads | 35.91 ms | 5.73 ms | 7.76e-6 |
| RTX 4090 | 23.01 ms | 1.45 ms | 3.71e-6 |

The regression tests also compare with a float64 augmented least-squares reference. The DCF tests compare with an explicit regression over circularly shifted samples. CPU and CUDA were exercised on this machine. Ascend hardware validation is pending. On a supported host, enable [strict TorchNPU fallback checking](https://www.hiascend.com/document/detail/en/Pytorch/2620/apiref/ENV/docs/en/api/environment_variable/op_execution/TORCH_NPU_FALLBACK_CPU_DISABLE.md) as shown above.
