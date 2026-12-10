# RidgeOps

RidgeOps is a native accelerator library for batched linear correlation tracking and rolling multi-target ridge regression. C and C++ applications pass contiguous device buffers through a [shared C header](include/ridgeops/ridgeops.h). Link the backend for the device that owns those buffers. The compiled libraries run independently of Python and PyTorch.

| Backend | Implementation | Verification |
| --- | --- | --- |
| CUDA | CUDA C++ kernels, batched cuFFT and CUDA linear algebra libraries | Built and exercised on an RTX 4090 |
| CANN | AscendCL host code and Ascend C device kernels, float32 | Experimental. SDK build and validation on Ascend hardware pending |

## Build for NVIDIA

Install CMake 3.22 or newer, the CUDA Toolkit and a supported host compiler. These commands target an RTX 4090 (compute capability 8.9). Adjust `CMAKE_CUDA_ARCHITECTURES` for your deployment.

```sh
cmake -S . -B build/cuda -DRIDGEOPS_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --output-on-failure
cmake --install build/cuda --config Release --prefix build/install
```

Link your application against `ridgeops_cuda`. The install step places the public header in `include/ridgeops` and the shared library in the platform library or binary directory. Keep the CUDA runtime, cuFFT, cuBLAS and cuSOLVER libraries available to the loader.

## Build for Ascend

On a Linux host with the CANN developer toolkit and Ascend C compiler installed, source the toolkit environment and set the SoC to the installed device. The example below uses Ascend 910B1:

```sh
cmake -S . -B build/cann -DRIDGEOPS_BACKEND=CANN -DSOC_VERSION=Ascend910B1 -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" -DCMAKE_BUILD_TYPE=Release
cmake --build build/cann --parallel
ctest --test-dir build/cann --output-on-failure
cmake --install build/cann --prefix build/install-cann
```

Link against `ridgeops_cann`, initialize AscendCL and pass an explicit `aclrtStream`. This backend uses a separable DFT for small patches and float32 elimination for the regression solve. Its Ascend C kernels are built by the toolkit's `ascendc_library` macro. The [same C test](tests/native/smoke.c) exercises the CANN library when this backend is selected. [CANN kernel build and launch guide](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/appendix/kernel_direct_call_from_sample.md)

## Use the native operators

For tracking, create one handle per batch geometry. Call `ro_dcf_update` with aligned patches to initialize it. Use `ro_dcf_localize` to get a response map, a peak score and a displacement in pixels for each target. Once the caller has aligned the new patches, an update with rate 0.25 reproduces the legacy learning rate. An optional device mask freezes individual targets during an occlusion.

```c
#include <ridgeops/ridgeops.h>

/* first and next each point to batch * 128 * 64 float32 values on the device.
   response has that same shape. peak has batch values and xy has 2 * batch. */
ro_status track_pair(void* stream, int batch, const float* first, const float* next,
                     float* response, float* peak, float* xy) {
    ro_dcf* model = 0;
    ro_status status = ro_dcf_create(&model, batch, 128, 64, 1e-4f, stream);
    if (status != RO_OK) return status;
    status = ro_dcf_update(model, first, 1.0f, 0);
    if (status == RO_OK)
        status = ro_dcf_localize(model, next, 1, response, peak, xy);
    ro_status cleanup = ro_dcf_destroy(model);
    return status == RO_OK ? cleanup : status;
}
```

The CUDA port retains the legacy contiguous spectrum per target, the 2D `cufftPlanMany` batch, centered Gaussian training target, linear correlation, and separate updates of the appearance and coefficient spectra. Peak extraction stays on the device. Responses use a normalized inverse transform. Multiply scores by the patch area to recover the archived cuFFT amplitude convention. `ro_extract_bgr` crops grayscale patches from a BGR frame with replicated borders.

For regression, call `ro_ridge` with `X[rows,features]` and `Y[rows,targets]`. Each fit shares its design matrix across targets. Set `window=rows` for a static fit, or supply a shorter window for a rolling fit. An output panel with `n = rows-window+1` windows has coefficients of shape `[n,features,targets]` and intercepts of shape `[n,targets]`. All observations must be finite and aligned. The intercept is optional and unpenalized. The regularizer is applied to the summed squared error. Zero penalty requests ordinary least squares and requires numerical full column rank. Return codes distinguish invalid arguments, numerical errors and backend failures.

The CUDA solver accumulates shared window statistics in double precision for both float32 and float64 inputs. It rebuilds the first window in each group of 32 with cuBLAS, adds and removes outer products for subsequent windows, and factors the regularized Gram matrices with batched cuSOLVER Cholesky. Each window shares one factorization across all target columns.

The caller creates the device context and stream, supplies output buffers, and owns their lifetime. Calls complete synchronously on the supplied stream. A standalone [C application](tests/native/smoke.c) allocates device memory, crops an image, trains a filter, recovers a known displacement and fits two rolling regressions.

## Python reference and numerical checks

The [Python reference](docs/python-reference.md) remains available through the existing `ridgeops` package. Its historical benchmark numbers measure the PyTorch implementation. The optional [parity suite](tests/native/parity.py) passes device pointers to the C library and compares its outputs with the CPU reference. With the reference package installed, run the CUDA suite against the shared library from your build:

```powershell
python tests/native/parity.py --device cuda --library build/cuda/Release/ridgeops_cuda.dll
```

For a single-configuration Linux build use `build/cuda/libridgeops_cuda.so`. CTest only requires the native toolchain and hardware.
