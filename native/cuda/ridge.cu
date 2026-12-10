#include "ridgeops/ridgeops.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {

constexpr int threads = 256;
constexpr int windows_per_block = 32;
constexpr int invalid_input = 1, unstable_solve = 2;

int grid(size_t elements) {
    return static_cast<int>(std::min<size_t>((elements - 1) / threads + 1, 65535));
}

bool fits(size_t a, size_t b, size_t c, size_t element_bytes) {
    const size_t limit = std::numeric_limits<size_t>::max() / element_bytes;
    return a <= limit / b && a * b <= limit / c;
}

template <class T>
struct Buffer {
    T* ptr = nullptr;
    bool allocate(size_t n) { return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess; }
    ~Buffer() { if (ptr) cudaFree(ptr); }
};

struct Handles {
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    ~Handles() {
        if (solver) cusolverDnDestroy(solver);
        if (blas) cublasDestroy(blas);
    }
};

template <class T>
__global__ void check_finite(const T* data, size_t n, int* flags) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += size_t(gridDim.x) * blockDim.x) {
        if (!isfinite(data[i])) atomicOr(flags, invalid_input);
    }
}

template <class T>
__device__ double column_value(const T* x, const T* y, int row, int col, int p, int k) {
    return col < p ? double(x[size_t(row) * p + col])
                   : double(y[size_t(row) * k + col - p]);
}

template <class T>
__global__ void compute_origin(const T* x, const T* y, int p, int k, int window,
                               bool center, double* origin) {
    const int d = p + k;
    for (size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         col < size_t(d); col += size_t(gridDim.x) * blockDim.x) {
        if (!center) { origin[col] = 0.0; continue; }
        // Differences preserve small variations when the observations have a large offset.
        const double anchor = column_value(x, y, 0, static_cast<int>(col), p, k);
        double sum = 0.0;
        for (int i = 0; i < window; ++i)
            sum += column_value(x, y, i, static_cast<int>(col), p, k) - anchor;
        origin[col] = anchor + sum / window;
    }
}

template <class T>
__global__ void pack_rows(const T* x, const T* y, int p, int k, int rows,
                          const double* origin, double* packed) {
    const int d = p + k;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(rows) * d; i += size_t(gridDim.x) * blockDim.x) {
        const int col = static_cast<int>(i % d);
        packed[i] = column_value(x, y, static_cast<int>(i / d), col, p, k) - origin[col];
    }
}

__global__ void rolling_means(const double* packed, int d, int window, int batch,
                              double* means) {
    for (size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         col < size_t(d); col += size_t(gridDim.x) * blockDim.x) {
        double sum = 0.0;
        for (int i = 0; i < window; ++i) sum += packed[size_t(i) * d + col];
        for (int w = 0; w < batch; ++w) {
            means[size_t(w) * d + col] = sum / window;
            if (w + 1 < batch)
                sum += packed[size_t(w + window) * d + col] - packed[size_t(w) * d + col];
        }
    }
}

__global__ void rolling_moments(const double* packed, const double* first, const double* means,
                                int p, int k, int window, int batch, double alpha,
                                bool center, double* gram, double* rhs) {
    const int d = p + k;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(p) * d; i += size_t(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(i / d), col = static_cast<int>(i % d);
        double moment = first[i];
        for (int w = 0; w < batch; ++w) {
            double value = moment;
            if (center) {
                const double* mean = means + size_t(w) * d;
                value -= mean[row] * mean[col] * window;
            }
            if (col < p)
                gram[(size_t(w) * p + row) * p + col] = value + (row == col ? alpha : 0.0);
            else
                rhs[(size_t(w) * p + row) * k + col - p] = value;
            if (w + 1 < batch) {
                const double* add = packed + size_t(w + window) * d;
                const double* remove = packed + size_t(w) * d;
                moment += add[row] * add[col] - remove[row] * remove[col];
            }
        }
    }
}

__global__ void prepare_solve(double* gram, double* rhs, int p, int k, int batch,
                              double epsilon, double** matrices, double** solutions, double* cutoffs) {
    int w = threadIdx.x;
    if (w >= batch) return;
    matrices[w] = gram + size_t(w) * p * p;
    solutions[w] = rhs + size_t(w) * p * k;
    double max_diagonal = 0.0;
    for (int j = 0; j < p; ++j)
        max_diagonal = fmax(max_diagonal, matrices[w][size_t(j) * p + j]);
    cutoffs[w] = epsilon * p * max_diagonal;
}

__global__ void check_factor(const double* gram, const int* info, const double* cutoffs,
                             int batch, int p, int* flags) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(batch) * p; i += size_t(gridDim.x) * blockDim.x) {
        const double diag = gram[i * p + i % p];
        if (info[i / p] != 0 || !isfinite(diag) || !(diag * diag > cutoffs[i / p]))
            atomicOr(flags, unstable_solve);
    }
}

template <class T>
__global__ void write_results(const double* rhs, const double* origin, const double* means,
                              int p, int k, int batch, bool center, T* slopes, T* offsets, int* flags) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(batch) * k; i += size_t(gridDim.x) * blockDim.x) {
        const size_t w = i / k, col = i % k;
        const double* mean = means + w * (p + k);
        double b = center ? origin[p + col] + mean[p + col] : 0.0;
        for (int j = 0; j < p; ++j) {
            const size_t index = (w * p + j) * k + col;
            const T slope = static_cast<T>(rhs[index]);
            slopes[index] = slope;
            if (!isfinite(slope)) atomicOr(flags, unstable_solve);
            // Use the returned coefficients for the intercept, keeping predictions
            // centered even if large means amplify rounding in a float output.
            if (center) b -= (origin[j] + mean[j]) * double(slope);
        }
        offsets[i] = static_cast<T>(b);
        if (!isfinite(offsets[i])) atomicOr(flags, unstable_solve);
    }
}

ro_status read_flags(const int* flags, cudaStream_t stream) {
    int value = 0;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&value, flags, sizeof(value), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return RO_BACKEND_ERROR;
    if (value & invalid_input) return RO_INVALID_ARGUMENT;
    return value & unstable_solve ? RO_NUMERICAL_ERROR : RO_OK;
}

template <class T>
ro_status solve(const T* x, const T* y, int rows, int p, int k, int window, double alpha,
                bool center, T* slopes, T* offsets, cudaStream_t stream) {
    const int windows = rows - window + 1;
    const int batch = std::min(windows, windows_per_block);
    const int d = p + k;
    if (!fits(rows, p, 1, sizeof(T)) || !fits(rows, k, 1, sizeof(T)) ||
        !fits(windows, p, k, sizeof(T)) || !fits(batch, p, d, sizeof(double)) ||
        !fits(window + (batch - 1), d, 1, sizeof(double))) return RO_INVALID_ARGUMENT;

    Buffer<int> flags;
    if (!flags.allocate(1) || cudaMemsetAsync(flags.ptr, 0, sizeof(int), stream) != cudaSuccess)
        return RO_BACKEND_ERROR;
    check_finite<<<grid(size_t(rows) * p), threads, 0, stream>>>(x, size_t(rows) * p, flags.ptr);
    check_finite<<<grid(size_t(rows) * k), threads, 0, stream>>>(y, size_t(rows) * k, flags.ptr);
    const ro_status input_status = read_flags(flags.ptr, stream);
    if (input_status != RO_OK) return input_status;
    if (alpha == 0 && window - int(center) < p) return RO_NUMERICAL_ERROR;
    if (window == 1 && center) {
        if (cudaMemsetAsync(slopes, 0, size_t(windows) * p * k * sizeof(T), stream) != cudaSuccess ||
            cudaMemcpyAsync(offsets, y, size_t(rows) * k * sizeof(T), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return RO_BACKEND_ERROR;
        return RO_OK;
    }

    Handles handles;
    Buffer<double> origin, packed, means, first, gram, rhs, cutoffs;
    Buffer<double*> matrices, solutions;
    Buffer<int> info;
    if (cublasCreate(&handles.blas) != CUBLAS_STATUS_SUCCESS ||
        cusolverDnCreate(&handles.solver) != CUSOLVER_STATUS_SUCCESS ||
        cublasSetStream(handles.blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cusolverDnSetStream(handles.solver, stream) != CUSOLVER_STATUS_SUCCESS ||
        !origin.allocate(d) || !packed.allocate(size_t(window + (batch - 1)) * d) ||
        !means.allocate(size_t(batch) * d) || !first.allocate(size_t(p) * d) ||
        !gram.allocate(size_t(batch) * p * p) || !rhs.allocate(size_t(batch) * p * k) ||
        !cutoffs.allocate(batch) || !matrices.allocate(batch) || !solutions.allocate(batch) ||
        !info.allocate(batch)) return RO_BACKEND_ERROR;

    const double one = 1.0, zero = 0.0;
    const double epsilon = alpha == 0 ? std::numeric_limits<T>::epsilon() : 0.0;
    for (int start = 0; start < windows;) {
        const int count = std::min(batch, windows - start);
        const int n = window + (count - 1);
        const T* block_x = x + size_t(start) * p;
        const T* block_y = y + size_t(start) * k;
        compute_origin<<<grid(d), threads, 0, stream>>>(block_x, block_y, p, k, window, center, origin.ptr);
        pack_rows<<<grid(size_t(n) * d), threads, 0, stream>>>(block_x, block_y, p, k, n, origin.ptr, packed.ptr);
        if (center) rolling_means<<<grid(d), threads, 0, stream>>>(packed.ptr, d, window, count, means.ptr);

        // Row-major [X|Y] is the column-major transpose. Multiply the first
        // window once. Subsequent windows replace the two affected outer products.
        if (cudaGetLastError() != cudaSuccess ||
            cublasDgemm(handles.blas, CUBLAS_OP_N, CUBLAS_OP_T, d, p, window,
                        &one, packed.ptr, d, packed.ptr, d, &zero, first.ptr, d) != CUBLAS_STATUS_SUCCESS)
            return RO_BACKEND_ERROR;
        rolling_moments<<<grid(size_t(p) * d), threads, 0, stream>>>(
            packed.ptr, first.ptr, means.ptr, p, k, window, count, alpha, center, gram.ptr, rhs.ptr);
        prepare_solve<<<1, batch, 0, stream>>>(gram.ptr, rhs.ptr, p, k, count, epsilon,
                                              matrices.ptr, solutions.ptr, cutoffs.ptr);
        if (cudaGetLastError() != cudaSuccess ||
            cusolverDnDpotrfBatched(handles.solver, CUBLAS_FILL_MODE_LOWER, p, matrices.ptr,
                                    p, info.ptr, count) != CUSOLVER_STATUS_SUCCESS) return RO_BACKEND_ERROR;
        check_factor<<<grid(size_t(count) * p), threads, 0, stream>>>(gram.ptr, info.ptr, cutoffs.ptr, count, p, flags.ptr);
        // RHS is column-major [targets, features]. Right-solves apply L^-T, then L^-1.
        for (auto op : {CUBLAS_OP_T, CUBLAS_OP_N}) {
            if (cublasDtrsmBatched(handles.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, op,
                                   CUBLAS_DIAG_NON_UNIT, k, p, &one, matrices.ptr, p, solutions.ptr,
                                   k, count) != CUBLAS_STATUS_SUCCESS) return RO_BACKEND_ERROR;
        }
        write_results<<<grid(size_t(count) * k), threads, 0, stream>>>(
            rhs.ptr, origin.ptr, means.ptr, p, k, count, center, slopes + size_t(start) * p * k,
            offsets + size_t(start) * k, flags.ptr);
        if (cudaGetLastError() != cudaSuccess) return RO_BACKEND_ERROR;
        start += count;
    }
    return read_flags(flags.ptr, stream);
}

}  // namespace

extern "C" ro_status ro_ridge(const void* x, const void* y, int rows, int p, int k, int window,
                              double alpha, int fit_intercept, ro_dtype dtype, void* slopes,
                              void* offsets, void* stream) {
    if (!x || !y || !slopes || !offsets || rows < 1 || p < 1 || k < 1 || p > INT_MAX - k ||
        window < 1 || window > rows || !std::isfinite(alpha) || alpha < 0 ||
        (fit_intercept != 0 && fit_intercept != 1)) return RO_INVALID_ARGUMENT;
    const auto queue = static_cast<cudaStream_t>(stream);
    if (dtype == RO_F32)
        return solve(static_cast<const float*>(x), static_cast<const float*>(y), rows, p, k, window,
                     alpha, fit_intercept != 0, static_cast<float*>(slopes), static_cast<float*>(offsets), queue);
    if (dtype == RO_F64)
        return solve(static_cast<const double*>(x), static_cast<const double*>(y), rows, p, k, window,
                     alpha, fit_intercept != 0, static_cast<double*>(slopes), static_cast<double*>(offsets), queue);
    return RO_UNSUPPORTED;
}
