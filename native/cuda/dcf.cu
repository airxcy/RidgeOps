#include "ridgeops/ridgeops.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <cuComplex.h>

#include <climits>
#include <cmath>
#include <memory>
#include <new>

// One contiguous complex spectrum per tracked object, as in the original TX1
// implementation. A single C2C plan handles both training and localization.
struct ro_dcf {
    int batch, height, width, area, count;
    float alpha;
    cudaStream_t stream;
    bool initialized = false;
    cufftHandle plan = 0;
    cufftComplex* work = nullptr;
    cufftComplex* label = nullptr;
    cufftComplex* appearance = nullptr;
    cufftComplex* coefficients = nullptr;

    ~ro_dcf() {
        if (plan) cufftDestroy(plan);
        if (work) cudaFree(work);
        if (label) cudaFree(label);
        if (appearance) cudaFree(appearance);
        if (coefficients) cudaFree(coefficients);
    }
};

namespace {
constexpr int threads = 256;

bool valid_shape(int batch, int height, int width) {
    // The int dimensions and distances below target the 32-bit cuFFT plan API.
    return batch > 0 && height > 0 && width > 0 && height <= INT_MAX / width
        && batch <= INT_MAX / (height * width);
}

int blocks_for(int count) {
    return 1 + (count - 1) / threads;
}

__device__ int linear_index() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void gaussian_labels(cufftComplex* out, int count, int height, int width) {
    const int i = linear_index();
    if (i >= count) return;
    const int cy = height / 2, cx = width / 2;
    const float dx = float(i % width - cx) / max(cx, 1);
    const float dy = float(i / width % height - cy) / max(cy, 1);
    out[i] = make_cuFloatComplex(expf(-3.0f * (dx * dx + dy * dy)), 0.0f);
}

__global__ void real_to_complex(const float* patches, cufftComplex* out, int count) {
    const int i = linear_index();
    if (i < count) out[i] = make_cuFloatComplex(patches[i], 0.0f);
}

__device__ cufftComplex blend(cufftComplex old, cufftComplex sample, float rate) {
    return make_cuFloatComplex((1.0f - rate) * old.x + rate * sample.x,
                               (1.0f - rate) * old.y + rate * sample.y);
}

// Port of linearK(x,x), _trainK and updateMdl: the two model spectra have
// independent exponential averages, even when they use the same learning rate.
__global__ void train(const cufftComplex* spectrum, const cufftComplex* label,
                      cufftComplex* appearance, cufftComplex* coefficients,
                      float lambda, float rate, const uint8_t* mask, int count, int area) {
    const int i = linear_index();
    if (i >= count || (mask && !mask[i / area])) return;
    const cufftComplex sample = spectrum[i];
    const float divisor = sample.x * sample.x + sample.y * sample.y + lambda;
    const cufftComplex y = label[i % area];
    const cufftComplex weight = make_cuFloatComplex(y.x / divisor, y.y / divisor);
    if (rate == 1.0f) {
        appearance[i] = sample;
        coefficients[i] = weight;
    } else {
        appearance[i] = blend(appearance[i], sample, rate);
        coefficients[i] = blend(coefficients[i], weight, rate);
    }
}

__global__ void detect(cufftComplex* work, const cufftComplex* appearance,
                       const cufftComplex* coefficients, int count) {
    const int i = linear_index();
    if (i < count) {
        const cufftComplex correlation = cuCmulf(work[i], cuConjf(appearance[i]));
        work[i] = cuCmulf(coefficients[i], correlation);
    }
}

__global__ void normalize_response(const cufftComplex* work, float* response, int count, int area) {
    const int i = linear_index();
    if (i < count) response[i] = work[i].x / float(area);
}

__device__ float subpixel_offset(float left, float peak, float right) {
    const float curvature = (peak - left) + (peak - right);
    return curvature > 0 ? 0.5f * (right - left) / curvature : 0.0f;
}

// Each block searches a full response map on the device. For tied maxima the
// earliest row-major index wins, matching the original max_element behavior.
__global__ void locate_peaks(const float* response, int height, int width,
                             bool subpixel, float* peaks, float* xy) {
    __shared__ int indices[threads];
    __shared__ float values[threads];
    const int lane = threadIdx.x;
    const int area = height * width;
    const float* map = response + size_t(blockIdx.x) * area;
    int best = 0;
    float value = map[0];
    for (int64_t i = lane; i < area; i += threads) {
        if (map[i] > value) {
            best = static_cast<int>(i);
            value = map[i];
        }
    }
    indices[lane] = best;
    values[lane] = value;
    __syncthreads();
    for (int step = threads / 2; step != 0; step /= 2) {
        if (lane < step) {
            const int other = lane + step;
            if (values[other] > values[lane] ||
                (values[other] == values[lane] && indices[other] < indices[lane])) {
                values[lane] = values[other];
                indices[lane] = indices[other];
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        const int pos = indices[0], x = pos % width, y = pos / width;
        float dx = float(x - width / 2), dy = float(y - height / 2);
        if (subpixel && x > 0 && x < width - 1)
            dx += subpixel_offset(map[pos - 1], values[0], map[pos + 1]);
        if (subpixel && y > 0 && y < height - 1)
            dy += subpixel_offset(map[pos - width], values[0], map[pos + width]);
        peaks[blockIdx.x] = values[0];
        xy[size_t(blockIdx.x) * 2] = dx;
        xy[size_t(blockIdx.x) * 2 + 1] = dy;
    }
}

__device__ int clamp_pixel(int origin, int offset, int extent) {
    const int64_t pixel = int64_t(origin) + offset;
    return pixel < 0 ? 0 : (pixel >= extent ? extent - 1 : static_cast<int>(pixel));
}

__global__ void crop_bgr(const uint8_t* frame, int height, int width, const int32_t* origins,
                         int patch_h, int patch_w, float* patches, int count) {
    const int i = linear_index();
    if (i >= count) return;
    const size_t track = i / (patch_h * patch_w);
    const int x = clamp_pixel(origins[2 * track], i % patch_w, width);
    const int y = clamp_pixel(origins[2 * track + 1], i / patch_w % patch_h, height);
    const uint8_t* pixel = frame + (size_t(y) * width + x) * 3;
    patches[i] = (0.2989f * pixel[2] + 0.5870f * pixel[1] + 0.1140f * pixel[0]) / 255.0f;
}

bool forward(ro_dcf* m, const float* patches) {
    real_to_complex<<<blocks_for(m->count), threads, 0, m->stream>>>(patches, m->work, m->count);
    return cudaGetLastError() == cudaSuccess &&
           cufftExecC2C(m->plan, m->work, m->work, CUFFT_FORWARD) == CUFFT_SUCCESS;
}

ro_status finish(cudaStream_t stream, bool queued) {
    // Wait even on an enqueue error: earlier kernels can still reference caller buffers.
    const auto status = cudaStreamSynchronize(stream);
    return queued && status == cudaSuccess ? RO_OK : RO_BACKEND_ERROR;
}
} // namespace

ro_status ro_extract_bgr(const uint8_t* frame, int height, int width, const int32_t* origins,
                         int batch, int patch_h, int patch_w, float* patches, void* stream) {
    if (!frame || !origins || !patches || height <= 0 || width <= 0 ||
        !valid_shape(batch, patch_h, patch_w)) return RO_INVALID_ARGUMENT;
    const int count = batch * (patch_h * patch_w);
    const auto queue = static_cast<cudaStream_t>(stream);
    crop_bgr<<<blocks_for(count), threads, 0, queue>>>(frame, height, width, origins,
                                                        patch_h, patch_w, patches, count);
    return finish(queue, cudaGetLastError() == cudaSuccess);
}

ro_status ro_dcf_create(ro_dcf** out, int batch, int height, int width, float alpha, void* stream) {
    if (!out) return RO_INVALID_ARGUMENT;
    *out = nullptr;
    if (!valid_shape(batch, height, width) || !std::isfinite(alpha) || alpha <= 0)
        return RO_INVALID_ARGUMENT;
    std::unique_ptr<ro_dcf> m(new (std::nothrow) ro_dcf{});
    if (!m) return RO_BACKEND_ERROR;
    m->batch = batch;
    m->height = height;
    m->width = width;
    m->area = height * width;
    m->count = batch * m->area;
    m->alpha = alpha;
    m->stream = static_cast<cudaStream_t>(stream);
    const size_t patch_bytes = size_t(m->area) * sizeof(cufftComplex);
    const size_t batch_bytes = size_t(batch) * patch_bytes;
    if (cudaMalloc(&m->work, batch_bytes) != cudaSuccess ||
        cudaMalloc(&m->appearance, batch_bytes) != cudaSuccess ||
        cudaMalloc(&m->coefficients, batch_bytes) != cudaSuccess ||
        cudaMalloc(&m->label, patch_bytes) != cudaSuccess) return RO_BACKEND_ERROR;
    int shape[] = {height, width};
    if (cufftPlanMany(&m->plan, 2, shape, nullptr, 1, m->area, nullptr, 1, m->area,
                      CUFFT_C2C, batch) != CUFFT_SUCCESS ||
        cufftSetStream(m->plan, m->stream) != CUFFT_SUCCESS) return RO_BACKEND_ERROR;

    // Reuse the object's batched plan for the one-time Gaussian transform;
    // only one copy of its spectrum is needed after initialization.
    gaussian_labels<<<blocks_for(m->count), threads, 0, m->stream>>>(m->work, m->count, height, width);
    const bool queued = cudaGetLastError() == cudaSuccess &&
        cufftExecC2C(m->plan, m->work, m->work, CUFFT_FORWARD) == CUFFT_SUCCESS &&
        cudaMemcpyAsync(m->label, m->work, patch_bytes, cudaMemcpyDeviceToDevice, m->stream) == cudaSuccess;
    const ro_status status = finish(m->stream, queued);
    if (status == RO_OK) *out = m.release();
    return status;
}

ro_status ro_dcf_update(ro_dcf* m, const float* patches, float rate, const uint8_t* mask) {
    if (!m || !patches || !std::isfinite(rate) || rate < 0 || rate > 1 ||
        (!m->initialized && (rate != 1 || mask))) return RO_INVALID_ARGUMENT;
    if (rate == 0) return finish(m->stream, true);
    if (!forward(m, patches)) return finish(m->stream, false);
    train<<<blocks_for(m->count), threads, 0, m->stream>>>(m->work, m->label, m->appearance,
        m->coefficients, m->alpha, rate, mask, m->count, m->area);
    const ro_status status = finish(m->stream, cudaGetLastError() == cudaSuccess);
    m->initialized = status == RO_OK;
    return status;
}

ro_status ro_dcf_localize(ro_dcf* m, const float* patches, int subpixel,
                          float* response, float* peak, float* displacement_xy) {
    if (!m || !m->initialized || !patches || !response || !peak || !displacement_xy ||
        (subpixel != 0 && subpixel != 1)) return RO_INVALID_ARGUMENT;
    if (!forward(m, patches)) return finish(m->stream, false);
    const int blocks = blocks_for(m->count);
    detect<<<blocks, threads, 0, m->stream>>>(m->work, m->appearance, m->coefficients, m->count);
    if (cudaGetLastError() != cudaSuccess ||
        cufftExecC2C(m->plan, m->work, m->work, CUFFT_INVERSE) != CUFFT_SUCCESS)
        return finish(m->stream, false);
    normalize_response<<<blocks, threads, 0, m->stream>>>(m->work, response, m->count, m->area);
    if (cudaGetLastError() != cudaSuccess) return finish(m->stream, false);
    locate_peaks<<<m->batch, threads, 0, m->stream>>>(response, m->height, m->width,
                                                      subpixel != 0, peak, displacement_xy);
    return finish(m->stream, cudaGetLastError() == cudaSuccess);
}

ro_status ro_dcf_destroy(ro_dcf* m) {
    if (!m) return RO_OK;
    const ro_status status = finish(m->stream, true);
    delete m;
    return status;
}
