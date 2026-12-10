#include "kernel_common.h"

// A separable complex DFT. Twiddles are interleaved {cos,sin} for one period.
// Each output position is assigned to exactly one core, including odd sizes.
extern "C" __global__ __aicore__ void ro_dft(GM_ADDR source, GM_ADDR output, GM_ADDR basis,
                                             int batch, int h, int w, int vertical, int inverse,
                                             int real_input, int real_output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto src = reinterpret_cast<__gm__ float *>(source);
    auto dst = reinterpret_cast<__gm__ float *>(output);
    auto twiddle = reinterpret_cast<__gm__ float *>(basis);
    int64_t area = int64_t(h) * w, count = int64_t(batch) * area;
    int64_t length = vertical ? h : w;
    int64_t stride = vertical ? w : 1;
    for (int64_t start = core_id() * 16; start < count; start += core_count() * 16) {
        for (int j = 0; j < 16 && start + j < count; ++j) {
            int64_t i = start + j;
            int64_t freq = vertical ? i % area / w : i % w;
            int64_t src_idx = i - freq * stride;
            int64_t angle = 0;
            float re = 0, im = 0;
            for (int64_t t = 0; t < length; ++t, src_idx += stride) {
                float c = twiddle[2 * angle], s = twiddle[2 * angle + 1];
                if (!inverse)
                    s = -s;
                float a = real_input ? src[src_idx] : src[2 * src_idx];
                float b = real_input ? 0.0f : src[2 * src_idx + 1];
                re += a * c - b * s;
                im += a * s + b * c;
                angle += freq;
                if (angle >= length)
                    angle -= length;
            }
            if (real_output)
                dst[i] = re / static_cast<float>(area);
            else {
                dst[2 * i] = re;
                dst[2 * i + 1] = im;
            }
        }
    }
    flush_cache(output);
}
