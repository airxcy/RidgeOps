#include "kernel_common.h"

__aicore__ inline int64_t clamp_pixel(int64_t v, int limit) {
    return v < 0 ? 0 : (v >= limit ? limit - 1 : v);
}
extern "C" __global__ __aicore__ void ro_crop(GM_ADDR image, GM_ADDR origins, GM_ADDR output,
                                              int height, int width, int batch, int h, int w) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto xy = reinterpret_cast<__gm__ int32_t *>(origins);
    auto patches = reinterpret_cast<__gm__ float *>(output);
    int64_t area = int64_t(h) * w;
    int64_t count = area * batch;
    for (int64_t start = core_id() * 16; start < count; start += core_count() * 16) {
        for (int j = 0; j < 16 && start + j < count; ++j) {
            int64_t i = start + j, b = i / area;
            int64_t x = clamp_pixel(int64_t(xy[2 * b]) + i % w, width);
            int64_t y = clamp_pixel(int64_t(xy[2 * b + 1]) + i % area / w, height);
            int64_t src = 3 * (y * width + x);
            patches[i] =
                (0.1140f * image[src] + 0.5870f * image[src + 1] + 0.2989f * image[src + 2]) /
                255.0f;
        }
    }
    flush_cache(output);
}
