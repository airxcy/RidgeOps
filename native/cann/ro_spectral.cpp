#include "kernel_common.h"

extern "C" __global__ __aicore__ void ro_spectral(GM_ADDR spectrum, GM_ADDR target,
                                                  GM_ADDR appearance, GM_ADDR coefficients,
                                                  GM_ADDR mask, int batch, int area, float alpha,
                                                  float rate, int train, int masked) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto z = reinterpret_cast<__gm__ float *>(spectrum);
    auto label = reinterpret_cast<__gm__ float *>(target);
    auto x = reinterpret_cast<__gm__ float *>(appearance);
    auto a = reinterpret_cast<__gm__ float *>(coefficients);
    const int64_t count = int64_t(batch) * area;
    for (int64_t start = core_id() * 16; start < count; start += core_count() * 16) {
        for (int j = 0; j < 16 && start + j < count; ++j) {
            int64_t i = start + j, re = 2 * i, im = re + 1;
            float zr = z[re], zi = z[im];
            if (train) {
                if (masked && !mask[i / area])
                    continue;
                float divisor = zr * zr + zi * zi + alpha;
                int64_t k = 2 * (i % area);
                float ar = label[k] / divisor, ai = label[k + 1] / divisor;
                if (rate < 1.0f) {
                    zr = (1.0f - rate) * x[re] + rate * zr;
                    zi = (1.0f - rate) * x[im] + rate * zi;
                    ar = (1.0f - rate) * a[re] + rate * ar;
                    ai = (1.0f - rate) * a[im] + rate * ai;
                }
                x[re] = zr;
                x[im] = zi;
                a[re] = ar;
                a[im] = ai;
            } else {
                float rr = zr * x[re] + zi * x[im], ri = zi * x[re] - zr * x[im];
                z[re] = rr * a[re] - ri * a[im];
                z[im] = ri * a[re] + rr * a[im];
            }
        }
    }
    flush_cache(spectrum);
}
