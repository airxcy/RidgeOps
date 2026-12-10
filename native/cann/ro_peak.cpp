#include "kernel_common.h"

__aicore__ inline float refine(float left, float center, float right) {
    float d = (center - left) + (center - right);
    return d > 0 ? 0.5f * (right - left) / d : 0.0f;
}
extern "C" __global__ __aicore__ void ro_peak(GM_ADDR scores, GM_ADDR peaks, GM_ADDR displacement,
                                              int batch, int h, int w, int subpixel) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto maps = reinterpret_cast<__gm__ float *>(scores);
    auto dxdy = reinterpret_cast<__gm__ float *>(displacement);
    auto peak = reinterpret_cast<__gm__ float *>(peaks);
    int64_t area = int64_t(h) * w;
    for (int64_t start = core_id() * 16; start < batch; start += core_count() * 16) {
        for (int j = 0; j < 16 && start + j < batch; ++j) {
            int64_t b = start + j;
            auto map = maps + b * area;
            int64_t best = 0;
            for (int64_t i = 1; i < area; ++i)
                if (map[i] > map[best])
                    best = i;
            int x = best % w, y = best / w;
            float val = map[best], dx = x - w / 2, dy = y - h / 2;
            if (subpixel && x > 0 && x < w - 1)
                dx += refine(map[best - 1], val, map[best + 1]);
            if (subpixel && y > 0 && y < h - 1)
                dy += refine(map[best - w], val, map[best + w]);
            peak[b] = val;
            dxdy[2 * b] = dx;
            dxdy[2 * b + 1] = dy;
        }
    }
    flush_cache(peaks);
}
