#include "kernel_common.h"

__aicore__ inline float panel(__gm__ float *x, __gm__ float *y, int64_t row, int col, int p,
                              int k) {
    return col < p ? x[row * p + col] : y[row * k + (col - p)];
}

__aicore__ inline float contribution(__gm__ float *x, __gm__ float *y, int64_t row, int i, int j,
                                     int p, int k, float anchor_i, float anchor_j, bool &valid) {
    float right = panel(x, y, row, j, p, k);
    valid = valid && finite_value(right);
    right -= anchor_j;
    if (i == p)
        return right;
    float left = x[row * p + i];
    valid = valid && finite_value(left);
    return (left - anchor_i) * right;
}

// The final row contains first moments. Every matrix entry has storage for
// 16 consecutive windows. This gives each core whole, independent cache lines.
extern "C" __global__ __aicore__ void ro_moments(GM_ADDR xs, GM_ADDR ys, GM_ADDR result,
                                                 GM_ADDR flags, int first, int count, int window,
                                                 int p, int k, int center) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto x = reinterpret_cast<__gm__ float *>(xs), y = reinterpret_cast<__gm__ float *>(ys);
    auto stats = reinterpret_cast<__gm__ float *>(result);
    auto bad = reinterpret_cast<__gm__ int32_t *>(flags);
    int64_t cols = int64_t(p) + k, cells = (int64_t(p) + 1) * cols;
    bool valid = true;
    for (int64_t cell = core_id(); cell < cells; cell += core_count()) {
        int i = cell / cols, j = cell % cols;
        float origin_i = (center && i < p) ? x[int64_t(first) * p + i] : 0.0f;
        float origin_j = center ? panel(x, y, first, j, p, k) : 0.0f;
        float sum = 0;
        for (int t = 0; t < window; ++t)
            sum += contribution(x, y, int64_t(first) + t, i, j, p, k, origin_i, origin_j, valid);
        stats[cell * 16] = sum;
        for (int n = 1; n < count; ++n) {
            int64_t leaving = int64_t(first) + n - 1;
            float old = contribution(x, y, leaving, i, j, p, k, origin_i, origin_j, valid);
            float add = contribution(x, y, leaving + window, i, j, p, k, origin_i, origin_j, valid);
            sum += add - old;
            stats[cell * 16 + n] = sum;
        }
    }
    bad[core_id() * 16] = valid ? 0 : 1;
    flush_cache(flags);
}
