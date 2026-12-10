#include "kernel_common.h"

// One regularized normal matrix per window and one elimination for all right
// hand sides. Workspaces are padded to a 64-byte boundary for scalar stores.
extern "C" __global__ __aicore__ void ro_solve(GM_ADDR xs, GM_ADDR ys, GM_ADDR statistics,
                                               GM_ADDR work, GM_ADDR output, GM_ADDR bias,
                                               GM_ADDR flags, int first, int count, int window,
                                               int p, int k, float alpha, int center) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto x = reinterpret_cast<__gm__ float *>(xs), y = reinterpret_cast<__gm__ float *>(ys);
    auto stats = reinterpret_cast<__gm__ float *>(statistics);
    auto coefficients = reinterpret_cast<__gm__ float *>(output);
    auto intercepts = reinterpret_cast<__gm__ float *>(bias);
    auto status = reinterpret_cast<__gm__ int32_t *>(flags);
    int64_t cols = int64_t(p) + k, area = int64_t(p) * cols, stride = ((area + 15) / 16) * 16;
    for (int64_t n = core_id(); n < count; n += core_count()) {
        auto a = reinterpret_cast<__gm__ float *>(work) + n * stride;
        auto B = coefficients + (int64_t(first) + n) * p * k;
        auto b = intercepts + (int64_t(first) + n) * k;
        if (center && window == 1) {
            for (int64_t i = 0; i < int64_t(p) * k; ++i)
                B[i] = 0.0f;
            for (int j = 0; j < k; ++j)
                b[j] = y[(int64_t(first) + n) * k + j];
            status[(32 + n) * 16] = 0;
            continue;
        }
        auto sums = stats + area * 16 + n;
        bool valid = true;
        float largest = 0;
        for (int i = 0; i < p; ++i) {
            float mean = center ? sums[int64_t(i) * 16] / window : 0.0f;
            for (int64_t j = 0; j < cols; ++j) {
                float sum = stats[(int64_t(i) * cols + j) * 16 + n] - mean * sums[j * 16];
                a[int64_t(i) * cols + j] = sum;
            }
            auto diag = a + int64_t(i) * cols + i;
            if (*diag > largest)
                largest = *diag;
            *diag += alpha;
        }
        float cutoff = alpha == 0 ? largest * p * 1.1920928955078125e-7f : 0.0f;
        for (int i = 0; i < p; ++i) {
            auto pivot_row = a + int64_t(i) * cols;
            float pivot = pivot_row[i];
            if (!finite_value(pivot) || pivot <= cutoff) {
                valid = false;
                break;
            }
            for (int r = i + 1; r < p; ++r) {
                auto row = a + int64_t(r) * cols;
                float factor = row[i] / pivot;
                for (int64_t j = i + 1; j < cols; ++j)
                    row[j] -= factor * pivot_row[j];
            }
        }
        for (int i = p - 1; valid && i >= 0; --i) {
            auto row = a + int64_t(i) * cols;
            for (int j = 0; j < k; ++j) {
                float v = row[p + j];
                for (int c = i + 1; c < p; ++c)
                    v -= row[c] * B[int64_t(c) * k + j];
                v /= row[i];
                B[int64_t(i) * k + j] = v;
                valid = valid && finite_value(v);
            }
        }
        for (int j = 0; valid && j < k; ++j) {
            float value = 0.0f;
            if (center) {
                value = y[int64_t(first) * k + j] + sums[(int64_t(p) + j) * 16] / window;
                for (int i = 0; i < p; ++i) {
                    float mean = x[int64_t(first) * p + i] + sums[int64_t(i) * 16] / window;
                    value -= mean * B[int64_t(i) * k + j];
                }
            }
            b[j] = value;
            valid = valid && finite_value(value);
        }
        status[(32 + n) * 16] = valid ? 0 : 1;
    }
    flush_cache(flags);
}
