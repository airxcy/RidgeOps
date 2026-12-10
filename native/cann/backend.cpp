#include "ridgeops/ridgeops.h"
#include <acl/acl.h>
#include "aclrtlaunch_ro_crop.h"
#include "aclrtlaunch_ro_dft.h"
#include "aclrtlaunch_ro_spectral.h"
#include "aclrtlaunch_ro_peak.h"
#include "aclrtlaunch_ro_moments.h"
#include "aclrtlaunch_ro_solve.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

namespace {
constexpr int max_blocks = 32;
constexpr int window_chunk = 16;

void check(int rc) {
    if (rc != ACL_SUCCESS)
        throw RO_BACKEND_ERROR;
}

void enqueued(int rc, aclrtStream stream) {
    // Drain earlier launches before releasing their argument buffers on error.
    if (rc != ACL_SUCCESS) {
        aclrtSynchronizeStream(stream);
        throw RO_BACKEND_ERROR;
    }
}

template <class F> ro_status call(F run) noexcept {
    try {
        run();
        return RO_OK;
    } catch (ro_status status) {
        return status;
    } catch (...) {
        return RO_BACKEND_ERROR;
    }
}

size_t bytes(std::initializer_list<size_t> factors) {
    size_t n = 1;
    for (size_t f : factors) {
        if (!f || n > static_cast<size_t>(INT64_MAX) / f)
            throw RO_INVALID_ARGUMENT;
        n *= f;
    }
    return n;
}

uint8_t *gm(const void *address) {
    return static_cast<uint8_t *>(const_cast<void *>(address));
}

bool aligned(const void *p) {
    return reinterpret_cast<uintptr_t>(p) % 64 == 0;
}

unsigned blocks(size_t count, const void *output) {
    if (!aligned(output))
        return 1;
    return static_cast<unsigned>(std::min<size_t>(max_blocks, (count + 15) / 16));
}

struct DeviceBuffer {
    void *ptr = nullptr;
    size_t size = 0;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() {
        if (ptr)
            aclrtFree(ptr);
    }
    void allocate(size_t n) {
        check(aclrtMalloc(&ptr, n, ACL_MEM_MALLOC_NORMAL_ONLY));
        size = n;
    }
    void upload(const void *host) {
        check(aclrtMemcpy(ptr, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    uint8_t *data() const {
        return gm(ptr);
    }
};

void make_twiddles(DeviceBuffer &dst, int n) {
    std::vector<float> values(2 * size_t(n));
    for (int i = 0; i < n; ++i) {
        double phase = 6.2831853071795864769 * double(i) / n;
        values[2 * size_t(i)] = static_cast<float>(std::cos(phase));
        values[2 * size_t(i) + 1] = static_cast<float>(std::sin(phase));
    }
    dst.allocate(values.size() * sizeof(float));
    dst.upload(values.data());
}
} // namespace

struct ro_dcf {
    int batch, h, w, area;
    size_t count;
    float alpha;
    aclrtStream stream;
    bool trained = false;
    DeviceBuffer twiddle_h, twiddle_w, temp, spectrum, appearance, coef, label;

    void transform(const void *source, void *output, int batches, bool inverse) {
        size_t n = size_t(batches) * area;
        enqueued(ACLRT_LAUNCH_KERNEL(ro_dft)(blocks(n, temp.ptr), stream, gm(source), temp.data(),
                                             twiddle_w.data(), batches, h, w, 0, int(inverse),
                                             int(!inverse), 0),
                 stream);
        enqueued(ACLRT_LAUNCH_KERNEL(ro_dft)(blocks(n, output), stream, temp.data(), gm(output),
                                             twiddle_h.data(), batches, h, w, 1, int(inverse), 0,
                                             int(inverse)),
                 stream);
    }

    void spectral(const uint8_t *mask, float rate, bool train) {
        enqueued(ACLRT_LAUNCH_KERNEL(ro_spectral)(
                     blocks(count, spectrum.ptr), stream, spectrum.data(), label.data(),
                     appearance.data(), coef.data(), mask ? gm(mask) : label.data(), batch, area,
                     alpha, rate, int(train), int(mask != nullptr)),
                 stream);
    }
};

extern "C" ro_status ro_dcf_create(ro_dcf **out, int batch, int h, int w, float alpha,
                                   void *stream) {
    if (!out)
        return RO_INVALID_ARGUMENT;
    *out = nullptr;
    if (batch <= 0 || h <= 0 || w <= 0 || !stream || !(alpha > 0) || !std::isfinite(alpha) ||
        int64_t(h) * w > INT_MAX)
        return RO_INVALID_ARGUMENT;
    return call([&] {
        std::unique_ptr<ro_dcf> model(new ro_dcf);
        model->area = h * w;
        model->h = h;
        model->w = w;
        model->batch = batch;
        model->count = bytes({size_t(batch), size_t(model->area)});
        model->alpha = alpha;
        model->stream = stream;
        size_t complex_bytes = bytes({model->count, 2, sizeof(float)});
        model->spectrum.allocate(complex_bytes);
        model->temp.allocate(complex_bytes);
        model->appearance.allocate(complex_bytes);
        model->coef.allocate(complex_bytes);
        model->label.allocate(2 * size_t(model->area) * sizeof(float));
        make_twiddles(model->twiddle_h, h);
        make_twiddles(model->twiddle_w, w);
        // Host-side constants depend only on geometry; the transform and all
        // frame-dependent arithmetic run on the accelerator.
        std::vector<float> target(model->area);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double u = double(x - w / 2) / std::max(1, w / 2),
                       v = double(y - h / 2) / std::max(1, h / 2);
                target[size_t(y) * w + x] = static_cast<float>(std::exp(-3 * (u * u + v * v)));
            }
        DeviceBuffer spatial;
        spatial.allocate(target.size() * sizeof(float));
        spatial.upload(target.data());
        model->transform(spatial.ptr, model->label.ptr, 1, false);
        check(aclrtSynchronizeStream(stream));
        *out = model.release();
    });
}

extern "C" ro_status ro_dcf_update(ro_dcf *m, const float *patches, float rate,
                                   const uint8_t *mask) {
    if (!m || !patches || !std::isfinite(rate) || rate < 0 || rate > 1 ||
        (!m->trained && (rate != 1 || mask)))
        return RO_INVALID_ARGUMENT;
    return call([&] {
        if (rate > 0) {
            m->transform(patches, m->spectrum.ptr, m->batch, false);
            m->trained = false;
            m->spectral(mask, rate, true);
        }
        check(aclrtSynchronizeStream(m->stream));
        m->trained = true;
    });
}

extern "C" ro_status ro_dcf_localize(ro_dcf *m, const float *patches, int subpixel, float *response,
                                     float *peak, float *displacement) {
    if (!m || !m->trained || !patches || !response || !peak || !displacement ||
        (subpixel != 0 && subpixel != 1))
        return RO_INVALID_ARGUMENT;
    return call([&] {
        m->transform(patches, m->spectrum.ptr, m->batch, false);
        m->spectral(nullptr, 0, false);
        m->transform(m->spectrum.ptr, response, m->batch, true);
        unsigned grid = aligned(displacement) ? blocks(m->batch, peak) : 1;
        enqueued(ACLRT_LAUNCH_KERNEL(ro_peak)(grid, m->stream, gm(response), gm(peak),
                                              gm(displacement), m->batch, m->h, m->w, subpixel),
                 m->stream);
        check(aclrtSynchronizeStream(m->stream));
    });
}

extern "C" ro_status ro_dcf_destroy(ro_dcf *m) {
    delete m;
    return RO_OK;
}

extern "C" ro_status ro_extract_bgr(const uint8_t *image, int height, int width, const int32_t *xy,
                                    int batch, int h, int w, float *patches, void *stream) {
    if (!image || !xy || !patches || !stream || height <= 0 || width <= 0 || batch <= 0 || h <= 0 ||
        w <= 0)
        return RO_INVALID_ARGUMENT;
    return call([&] {
        bytes({size_t(height), size_t(width), 3});
        size_t count = bytes({size_t(batch), size_t(h), size_t(w), sizeof(float)}) / sizeof(float);
        enqueued(ACLRT_LAUNCH_KERNEL(ro_crop)(blocks(count, patches), stream, gm(image), gm(xy),
                                              gm(patches), height, width, batch, h, w),
                 stream);
        check(aclrtSynchronizeStream(stream));
    });
}

extern "C" ro_status ro_ridge(const void *x, const void *y, int rows, int p, int k, int window,
                              double alpha, int center, ro_dtype dtype, void *coef, void *intercept,
                              void *stream) {
    if (!x || !y || !coef || !intercept || !stream || p <= 0 || k <= 0 || rows <= 0 ||
        window <= 0 || window > rows || !std::isfinite(alpha) || alpha < 0 ||
        (center != 0 && center != 1) || int64_t(p) + k > INT_MAX)
        return RO_INVALID_ARGUMENT;
    if (dtype != RO_F32)
        return RO_UNSUPPORTED;
    if (alpha == 0 && window - center < p)
        return RO_NUMERICAL_ERROR;
    const float penalty = static_cast<float>(alpha);
    if (!std::isfinite(penalty) || (alpha > 0 && penalty == 0))
        return RO_INVALID_ARGUMENT;
    return call([&] {
        int windows = rows - window + 1, cols = p + k;
        bytes({size_t(rows), size_t(std::max(p, k)), sizeof(float)});
        bytes({size_t(windows), size_t(p), size_t(k), sizeof(float)});
        size_t cells = bytes({size_t(p) + 1, size_t(cols)});
        size_t stride = ((bytes({size_t(p), size_t(cols)}) + 15) / 16) * 16;
        unsigned grid = static_cast<unsigned>(std::min<size_t>(max_blocks, cells));
        DeviceBuffer stats, work, flags;
        stats.allocate(bytes({cells, window_chunk, sizeof(float)}));
        work.allocate(bytes({stride, size_t(std::min(window_chunk, windows)), sizeof(float)}));
        std::array<int32_t, (max_blocks + window_chunk) * 16> statuses{};
        flags.allocate(sizeof(statuses));
        for (int first = 0; first < windows;) {
            int count = std::min(window_chunk, windows - first);
            // Distinct windows can concurrently write aligned rows of results.
            unsigned solves = (k % 16 == 0 && aligned(coef) && aligned(intercept)) ? count : 1;
            enqueued(ACLRT_LAUNCH_KERNEL(ro_moments)(grid, stream, gm(x), gm(y), stats.data(),
                                                     flags.data(), first, count, window, p, k,
                                                     center),
                     stream);
            enqueued(ACLRT_LAUNCH_KERNEL(ro_solve)(
                         solves, stream, gm(x), gm(y), stats.data(), work.data(), gm(coef),
                         gm(intercept), flags.data(), first, count, window, p, k, penalty, center),
                     stream);
            check(aclrtSynchronizeStream(stream));
            check(aclrtMemcpy(statuses.data(), sizeof(statuses), flags.ptr, sizeof(statuses),
                              ACL_MEMCPY_DEVICE_TO_HOST));
            for (unsigned i = 0; i < grid; ++i)
                if (statuses[16 * i])
                    throw RO_INVALID_ARGUMENT;
            for (int i = 0; i < count; ++i)
                if (statuses[(max_blocks + i) * 16])
                    throw RO_NUMERICAL_ERROR;
            first += count;
        }
    });
}
