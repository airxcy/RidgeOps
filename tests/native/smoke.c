/* Exercise the installed C ABI with allocations from the accelerator runtime. */
#include "ridgeops/ridgeops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef RO_TEST_CANN
#include <acl/acl.h>
typedef aclrtStream device_stream;
#define allocate(p, n) aclrtMalloc((p), (n), ACL_MEM_MALLOC_NORMAL_ONLY)
#define release(p) aclrtFree(p)
#define upload(dst, src, n) aclrtMemcpy((dst), (n), (src), (n), ACL_MEMCPY_HOST_TO_DEVICE)
#define download(dst, src, n) aclrtMemcpy((dst), (n), (src), (n), ACL_MEMCPY_DEVICE_TO_HOST)
#else
#include <cuda_runtime_api.h>
typedef cudaStream_t device_stream;
#define allocate(p, n) cudaMalloc((p), (n))
#define release(p) cudaFree(p)
#define upload(dst, src, n) cudaMemcpy((dst), (src), (n), cudaMemcpyHostToDevice)
#define download(dst, src, n) cudaMemcpy((dst), (src), (n), cudaMemcpyDeviceToHost)
#endif

static void check(int status, const char* operation) {
    if (status != 0) {
        fprintf(stderr, "%s returned %d\n", operation, status);
        exit(EXIT_FAILURE);
    }
}
#define CHECK(operation) check((int)(operation), #operation)

static void* buffer(size_t bytes, const void* host) {
    void* ptr = NULL;
    CHECK(allocate(&ptr, bytes));
    if (host) CHECK(upload(ptr, host, bytes));
    return ptr;
}

static void near_value(float got, float want, float tolerance) {
    if (!(fabsf(got - want) <= tolerance)) {
        fprintf(stderr, "expected %g, got %g\n", (double)want, (double)got);
        exit(EXIT_FAILURE);
    }
}

static void regression(device_stream stream) {
    const float x[] = {-1, 0, 1, 2}, y[] = {1, 9, 3, 7, 5, 5, 7, 3};
    const float expect_b[] = {1, -1, 1, -1}, expect_i[] = {3, 7, 4, 6};
    float b[4], intercept[4];
    void* dx = buffer(sizeof(x), x);
    void* dy = buffer(sizeof(y), y);
    void* db = buffer(sizeof(b), NULL);
    void* di = buffer(sizeof(intercept), NULL);
    CHECK(ro_ridge(dx, dy, 4, 1, 2, 3, 2.0, 1, RO_F32, db, di, stream));
    CHECK(download(b, db, sizeof(b)));
    CHECK(download(intercept, di, sizeof(intercept)));
    for (int i = 0; i < 4; ++i) {
        near_value(b[i], expect_b[i], 2e-4f);
        near_value(intercept[i], expect_i[i], 2e-4f);
    }
    CHECK(release(di)); CHECK(release(db)); CHECK(release(dy)); CHECK(release(dx));
}

static void tracking(device_stream stream) {
    enum { height = 5, width = 7, pixels = height * width };
    uint8_t frame[3 * pixels] = {0};
    int32_t xy[2] = {0, 0};
    float move[2], peak;
    void* image = buffer(sizeof(frame), NULL);
    void* origin = buffer(sizeof(xy), xy);
    float* patches = buffer(pixels * sizeof(float), NULL);
    float* scores = buffer(pixels * sizeof(float), NULL);
    float* best = buffer(sizeof(peak), NULL);
    float* displacement = buffer(sizeof(move), NULL);
    ro_dcf* model = NULL;
    frame[3 * (2 * width + 3) + 2] = 255;
    CHECK(upload(image, frame, sizeof(frame)));
    CHECK(ro_extract_bgr(image, height, width, origin, 1, height, width, patches, stream));
    CHECK(ro_dcf_create(&model, 1, height, width, 0.02f, stream));
    CHECK(ro_dcf_update(model, patches, 1.f, NULL));
    frame[3 * (2 * width + 3) + 2] = 0;
    frame[3 * (width + 5) + 2] = 255;
    CHECK(upload(image, frame, sizeof(frame)));
    CHECK(ro_extract_bgr(image, height, width, origin, 1, height, width, patches, stream));
    CHECK(ro_dcf_localize(model, patches, 0, scores, best, displacement));
    CHECK(download(move, displacement, sizeof(move)));
    CHECK(download(&peak, best, sizeof(peak)));
    near_value(move[0], 2.f, 0.f);
    near_value(move[1], -1.f, 0.f);
    near_value(peak, 0.2989f * 0.2989f / (0.2989f * 0.2989f + 0.02f), 2e-4f);
    CHECK(ro_dcf_destroy(model));
    CHECK(release(displacement)); CHECK(release(best)); CHECK(release(scores));
    CHECK(release(patches)); CHECK(release(origin)); CHECK(release(image));
}

int main(void) {
    device_stream stream;
#ifdef RO_TEST_CANN
    CHECK(aclInit(NULL));
    CHECK(aclrtSetDevice(0));
    CHECK(aclrtCreateStream(&stream));
#else
    CHECK(cudaStreamCreate(&stream));
#endif
    regression(stream);
    tracking(stream);
#ifdef RO_TEST_CANN
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
#else
    CHECK(cudaStreamDestroy(stream));
#endif
    puts("Native regression and tracking passed.");
    return EXIT_SUCCESS;
}
