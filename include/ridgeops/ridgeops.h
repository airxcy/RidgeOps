#ifndef RIDGEOPS_H
#define RIDGEOPS_H

#include <stdint.h>

#if defined(_WIN32) && defined(RIDGEOPS_BUILDING_LIBRARY)
#define RO_API __declspec(dllexport)
#elif defined(_WIN32)
#define RO_API __declspec(dllimport)
#elif defined(__GNUC__)
#define RO_API __attribute__((visibility("default")))
#else
#define RO_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ro_status {
    RO_OK = 0,
    RO_INVALID_ARGUMENT = 1,
    RO_BACKEND_ERROR = 2,
    RO_NUMERICAL_ERROR = 3,
    RO_UNSUPPORTED = 4
} ro_status;

typedef enum ro_dtype { RO_F32 = 0, RO_F64 = 1 } ro_dtype;
typedef struct ro_dcf ro_dcf;

/*
 * All array arguments are contiguous row-major device buffers on the caller's
 * current device. Inputs and outputs must be disjoint. Sizes are in elements.
 * The caller owns the buffers and stream. Calls are synchronous on that stream.
 * CUDA accepts its null default stream. Pass an explicit aclrtStream for CANN.
 * After an error discard any results from that call.
 */

/* x[rows,features], y[rows,targets]. For n = rows-window+1, outputs are
 * coefficients[n,features,targets], intercepts[n,targets]. Set window=rows
 * for one fit. Window i covers rows [i,i+window). All input values must be
 * finite. Alpha is the nonnegative penalty on slopes for summed squared error.
 * With alpha=0 the optionally centered design must have numerical full rank.
 * fit_intercept is 0 or 1. CUDA accepts both dtypes, CANN accepts RO_F32.
 */
RO_API ro_status ro_ridge(const void* x, const void* y, int rows, int features,
                          int targets, int window, double alpha, int fit_intercept,
                          ro_dtype dtype, void* coefficients, void* intercepts,
                          void* stream);

/* Crop uint8 BGR[height,width,3] at int32 origins_xy[batch,2] using replicated
 * borders. Output is normalized float32 grayscale [batch,patch_h,patch_w]. */
RO_API ro_status ro_extract_bgr(const uint8_t* frame, int height, int width,
                                const int32_t* origins_xy, int batch, int patch_h,
                                int patch_w, float* patches, void* stream);

/* The handle owns model state and work buffers, bound to the creating device
 * and stream. Serialize calls on one handle and make that device current.
 * Batch and spatial dimensions must be positive. Alpha must be positive. */
RO_API ro_status ro_dcf_create(ro_dcf** out, int batch, int height, int width,
                               float alpha, void* stream);
/* patches[batch,height,width]. First update initializes every target: pass
 * rate=1 and mask=NULL. Later updates accept rates in [0,1] and an optional
 * uint8 mask[batch] (zero freezes the target). */
RO_API ro_status ro_dcf_update(ro_dcf* model, const float* patches, float rate,
                               const uint8_t* update_mask);
/* response[batch,height,width] uses a normalized inverse DFT. peak[batch]
 * contains the discrete maximum; displacement_xy[batch,2] is relative to the
 * integer patch center. Set subpixel=1 for quadratic peak interpolation. */
RO_API ro_status ro_dcf_localize(ro_dcf* model, const float* patches, int subpixel,
                                 float* response, float* peak, float* displacement_xy);
RO_API ro_status ro_dcf_destroy(ro_dcf* model);

#ifdef __cplusplus
}
#endif
#endif
