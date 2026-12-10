#pragma once
#include "kernel_operator.h"

// Each participating core owns full 64-byte cache lines. Callers switch to
// one core for unaligned user buffers. Flush scalar GM writes at kernel exit.
__aicore__ inline void flush_cache(GM_ADDR addr) {
    AscendC::GlobalTensor<uint8_t> tensor;
    tensor.SetGlobalBuffer(addr);
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(tensor);
}
__aicore__ inline int64_t core_id() {
    return AscendC::GetBlockIdx();
}
__aicore__ inline int64_t core_count() {
    return AscendC::GetBlockNum();
}
__aicore__ inline bool finite_value(float x) {
    return x <= 3.402823466e38f && x >= -3.402823466e38f;
}
