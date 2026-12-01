// src/kernels/residual_sum.cuh — the addition of the transformer residual stream
#pragma once
#include <cuda_fp16.h>

namespace fish::kernels {

// The transformer residual stream peaks close to the FP16 limit (about 58500
// measured), where the reference uses bfloat16. Saturate instead of producing
// infinity; NaN passes through so that the samplers can report it.
__device__ __forceinline__ __half residual_sum(__half a, __half b) {
    float v = __half2float(a) + __half2float(b);
    if (v > 65504.0f) v = 65504.0f;
    else if (v < -65504.0f) v = -65504.0f;
    return __float2half(v);
}

}  // namespace fish::kernels
