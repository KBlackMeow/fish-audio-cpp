// src/kernels/ras_sampling.cu
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"

namespace fish::kernels {

__global__ void semantic_to_codebook0_kernel(
    const int32_t* semantic_token,
    int32_t* codebook0,
    int semantic_begin_id,
    int codebook_size,
    int batch_size)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    int32_t v = semantic_token[b] - semantic_begin_id;
    if (v < 0) v = 0;
    if (v >= codebook_size) v = codebook_size - 1;
    codebook0[b] = v;
}

void semantic_to_codebook0(
    const int32_t* semantic_token,
    int32_t* codebook0,
    int semantic_begin_id,
    int codebook_size,
    int batch_size,
    cudaStream_t stream)
{
    int threads = 256;
    int blocks = div_up(batch_size, threads);
    semantic_to_codebook0_kernel<<<blocks, threads, 0, stream>>>(
        semantic_token, codebook0, semantic_begin_id, codebook_size, batch_size);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace fish::kernels
