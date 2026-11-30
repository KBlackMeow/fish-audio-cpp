// src/kernels/embedding.cu — GPU embedding lookup
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <cuda_fp16.h>

namespace fish::kernels {

__global__ void embedding_lookup_kernel(
    const int32_t* __restrict__ indices,
    const __half* __restrict__ table,
    __half* __restrict__ output,
    int n_tokens,
    int dim,
    int vocab_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = idx / dim;
    int d = idx % dim;
    if (tok >= n_tokens) return;

    int token = indices[tok];
    if (token < 0 || token >= vocab_size) token = 0;

    output[idx] = table[token * dim + d];
}

void embedding_lookup(
    const int32_t* indices,
    const __half* table,
    __half* output,
    int n_tokens,
    int dim,
    int vocab_size,
    cudaStream_t stream
) {
    int threads = 256;
    int total = n_tokens * dim;
    int blocks = (total + threads - 1) / threads;
    embedding_lookup_kernel<<<blocks, threads, 0, stream>>>(
        indices, table, output, n_tokens, dim, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void decode_embedding_lookup_kernel(
    const int32_t* __restrict__ semantic_token,
    const int32_t* __restrict__ codebook_tokens,
    const __half* __restrict__ text_table,
    const __half* __restrict__ codebook_table,
    __half* __restrict__ output,
    int batch_size,
    int dim,
    int vocab_size,
    int num_codebooks,
    int codebook_size,
    float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / dim;
    int d = idx % dim;
    if (b >= batch_size) return;

    int sem = semantic_token[b];
    if (sem < 0 || sem >= vocab_size) sem = 0;
    float acc = __half2float(text_table[sem * dim + d]);
    for (int cb = 0; cb < num_codebooks; ++cb) {
        int tok = codebook_tokens[b * num_codebooks + cb];
        int table_idx = tok + cb * codebook_size;
        int limit = num_codebooks * codebook_size;
        if (table_idx < 0 || table_idx >= limit) table_idx = 0;
        acc += __half2float(codebook_table[table_idx * dim + d]);
    }
    output[idx] = __float2half(acc * scale);
}

void decode_embedding_lookup(
    const int32_t* semantic_token,
    const int32_t* codebook_tokens,
    const __half* text_table,
    const __half* codebook_table,
    __half* output,
    int batch_size,
    int dim,
    int vocab_size,
    int num_codebooks,
    int codebook_size,
    float scale,
    cudaStream_t stream)
{
    int threads = 256;
    int total = batch_size * dim;
    int blocks = (total + threads - 1) / threads;
    decode_embedding_lookup_kernel<<<blocks, threads, 0, stream>>>(
        semantic_token, codebook_tokens, text_table, codebook_table, output,
        batch_size, dim, vocab_size, num_codebooks, codebook_size, scale);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void prefill_embedding_kernel(
    const int32_t* __restrict__ prompt,
    const __half* __restrict__ text_table,
    const __half* __restrict__ codebook_table,
    __half* __restrict__ output,
    int total,
    int row_length,
    int dim,
    int vocab_size,
    int active_codebooks,
    int num_codebooks,
    int codebook_size,
    int semantic_begin_id,
    int semantic_end_id,
    float semantic_scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;

    const int token = prompt[t];
    const int row = (token < 0 || token >= vocab_size) ? 0 : token;
    __half value = text_table[static_cast<size_t>(row) * dim + d];

    // Code 0 is a valid DAC code, so voice positions are identified by the
    // semantic token in row 0, not by non-zero codes.
    if (active_codebooks > 0 && token >= semantic_begin_id && token <= semantic_end_id) {
        const int limit = num_codebooks * codebook_size;
        for (int cb = 0; cb < active_codebooks; ++cb) {
            int entry = prompt[static_cast<size_t>(cb + 1) * row_length + t] + cb * codebook_size;
            if (entry < 0 || entry >= limit) entry = 0;
            value = __float2half(__half2float(value) +
                __half2float(codebook_table[static_cast<size_t>(entry) * dim + d]));
        }
        value = __float2half(__half2float(value) *
            __half2float(__float2half(semantic_scale)));
    }
    output[idx] = value;
}

void prefill_embedding_lookup(
    const int32_t* prompt,
    const __half* text_table,
    const __half* codebook_table,
    __half* output,
    int T,
    int row_length,
    int rows,
    int dim,
    int vocab_size,
    int num_codebooks,
    int codebook_size,
    int semantic_begin_id,
    int semantic_end_id,
    float semantic_scale,
    cudaStream_t stream)
{
    const int active = rows - 1 < num_codebooks ? rows - 1 : num_codebooks;
    int threads = 256;
    int total = T * dim;
    int blocks = (total + threads - 1) / threads;
    prefill_embedding_kernel<<<blocks, threads, 0, stream>>>(
        prompt, text_table, codebook_table, output, total, row_length, dim, vocab_size,
        active, num_codebooks, codebook_size, semantic_begin_id, semantic_end_id,
        semantic_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace fish::kernels
