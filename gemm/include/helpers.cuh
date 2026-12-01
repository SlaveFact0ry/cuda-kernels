#pragma once
#include <cuda_pipeline.h>
template <class T, int BM, int BK, int NUM_THREADS>
__device__ void loadTileA_scalar( const T *A, T *As, int K, uint tid)
{
    constexpr int ELEMS_PER_THREAD = (BM * BK) / NUM_THREADS;

    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        uint idx = tid + i * NUM_THREADS;
        uint row = idx / BK;
        uint col = idx % BK;
        As[row * BK + col] = A[row * K + col];
    }
}

template <class T, int BK, int BN, int NUM_THREADS>
__device__ void loadTileB_scalar(
    const T *B,   // B[K,N] row-major, pointing to tile start
    T *Bs,        // Bs[BK][BN]
    int N,
    uint tid)
{
    constexpr int ELEMS_PER_THREAD = (BK * BN) / NUM_THREADS;

    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        uint idx = tid + i * NUM_THREADS;
        uint row = idx / BN;
        uint col = idx % BN;
        Bs[row * BN + col] = B[row * N + col];
    }
}

template <class T, int ROWS, int COLS, int NUM_THREADS>
__device__ void loadTile_vec4(const T* __restrict__ src, T* __restrict__ dst, int ld, uint tid) {

    constexpr int VEC = 16/sizeof(T);
    constexpr int VEC_PER_ROW = COLS / VEC;
    constexpr int TOTAL_VEC   = ROWS * VEC_PER_ROW;
    static_assert(COLS % VEC == 0, "COLS must be a multiple of the vector width");
    #pragma unroll
    for (int idx = tid; idx < TOTAL_VEC; idx += NUM_THREADS){
        int row = idx / VEC_PER_ROW;
        int col = (idx % VEC_PER_ROW) * VEC;
        *reinterpret_cast<int4*>(&dst[row * COLS + col]) =
        *reinterpret_cast<const int4*>(&src[row * ld + col]);
    }
}


template <class T, int ROWS, int COLS, int NUM_THREADS>
__device__ void loadTile_async(const T* __restrict__ src, T* __restrict__ dst, int ld, uint tid) {
    constexpr int VEC = 16/sizeof(T);
    constexpr int VEC_PER_ROW = COLS / VEC;
    constexpr int TOTAL_VEC   = ROWS * VEC_PER_ROW;
    static_assert(COLS % VEC == 0, "COLS must be a multiple of the vector width");
    #pragma unroll
    for (int idx = tid; idx < TOTAL_VEC; idx += NUM_THREADS){
        int row = idx / VEC_PER_ROW;
        int col = (idx % VEC_PER_ROW) * VEC;
    __pipeline_memcpy_async(&dst[row * COLS + col],
        &src[row * ld + col],
    sizeof(float4));
    }
}

template <class T, int ROWS, int COLS, int NUM_THREADS, int SMEM_PAD>
__device__ void loadTile_async_padding(const T* __restrict__ src, T* __restrict__ dst, int ld, uint tid) {
    constexpr int VEC = 16/sizeof(T);
    constexpr int VEC_PER_ROW = COLS / VEC;
    constexpr int TOTAL_VEC   = ROWS * VEC_PER_ROW;
    static_assert(COLS % VEC == 0, "COLS must be a multiple of the vector width");
    #pragma unroll
    for (int idx = tid; idx < TOTAL_VEC; idx += NUM_THREADS){
        int row = idx / VEC_PER_ROW;
        int col = (idx % VEC_PER_ROW) * VEC;
    __pipeline_memcpy_async(
    &dst[row * (COLS +SMEM_PAD) + col],
        &src[row * ld + col],
    sizeof(float4));
    }
}
