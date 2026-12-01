#pragma once
template <class T, int BM, int BK, int NUM_THREADS>
__device__ void loadTileA_scalar(
    const T *A,
    T *As,
    int K,
    uint tid)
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

