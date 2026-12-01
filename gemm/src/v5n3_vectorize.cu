
// v5n3: block 128x128, 8 warps, warp tile 64x32 (4x2 fragments), 16B
// vectorized global->smem loads. FP32 counterparts: v3 (register tile) + v3b (vectorize).

#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include "common.cuh"
#include "gemm_tc.h"
#include "tc_traits.cuh"

using namespace nvcuda;

constexpr int BM = 128, BN = 128, BK = 16;
constexpr int WM = 64, WN = 32;
constexpr int WMMA_M = 16, WMMA_N = 16;
constexpr int WARPS_M = BM / WM, WARPS_N = BN / WN;
constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
constexpr int MMA_M_TILES = WM / WMMA_M;
constexpr int MMA_N_TILES = WN / WMMA_N;


static_assert(BM % WM == 0, "BM must be a multiple of WM");
static_assert(BN % WN == 0, "BN must be a multiple of WN");
static_assert(NUM_THREADS <= 1024, "too many threads per block");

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


template <class Tr>
__global__ void v5n3_vectorize(const typename Tr::Elem* __restrict__ A,
  const typename Tr::Elem* __restrict__ B,
  float* __restrict__ C,
  int M, int N, int K, float alpha, float beta) {
    
    __shared__ __align__(32) typename Tr::Elem As[BM * BK];
    __shared__ __align__(32) typename Tr::Elem Bs[BK * BN];
    using T = typename Tr::Elem;
    
    const uint tid = threadIdx.x;
    const uint warpId = tid / 32;
    const uint warpM = warpId / WARPS_N;
    const uint warpN = warpId % WARPS_N;

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    // Initialize accumulators
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, Tr::MMA_K, float> acc[MMA_M_TILES][MMA_N_TILES];

    #pragma unroll
    for (int m = 0; m < MMA_M_TILES; ++m)
        for (int n = 0; n < MMA_N_TILES; ++n)
            wmma::fill_fragment(acc[m][n], 0.0f);

    for (int tileK = 0; tileK < K; tileK += BK) {
        
        loadTile_vec4<T, BM, BK, NUM_THREADS>(A, As, K, tid);
        loadTile_vec4<T, BK, BN, NUM_THREADS>(B, Bs, N, tid);

        __syncthreads();

        // Process BK elements in MMA_K chunks

        #pragma unroll
        for (int innerK = 0; innerK < BK; innerK += Tr::MMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, Tr::MMA_K, typename Tr::FragT, wmma::row_major>
                a_frag[MMA_M_TILES];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, Tr::MMA_K, typename Tr::FragT, wmma::row_major>
                b_frag[MMA_N_TILES];

            // Load fragments and execute MMA
            #pragma unroll
            for (int m = 0; m < MMA_M_TILES; ++m) {
                wmma::load_matrix_sync(a_frag[m],
                    &As[(warpM * WM + m * WMMA_M) * BK + innerK], BK);
                Tr::convert(a_frag[m]);
            }

            #pragma unroll
            for (int n = 0; n < MMA_N_TILES; ++n) {
                wmma::load_matrix_sync(b_frag[n],
                    &Bs[innerK * BN + warpN * WN + n * WMMA_N], BN);
                Tr::convert(b_frag[n]);
            }

            #pragma unroll
            for (int m = 0; m < MMA_M_TILES; ++m)
                #pragma unroll
                for (int n = 0; n < MMA_N_TILES; ++n)
                    wmma::mma_sync(acc[m][n], a_frag[m], b_frag[n], acc[m][n]);
        }
        __syncthreads();
        A += BK;
        B += BK * N;
    }


    #pragma unroll
    for (int m = 0; m < MMA_M_TILES; ++m) {
        #pragma unroll
        for (int n = 0; n < MMA_N_TILES; ++n) {
            float *C_ptr = C + (warpM * WM + m * WMMA_M) * N
                              + (warpN * WN + n * WMMA_N);

            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, Tr::MMA_K, float> c_old;
            wmma::load_matrix_sync(c_old, C_ptr, N, wmma::mem_row_major);

            #pragma unroll
            for (int i = 0; i < acc[m][n].num_elements; ++i) {
                acc[m][n].x[i] = alpha * acc[m][n].x[i] + beta * c_old.x[i];
            }

            wmma::store_matrix_sync(C_ptr, acc[m][n], N, wmma::mem_row_major);
        }
    }
}

template <class Tr>
static bool launch_v5n3(int M, int N, int K, float alpha, float beta,
                        const typename Tr::Elem* A, const typename Tr::Elem* B, float* C) {
    if (M % BM || N % BN || K % BK) {
        fprintf(stderr,
            "v5n3: requires M,N,K multiples of %d/%d/%d (got %d,%d,%d)\n",
            BM, BN, BK, M, N, K);
        return false;
    }
    dim3 block(NUM_THREADS);
    dim3 grid(N / BN, M / BM);
    v5n3_vectorize<Tr><<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool launch_v5n3_tf32(int M, int N, int K, float alpha, float beta,
                      const float* dA, const float* dB, float* dC) {
    return launch_v5n3<Tf32Traits>(M, N, K, alpha, beta, dA, dB, dC);
}

bool launch_v5n3_bf16(int M, int N, int K, float alpha, float beta,
                      const __nv_bfloat16* dA, const __nv_bfloat16* dB, float* dC) {
    return launch_v5n3<Bf16Traits>(M, N, K, alpha, beta, dA, dB, dC);
}
