// v5n5: v5n4 + smem row padding on As and Bs (SMEM_PAD elements per row:
// 16 B for bf16, 32 B for tf32).
// FP32 counterpart: v4f.

#include "common.cuh"
#include "gemm_tc.h"
#include "tc_traits.cuh"
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "helpers.cuh"

using namespace nvcuda;

constexpr int BM = 128, BN = 128, BK = 16;
constexpr int WM = 64, WN = 32;
constexpr int WMMA_M = 16, WMMA_N = 16;
constexpr int WARPS_M = BM / WM, WARPS_N = BN / WN;
constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
constexpr int MMA_M_TILES = WM / WMMA_M;
constexpr int MMA_N_TILES = WN / WMMA_N;
constexpr int SMEM_PAD = 8;


static_assert(BM % WM == 0, "BM must be a multiple of WM");
static_assert(BN % WN == 0, "BN must be a multiple of WN");
static_assert(NUM_THREADS <= 1024, "too many threads per block");

template <class Tr>
__global__ void v5n5_padding(const typename Tr::Elem *__restrict__ A,
                           const typename Tr::Elem *__restrict__ B,
                           float *__restrict__ C, int M, int N, int K,
                          float alpha, float beta) {

  __shared__ __align__(32) typename Tr::Elem As[BM * (BK+SMEM_PAD)];
  __shared__ __align__(32) typename Tr::Elem Bs[BK * (BN+SMEM_PAD)];
  using T = typename Tr::Elem;

  const uint tid = threadIdx.x;
  const uint warpId = tid / 32;
  const uint warpM = warpId / WARPS_N;
  const uint warpN = warpId % WARPS_N;

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // Initialize accumulators
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, Tr::MMA_K, float>
      acc[MMA_M_TILES][MMA_N_TILES];

#pragma unroll
  for (int m = 0; m < MMA_M_TILES; ++m)
    for (int n = 0; n < MMA_N_TILES; ++n)
      wmma::fill_fragment(acc[m][n], 0.0f);

  for (int tileK = 0; tileK < K; tileK += BK) {

    loadTile_async_padding<T, BM, BK, NUM_THREADS, SMEM_PAD>(A, As, K, tid);
    loadTile_async_padding<T, BK, BN, NUM_THREADS, SMEM_PAD>(B, Bs, N, tid);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    // Process BK elements in MMA_K chunks

#pragma unroll
    for (int innerK = 0; innerK < BK; innerK += Tr::MMA_K) {
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, Tr::MMA_K,
                    typename Tr::FragT, wmma::row_major>
          a_frag[MMA_M_TILES];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, Tr::MMA_K,
                    typename Tr::FragT, wmma::row_major>
          b_frag[MMA_N_TILES];

// Load fragments and execute MMA
#pragma unroll
      for (int m = 0; m < MMA_M_TILES; ++m) {
        wmma::load_matrix_sync(
            a_frag[m],
            &As[(warpM * WM + m * WMMA_M) * (BK+SMEM_PAD) + innerK],
            BK+SMEM_PAD);
        Tr::convert(a_frag[m]);
      }

#pragma unroll
      for (int n = 0; n < MMA_N_TILES; ++n) {
        wmma::load_matrix_sync(b_frag[n],
                               &Bs[innerK * (BN+SMEM_PAD) + warpN * WN + n * WMMA_N], BN+SMEM_PAD);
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
      float *C_ptr =
          C + (warpM * WM + m * WMMA_M) * N + (warpN * WN + n * WMMA_N);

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
static bool launch_v5n5(int M, int N, int K, float alpha, float beta,
                        const typename Tr::Elem *A, const typename Tr::Elem *B,
                        float *C) {
  if (M % BM || N % BN || K % BK) {
    fprintf(stderr,
            "v5n5: requires M,N,K multiples of %d/%d/%d (got %d,%d,%d)\n", BM,
            BN, BK, M, N, K);
    return false;
  }
  dim3 block(NUM_THREADS);
  dim3 grid(N / BN, M / BM);
  v5n5_padding<Tr><<<grid, block>>>(A, B, C, M, N, K, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

bool launch_v5n5_tf32(int M, int N, int K, float alpha, float beta,
                      const float *dA, const float *dB, float *dC) {
  return launch_v5n5<Tf32Traits>(M, N, K, alpha, beta, dA, dB, dC);
}

bool launch_v5n5_bf16(int M, int N, int K, float alpha, float beta,
                      const __nv_bfloat16 *dA, const __nv_bfloat16 *dB,
                      float *dC) {
  return launch_v5n5<Bf16Traits>(M, N, K, alpha, beta, dA, dB, dC);
}
