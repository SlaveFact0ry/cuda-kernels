#pragma once
#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

// ---------------------------------------------------------------------------
// Precision traits
// ---------------------------------------------------------------------------
struct Bf16Traits {
    using Elem  = __nv_bfloat16;          // storage type of A/B in global memory
    using FragT = __nv_bfloat16;          // fragment element type
    static constexpr int MMA_K = 16;      // m16n16k16
    template <class Frag>
    __device__ static void convert(Frag&) {}   // nothing to do
};

struct Tf32Traits {
    using Elem  = float;                  // TF32 is stored as FP32
    using FragT = nvcuda::wmma::precision::tf32;
    static constexpr int MMA_K = 8;       // m16n16k8
    template <class Frag>
    __device__ static void convert(Frag& f) {
        // Element-to-thread mapping is unspecified, but applying the same op to
        // every element is safe. Inputs are pre-rounded on the host, so this is
        // an identity op (toggle it off for H6: results must be bit-identical).
#pragma unroll
        for (int i = 0; i < f.num_elements; ++i) f.x[i] = nvcuda::wmma::__float_to_tf32(f.x[i]);
    }
};
