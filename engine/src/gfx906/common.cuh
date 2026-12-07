// gfx906 port: stand-in for ggml-cuda/common.cuh. The real one pulls ggml's HIP vendor header (its __shfl* macros collide with
// amd_hip_bf16.h and with ours) and the whole ggml-cuda device library. The engine's kernels need ggml-common.h's block structs and
// tables, vecdotq.cuh's helpers (below), nothing else.
#pragma once
#include "gfx906_compat.h"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml.h"   // enum ggml_type (the real common.cuh gets it through ggml-cuda.h)
#include "ggml-common.h"
#define WARP_SIZE 32   /* the engine's logical warp: half a wave64 */

// ---- the helpers vecdotq.cuh takes from ggml-cuda/common.cuh and vendors/hip.h (copied logic, no ggml-cuda device library needed)
#include <limits>
typedef int8_t int8x4_t __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ int __vsubss4(const int a, const int b) {
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    const int8x4_t c = __builtin_elementwise_sub_sat(va, vb);
    return reinterpret_cast<const int&>(c);
}
static __device__ __forceinline__ int __vsub4(const int a, const int b) {
    const unsigned int a_large = a | 0x80808080, b_small = b & 0x7f7f7f7f;
    const unsigned int result_low_7bits = a_large - b_small;
    const unsigned int should_flip_high_1bit = (a ^ ~b) & 0x80808080;
    return result_low_7bits ^ should_flip_high_1bit;
}
static __device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    const unsigned int x = a ^ b;
    const unsigned int ne_low_7bits = ((x & 0x7f7f7f7f) + 0x7f7f7f7f) & 0x80808080;
    const unsigned int ne_high_1bit = x & 0x80808080;
    return ((ne_low_7bits | ne_high_1bit) >> 7) * 0xff;
}
static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
    const uint32_t bits = x == 0 ? 0x00400000u : (uint32_t) x << 23;
    float r;
    memcpy(&r, &bits, sizeof(float));
    return r;
}
static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || (x == 0x7F && x != 0xFF)) return 0.0f;
    const int exp = (x >> 3) & 0xF, man = x & 0x7;
    const float raw = exp == 0 ? ldexpf((float) man, -9) : ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return raw / 2;
}
#include "type_traits.cuh"
