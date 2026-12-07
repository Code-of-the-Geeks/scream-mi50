// gfx906_compat.h: the whole CUDA -> HIP/gfx906 (MI50, wave64, ROCm 6.3) shim of the Scream-P100 engine port.
// Force-included (-include) in every source, and reached through the cuda_runtime.h / cuda_fp16.h forwarders beside it.
// It REPLACES p100_compat.h (vmad/xmad/nanosleep) and the Strata tree's missing hip_compat/ headers. The sources keep their CUDA
// spellings (engine-32g's patch anchors match them): never rename cuda* in the engine, add a mapping here.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

#ifndef FNX_GFX906
#define FNX_GFX906 1
#endif

// ---------------------------------------------------------------- logical cards -> physical devices (Task E, single MI50)
// The engine is built for FNX_NCARD (2) logical cards and addresses them as devices 0..NCARD-1. With fewer physical devices
// visible (one MI50), logical card c runs on physical device c % ndev. The CURRENT LOGICAL card is kept per thread, so the
// engine's per-card caches keyed by cudaGetDevice (hc grid, IQ tables, smem flags, owned releases) stay per logical card.
// With ndev >= NCARD every mapping is the identity. Only the cuda* spellings are mapped: direct hip* calls (hip/peer.h,
// hip/rccl.h: FNX_PEER / FNX_PF_RCCL, which must be 0 on one card) see physical ids.
inline int fnx_phys_ndev() {
    static const int n = [] { int k = 0; if (hipGetDeviceCount(&k) != hipSuccess || k < 1) k = 1; return k; }();
    return n;
}
inline int fnx_phys_dev(int d) { return d < 0 ? d : d % fnx_phys_ndev(); }
inline int& fnx_logical_dev() { static thread_local int d = 0; return d; }
inline hipError_t fnx_set_device(int d) {
    const hipError_t e = hipSetDevice(fnx_phys_dev(d));
    if (e == hipSuccess) fnx_logical_dev() = d;
    return e;
}
inline hipError_t fnx_get_device(int* d) {
    int p = 0;
    const hipError_t e = hipGetDevice(&p);
    if (e != hipSuccess) return e;
    *d = fnx_phys_dev(fnx_logical_dev()) == p ? fnx_logical_dev() : p;   // a direct hipSetDevice elsewhere: the physical id
    return hipSuccess;
}
inline hipError_t fnx_get_device_properties(hipDeviceProp_t* prop, int d) { return hipGetDeviceProperties(prop, fnx_phys_dev(d)); }
inline hipError_t fnx_device_get_attribute(int* v, hipDeviceAttribute_t a, int d) { return hipDeviceGetAttribute(v, a, fnx_phys_dev(d)); }
inline hipError_t fnx_device_get_pci_bus_id(char* buf, int len, int d) { return hipDeviceGetPCIBusId(buf, len, fnx_phys_dev(d)); }
inline hipError_t fnx_device_can_access_peer(int* can, int d, int peer) {
    if (fnx_phys_dev(d) == fnx_phys_dev(peer)) { *can = 0; return hipSuccess; }   // one device: no peer path (host exchange)
    return hipDeviceCanAccessPeer(can, fnx_phys_dev(d), fnx_phys_dev(peer));
}
inline hipError_t fnx_device_enable_peer_access(int peer, unsigned flags) { return hipDeviceEnablePeerAccess(fnx_phys_dev(peer), flags); }
inline hipError_t fnx_memcpy_peer_async(void* dst, int dd, const void* src, int sd, size_t n, hipStream_t s) {
    return hipMemcpyPeerAsync(dst, fnx_phys_dev(dd), src, fnx_phys_dev(sd), n, s);
}

// ---------------------------------------------------------------- cuda* -> hip* (runtime API)
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaSetDevice fnx_set_device
#define cudaGetDevice fnx_get_device
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceProperties fnx_get_device_properties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetAttribute fnx_device_get_attribute
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceCanAccessPeer fnx_device_can_access_peer
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaMemGetInfo hipMemGetInfo
// streams / events / graphs
#define cudaStream_t hipStream_t
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamWaitEvent(s, e, f) hipStreamWaitEvent((s), (e), (f))
#define cudaStreamAddCallback hipStreamAddCallback
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDestroy hipEventDestroy
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
// CUDA 12's 3-arg instantiate (exec, graph, flags) -> HIP's 5-arg form
#define cudaGraphInstantiate(ge, g, f) hipGraphInstantiate((ge), (g), nullptr, nullptr, 0)
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphDestroy hipGraphDestroy
// memory
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyKind hipMemcpyKind
// pinned host memory: the 32g mode's backbone. cudaHostAlloc/cudaMallocHost -> hipHostMalloc (flags have the same meaning)
#define cudaHostAlloc(p, n, f) hipHostMalloc((p), (n), (f))
#define cudaMallocHost(p, n) hipHostMalloc((p), (n), 0)
#define cudaFreeHost hipHostFree
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
// symbols
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
// profiler hooks are no-ops here
#define cudaProfilerStart() hipSuccess
#define cudaProfilerStop() hipSuccess
// templates, not macros: a macro breaks on template-ids with commas
template <class F> static inline hipError_t cudaFuncSetAttribute(F f, hipFuncAttribute a, int v) { return hipFuncSetAttribute((const void*) f, a, v); }
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
template <class F> static inline hipError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F f, int bs, size_t sm) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(n, (const void*) f, bs, sm);
}


// ---- extras the q4e engine uses (engine-q4e/, 2-card build: peer calls compile, are gated at runtime by hardware/NCARD surgery in Task E)
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemcpyPeerAsync fnx_memcpy_peer_async
#define cudaDeviceEnablePeerAccess fnx_device_enable_peer_access
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorPeerAccessUnsupported hipErrorPeerAccessUnsupported
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#ifdef Q4E_GFX906
// q4e does not force-include engine/src/hip/fnx_hip.h, so the 4/8-byte __ldcg lives here (engine/ gets it from fnx_hip.h)
template <typename T> __device__ __forceinline__ T __ldcg(const T* p) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "__ldcg: 4 or 8 bytes");
    if constexpr (sizeof(T) == 4) {
        const unsigned u = __hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        T r; __builtin_memcpy(&r, &u, 4); return r;
    } else {
        const unsigned long long u = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        T r; __builtin_memcpy(&r, &u, 8); return r;
    }
}
#endif

// ---------------------------------------------------------------- device intrinsics
// __ldg: plain loads on gfx906 (works for uint4/int4/float4 too)
#ifndef FNX_NO_LDG
template <class T> __device__ __forceinline__ T __ldg(const T* p) { return *p; }
#endif

// wave64: the source's "warp" is the 32-lane half of a wave. Masks are ignored, width is pinned to 32: xor <= 16 stays in its half,
// up/down/idx need width=32 to behave as a 32-lane warp.
#define __shfl_xor_sync(m, v, o, ...)  __shfl_xor((v), (o), 32)
#define __shfl_up_sync(m, v, o, ...)   __shfl_up((v), (o), 32)
#define __shfl_down_sync(m, v, o, ...) __shfl_down((v), (o), 32)
#define __shfl_sync(m, v, l, ...)      __shfl((v), (l), 32)
#define __syncwarp(...) ((void) 0)
// 32-bit ballot of the logical warp (lane & 32 picks the half). blockDim.x is a multiple of 32, halves are tid-aligned.
__device__ __forceinline__ unsigned fnx_ballot32(bool p) { return (unsigned) (__ballot(p) >> (threadIdx.x & 32)); }
#define __ballot_sync(m, p) fnx_ballot32(p)
// __any_sync / __all_sync on the half-wave
__device__ __forceinline__ int fnx_any32(bool p) { return fnx_ballot32(p) != 0u; }
__device__ __forceinline__ int fnx_all32(bool p) { return fnx_ballot32(p) == 0xffffffffu; }
#define __any_sync(m, p) fnx_any32(p)
#define __all_sync(m, p) fnx_all32(p)

// __ldcg / __ldcv: loads that must not be served from a stale L1 (cross-block data behind the hc grid barrier): relaxed atomic loads.
// (fnx_hip.h defines the 4/8-byte __ldcg template; ours is the generic scalar one it overrides, so it is only used if that is absent.)
// 16-byte __ldcg (p100_moe_rows.cuh group_load reads uint4 rows "past L1"): fnx_hip.h's template only does 4/8 bytes; this non-template
// overload wins for uint4. Two 64-bit relaxed agent-scope atomic loads (glc): not served from the non-coherent L1.
__device__ __forceinline__ uint4 __ldcg(const uint4* p) {
    const unsigned long long* q = reinterpret_cast<const unsigned long long*>(p);
    const unsigned long long a = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long b = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return make_uint4((unsigned) a, (unsigned) (a >> 32), (unsigned) b, (unsigned) (b >> 32));
}
__device__ __forceinline__ float4 __ldcg(const float4* p) {
    const uint4 u = __ldcg(reinterpret_cast<const uint4*>(p));
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}
#define CUDART_CB   /* hipStreamCallback_t is a plain function pointer */
#define __ldcv(p) __hip_atomic_load((p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
#define __trap() __builtin_trap()

// the wait loops' short sleep (sm_70 __nanosleep): s_sleep is in units of 64 clocks
__device__ __forceinline__ void fnx_nanosleep(unsigned) { __builtin_amdgcn_s_sleep(1); }
#define __nanosleep fnx_nanosleep

// the clock the engine's timeouts read ("%globaltimer", ns on NVIDIA): wall_clock64() is 100 MHz on gfx9 -> ns
__device__ __forceinline__ unsigned long long fnx_globaltimer() { return (unsigned long long) wall_clock64() * 10ull; }

// ---------------------------------------------------------------- __dp4a: NATIVE v_dot4_i32_i8 (PORTMAP/CORRECTIONS: gfx906 has it)
// p100_compat.h had two emulations (fnx_dp4a_vmad / fnx_dp4a_xmad, bit-identical sums); both names are kept (dense.cuh, hc.cuh,
// iq3s_x.cuh name them) and map to the one instruction.
__device__ __forceinline__ int fnx_dp4a_c(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
__device__ __forceinline__ int fnx_dp4a_vmad(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
__device__ __forceinline__ int fnx_dp4a_xmad(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#define FNX_DP4A_FORMS 1
#define __dp4a fnx_dp4a_vmad
// ggml's own name (vecdotq.cuh in ggml-cuda/common.cuh): the same instruction
__device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
// Task E: cudaDeviceGetPCIBusId through the logical->physical map (fnx_hip.h leaves it to us under FNX_GFX906)
#define cudaDeviceGetPCIBusId fnx_device_get_pci_bus_id
