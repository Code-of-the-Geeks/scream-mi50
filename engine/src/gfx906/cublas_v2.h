// gfx906 port: cuBLAS names -> hipBLAS (rocBLAS/Tensile backend; no tensor ops on gfx906, the math-mode setter is harmless)
#pragma once
#include "gfx906_compat.h"
#ifndef HIPBLAS_V2
#define HIPBLAS_V2 1
#endif
#include <hipblas/hipblas.h>
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define cublasGemmAlgo_t hipblasGemmAlgo_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSetMathMode(h, m) HIPBLAS_STATUS_SUCCESS   /* gfx906 has no tensor-op math mode */
#define cublasGemmEx hipblasGemmEx
#define cublasSgemm hipblasSgemm
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_ALGO1 HIPBLAS_GEMM_DEFAULT   /* explicit-algo selection does not exist in rocBLAS: default heuristics */
#define CUBLAS_GEMM_ALGO4 HIPBLAS_GEMM_DEFAULT
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
