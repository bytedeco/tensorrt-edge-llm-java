/* 最小 CUDA stub: JavaCPP 只需要看到类型, 不需要 kernel 内建语义。 */
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif

/* CUDA 内建变量与函数 (解析期占位) */
extern "C" {
extern int threadIdx_x, threadIdx_y, threadIdx_z;
extern int blockIdx_x, blockIdx_y, blockIdx_z;
extern int blockDim_x, blockDim_y, blockDim_z;
extern int gridDim_x, gridDim_y, gridDim_z;
int __syncthreads();
int __syncwarp();
int __ldg(int const*);
}
