/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// Based on http://www.iti.fh-flensburg.de/lang/algorithmen/sortieren/bitonic/bitonicen.htm

#include <assert.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
#include <helper_cuda.h>

#include "sortingNetworks_common.cuh"
#include "sortingNetworks_common.h"

////////////////////////////////////////////////////////////////////////////////
// Monolithic bitonic sort kernel for short arrays fitting into shared memory
////////////////////////////////////////////////////////////////////////////////
__global__ void
bitonicSortShared(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal, uint arrayLength, uint dir)
{
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    const uint tid  = threadIdx.x;
    const uint bdim = blockDim.x;

    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;

#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        s_key[tid + i * bdim] = d_SrcKey[i * bdim];
        s_val[tid + i * bdim] = d_SrcVal[i * bdim];
    }

    for (uint size = 2; size < arrayLength; size <<= 1) {
        for (uint stride = size / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);
#pragma unroll
            for (uint c = 0; c < SHARED_COMPARATORS_PER_THREAD; ++c) {
                uint t   = tid + c * bdim;
                uint ddd = dir ^ ((t & (size / 2)) != 0);
                uint pos = 2 * t - (t & (stride - 1));
                Comparator(s_key[pos], s_val[pos], s_key[pos + stride], s_val[pos + stride], ddd);
            }
        }
    }
    // Final merge
    for (uint stride = arrayLength / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);
#pragma unroll
        for (uint c = 0; c < SHARED_COMPARATORS_PER_THREAD; ++c) {
            uint t   = tid + c * bdim;
            uint pos = 2 * t - (t & (stride - 1));
            Comparator(s_key[pos], s_val[pos], s_key[pos + stride], s_val[pos + stride], dir);
        }
    }

    cg::sync(cta);
#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        d_DstKey[i * bdim] = s_key[tid + i * bdim];
        d_DstVal[i * bdim] = s_val[tid + i * bdim];
    }
}

////////////////////////////////////////////////////////////////////////////////
// Bitonic sort kernel for large arrays (not fitting into shared memory)
////////////////////////////////////////////////////////////////////////////////
// Bottom-level bitonic sort
// Almost the same as bitonicSortShared with the exception of
// even / odd subarrays being sorted in opposite directions
// Bitonic merge accepts both
// Ascending | descending or descending | ascending sorted pairs
__global__ void bitonicSortShared1(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal)
{
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    const uint tid  = threadIdx.x;
    const uint bdim = blockDim.x;

    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;

#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        s_key[tid + i * bdim] = d_SrcKey[i * bdim];
        s_val[tid + i * bdim] = d_SrcVal[i * bdim];
    }

    for (uint size = 2; size < SHARED_SIZE_LIMIT; size <<= 1) {
        for (uint stride = size / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);
#pragma unroll
            for (uint c = 0; c < SHARED_COMPARATORS_PER_THREAD; ++c) {
                uint t   = tid + c * bdim;
                uint ddd = (t & (size / 2)) != 0;
                uint pos = 2 * t - (t & (stride - 1));
                Comparator(s_key[pos], s_val[pos], s_key[pos + stride], s_val[pos + stride], ddd);
            }
        }
    }

    // Final merge: odd/even blocks sorted in opposite directions
    uint ddd_block = blockIdx.x & 1;
    for (uint stride = SHARED_SIZE_LIMIT / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);
#pragma unroll
        for (uint c = 0; c < SHARED_COMPARATORS_PER_THREAD; ++c) {
            uint t   = tid + c * bdim;
            uint pos = 2 * t - (t & (stride - 1));
            Comparator(s_key[pos], s_val[pos], s_key[pos + stride], s_val[pos + stride], ddd_block);
        }
    }

    cg::sync(cta);
#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        d_DstKey[i * bdim] = s_key[tid + i * bdim];
        d_DstVal[i * bdim] = s_val[tid + i * bdim];
    }
}

// Bitonic merge iteration for stride >= SHARED_SIZE_LIMIT
__global__ void bitonicMergeGlobal(uint *d_DstKey,
                                   uint *d_DstVal,
                                   uint *d_SrcKey,
                                   uint *d_SrcVal,
                                   uint  arrayLength,
                                   uint  size,
                                   uint  stride,
                                   uint  dir)
{
    uint global_comparatorI = blockIdx.x * blockDim.x + threadIdx.x;
    uint comparatorI        = global_comparatorI & (arrayLength / 2 - 1);

    // Bitonic merge
    uint ddd = dir ^ ((comparatorI & (size / 2)) != 0);
    uint pos = 2 * global_comparatorI - (global_comparatorI & (stride - 1));

    uint keyA = d_SrcKey[pos + 0];
    uint valA = d_SrcVal[pos + 0];
    uint keyB = d_SrcKey[pos + stride];
    uint valB = d_SrcVal[pos + stride];

    Comparator(keyA, valA, keyB, valB, ddd);

    d_DstKey[pos + 0]      = keyA;
    d_DstVal[pos + 0]      = valA;
    d_DstKey[pos + stride] = keyB;
    d_DstVal[pos + stride] = valB;
}

// Fused two-stride global merge: processes strides (stride) and (stride/2) in one launch.
// Each thread loads 4 elements at positions (p, p+half, p+stride, p+stride+half)
// where p has bits log2(half) and log2(stride) cleared.
// Requires stride >= 2*SHARED_SIZE_LIMIT (so both strides are "global"-sized).
__global__ void bitonicMergeGlobal2(uint *d_DstKey,
                                    uint *d_DstVal,
                                    uint *d_SrcKey,
                                    uint *d_SrcVal,
                                    uint  arrayLength,
                                    uint  size,
                                    uint  stride,
                                    uint  dir)
{
    uint gid       = blockIdx.x * blockDim.x + threadIdx.x;
    uint half      = stride >> 1;
    uint half_mask = half - 1;

    // Compose pos by inserting two zero bits at log2(half) and log2(half)+1 (=log2(stride))
    uint pos = (gid & half_mask) | ((gid & ~half_mask) << 2);

    // ddd determined by which size-block contains 'pos'.
    // Equivalent to original (gid & (size/2)) on the comparator-space index.
    uint ddd = dir ^ ((pos & size) != 0);

    uint k0 = d_SrcKey[pos];
    uint v0 = d_SrcVal[pos];
    uint k1 = d_SrcKey[pos + half];
    uint v1 = d_SrcVal[pos + half];
    uint k2 = d_SrcKey[pos + stride];
    uint v2 = d_SrcVal[pos + stride];
    uint k3 = d_SrcKey[pos + stride + half];
    uint v3 = d_SrcVal[pos + stride + half];

    // Stride = stride: pair (0,2) and (1,3)
    Comparator(k0, v0, k2, v2, ddd);
    Comparator(k1, v1, k3, v3, ddd);
    // Stride = half: pair (0,1) and (2,3)
    Comparator(k0, v0, k1, v1, ddd);
    Comparator(k2, v2, k3, v3, ddd);

    d_DstKey[pos]                  = k0;
    d_DstVal[pos]                  = v0;
    d_DstKey[pos + half]           = k1;
    d_DstVal[pos + half]           = v1;
    d_DstKey[pos + stride]         = k2;
    d_DstVal[pos + stride]         = v2;
    d_DstKey[pos + stride + half]  = k3;
    d_DstVal[pos + stride + half]  = v3;
}

// Fused four-stride global merge: processes strides (S, S/2, S/4, S/8) in one launch.
// Each thread loads 16 elements at positions (p + i * S/8) for i in [0,16).
// Requires stride >= 8*SHARED_SIZE_LIMIT? Actually only requires stride/8 >= SHARED so all
// four strides are above shared-merge territory. For our use we require stride >= 4*SHARED
// so that the smallest stride (S/8) is at least SHARED/2; we still let bitonicMergeShared
// pick up from SHARED/2 downward.  In practice we call this with stride >= 8*SHARED so
// stride/8 >= SHARED (clean handoff).
__global__ void bitonicMergeGlobal4(uint *d_DstKey,
                                    uint *d_DstVal,
                                    uint *d_SrcKey,
                                    uint *d_SrcVal,
                                    uint  arrayLength,
                                    uint  size,
                                    uint  stride,
                                    uint  dir)
{
    uint gid     = blockIdx.x * blockDim.x + threadIdx.x;
    uint stride8 = stride >> 3;
    uint mask8   = stride8 - 1;

    // Insert 4 zero bits at positions log2(S/8) .. log2(S)
    uint pos = (gid & mask8) | ((gid & ~mask8) << 4);

    uint ddd = dir ^ ((pos & size) != 0);

    uint k[16];
    uint v[16];
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        uint p = pos + i * stride8;
        k[i]   = d_SrcKey[p];
        v[i]   = d_SrcVal[p];
    }

    // Stride S (bit 3 of l)
#pragma unroll
    for (uint l = 0; l < 16; ++l) {
        if (!(l & 8)) Comparator(k[l], v[l], k[l | 8], v[l | 8], ddd);
    }
    // Stride S/2 (bit 2)
#pragma unroll
    for (uint l = 0; l < 16; ++l) {
        if (!(l & 4)) Comparator(k[l], v[l], k[l | 4], v[l | 4], ddd);
    }
    // Stride S/4 (bit 1)
#pragma unroll
    for (uint l = 0; l < 16; ++l) {
        if (!(l & 2)) Comparator(k[l], v[l], k[l | 2], v[l | 2], ddd);
    }
    // Stride S/8 (bit 0)
#pragma unroll
    for (uint l = 0; l < 16; ++l) {
        if (!(l & 1)) Comparator(k[l], v[l], k[l | 1], v[l | 1], ddd);
    }

#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        uint p     = pos + i * stride8;
        d_DstKey[p] = k[i];
        d_DstVal[p] = v[i];
    }
}

// Fused five-stride global merge: processes (S, S/2, S/4, S/8, S/16) in one launch.
// 32 elements per thread.  Use when stride >= 16*SHARED_SIZE_LIMIT for clean handoff.
__global__ void bitonicMergeGlobal5(uint *d_DstKey,
                                    uint *d_DstVal,
                                    uint *d_SrcKey,
                                    uint *d_SrcVal,
                                    uint  arrayLength,
                                    uint  size,
                                    uint  stride,
                                    uint  dir)
{
    uint gid      = blockIdx.x * blockDim.x + threadIdx.x;
    uint stride16 = stride >> 4;
    uint mask16   = stride16 - 1;

    // Insert 5 zero bits at positions log2(S/16)..log2(S)
    uint pos = (gid & mask16) | ((gid & ~mask16) << 5);
    uint ddd = dir ^ ((pos & size) != 0);

    uint k[32];
    uint v[32];
#pragma unroll
    for (uint i = 0; i < 32; ++i) {
        uint p = pos + i * stride16;
        k[i]   = d_SrcKey[p];
        v[i]   = d_SrcVal[p];
    }

    // Strides: bits 4,3,2,1,0
#pragma unroll
    for (uint l = 0; l < 32; ++l) if (!(l & 16)) Comparator(k[l], v[l], k[l | 16], v[l | 16], ddd);
#pragma unroll
    for (uint l = 0; l < 32; ++l) if (!(l & 8))  Comparator(k[l], v[l], k[l | 8],  v[l | 8],  ddd);
#pragma unroll
    for (uint l = 0; l < 32; ++l) if (!(l & 4))  Comparator(k[l], v[l], k[l | 4],  v[l | 4],  ddd);
#pragma unroll
    for (uint l = 0; l < 32; ++l) if (!(l & 2))  Comparator(k[l], v[l], k[l | 2],  v[l | 2],  ddd);
#pragma unroll
    for (uint l = 0; l < 32; ++l) if (!(l & 1))  Comparator(k[l], v[l], k[l | 1],  v[l | 1],  ddd);

#pragma unroll
    for (uint i = 0; i < 32; ++i) {
        uint p      = pos + i * stride16;
        d_DstKey[p] = k[i];
        d_DstVal[p] = v[i];
    }
}

// Combined bitonic merge steps for
// size > SHARED_SIZE_LIMIT and stride = [1 .. SHARED_SIZE_LIMIT / 2]
__global__ void bitonicMergeShared(uint *d_DstKey,
                                   uint *d_DstVal,
                                   uint *d_SrcKey,
                                   uint *d_SrcVal,
                                   uint  arrayLength,
                                   uint  size,
                                   uint  dir)
{
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint s_key[SHARED_SIZE_LIMIT];
    __shared__ uint s_val[SHARED_SIZE_LIMIT];

    const uint tid  = threadIdx.x;
    const uint bdim = blockDim.x;

    d_SrcKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_SrcVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstKey += blockIdx.x * SHARED_SIZE_LIMIT + tid;
    d_DstVal += blockIdx.x * SHARED_SIZE_LIMIT + tid;

#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        s_key[tid + i * bdim] = d_SrcKey[i * bdim];
        s_val[tid + i * bdim] = d_SrcVal[i * bdim];
    }

    // ddd is constant per block (since size/2 >= SHARED_SIZE_LIMIT/2 > blockDim, so the bit
    // log2(size/2) of comparatorI is in the blockIdx-portion).
    uint comparatorI_base = (blockIdx.x * (SHARED_SIZE_LIMIT / 2)) & ((arrayLength / 2) - 1);
    uint ddd              = dir ^ ((comparatorI_base & (size / 2)) != 0);

    for (uint stride = SHARED_SIZE_LIMIT / 2; stride > 0; stride >>= 1) {
        cg::sync(cta);
#pragma unroll
        for (uint c = 0; c < SHARED_COMPARATORS_PER_THREAD; ++c) {
            uint t   = tid + c * bdim;
            uint pos = 2 * t - (t & (stride - 1));
            Comparator(s_key[pos], s_val[pos], s_key[pos + stride], s_val[pos + stride], ddd);
        }
    }

    cg::sync(cta);
#pragma unroll
    for (uint i = 0; i < SHARED_ELEMS_PER_THREAD; ++i) {
        d_DstKey[i * bdim] = s_key[tid + i * bdim];
        d_DstVal[i * bdim] = s_val[tid + i * bdim];
    }
}

////////////////////////////////////////////////////////////////////////////////
// Interface function
////////////////////////////////////////////////////////////////////////////////
// Helper function (also used by odd-even merge sort)
extern "C" uint factorRadix2(uint *log2L, uint L)
{
    if (!L) {
        *log2L = 0;
        return 0;
    }
    else {
        for (*log2L = 0; (L & 1) == 0; L >>= 1, *log2L++)
            ;

        return L;
    }
}

extern "C" uint
bitonicSort(uint *d_DstKey, uint *d_DstVal, uint *d_SrcKey, uint *d_SrcVal, uint batchSize, uint arrayLength, uint dir)
{
    // Nothing to sort
    if (arrayLength < 2)
        return 0;

    // Only power-of-two array lengths are supported by this implementation
    uint log2L;
    uint factorizationRemainder = factorRadix2(&log2L, arrayLength);
    assert(factorizationRemainder == 1);

    dir = (dir != 0);

    uint blockCount  = batchSize * arrayLength / SHARED_SIZE_LIMIT;
    uint threadCount = SHARED_BLOCK_THREADS;

    if (arrayLength <= SHARED_SIZE_LIMIT) {
        assert((batchSize * arrayLength) % SHARED_SIZE_LIMIT == 0);
        bitonicSortShared<<<blockCount, threadCount>>>(d_DstKey, d_DstVal, d_SrcKey, d_SrcVal, arrayLength, dir);
    }
    else {
        bitonicSortShared1<<<blockCount, threadCount>>>(d_DstKey, d_DstVal, d_SrcKey, d_SrcVal);

        for (uint size = 2 * SHARED_SIZE_LIMIT; size <= arrayLength; size <<= 1) {
            unsigned stride = size / 2;
            // 5-stride fusion when stride >= 16*SHARED (clean handoff to 4-/2-/1-stride or shared)
            while (stride >= 16 * SHARED_SIZE_LIMIT) {
                uint totalThreads = (batchSize * arrayLength) / 32;
                uint blk          = 128;
                bitonicMergeGlobal5<<<totalThreads / blk, blk>>>(
                    d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
                stride >>= 5;
            }
            // 4-stride fusion when stride/8 >= SHARED (i.e. stride >= 8*SHARED)
            while (stride >= 8 * SHARED_SIZE_LIMIT) {
                uint totalThreads = (batchSize * arrayLength) / 16;
                uint blk          = 256;
                bitonicMergeGlobal4<<<totalThreads / blk, blk>>>(
                    d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
                stride >>= 4;
            }
            // 2-stride fusion when both strides global (stride >= 2*SHARED)
            while (stride >= 2 * SHARED_SIZE_LIMIT) {
                uint totalThreads = (batchSize * arrayLength) / 4;
                uint blk          = 256;
                bitonicMergeGlobal2<<<totalThreads / blk, blk>>>(
                    d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
                stride >>= 2;
            }
            // Remaining: at most one "global" stride (= SHARED_SIZE_LIMIT) before shared-merge
            if (stride >= SHARED_SIZE_LIMIT) {
                bitonicMergeGlobal<<<(batchSize * arrayLength) / 512, 256>>>(
                    d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, stride, dir);
                stride >>= 1;
            }
            // stride < SHARED_SIZE_LIMIT here -> finish in shared kernel
            bitonicMergeShared<<<blockCount, threadCount>>>(
                d_DstKey, d_DstVal, d_DstKey, d_DstVal, arrayLength, size, dir);
        }
    }

    return threadCount;
}
