// P01 Week 3 — Tiled SGEMM: stage A and B tiles in __shared__ memory.
//
// The point: a TILE_DIM x TILE_DIM tile of A loaded once is reused TILE_DIM
// times from shared memory instead of being re-read from global. That is the
// arithmetic-intensity win you computed for the naive kernel in Week 2.
#include "sgemm.cuh"

#ifndef TILED_PATCH
#define TILED_PATCH 8 // default when make gets no PATCH=
#endif
constexpr int PATCH = TILED_PATCH; // each thread computes PATCH x PATCH of C
static_assert(PATCH % 4 == 0, "PATCH must be a multiple of 4");

constexpr int PAD = 4;

constexpr int GROUP = PATCH < 4 ? PATCH : 4; // 4 when PATCH is 8

__device__ __forceinline__ int bslot(int tx, int p){
    return (p / GROUP) * (TILE_DIM * GROUP)
        + tx * GROUP
        + p % GROUP;
}

__device__ __forceinline__ void loadvalues(const float *A, const float *B, int M, int N, int K,
    int row, int col, int ka, int tx, int ty, float *na, float *nb){
        #pragma unroll
        for(int p = 0 ; p < PATCH; p++){
            na[p] = (row + p < M && (ka + tx) < K) ? A[(row + p) * K + (ka + tx)] : 0.0f;
            nb[p] = ((ka + ty) < K && (col + p) < N) ? B[(ka + ty) * N + (col + p)] : 0.0f;
        }
}

    // TODO: tiled version.
    //   - declare __shared__ float As[TILE_DIM][TILE_DIM], Bs[...]
    //   - loop over the K dimension in ceil(K / TILE_DIM) tiles:
    //       * cooperatively load one A tile and one B tile (zero-pad out-of-range
    //         elements so ragged M/N/K stay correct)
    //       * __syncthreads()
    //       * accumulate the TILE_DIM partial products from shared memory
    //       * __syncthreads() before overwriting the tiles on the next iteration
    //   - write C = alpha * acc + beta * C, guarded by the M/N bounds
    //
    // Bank conflicts: shared memory has 32 banks, 4 bytes wide. For a
    // [TILE_DIM][TILE_DIM] float array with TILE_DIM == 32, work out which bank
    // element [r][c] lands in. Then: when the 32 lanes of a warp each read a
    // different row of the SAME column, how many distinct banks do they hit?
    // Find the fix yourself — but measure first with ncu
    // (l1tex__data_bank_conflicts_pipe_lsu_mem_shared*) so the README records
    // the before/after rather than just the fix.
    __global__ void sgemmTiledKernel(int M, int N, int K, float alpha,
                                     const float *A, const float *B,
                                     float beta, float *C)
{
    // TODO
    __shared__ __align__(16) float dATile[TILE_DIM][TILE_DIM * PATCH + PAD];
    __shared__ __align__(16) float dBTile[TILE_DIM][TILE_DIM * PATCH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int col = (threadIdx.x + blockDim.x * blockIdx.x) * PATCH;
    int row = (threadIdx.y + blockDim.y * blockIdx.y) * PATCH; // rows 

    // if (col >= N || row >= M){
    //     return;
    // }

    float psum[PATCH][PATCH]; //= 0;
    #pragma unroll
    for(int p =0; p < PATCH; p++){
        #pragma unroll
        for(int i = 0; i < PATCH; i++)
            psum[p][i] = 0.0f;
    }

    int numPhases = (K + TILE_DIM - 1 )/ TILE_DIM;

    float na[PATCH], nb[PATCH];
    loadvalues(A, B, M, N, K, row, col, 0, tx, ty, na, nb);

    for (int i = 0; i < numPhases; i++){
        int ka = i * TILE_DIM;// + tx;
        
        // #pragma unroll
        // for(int p = 0; p < PATCH; p++){
        //     dATile[tx][bslot(ty, p)] = (row + p < M && (ka + tx) < K) ? A[(row + p) * K + (ka + tx)] : 0.0f;
        //     dBTile[ty][bslot(tx, p)] = ((ka + ty) < K && (col + p) < N) ? B[(ka + ty) * N + (col + p)] : 0.0f;
        // }
        // #pragma unroll
        // for(int g = 0; g < PATCH; g+=4){
        //     float va[4], vb[4];

        //     #pragma unroll
        //     for(int q = 0; q < 4; q++){
        //         int p = g + q;
        //         va[q] = (row + p < M && (ka + tx) < K) ? A[(row + p) * K + (ka + tx)] : 0.0f;
        //         vb[q] = ((ka + ty) < K && (col + p) < N) ? B[(ka + ty) * N + (col + p)] : 0.0f;

        //     }

        //     *(float4 *) &dATile[tx][bslot(ty, g)] = make_float4(va[0], va[1], va[2], va[3]);
        //     *(float4 *) &dBTile[ty][bslot(tx, g)] = make_float4(vb[0], vb[1], vb[2], vb[3]);
        // }

        #pragma unroll
        for (int g = 0; g < PATCH; g += 4){
            *(float4 *)&dATile[tx][bslot(ty, g)] = make_float4(na[g], na[g + 1], na[g + 2], na[g + 3]);
            *(float4 *)&dBTile[ty][bslot(tx, g)] = make_float4(nb[g], nb[g + 1], nb[g + 2], nb[g + 3]);
        }

        __syncthreads();

        // prefetch next tile
        loadvalues(A, B, M, N, K, row, col, (i + 1) * TILE_DIM, tx, ty, na, nb);

        #pragma unroll
        for(int j = 0; j < TILE_DIM; j++){
            
            float a[PATCH], b[PATCH];

            #pragma unroll
            for(int p = 0; p < PATCH; p++){
                a[p] = dATile[j][bslot(ty, p)];
                b[p] = dBTile[j][bslot(tx, p)];
            }

            #pragma unroll
            for(int p = 0; p < PATCH; p++){
                #pragma unroll
                for(int q = 0; q < PATCH; q++){
                    psum[p][q] += a[p] * b[q];
                }
            }
        }        
        // psum += A[K * row + i] * B[i * N + col];
        __syncthreads();
    }

    #pragma unroll
    for(int p = 0; p < PATCH; p++){
        #pragma unroll
        for(int q = 0; q < PATCH; q++){
            if (row + p < M && col + q < N)
                C[(row + p) * N + (col + q)] = alpha * psum[p][q] + beta * C[(row + p) * N + (col + q)];
        }
    }
}

// No default argument here: C++ allows it on the DECLARATION only (sgemm.cuh).
void sgemm_tiled(int M, int N, int K, float alpha,
                 const float *dA, const float *dB,
                 float beta, float *dC, dim3 block) {
    // The block shape is NOT free for this kernel: the shared tiles are
    // [TILE_DIM][TILE_DIM] and the cooperative load assumes one element per
    // thread, so anything else either leaves part of the tile unloaded or
    // indexes past it. A zero extent means "no override" and gets the only
    // legal shape; anything else is rejected loudly rather than silently
    // producing wrong answers.
    const dim3 blockSize = (block.x == 0 || block.y == 0)
                         ? dim3(TILE_DIM, TILE_DIM) : block;
    if (blockSize.x != TILE_DIM || blockSize.y != TILE_DIM) {
        fprintf(stderr,
                "sgemm_tiled: block must be %dx%d (shared tiles are sized by "
                "TILE_DIM), got %ux%u. Rebuild with TILE=%u to change it.\n",
                TILE_DIM, TILE_DIM, blockSize.x, blockSize.y, blockSize.x);
        exit(EXIT_FAILURE);
    }
    
    dim3 gridSize ((N + blockSize.x * PATCH- 1) / (blockSize.x * PATCH),
                   (M + blockSize.y * PATCH - 1) / (blockSize.y * PATCH));

    sgemmTiledKernel<<<gridSize, blockSize>>>(M, N, K, alpha, dA, dB, beta, dC);
    CUDA_CHECK(cudaGetLastError());
    
}
