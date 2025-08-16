//
// Created by matthew on 8/16/25.
//
//
//
#include "MatrixMults.cuh"
#define TILE_SIZE 16 // watch out for bank cahce misses due to threads accessing the same bank

__global__ void MultV2(float const *a, float const *b, float *c, const int N) {
    __shared__ float sharedA[TILE_SIZE][TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE][TILE_SIZE];

    const uint cols = threadIdx.x;
    const uint rows = threadIdx.y;

    const uint globalCols = blockIdx.x * blockDim.x + threadIdx.x;
    const uint globalRows = blockIdx.y * blockDim.y + threadIdx.y;

    float Cvalue = 0.0f;


    // so we gott load the threads
    for (int tileNo = 0; tileNo < (N + TILE_SIZE - 1) / TILE_SIZE; tileNo++) {
        // gotta check that the current thread is in bounds else 0

        if (cols + (tileNo * TILE_SIZE) > N || globalRows > N) {
            // meaning this thread should load 0 into the matrix
            sharedA[rows][cols] = 0.0f;
        } else {
            sharedA[rows][cols] = a[(globalRows * N) + (tileNo * TILE_SIZE) + cols];
        }

        if (rows + tileNo * TILE_SIZE > N || (globalCols) > N) {
            sharedB[rows][cols] = 0.0f;
        } else {
            sharedB[rows][cols] = b[(rows + tileNo * TILE_SIZE) * N + globalCols];
        }

        // syncs the threads that have all loaded there part of the tile
        __syncthreads();
        // if tile size was 32 bank could be a problem as shared b would be accessing hte same banks
        for (int index = 0; index < TILE_SIZE; index++) {
            Cvalue += sharedA[rows][index] * sharedB[index][cols];
        }
        __syncthreads();
    }

    if (globalRows < N && globalCols < N) {
        c[globalRows * N + globalCols] = Cvalue;
    }
}

namespace MatrixMult {
    extern "C" void callMultV2(float const *a, float const *b, float *c, const int N) {
        dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
        dim3 blocksPerGrid((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
        MultV2<<<blocksPerGrid, threadsPerBlock>>>(a, b, c, N);
    }
} // namespace MatrixMult
