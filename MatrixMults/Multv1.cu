//
// Created by matthew on 8/16/25.
//
#include "MatrixMults.cuh"


__global__ void Mult(float const *a, float const *b, float *c, int N) {
    const uint cols = blockIdx.x * blockDim.x + threadIdx.x;
    const uint rows = blockIdx.y * blockDim.y + threadIdx.y;

    if (cols < N && rows < N) {
        c[rows * N + cols] = 0;
        for (int index = 0; index < N; index++) {
            c[rows * N + cols] += a[rows * N + index] * b[index * N + cols];
        }
    }
}


namespace MatrixMults {
    extern "C" void callMultV1(float const *a, float const *b, float *c, const int N) {
        // assert(N * N <= 1024); // exceeds the thread limit
        dim3 threadsPerBlock(N, N);
        dim3 blocksPerGrid(1, 1);
        (Mult<<<blocksPerGrid, threadsPerBlock>>>(a, b, c, N));
    }
} // namespace MatrixMults
