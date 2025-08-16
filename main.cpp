#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <ostream>
#include <vector>
#include <cuda_runtime.h>
#include "MatrixMults.cuh"

float test(std::function<MatrixMults::MatrixMult> testFunc, float const *a, float const *b, float *c, const int N) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const unsigned int runs = 100;

    float elapsed = 0.0f;
    float totalMili = 0.0f;

    for (int index = 0; index < runs; index++) {
        cudaEventRecord(start, 0);
        testFunc(a, b, c, N);
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsed, start, stop);
        totalMili += elapsed;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return totalMili / runs;
}


template<typename T>
void printMatrix(std::vector<T> const &a) {
    // assume squeare
    const int size = sqrt(a.size());

    std::cout << "[";
    for (int i = 0; i < size; i++) {
        std::cout << "[";
        for (int j = 0; j < size; j++) {
            std::cout << static_cast<int>(a[i * size + j]) << ", ";
        }
        std::cout << "]," << std::endl;
    }
    std::cout << "]" << std::endl;
}

int main() {
    // size of the matrix
    const int N = 17;
    const int SIZE = N * N;
    std::vector<float> h_a(SIZE);
    std::vector<float> h_b(SIZE);
    std::vector<float> h_c(SIZE);
    std::vector<float> h_d(SIZE);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            h_a[i * N + j] = sin(i);
            h_b[i * N + j] = cos(j);
        }
    }


    float *d_a;
    float *d_b;
    float *d_c;

    // Allocate memory on the GPU

    CUDA_CHECK(cudaMalloc(&d_a, SIZE * sizeof(float)));
    cudaMalloc(&d_b, SIZE * sizeof(float));
    cudaMalloc(&d_c, SIZE * sizeof(float));

    // You would then copy data from host to device
    cudaMemcpy(d_a, h_a.data(), SIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), SIZE * sizeof(float), cudaMemcpyHostToDevice);

    MatrixMults::callMultCPU(h_a.data(), h_b.data(), h_d.data(), N);

    std::cout << test(MatrixMults::callMultV2, d_a, d_b, d_c, N) << std::endl;

    cudaDeviceSynchronize();

    cudaMemcpy(h_c.data(), d_c, SIZE * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();


    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            assert(static_cast<int>(h_d[y * N + x]) == static_cast<int>(h_c[y * N + x]));
        }
    }
    return 0;
}
