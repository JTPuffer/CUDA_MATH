#include <algorithm>
#include <cassert>
#include <iostream>
#include <sys/types.h>
#include <thread>
#include <vector>
// #include <mma.h>
#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err = call;                                                   \
        if (err != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(err));                 \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

__global__ void Mult(float *a, float *b, float *c, int N) {
    const uint cols = blockIdx.x * blockDim.x + threadIdx.x;
    const uint rows = blockIdx.y * blockDim.y + threadIdx.y;

    if (cols < N && rows < N) {
        c[rows * N + cols] = 0;
        for (int index = 0; index < N; index++) {
            c[rows * N + cols] += a[rows * N + index] * b[index * N + cols];
        }
    }
}

void cpuMult(float const *a, float const *b, float *c, const int N) {
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            c[y * N + x] = 0;
            for (int index = 0; index < N; index++) {
                c[y * N + x] += a[y * N + index] * b[index * N + x];
            }
        }
    }
}

int main() {
    const int N = 16;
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
    dim3 threadsPerBlock(N, N);
    dim3 blocksPerGrid(1, 1);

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

    auto start = std::chrono::high_resolution_clock::now();

    Mult<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> duration = end - start;


    cpuMult(h_a.data(), h_b.data(), h_d.data(), N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c.data(), d_c, SIZE * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    for (int x = 0; x < N; x++) {
        for (int y = 0; y < N; y++) {
            assert(static_cast<int>(h_d[y * N + x]) ==static_cast<int>(h_c[y * N + x]));
        }
    }
    std::cout << "Kernel execution time: " << duration.count() * 1000.0f << " ms" << std::endl;
    return 0;
}
