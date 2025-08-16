//
// Created by matthew on 8/16/25.
//

#ifndef UNTITLED_MATRIXMULTS_CUH
#define UNTITLED_MATRIXMULTS_CUH

#define CUDA_CHECK(call)                                                                                               \
    do {                                                                                                               \
        cudaError_t err = call;                                                                                        \
        if (err != cudaSuccess) {                                                                                      \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));                 \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)
#define KERNEL_CHECK(call)                                                                                             \
    do {                                                                                                               \
        call;                                                                                                          \
        cudaError_t err = cudaGetLastError();                                                                          \
        if (err != cudaSuccess) {                                                                                      \
            fprintf(stderr, "CUDA kernel error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)

namespace MatrixMults {
    using MatrixMult = void(float const *a, float const *b, float *c, const int N);


    extern "C" void callMultCPU(float const *a, float const *b, float *c, const int N);

    extern "C" void callMultV1(float const *a, float const *b, float *c, const int N);

    extern "C" void callMultV2(float const *a, float const *b, float *c, const int N);
} // namespace MatrixMults
#endif // UNTITLED_MATRIXMULTS_CUH
