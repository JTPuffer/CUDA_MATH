#include "MatrixMults.cuh"

namespace MatrixMults {
    extern "C" void callMultCPU(float const *a, float const *b, float *c, const int N) {
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                c[y * N + x] = 0;
                for (int index = 0; index < N; index++) {
                    c[y * N + x] += a[y * N + index] * b[index * N + x];
                }
            }
        }
    }
}
