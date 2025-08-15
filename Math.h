//
// Created by matthew on 8/14/25.
//

#ifndef UNTITLED_MATH_H
#define UNTITLED_MATH_H

#include <mma.h>

#if CMAKE_CUDA_ARCHITECTURES >= 80 && CMAKE_CUDA_ARCHITECTURES < 90
#define TENSOR_SIZE
#else
// Performance is better when equivalent matrix dimensions
//M, N, and K are aligned to multiples of 16 bytes (or 128 bytes on A100).
namespace Math {
    using namespace nvcuda;

    template<int N>
    concept mult_16 = (N % 16 == 0);

    template<int ROWS, int COLS> requires mult_16<ROWS> && mult_16<COLS>
    concept valid_tensor = requires

    template<typename T, int ROWS, int COLS>
    class Tensor {
        T data[ROWS][COLS];

    public:
        auto operator+(const auto &other) {
        }

        auto operator+=(const auto &other) {
        }

        auto operator*(const auto &other) {
        }

        auto operator*=(const auto &other) {
        }
    };

    using Vector3f = Tensor<float, 1, 3>;
    using Matrix3f = Tensor<float, 3, 3>;
}


#endif //UNTITLED_MATH_H
