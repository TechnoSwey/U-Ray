/*
 * U-Ray's built-in CPU kernels.
 *
 * This file has no third-party dependencies.  AVX-512, AVX2, and scalar
 * implementations are selected at runtime so the same source can be built
 * for machines with different x86 capabilities.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define URAY_X86_GNU 1
#else
#define URAY_X86_GNU 0
#endif

int uray_sum_all(size_t count, const double *values, double *result) {
    if (result == NULL || (count > 0 && values == NULL)) return 1;
    double total = 0.0;
    double correction = 0.0;
    for (size_t index = 0; index < count; ++index) {
        double value = values[index];
        if (!isfinite(value)) return 2;
        double next = total + value;
        if (!isfinite(next)) return 2;
        if (fabs(total) >= fabs(value)) {
            correction += (total - next) + value;
        } else {
            correction += (value - next) + total;
        }
        if (!isfinite(correction)) return 2;
        total = next;
    }
    double sum = total + correction;
    if (!isfinite(sum)) return 2;
    *result = sum;
    return 0;
}

int uray_softmax_cross_entropy_forward(
    size_t rows,
    size_t classes,
    const double *logits,
    const double *targets,
    double *probabilities,
    double *loss
) {
    if (
        rows == 0 || classes == 0 || logits == NULL || targets == NULL ||
        probabilities == NULL || loss == NULL
    ) return 1;

    double total_loss = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * classes;
        double maximum = -INFINITY;
        for (size_t column = 0; column < classes; ++column) {
            double value = logits[offset + column];
            if (!isfinite(value)) return 2;
            if (value > maximum) maximum = value;
        }

        double total = 0.0;
        for (size_t column = 0; column < classes; ++column) {
            double value = exp(logits[offset + column] - maximum);
            if (!isfinite(value)) return 2;
            probabilities[offset + column] = value;
            total += value;
        }
        if (!isfinite(total) || total <= 0.0) return 2;

        for (size_t column = 0; column < classes; ++column) {
            size_t index = offset + column;
            double target = targets[index];
            if (!isfinite(target)) return 2;
            double probability = probabilities[index] / total;
            probabilities[index] = probability;
            double safe_probability = probability > 1e-12
                ? probability : 1e-12;
            total_loss -= target * log(safe_probability);
        }
    }

    *loss = total_loss / (double) rows;
    return isfinite(*loss) ? 0 : 2;
}

int uray_softmax_cross_entropy_backward(
    size_t rows,
    size_t classes,
    const double *probabilities,
    const double *targets,
    double gradient,
    double *result
) {
    if (
        rows == 0 || classes == 0 || probabilities == NULL ||
        targets == NULL || result == NULL || !isfinite(gradient)
    ) return 1;

    size_t count = rows * classes;
    for (size_t index = 0; index < count; ++index) {
        double probability = probabilities[index];
        double target = targets[index];
        if (!isfinite(probability) || !isfinite(target)) return 2;
        result[index] = (probability - target) * gradient / (double) rows;
        if (!isfinite(result[index])) return 2;
    }
    return 0;
}

int uray_softmax_cross_entropy_indices_forward(
    size_t rows, size_t classes,
    const double *logits, const size_t *targets,
    double *probabilities, double *loss
) {
    if (
        rows == 0 || classes == 0 || rows > SIZE_MAX / classes ||
        rows * classes > SIZE_MAX / sizeof(double) ||
        logits == NULL || targets == NULL || probabilities == NULL ||
        loss == NULL
    ) return 1;
    for (size_t row = 0; row < rows; ++row) {
        if (targets[row] >= classes) return 1;
    }

    double total_loss = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * classes;
        double maximum = -INFINITY;
        for (size_t column = 0; column < classes; ++column) {
            double value = logits[offset + column];
            if (!isfinite(value)) return 2;
            if (value > maximum) maximum = value;
        }

        double total = 0.0;
        for (size_t column = 0; column < classes; ++column) {
            double value = exp(logits[offset + column] - maximum);
            if (!isfinite(value)) return 2;
            probabilities[offset + column] = value;
            total += value;
        }
        if (!isfinite(total) || total <= 0.0) return 2;

        for (size_t column = 0; column < classes; ++column) {
            probabilities[offset + column] /= total;
        }
        double probability = probabilities[offset + targets[row]];
        total_loss -= log(probability > 1e-12 ? probability : 1e-12);
    }

    *loss = total_loss / (double)rows;
    return isfinite(*loss) ? 0 : 2;
}

int uray_softmax_cross_entropy_indices_backward(
    size_t rows, size_t classes,
    const double *probabilities, const size_t *targets,
    double gradient, double *result
) {
    if (
        rows == 0 || classes == 0 || rows > SIZE_MAX / classes ||
        rows * classes > SIZE_MAX / sizeof(double) ||
        probabilities == NULL || targets == NULL || result == NULL ||
        !isfinite(gradient)
    ) return 1;
    for (size_t row = 0; row < rows; ++row) {
        if (targets[row] >= classes) return 1;
    }

    double scale = gradient / (double)rows;
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * classes;
        for (size_t column = 0; column < classes; ++column) {
            double probability = probabilities[offset + column];
            if (!isfinite(probability)) return 2;
            result[offset + column] =
                (probability - (column == targets[row] ? 1.0 : 0.0)) * scale;
            if (!isfinite(result[offset + column])) return 2;
        }
    }
    return 0;
}

static void gemm_scalar(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double total = 0.0;
            for (size_t p = 0; p < k; ++p) {
                total += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = total;
        }
    }
}

#if URAY_X86_GNU
__attribute__((target("avx512f,fma")))
static void gemm_avx512(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    size_t i = 0;
    size_t j = 0;

    for (; i + 8 <= m; i += 8) {
        for (j = 0; j + 16 <= n; j += 16) {
            __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
            __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
            __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
            __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
            __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
            __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
            __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
            __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();

            for (size_t p = 0; p < k; ++p) {
                __m512d b0 = _mm512_loadu_pd(b + p * n + j);
                __m512d b1 = _mm512_loadu_pd(b + p * n + j + 8);
                __m512d a0 = _mm512_set1_pd(a[(i + 0) * k + p]);
                __m512d a1 = _mm512_set1_pd(a[(i + 1) * k + p]);
                __m512d a2 = _mm512_set1_pd(a[(i + 2) * k + p]);
                __m512d a3 = _mm512_set1_pd(a[(i + 3) * k + p]);
                __m512d a4 = _mm512_set1_pd(a[(i + 4) * k + p]);
                __m512d a5 = _mm512_set1_pd(a[(i + 5) * k + p]);
                __m512d a6 = _mm512_set1_pd(a[(i + 6) * k + p]);
                __m512d a7 = _mm512_set1_pd(a[(i + 7) * k + p]);

                c00 = _mm512_fmadd_pd(a0, b0, c00);
                c01 = _mm512_fmadd_pd(a0, b1, c01);
                c10 = _mm512_fmadd_pd(a1, b0, c10);
                c11 = _mm512_fmadd_pd(a1, b1, c11);
                c20 = _mm512_fmadd_pd(a2, b0, c20);
                c21 = _mm512_fmadd_pd(a2, b1, c21);
                c30 = _mm512_fmadd_pd(a3, b0, c30);
                c31 = _mm512_fmadd_pd(a3, b1, c31);
                c40 = _mm512_fmadd_pd(a4, b0, c40);
                c41 = _mm512_fmadd_pd(a4, b1, c41);
                c50 = _mm512_fmadd_pd(a5, b0, c50);
                c51 = _mm512_fmadd_pd(a5, b1, c51);
                c60 = _mm512_fmadd_pd(a6, b0, c60);
                c61 = _mm512_fmadd_pd(a6, b1, c61);
                c70 = _mm512_fmadd_pd(a7, b0, c70);
                c71 = _mm512_fmadd_pd(a7, b1, c71);
            }

#define STORE_ROW(r) \
            _mm512_storeu_pd(c + (i + r) * n + j, c##r##0); \
            _mm512_storeu_pd(c + (i + r) * n + j + 8, c##r##1)
            STORE_ROW(0);
            STORE_ROW(1);
            STORE_ROW(2);
            STORE_ROW(3);
            STORE_ROW(4);
            STORE_ROW(5);
            STORE_ROW(6);
            STORE_ROW(7);
#undef STORE_ROW
        }
        for (; j < n; ++j) {
            for (size_t r = 0; r < 8; ++r) {
                double total = 0.0;
                for (size_t p = 0; p < k; ++p) {
                    total += a[(i + r) * k + p] * b[p * n + j];
                }
                c[(i + r) * n + j] = total;
            }
        }
        j = 0;
    }

    if (i < m) {
        gemm_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}

__attribute__((target("avx2,fma")))
static void gemm_avx2(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    size_t i = 0;
    size_t j = 0;

    for (; i + 6 <= m; i += 6) {
        for (j = 0; j + 8 <= n; j += 8) {
            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
            __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
            __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

            for (size_t p = 0; p < k; ++p) {
                __m256d b0 = _mm256_loadu_pd(b + p * n + j);
                __m256d b1 = _mm256_loadu_pd(b + p * n + j + 4);
                __m256d a0 = _mm256_broadcast_sd(a + (i + 0) * k + p);
                __m256d a1 = _mm256_broadcast_sd(a + (i + 1) * k + p);
                __m256d a2 = _mm256_broadcast_sd(a + (i + 2) * k + p);
                __m256d a3 = _mm256_broadcast_sd(a + (i + 3) * k + p);
                __m256d a4 = _mm256_broadcast_sd(a + (i + 4) * k + p);
                __m256d a5 = _mm256_broadcast_sd(a + (i + 5) * k + p);

                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                c20 = _mm256_fmadd_pd(a2, b0, c20);
                c21 = _mm256_fmadd_pd(a2, b1, c21);
                c30 = _mm256_fmadd_pd(a3, b0, c30);
                c31 = _mm256_fmadd_pd(a3, b1, c31);
                c40 = _mm256_fmadd_pd(a4, b0, c40);
                c41 = _mm256_fmadd_pd(a4, b1, c41);
                c50 = _mm256_fmadd_pd(a5, b0, c50);
                c51 = _mm256_fmadd_pd(a5, b1, c51);
            }

#define STORE_ROW(r) \
            _mm256_storeu_pd(c + (i + r) * n + j, c##r##0); \
            _mm256_storeu_pd(c + (i + r) * n + j + 4, c##r##1)
            STORE_ROW(0);
            STORE_ROW(1);
            STORE_ROW(2);
            STORE_ROW(3);
            STORE_ROW(4);
            STORE_ROW(5);
#undef STORE_ROW
        }
        for (; j < n; ++j) {
            for (size_t r = 0; r < 6; ++r) {
                double total = 0.0;
                for (size_t p = 0; p < k; ++p) {
                    total += a[(i + r) * k + p] * b[p * n + j];
                }
                c[(i + r) * n + j] = total;
            }
        }
        j = 0;
    }

    if (i < m) {
        gemm_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}
#endif

void uray_matmul(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, double *c
) {
    if (m == 0 || k == 0 || n == 0 || a == NULL || b == NULL || c == NULL) {
        return;
    }
#if URAY_X86_GNU
    __builtin_cpu_init();
    if (n >= 16 && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx512(m, k, n, a, b, c);
        return;
    }
    if (n >= 8 && __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx2(m, k, n, a, b, c);
        return;
    }
#endif
    gemm_scalar(m, k, n, a, b, c);
}

int uray_all_finite(size_t count, const double *values);

int uray_matmul_ex(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c
) {
    if (
        m == 0 || k == 0 || n == 0 || a == NULL || b == NULL || c == NULL ||
        (transpose_a != 0 && transpose_a != 1) ||
        (transpose_b != 0 && transpose_b != 1)
    ) return 1;
    if (!uray_all_finite(m * k, a) || !uray_all_finite(k * n, b)) return 2;

    const double *matrix_a = a;
    const double *matrix_b = b;
    double *packed_a = NULL;
    double *packed_b = NULL;
    if (transpose_a) {
        if (m > SIZE_MAX / k || m * k > SIZE_MAX / sizeof(double)) return 3;
        packed_a = malloc(m * k * sizeof(double));
        if (packed_a == NULL) return 3;
        for (size_t row = 0; row < m; ++row) {
            for (size_t column = 0; column < k; ++column) {
                packed_a[row * k + column] = a[column * m + row];
            }
        }
        matrix_a = packed_a;
    }
    if (transpose_b) {
        if (k > SIZE_MAX / n || k * n > SIZE_MAX / sizeof(double)) {
            free(packed_a);
            return 3;
        }
        packed_b = malloc(k * n * sizeof(double));
        if (packed_b == NULL) {
            free(packed_a);
            return 3;
        }
        for (size_t row = 0; row < k; ++row) {
            for (size_t column = 0; column < n; ++column) {
                packed_b[row * n + column] = b[column * k + row];
            }
        }
        matrix_b = packed_b;
    }
    uray_matmul(m, k, n, matrix_a, matrix_b, c);
    free(packed_a);
    free(packed_b);
    return 0;
}

int uray_reduce_sum_rows(
    size_t rows, size_t features, const double *input, double *output
) {
    if (rows == 0 || features == 0 || input == NULL || output == NULL) return 1;
    if (!uray_all_finite(rows * features, input)) return 2;
    for (size_t feature = 0; feature < features; ++feature) {
        double total = 0.0;
        for (size_t row = 0; row < rows; ++row) {
            total += input[row * features + feature];
        }
        if (!isfinite(total)) return 2;
        output[feature] = total;
    }
    return 0;
}

int uray_matmul_bias(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, const double *bias,
    int transpose_right, double *c
) {
    if (
        m == 0 || k == 0 || n == 0 || a == NULL || b == NULL ||
        bias == NULL || c == NULL ||
        (transpose_right != 0 && transpose_right != 1)
    ) return 1;
    if (
        !uray_all_finite(m * k, a) || !uray_all_finite(k * n, b) ||
        !uray_all_finite(n, bias)
    ) return 2;
    if (transpose_right) {
        if (k > SIZE_MAX / n || k * n > SIZE_MAX / sizeof(double)) return 3;
        size_t packed_count = k * n;
        double *packed = malloc(packed_count * sizeof(double));
        if (packed == NULL) return 3;
        for (size_t row = 0; row < k; ++row) {
            for (size_t column = 0; column < n; ++column) {
                packed[row * n + column] = b[column * k + row];
            }
        }
        uray_matmul(m, k, n, a, packed, c);
        free(packed);
    } else {
        uray_matmul(m, k, n, a, b, c);
    }
    for (size_t row = 0; row < m; ++row) {
        for (size_t column = 0; column < n; ++column) {
            c[row * n + column] += bias[column];
            if (!isfinite(c[row * n + column])) return 2;
        }
    }
    return 0;
}

int uray_add(
    size_t count, const double *left, const double *right, double *result
) {
    if (count == 0 || left == NULL || right == NULL || result == NULL) {
        return 1;
    }
    if (!uray_all_finite(count, left) || !uray_all_finite(count, right)) {
        return 2;
    }
    for (size_t index = 0; index < count; ++index) {
        result[index] = left[index] + right[index];
        if (!isfinite(result[index])) return 2;
    }
    return 0;
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int all_finite_avx512(size_t count, const double *values) {
    const __m512d minimum = _mm512_set1_pd(-DBL_MAX);
    const __m512d maximum = _mm512_set1_pd(DBL_MAX);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d value = _mm512_loadu_pd(values + index);
        __mmask8 finite = _mm512_cmp_pd_mask(
            value, minimum, _CMP_GE_OQ
        ) & _mm512_cmp_pd_mask(value, maximum, _CMP_LE_OQ);
        if (finite != 0xFF) return 0;
    }
    for (; index < count; ++index) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}
#endif

int uray_all_finite(size_t count, const double *values) {
    if (count != 0 && values == NULL) return 0;
#if URAY_X86_GNU
    if (count >= 8 && __builtin_cpu_supports("avx512f")) {
        return all_finite_avx512(count, values);
    }
#endif
    for (size_t index = 0; index < count; ++index) {
        if (!isfinite(values[index])) {
            return 0;
        }
    }
    return 1;
}

static int adam_update_range(
    size_t start, size_t end, double *parameters, const double *gradient,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1, double beta2, double epsilon,
    double correction1, double correction2
) {
    for (size_t index = start; index < end; ++index) {
        double grad = gradient[index];
        double first = beta1 * first_moment[index] + (1.0 - beta1) * grad;
        double second = beta2 * second_moment[index]
            + (1.0 - beta2) * grad * grad;
        double corrected1 = first / correction1;
        double corrected2 = second / correction2;
        double parameter = parameters[index]
            - learning_rate * corrected1 / (sqrt(corrected2) + epsilon);
        if (
            !isfinite(first) || !isfinite(second) ||
            !isfinite(parameter)
        ) return 2;
        first_moment[index] = first;
        second_moment[index] = second;
        parameters[index] = parameter;
    }
    return 0;
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int uray_adam_update_avx512(
    size_t count, double *parameters, const double *gradient,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1, double beta2, double epsilon,
    double correction1, double correction2
) {
    const __m512d beta1_vector = _mm512_set1_pd(beta1);
    const __m512d beta2_vector = _mm512_set1_pd(beta2);
    const __m512d one_minus_beta1 = _mm512_set1_pd(1.0 - beta1);
    const __m512d one_minus_beta2 = _mm512_set1_pd(1.0 - beta2);
    const __m512d learning_rate_vector = _mm512_set1_pd(learning_rate);
    const __m512d epsilon_vector = _mm512_set1_pd(epsilon);
    const __m512d correction1_vector = _mm512_set1_pd(correction1);
    const __m512d correction2_vector = _mm512_set1_pd(correction2);
    const __m512d minimum = _mm512_set1_pd(-DBL_MAX);
    const __m512d maximum = _mm512_set1_pd(DBL_MAX);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d grad = _mm512_loadu_pd(gradient + index);
        __m512d first = _mm512_add_pd(
            _mm512_mul_pd(
                beta1_vector, _mm512_loadu_pd(first_moment + index)
            ),
            _mm512_mul_pd(one_minus_beta1, grad)
        );
        __m512d second = _mm512_add_pd(
            _mm512_mul_pd(
                beta2_vector, _mm512_loadu_pd(second_moment + index)
            ),
            _mm512_mul_pd(
                one_minus_beta2, _mm512_mul_pd(grad, grad)
            )
        );
        __m512d corrected1 = _mm512_div_pd(first, correction1_vector);
        __m512d corrected2 = _mm512_div_pd(second, correction2_vector);
        __m512d denominator = _mm512_add_pd(
            _mm512_sqrt_pd(corrected2), epsilon_vector
        );
        __m512d parameter = _mm512_sub_pd(
            _mm512_loadu_pd(parameters + index),
            _mm512_div_pd(
                _mm512_mul_pd(learning_rate_vector, corrected1),
                denominator
            )
        );
        __mmask8 finite =
            _mm512_cmp_pd_mask(first, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(first, maximum, _CMP_LE_OQ) &
            _mm512_cmp_pd_mask(second, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(second, maximum, _CMP_LE_OQ) &
            _mm512_cmp_pd_mask(parameter, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(parameter, maximum, _CMP_LE_OQ);
        if (finite != 0xFF) return 2;
        _mm512_storeu_pd(first_moment + index, first);
        _mm512_storeu_pd(second_moment + index, second);
        _mm512_storeu_pd(parameters + index, parameter);
    }
    return adam_update_range(
        index, count, parameters, gradient, first_moment, second_moment,
        learning_rate, beta1, beta2, epsilon, correction1, correction2
    );
}
#endif

int uray_adam_update(
    size_t count,
    double *parameters,
    const double *gradient,
    double *first_moment,
    double *second_moment,
    double learning_rate,
    double beta1,
    double beta2,
    double epsilon,
    size_t step
) {
    if (
        count == 0 || parameters == NULL || gradient == NULL ||
        first_moment == NULL || second_moment == NULL || step == 0 ||
        !isfinite(learning_rate) || learning_rate < 0.0 ||
        !isfinite(beta1) || beta1 < 0.0 || beta1 >= 1.0 ||
        !isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0 ||
        !isfinite(epsilon) || epsilon <= 0.0
    ) return 1;
    if (
        !uray_all_finite(count, parameters) ||
        !uray_all_finite(count, gradient) ||
        !uray_all_finite(count, first_moment) ||
        !uray_all_finite(count, second_moment)
    ) return 2;

    double correction1 = 1.0 - pow(beta1, (double)step);
    double correction2 = 1.0 - pow(beta2, (double)step);
    if (
        !isfinite(correction1) || correction1 <= 0.0 ||
        !isfinite(correction2) || correction2 <= 0.0
    ) return 2;

#if URAY_X86_GNU
    if (count >= 8 && __builtin_cpu_supports("avx512f")) {
        return uray_adam_update_avx512(
            count, parameters, gradient, first_moment, second_moment,
            learning_rate, beta1, beta2, epsilon, correction1, correction2
        );
    }
#endif
    return adam_update_range(
        0, count, parameters, gradient, first_moment, second_moment,
        learning_rate, beta1, beta2, epsilon, correction1, correction2
    );
}

static int adam_update_range_scaled(
    size_t start, size_t end, double *parameters, const double *gradient,
    double *first_moment, double *second_moment,
    double beta1, double beta2, double scale, double scaled_epsilon
) {
    /* Bias correction is folded into scale and epsilon before the loop. */
    for (size_t index = start; index < end; ++index) {
        double grad = gradient[index];
        double first = beta1 * first_moment[index] + (1.0 - beta1) * grad;
        double second = beta2 * second_moment[index]
            + (1.0 - beta2) * grad * grad;
        double parameter = parameters[index]
            - scale * first / (sqrt(second) + scaled_epsilon);
        if (
            !isfinite(first) || !isfinite(second) ||
            !isfinite(parameter)
        ) return 2;
        first_moment[index] = first;
        second_moment[index] = second;
        parameters[index] = parameter;
    }
    return 0;
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int uray_adam_update_avx512_scaled(
    size_t count, double *parameters, const double *gradient,
    double *first_moment, double *second_moment,
    double beta1, double beta2, double scale, double scaled_epsilon
) {
    const __m512d beta1_vector = _mm512_set1_pd(beta1);
    const __m512d beta2_vector = _mm512_set1_pd(beta2);
    const __m512d one_minus_beta1 = _mm512_set1_pd(1.0 - beta1);
    const __m512d one_minus_beta2 = _mm512_set1_pd(1.0 - beta2);
    const __m512d scale_vector = _mm512_set1_pd(scale);
    const __m512d epsilon_vector = _mm512_set1_pd(scaled_epsilon);
    const __m512d minimum = _mm512_set1_pd(-DBL_MAX);
    const __m512d maximum = _mm512_set1_pd(DBL_MAX);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d grad = _mm512_loadu_pd(gradient + index);
        __m512d first = _mm512_add_pd(
            _mm512_mul_pd(
                beta1_vector, _mm512_loadu_pd(first_moment + index)
            ),
            _mm512_mul_pd(one_minus_beta1, grad)
        );
        __m512d second = _mm512_add_pd(
            _mm512_mul_pd(
                beta2_vector, _mm512_loadu_pd(second_moment + index)
            ),
            _mm512_mul_pd(
                one_minus_beta2, _mm512_mul_pd(grad, grad)
            )
        );
        __m512d denominator = _mm512_add_pd(
            _mm512_sqrt_pd(second), epsilon_vector
        );
        __m512d parameter = _mm512_sub_pd(
            _mm512_loadu_pd(parameters + index),
            _mm512_div_pd(
                _mm512_mul_pd(scale_vector, first), denominator
            )
        );
        __mmask8 finite =
            _mm512_cmp_pd_mask(first, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(first, maximum, _CMP_LE_OQ) &
            _mm512_cmp_pd_mask(second, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(second, maximum, _CMP_LE_OQ) &
            _mm512_cmp_pd_mask(parameter, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(parameter, maximum, _CMP_LE_OQ);
        if (finite != 0xFF) return 2;
        _mm512_storeu_pd(first_moment + index, first);
        _mm512_storeu_pd(second_moment + index, second);
        _mm512_storeu_pd(parameters + index, parameter);
    }
    return adam_update_range_scaled(
        index, count, parameters, gradient, first_moment, second_moment,
        beta1, beta2, scale, scaled_epsilon
    );
}
#endif

int uray_adam_update_scaled(
    size_t count,
    double *parameters,
    const double *gradient,
    double *first_moment,
    double *second_moment,
    double learning_rate,
    double beta1,
    double beta2,
    double epsilon,
    size_t step
) {
    if (
        count == 0 || parameters == NULL || gradient == NULL ||
        first_moment == NULL || second_moment == NULL || step == 0 ||
        !isfinite(learning_rate) || learning_rate < 0.0 ||
        !isfinite(beta1) || beta1 < 0.0 || beta1 >= 1.0 ||
        !isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0 ||
        !isfinite(epsilon) || epsilon <= 0.0
    ) return 1;
    if (
        !uray_all_finite(count, parameters) ||
        !uray_all_finite(count, gradient) ||
        !uray_all_finite(count, first_moment) ||
        !uray_all_finite(count, second_moment)
    ) return 2;

    double correction1 = 1.0 - pow(beta1, (double)step);
    double correction2 = 1.0 - pow(beta2, (double)step);
    if (
        !isfinite(correction1) || correction1 <= 0.0 ||
        !isfinite(correction2) || correction2 <= 0.0
    ) return 2;
    double correction2_root = sqrt(correction2);
    double scale = learning_rate * correction2_root / correction1;
    double scaled_epsilon = epsilon * correction2_root;
    if (!isfinite(scale) || !isfinite(scaled_epsilon)) return 2;

#if URAY_X86_GNU
    if (count >= 8 && __builtin_cpu_supports("avx512f")) {
        return uray_adam_update_avx512_scaled(
            count, parameters, gradient, first_moment, second_moment,
            beta1, beta2, scale, scaled_epsilon
        );
    }
#endif
    return adam_update_range_scaled(
        0, count, parameters, gradient, first_moment, second_moment,
        beta1, beta2, scale, scaled_epsilon
    );
}

static size_t sum_weights(const int *dims, size_t layers) {
    size_t total = 0;
    for (size_t i = 0; i < layers; ++i) {
        total += (size_t)dims[i] * (size_t)dims[i + 1];
    }
    return total;
}

static size_t sum_biases(const int *dims, size_t layers) {
    size_t total = 0;
    for (size_t i = 0; i < layers; ++i) {
        total += (size_t)dims[i + 1];
    }
    return total;
}

static double sigmoid(double value) {
    if (value >= 0.0) {
        return 1.0 / (1.0 + exp(-value));
    }
    double e = exp(value);
    return e / (1.0 + e);
}

static double clamp_probability(double value) {
    if (value < 1e-12) return 1e-12;
    if (value > 1.0 - 1e-12) return 1.0 - 1e-12;
    return value;
}

static void fill_batch(
    size_t batch_count, size_t input_dim, size_t output_dim,
    const size_t *indices, size_t offset,
    const double *x, const double *y,
    const unsigned char *mnist_images,
    const unsigned char *mnist_labels,
    int mnist_mode, double *batch_x, double *batch_y
) {
    for (size_t row = 0; row < batch_count; ++row) {
        size_t index = indices[offset + row];
        double *xrow = batch_x + row * input_dim;
        double *yrow = batch_y ? batch_y + row * output_dim : NULL;
        if (mnist_mode) {
            size_t image_start = index * input_dim;
            for (size_t col = 0; col < input_dim; ++col) {
                xrow[col] = (double)mnist_images[image_start + col] / 255.0;
            }
            if (yrow) {
                memset(yrow, 0, output_dim * sizeof(double));
                if (mnist_labels && (size_t)mnist_labels[index] < output_dim) {
                    yrow[mnist_labels[index]] = 1.0;
                }
            }
        } else {
            memcpy(xrow, x + index * input_dim, input_dim * sizeof(double));
            if (yrow) {
                memcpy(yrow, y + index * output_dim, output_dim * sizeof(double));
            }
        }
    }
}

static void forward_batch(
    size_t batch_count, size_t layers, const int *dims,
    const double *weights, const double *biases, double *weight_transposed,
    double **activations, double **pre_activations,
    int activation, int output_activation
) {
    size_t weight_offset = 0;
    size_t bias_offset = 0;
    for (size_t layer = 0; layer < layers; ++layer) {
        size_t input_dim = (size_t)dims[layer];
        size_t output_dim = (size_t)dims[layer + 1];
        const double *w = weights + weight_offset;
        double *wt = weight_transposed + weight_offset;

        for (size_t out = 0; out < output_dim; ++out) {
            for (size_t in = 0; in < input_dim; ++in) {
                wt[in * output_dim + out] = w[out * input_dim + in];
            }
        }

        uray_matmul(
            batch_count, input_dim, output_dim,
            activations[layer], wt, pre_activations[layer]
        );

        int is_last = layer + 1 == layers;
        for (size_t row = 0; row < batch_count; ++row) {
            double *z = pre_activations[layer] + row * output_dim;
            double *a = activations[layer + 1] + row * output_dim;
            const double *b = biases + bias_offset;
            double max_value = -INFINITY;

            for (size_t out = 0; out < output_dim; ++out) {
                z[out] += b[out];
                if (is_last && output_activation == 2 && z[out] > max_value) {
                    max_value = z[out];
                }
            }

            if (is_last && output_activation == 2) {
                double total = 0.0;
                for (size_t out = 0; out < output_dim; ++out) {
                    a[out] = exp(z[out] - max_value);
                    total += a[out];
                }
                for (size_t out = 0; out < output_dim; ++out) {
                    a[out] /= total;
                }
            } else {
                for (size_t out = 0; out < output_dim; ++out) {
                    if (is_last) {
                        if (output_activation == 1) a[out] = sigmoid(z[out]);
                        else a[out] = z[out];
                    } else if (activation == 0) {
                        a[out] = z[out] > 0.0 ? z[out] : 0.0;
                    } else if (activation == 1) {
                        a[out] = z[out] > 0.0 ? z[out] : 0.1 * z[out];
                    } else {
                        a[out] = sigmoid(z[out]);
                    }
                }
            }
        }
        weight_offset += input_dim * output_dim;
        bias_offset += output_dim;
    }
}

static void adam_update_one(
    double *parameter, const double *gradient,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1_correction,
    double beta2_correction
) {
    double grad = *gradient;
    *first_moment = 0.9 * *first_moment + 0.1 * grad;
    *second_moment = 0.999 * *second_moment + 0.001 * grad * grad;
    double mhat = *first_moment / beta1_correction;
    double vhat = *second_moment / beta2_correction;
    *parameter -= learning_rate * mhat / (sqrt(vhat) + 1e-8);
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static void adam_update_avx512(
    size_t count, double *parameters, const double *gradients,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1_correction,
    double beta2_correction
) {
    const __m512d beta1 = _mm512_set1_pd(0.9);
    const __m512d one_minus_beta1 = _mm512_set1_pd(0.1);
    const __m512d beta2 = _mm512_set1_pd(0.999);
    const __m512d one_minus_beta2 = _mm512_set1_pd(0.001);
    const __m512d beta1_correct = _mm512_set1_pd(beta1_correction);
    const __m512d beta2_correct = _mm512_set1_pd(beta2_correction);
    const __m512d rate = _mm512_set1_pd(learning_rate);
    const __m512d epsilon = _mm512_set1_pd(1e-8);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m512d grad = _mm512_loadu_pd(gradients + i);
        __m512d first = _mm512_add_pd(
            _mm512_mul_pd(beta1, _mm512_loadu_pd(first_moment + i)),
            _mm512_mul_pd(one_minus_beta1, grad)
        );
        __m512d second = _mm512_add_pd(
            _mm512_mul_pd(beta2, _mm512_loadu_pd(second_moment + i)),
            _mm512_mul_pd(_mm512_mul_pd(one_minus_beta2, grad), grad)
        );
        _mm512_storeu_pd(first_moment + i, first);
        _mm512_storeu_pd(second_moment + i, second);
        __m512d mhat = _mm512_div_pd(first, beta1_correct);
        __m512d vhat = _mm512_div_pd(second, beta2_correct);
        __m512d update = _mm512_div_pd(
            _mm512_mul_pd(rate, mhat),
            _mm512_add_pd(_mm512_sqrt_pd(vhat), epsilon)
        );
        _mm512_storeu_pd(
            parameters + i, _mm512_sub_pd(
                _mm512_loadu_pd(parameters + i), update
            )
        );
    }
    for (; i < count; ++i) {
        adam_update_one(
            parameters + i, gradients + i, first_moment + i,
            second_moment + i, learning_rate, beta1_correction,
            beta2_correction
        );
    }
}

__attribute__((target("avx2")))
static void adam_update_avx2(
    size_t count, double *parameters, const double *gradients,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1_correction,
    double beta2_correction
) {
    const __m256d beta1 = _mm256_set1_pd(0.9);
    const __m256d one_minus_beta1 = _mm256_set1_pd(0.1);
    const __m256d beta2 = _mm256_set1_pd(0.999);
    const __m256d one_minus_beta2 = _mm256_set1_pd(0.001);
    const __m256d beta1_correct = _mm256_set1_pd(beta1_correction);
    const __m256d beta2_correct = _mm256_set1_pd(beta2_correction);
    const __m256d rate = _mm256_set1_pd(learning_rate);
    const __m256d epsilon = _mm256_set1_pd(1e-8);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        __m256d grad = _mm256_loadu_pd(gradients + i);
        __m256d first = _mm256_add_pd(
            _mm256_mul_pd(beta1, _mm256_loadu_pd(first_moment + i)),
            _mm256_mul_pd(one_minus_beta1, grad)
        );
        __m256d second = _mm256_add_pd(
            _mm256_mul_pd(beta2, _mm256_loadu_pd(second_moment + i)),
            _mm256_mul_pd(_mm256_mul_pd(one_minus_beta2, grad), grad)
        );
        _mm256_storeu_pd(first_moment + i, first);
        _mm256_storeu_pd(second_moment + i, second);
        __m256d mhat = _mm256_div_pd(first, beta1_correct);
        __m256d vhat = _mm256_div_pd(second, beta2_correct);
        __m256d update = _mm256_div_pd(
            _mm256_mul_pd(rate, mhat),
            _mm256_add_pd(_mm256_sqrt_pd(vhat), epsilon)
        );
        _mm256_storeu_pd(
            parameters + i, _mm256_sub_pd(
                _mm256_loadu_pd(parameters + i), update
            )
        );
    }
    for (; i < count; ++i) {
        adam_update_one(
            parameters + i, gradients + i, first_moment + i,
            second_moment + i, learning_rate, beta1_correction,
            beta2_correction
        );
    }
}
#endif

static void adam_update_parameters(
    size_t count, double *parameters, const double *gradients,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1_correction,
    double beta2_correction
) {
#if URAY_X86_GNU
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) {
        adam_update_avx512(
            count, parameters, gradients, first_moment, second_moment,
            learning_rate, beta1_correction, beta2_correction
        );
        return;
    }
    if (__builtin_cpu_supports("avx2")) {
        adam_update_avx2(
            count, parameters, gradients, first_moment, second_moment,
            learning_rate, beta1_correction, beta2_correction
        );
        return;
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        adam_update_one(
            parameters + i, gradients + i, first_moment + i,
            second_moment + i, learning_rate, beta1_correction,
            beta2_correction
        );
    }
}

int uray_mlp_train_epoch(
    size_t sample_count, const double *x, const double *y,
    const unsigned char *mnist_images, const unsigned char *mnist_labels,
    int mnist_mode, const int *dims, size_t layers,
    double *weights, double *biases,
    double *state_mw, double *state_vw,
    double *state_mb, double *state_vb, int *step,
    int optimizer, int activation, int output_activation, int loss,
    double learning_rate, const size_t *indices, size_t batch_size,
    double *mean_loss_out
) {
    if (!dims || !weights || !biases || !indices || !mean_loss_out ||
        sample_count == 0 || layers == 0 || batch_size == 0 ||
        (mnist_mode && (!mnist_images || !mnist_labels)) ||
        (!mnist_mode && (!x || !y))) {
        return 1;
    }

    size_t input_dim = (size_t)dims[0];
    size_t output_dim = (size_t)dims[layers];
    size_t total_weights = sum_weights(dims, layers);
    size_t total_biases = sum_biases(dims, layers);
    size_t max_width = input_dim;
    for (size_t i = 1; i <= layers; ++i) {
        if ((size_t)dims[i] > max_width) max_width = (size_t)dims[i];
    }

    double **activations = (double **)calloc(layers + 1, sizeof(double *));
    double **pre_activations = (double **)calloc(layers, sizeof(double *));
    double **deltas = (double **)calloc(layers, sizeof(double *));
    double *weight_transposed = (double *)malloc(total_weights * sizeof(double));
    double *grad_weights = (double *)malloc(total_weights * sizeof(double));
    double *grad_biases = (double *)malloc(total_biases * sizeof(double));
    double *targets = (double *)malloc(batch_size * output_dim * sizeof(double));
    double *delta_transposed =
        (double *)malloc(batch_size * max_width * sizeof(double));
    if (!activations || !pre_activations || !deltas ||
        !weight_transposed || !grad_weights || !grad_biases ||
        !targets || !delta_transposed) {
        free(activations); free(pre_activations); free(deltas);
        free(weight_transposed); free(grad_weights); free(grad_biases);
        free(targets); free(delta_transposed);
        return 2;
    }

    int allocation_failed = 0;
    for (size_t layer = 0; layer <= layers; ++layer) {
        activations[layer] = (double *)malloc(
            batch_size * (size_t)dims[layer] * sizeof(double)
        );
        if (!activations[layer]) allocation_failed = 1;
        if (layer < layers) {
            pre_activations[layer] = (double *)malloc(
                batch_size * (size_t)dims[layer + 1] * sizeof(double)
            );
            deltas[layer] = (double *)malloc(
                batch_size * (size_t)dims[layer + 1] * sizeof(double)
            );
            if (!pre_activations[layer] || !deltas[layer]) {
                allocation_failed = 1;
            }
        }
    }
    if (allocation_failed) {
        for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
        for (size_t layer = 0; layer < layers; ++layer) {
            free(pre_activations[layer]); free(deltas[layer]);
        }
        free(activations); free(pre_activations); free(deltas);
        free(weight_transposed); free(grad_weights); free(grad_biases);
        free(targets); free(delta_transposed);
        return 2;
    }

    double total_loss = 0.0;
    size_t bias_offsets[128];
    size_t weight_offsets[128];
    if (layers > 128) {
        for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
        for (size_t layer = 0; layer < layers; ++layer) {
            free(pre_activations[layer]); free(deltas[layer]);
        }
        free(activations); free(pre_activations); free(deltas);
        free(weight_transposed); free(grad_weights); free(grad_biases);
        free(targets); free(delta_transposed);
        return 3;
    }
    size_t weight_offset = 0, bias_offset = 0;
    for (size_t layer = 0; layer < layers; ++layer) {
        weight_offsets[layer] = weight_offset;
        bias_offsets[layer] = bias_offset;
        weight_offset += (size_t)dims[layer] * (size_t)dims[layer + 1];
        bias_offset += (size_t)dims[layer + 1];
    }

    for (size_t start = 0; start < sample_count; start += batch_size) {
        size_t current_batch = sample_count - start;
        if (current_batch > batch_size) current_batch = batch_size;
        fill_batch(
            current_batch, input_dim, output_dim, indices, start,
            x, y, mnist_images, mnist_labels, mnist_mode,
            activations[0], targets
        );
        forward_batch(
            current_batch, layers, dims, weights, biases, weight_transposed,
            activations, pre_activations, activation, output_activation
        );

        double *prediction = activations[layers];
        for (size_t row = 0; row < current_batch; ++row) {
            const double *target = targets + row * output_dim;
            const double *pred = prediction + row * output_dim;
            if (loss == 0) {
                for (size_t out = 0; out < output_dim; ++out) {
                    double d = pred[out] - target[out];
                    total_loss += d * d / (double)output_dim;
                }
            } else if (loss == 1) {
                for (size_t out = 0; out < output_dim; ++out) {
                    if (target[out] != 0.0) {
                        double p = pred[out] < 1e-12 ? 1e-12 : pred[out];
                        total_loss -= target[out] * log(p) / (double)output_dim;
                    }
                }
            } else {
                for (size_t out = 0; out < output_dim; ++out) {
                    double p = clamp_probability(pred[out]);
                    total_loss -= (
                        target[out] * log(p) +
                        (1.0 - target[out]) * log(1.0 - p)
                    ) / (double)output_dim;
                }
            }
        }

        size_t last = layers - 1;
        size_t last_width = (size_t)dims[layers];
        for (size_t row = 0; row < current_batch; ++row) {
            double *delta = deltas[last] + row * last_width;
            const double *pred = prediction + row * last_width;
            const double *target = targets + row * last_width;
            if (loss == 1 || loss == 2) {
                double scale = 1.0 / ((double)current_batch * (double)last_width);
                for (size_t out = 0; out < last_width; ++out) {
                    delta[out] = (pred[out] - target[out]) * scale;
                }
            } else {
                double scale = 2.0 / ((double)current_batch * (double)last_width);
                for (size_t out = 0; out < last_width; ++out) {
                    delta[out] = (pred[out] - target[out]) * scale;
                }
                if (output_activation == 1) {
                    for (size_t out = 0; out < last_width; ++out) {
                        delta[out] *= pred[out] * (1.0 - pred[out]);
                    }
                } else if (output_activation == 2) {
                    double projection = 0.0;
                    for (size_t out = 0; out < last_width; ++out) {
                        projection += delta[out] * pred[out];
                    }
                    for (size_t out = 0; out < last_width; ++out) {
                        delta[out] = pred[out] * (delta[out] - projection);
                    }
                }
            }
        }

        for (size_t rev = layers; rev-- > 0;) {
            size_t in_dim = (size_t)dims[rev];
            size_t out_dim = (size_t)dims[rev + 1];
            double *delta = deltas[rev];
            double *grad_w = grad_weights + weight_offsets[rev];
            double *grad_b = grad_biases + bias_offsets[rev];

            for (size_t out = 0; out < out_dim; ++out) {
                for (size_t row = 0; row < current_batch; ++row) {
                    delta_transposed[out * current_batch + row] =
                        delta[row * out_dim + out];
                }
                double sum = 0.0;
                for (size_t row = 0; row < current_batch; ++row) {
                    sum += delta[row * out_dim + out];
                }
                grad_b[out] = sum;
            }
            uray_matmul(
                out_dim, current_batch, in_dim,
                delta_transposed, activations[rev], grad_w
            );

            if (rev > 0) {
                double *previous_delta = deltas[rev - 1];
                const double *w = weights + weight_offsets[rev];
                uray_matmul(current_batch, out_dim, in_dim, delta, w, previous_delta);
                const double *previous_z = pre_activations[rev - 1];
                const double *previous_a = activations[rev];
                size_t previous_width = in_dim;
                for (size_t row = 0; row < current_batch; ++row) {
                    for (size_t in = 0; in < previous_width; ++in) {
                        double deriv;
                        if (activation == 0) {
                            deriv = previous_z[row * previous_width + in] > 0.0
                                ? 1.0 : 0.0;
                        } else if (activation == 1) {
                            deriv = previous_z[row * previous_width + in] > 0.0
                                ? 1.0 : 0.1;
                        } else {
                            double value = previous_a[row * previous_width + in];
                            deriv = value * (1.0 - value);
                        }
                        previous_delta[row * previous_width + in] *= deriv;
                    }
                }
            }
        }

        if (optimizer == 2 && step != NULL) {
            ++(*step);
        }
        double beta1_correction = 1.0;
        double beta2_correction = 1.0;
        if (optimizer == 2 && step != NULL) {
            beta1_correction = 1.0 - pow(0.9, (double)*step);
            beta2_correction = 1.0 - pow(0.999, (double)*step);
        }

        if (optimizer == 2) {
            adam_update_parameters(
                total_weights, weights, grad_weights, state_mw, state_vw,
                learning_rate, beta1_correction, beta2_correction
            );
            adam_update_parameters(
                total_biases, biases, grad_biases, state_mb, state_vb,
                learning_rate, beta1_correction, beta2_correction
            );
        } else {
            for (size_t i = 0; i < total_weights; ++i) {
                double grad = grad_weights[i];
                if (optimizer == 1) {
                    state_mw[i] = 0.9 * state_mw[i] - learning_rate * grad;
                    weights[i] += state_mw[i];
                } else {
                    weights[i] -= learning_rate * grad;
                }
            }
            for (size_t i = 0; i < total_biases; ++i) {
                double grad = grad_biases[i];
                if (optimizer == 1) {
                    state_mb[i] = 0.9 * state_mb[i] - learning_rate * grad;
                    biases[i] += state_mb[i];
                } else {
                    biases[i] -= learning_rate * grad;
                }
            }
        }
    }

    *mean_loss_out = total_loss / (double)sample_count;
    for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
    for (size_t layer = 0; layer < layers; ++layer) {
        free(pre_activations[layer]);
        free(deltas[layer]);
    }
    free(activations); free(pre_activations); free(deltas);
    free(weight_transposed); free(grad_weights); free(grad_biases);
    free(targets); free(delta_transposed);
    return 0;
}

int uray_mlp_evaluate(
    size_t sample_count, const double *x, const double *y,
    const unsigned char *mnist_images, const unsigned char *mnist_labels,
    int mnist_mode, const int *dims, size_t layers,
    const double *weights, const double *biases,
    int activation, int output_activation, int loss,
    size_t batch_size, double *predictions, double *metrics
) {
    if (!dims || !weights || !biases || sample_count == 0 ||
        layers == 0 || batch_size == 0 ||
        (mnist_mode && (!mnist_images || (metrics && !mnist_labels))) ||
        (!mnist_mode && (!x || (metrics && !y)))) {
        return 1;
    }

    size_t input_dim = (size_t)dims[0];
    size_t output_dim = (size_t)dims[layers];
    size_t total_weights = sum_weights(dims, layers);
    size_t max_width = input_dim;
    for (size_t i = 1; i <= layers; ++i) {
        if ((size_t)dims[i] > max_width) max_width = (size_t)dims[i];
    }
    double **activations = (double **)calloc(layers + 1, sizeof(double *));
    double **pre_activations = (double **)calloc(layers, sizeof(double *));
    double *weight_transposed = (double *)malloc(total_weights * sizeof(double));
    double *targets = metrics
        ? (double *)malloc(batch_size * output_dim * sizeof(double))
        : NULL;
    if (!activations || !pre_activations || !weight_transposed ||
        (metrics && !targets)) {
        free(activations); free(pre_activations); free(weight_transposed);
        free(targets);
        return 2;
    }

    int allocation_failed = 0;
    for (size_t layer = 0; layer <= layers; ++layer) {
        activations[layer] = (double *)malloc(
            batch_size * (size_t)dims[layer] * sizeof(double)
        );
        if (!activations[layer]) allocation_failed = 1;
        if (layer < layers) {
            pre_activations[layer] = (double *)malloc(
                batch_size * (size_t)dims[layer + 1] * sizeof(double)
            );
            if (!pre_activations[layer]) allocation_failed = 1;
        }
    }
    if (allocation_failed) {
        for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
        for (size_t layer = 0; layer < layers; ++layer) free(pre_activations[layer]);
        free(activations); free(pre_activations); free(weight_transposed);
        free(targets);
        return 2;
    }

    double *batch_x = activations[0];
    double *batch_y = targets;
    double total_loss = 0.0;
    size_t correct = 0;
    if (layers > 128) {
        for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
        for (size_t layer = 0; layer < layers; ++layer) free(pre_activations[layer]);
        free(activations); free(pre_activations); free(weight_transposed);
        free(targets);
        return 3;
    }
    size_t *indices = (size_t *)malloc(batch_size * sizeof(size_t));
    if (!indices) {
        for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
        for (size_t layer = 0; layer < layers; ++layer) free(pre_activations[layer]);
        free(activations); free(pre_activations); free(weight_transposed);
        free(targets);
        return 2;
    }

    for (size_t start = 0; start < sample_count; start += batch_size) {
        size_t current_batch = sample_count - start;
        if (current_batch > batch_size) current_batch = batch_size;
        for (size_t row = 0; row < current_batch; ++row) {
            indices[row] = start + row;
        }
        fill_batch(
            current_batch, input_dim, output_dim, indices, 0,
            x, y, mnist_images, mnist_labels, mnist_mode,
            batch_x, batch_y
        );
        forward_batch(
            current_batch, layers, dims, weights, biases, weight_transposed,
            activations, pre_activations, activation, output_activation
        );
        double *batch_prediction = activations[layers];
        if (predictions) {
            memcpy(
                predictions + start * output_dim,
                batch_prediction,
                current_batch * output_dim * sizeof(double)
            );
        }
        if (metrics) {
            for (size_t row = 0; row < current_batch; ++row) {
                const double *target = batch_y + row * output_dim;
                const double *pred = batch_prediction + row * output_dim;
                if (loss == 0) {
                    for (size_t out = 0; out < output_dim; ++out) {
                        double d = pred[out] - target[out];
                        total_loss += d * d / (double)output_dim;
                    }
                } else if (loss == 1) {
                    for (size_t out = 0; out < output_dim; ++out) {
                        if (target[out] != 0.0) {
                            double p = pred[out] < 1e-12 ? 1e-12 : pred[out];
                            total_loss -= target[out] * log(p) / (double)output_dim;
                        }
                    }
                } else {
                    for (size_t out = 0; out < output_dim; ++out) {
                        double p = clamp_probability(pred[out]);
                        total_loss -= (
                            target[out] * log(p) +
                            (1.0 - target[out]) * log(1.0 - p)
                        ) / (double)output_dim;
                    }
                }

                size_t predicted = 0, actual = 0;
                if (output_dim == 1) {
                    predicted = pred[0] >= 0.5 ? 1 : 0;
                    actual = target[0] >= 0.5 ? 1 : 0;
                } else {
                    for (size_t out = 1; out < output_dim; ++out) {
                        if (pred[out] > pred[predicted]) predicted = out;
                        if (target[out] > target[actual]) actual = out;
                    }
                }
                if (predicted == actual) ++correct;
            }
        }
    }

    if (metrics) {
        metrics[0] = total_loss / (double)sample_count;
        metrics[1] = (double)correct / (double)sample_count;
    }
    free(indices);
    for (size_t layer = 0; layer <= layers; ++layer) free(activations[layer]);
    for (size_t layer = 0; layer < layers; ++layer) free(pre_activations[layer]);
    free(activations); free(pre_activations); free(weight_transposed);
    free(targets);
    return 0;
}

static int checked_product(size_t a, size_t b, size_t *result) {
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *result = a * b;
    return 1;
}

static size_t attention_qkv_index(
    size_t batch, size_t head, size_t position, size_t feature,
    size_t heads, size_t sequence, size_t depth
) {
    return ((batch * heads + head) * sequence + position) * depth + feature;
}

static size_t attention_score_index(
    size_t batch, size_t head, size_t query, size_t key,
    size_t heads, size_t sequence
) {
    return ((batch * heads + head) * sequence + query) * sequence + key;
}

static int attention_dimensions(
    size_t batches, size_t sequence, size_t features, size_t heads,
    size_t *input_count, size_t *attention_count, size_t *score_count,
    size_t *matrix_count
) {
    if (batches == 0 || sequence == 0 || features == 0 || heads == 0 ||
        features % heads != 0) {
        return 0;
    }
    size_t batch_sequence, batch_features, batch_heads, depth = features / heads;
    return checked_product(batches, sequence, &batch_sequence) &&
        checked_product(batch_sequence, features, input_count) &&
        checked_product(batch_sequence, features, &batch_features) &&
        checked_product(batches, heads, &batch_heads) &&
        checked_product(batch_heads, sequence, attention_count) &&
        checked_product(*attention_count, depth, attention_count) &&
        checked_product(batch_heads, sequence, score_count) &&
        checked_product(*score_count, sequence, score_count) &&
        checked_product(features, features, matrix_count) &&
        *input_count <= SIZE_MAX / sizeof(double) &&
        *attention_count <= SIZE_MAX / sizeof(double) &&
        *score_count <= SIZE_MAX / sizeof(double) &&
        *matrix_count <= SIZE_MAX / sizeof(double) &&
        batch_features == *input_count;
}

int uray_attention_forward(
    size_t batches, size_t sequence, size_t features, size_t heads, int causal,
    const double *input,
    const double *weight_q, const double *weight_k,
    const double *weight_v, const double *weight_o,
    const double *bias_q, const double *bias_k,
    const double *bias_v, const double *bias_o,
    double *output, double *queries, double *keys, double *values,
    double *probabilities, double *merged
) {
    size_t input_count, attention_count, score_count, matrix_count;
    if (causal < 0 || causal > 1 ||
        !attention_dimensions(
            batches, sequence, features, heads, &input_count,
            &attention_count, &score_count, &matrix_count
        ) ||
        input == NULL || weight_q == NULL || weight_k == NULL ||
        weight_v == NULL || weight_o == NULL || bias_q == NULL ||
        bias_k == NULL || bias_v == NULL || bias_o == NULL ||
        output == NULL || queries == NULL || keys == NULL || values == NULL ||
        probabilities == NULL || merged == NULL) {
        return 1;
    }
    (void)input_count;
    (void)matrix_count;

    size_t depth = features / heads;
    double scale = 1.0 / sqrt((double)depth);
    size_t scratch_count;
    if (!checked_product(sequence, features, &scratch_count) ||
        scratch_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    double *projected = calloc(scratch_count, sizeof(double));
    double *key_transposed = calloc(attention_count, sizeof(double));
    double *context = calloc(scratch_count, sizeof(double));
    if (projected == NULL || key_transposed == NULL || context == NULL) {
        free(projected);
        free(key_transposed);
        free(context);
        return 2;
    }
    const double *projection_weights[3] = {
        weight_q, weight_k, weight_v
    };
    const double *projection_biases[3] = {
        bias_q, bias_k, bias_v
    };
    double *projection_outputs[3] = {
        queries, keys, values
    };
    for (size_t projection = 0; projection < 3; ++projection) {
        for (size_t batch = 0; batch < batches; ++batch) {
            const double *input_batch =
                input + batch * sequence * features;
            uray_matmul(
                sequence, features, features, input_batch,
                projection_weights[projection], projected
            );
            for (size_t position = 0; position < sequence; ++position) {
                for (size_t head = 0; head < heads; ++head) {
                    for (size_t feature = 0; feature < depth; ++feature) {
                        size_t output_feature = head * depth + feature;
                        projection_outputs[projection][attention_qkv_index(
                            batch, head, position, feature,
                            heads, sequence, depth
                        )] = projected[position * features + output_feature]
                            + projection_biases[projection][output_feature];
                    }
                }
            }
        }
    }

    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t head = 0; head < heads; ++head) {
            for (size_t key = 0; key < sequence; ++key) {
                for (size_t feature = 0; feature < depth; ++feature) {
                    key_transposed[feature * sequence + key] =
                        keys[attention_qkv_index(
                            batch, head, key, feature,
                            heads, sequence, depth
                        )];
                }
            }
            double *head_probabilities = probabilities +
                (batch * heads + head) * sequence * sequence;
            const double *head_queries = queries +
                (batch * heads + head) * sequence * depth;
            uray_matmul(
                sequence, depth, sequence,
                head_queries, key_transposed, head_probabilities
            );
            for (size_t query = 0; query < sequence; ++query) {
                for (size_t key = 0; key < sequence; ++key) {
                    size_t index = query * sequence + key;
                    if (causal && key > query) {
                        head_probabilities[index] = -1e30;
                    } else {
                        head_probabilities[index] *= scale;
                    }
                }
            }
            for (size_t query = 0; query < sequence; ++query) {
                size_t row = query * sequence;
                double maximum = -INFINITY;
                for (size_t key = 0; key < sequence; ++key) {
                    if (head_probabilities[row + key] > maximum)
                        maximum = head_probabilities[row + key];
                }
                double total = 0.0;
                for (size_t key = 0; key < sequence; ++key) {
                    double value = head_probabilities[row + key];
                    value = (causal && key > query)
                        ? 0.0 : exp(value - maximum);
                    head_probabilities[row + key] = value;
                    total += value;
                }
                if (!(total > 0.0) || !isfinite(total)) {
                    free(projected);
                    free(key_transposed);
                    free(context);
                    return 2;
                }
                for (size_t key = 0; key < sequence; ++key) {
                    head_probabilities[row + key] /= total;
                }
            }
            const double *head_values = values +
                (batch * heads + head) * sequence * depth;
            uray_matmul(
                sequence, sequence, depth, head_probabilities,
                head_values, context
            );
            for (size_t position = 0; position < sequence; ++position) {
                for (size_t feature = 0; feature < depth; ++feature) {
                    merged[(batch * sequence + position) * features +
                           head * depth + feature] =
                        context[position * depth + feature];
                }
            }
        }
    }

    for (size_t batch = 0; batch < batches; ++batch) {
        size_t batch_offset = batch * sequence * features;
        uray_matmul(
            sequence, features, features,
            merged + batch_offset, weight_o, output + batch_offset
        );
        for (size_t position = 0; position < sequence; ++position) {
            size_t row = batch_offset + position * features;
            for (size_t out = 0; out < features; ++out) {
                output[row + out] += bias_o[out];
            }
        }
    }
    free(projected);
    free(key_transposed);
    free(context);
    (void)score_count;
    return 0;
}

int uray_attention_backward(
    size_t batches, size_t sequence, size_t features, size_t heads, int causal,
    const double *input, const double *queries, const double *keys,
    const double *values, const double *probabilities, const double *merged,
    const double *weight_q, const double *weight_k,
    const double *weight_v, const double *weight_o,
    const double *grad_output,
    double *grad_input, double *grad_weight_q, double *grad_weight_k,
    double *grad_weight_v, double *grad_weight_o,
    double *grad_bias_q, double *grad_bias_k,
    double *grad_bias_v, double *grad_bias_o
) {
    size_t input_count, attention_count, score_count, matrix_count;
    if (causal < 0 || causal > 1 ||
        !attention_dimensions(
            batches, sequence, features, heads, &input_count,
            &attention_count, &score_count, &matrix_count
        ) ||
        input == NULL || queries == NULL || keys == NULL || values == NULL ||
        probabilities == NULL || merged == NULL || weight_q == NULL ||
        weight_k == NULL || weight_v == NULL || weight_o == NULL ||
        grad_output == NULL || grad_input == NULL ||
        grad_weight_q == NULL || grad_weight_k == NULL ||
        grad_weight_v == NULL || grad_weight_o == NULL ||
        grad_bias_q == NULL || grad_bias_k == NULL ||
        grad_bias_v == NULL || grad_bias_o == NULL) {
        return 1;
    }

    size_t depth = features / heads;
    double scale = 1.0 / sqrt((double)depth);
    size_t projected_count;
    if (!checked_product(input_count, 3, &projected_count) ||
        projected_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    double *grad_context = calloc(attention_count, sizeof(double));
    double *grad_probabilities = calloc(score_count, sizeof(double));
    double *grad_scores = calloc(score_count, sizeof(double));
    double *grad_projected = calloc(projected_count, sizeof(double));
    size_t head_scratch_count;
    if (!checked_product(sequence, depth, &head_scratch_count) ||
        head_scratch_count > SIZE_MAX / sizeof(double)) {
        free(grad_context);
        free(grad_probabilities);
        free(grad_scores);
        free(grad_projected);
        return 1;
    }
    double *head_context = calloc(head_scratch_count, sizeof(double));
    double *head_gradient = calloc(head_scratch_count, sizeof(double));
    double *scratch_matrix = calloc(matrix_count, sizeof(double));
    double *scratch_input = calloc(input_count, sizeof(double));
    double *bias_scratch = calloc(features, sizeof(double));
    if (grad_context == NULL || grad_probabilities == NULL ||
        grad_scores == NULL || grad_projected == NULL ||
        head_context == NULL || head_gradient == NULL ||
        scratch_matrix == NULL || scratch_input == NULL ||
        bias_scratch == NULL) {
        free(grad_context);
        free(grad_probabilities);
        free(grad_scores);
        free(grad_projected);
        free(head_context);
        free(head_gradient);
        free(scratch_matrix);
        free(scratch_input);
        free(bias_scratch);
        return 2;
    }

    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weight_q, 0, matrix_count * sizeof(double));
    memset(grad_weight_k, 0, matrix_count * sizeof(double));
    memset(grad_weight_v, 0, matrix_count * sizeof(double));
    memset(grad_weight_o, 0, matrix_count * sizeof(double));
    memset(grad_bias_q, 0, features * sizeof(double));
    memset(grad_bias_k, 0, features * sizeof(double));
    memset(grad_bias_v, 0, features * sizeof(double));
    memset(grad_bias_o, 0, features * sizeof(double));

    int result_status = 0;
    for (size_t batch = 0; batch < batches; ++batch) {
        size_t batch_offset = batch * sequence * features;
        const double *batch_gradient = grad_output + batch_offset;
        double *batch_context = grad_context + batch_offset;

        result_status = uray_matmul_ex(
            features, sequence, features,
            merged + batch_offset, batch_gradient, 1, 0, scratch_matrix
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        for (size_t index = 0; index < matrix_count; ++index) {
            grad_weight_o[index] += scratch_matrix[index];
        }

        result_status = uray_matmul_ex(
            sequence, features, features,
            batch_gradient, weight_o, 0, 1, batch_context
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        result_status = uray_reduce_sum_rows(
            sequence, features, batch_gradient, bias_scratch
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        for (size_t feature = 0; feature < features; ++feature) {
            grad_bias_o[feature] += bias_scratch[feature];
        }
    }

    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t head = 0; head < heads; ++head) {
            size_t head_index = batch * heads + head;
            size_t score_offset = head_index * sequence * sequence;
            size_t qkv_offset = head_index * sequence * depth;
            const double *head_probabilities =
                probabilities + score_offset;
            const double *head_queries = queries + qkv_offset;
            const double *head_keys = keys + qkv_offset;
            const double *head_values = values + qkv_offset;
            double *head_grad_probabilities =
                grad_probabilities + score_offset;
            double *head_grad_scores = grad_scores + score_offset;

            for (size_t query = 0; query < sequence; ++query) {
                for (size_t feature = 0; feature < depth; ++feature) {
                    head_context[query * depth + feature] =
                        grad_context[
                            (batch * sequence + query) * features +
                            head * depth + feature
                        ];
                }
            }

            result_status = uray_matmul_ex(
                sequence, sequence, depth,
                head_probabilities, head_context, 1, 0, head_gradient
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t position = 0; position < sequence; ++position) {
                size_t row = (batch * sequence + position) * features
                    + head * depth;
                for (size_t feature = 0; feature < depth; ++feature) {
                    grad_projected[
                        2 * input_count + row + feature
                    ] = head_gradient[position * depth + feature];
                }
            }

            result_status = uray_matmul_ex(
                sequence, depth, sequence,
                head_context, head_values, 0, 1,
                head_grad_probabilities
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t query = 0; query < sequence; ++query) {
                size_t row = query * sequence;
                double softmax_dot = 0.0;
                for (size_t key = 0; key < sequence; ++key) {
                    softmax_dot += head_grad_probabilities[row + key]
                        * head_probabilities[row + key];
                }
                for (size_t key = 0; key < sequence; ++key) {
                    size_t index = row + key;
                    head_grad_scores[index] =
                        causal && key > query ? 0.0 :
                        head_probabilities[index]
                            * (head_grad_probabilities[index] - softmax_dot);
                }
            }

            result_status = uray_matmul_ex(
                sequence, sequence, depth,
                head_grad_scores, head_keys, 0, 0, head_gradient
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t position = 0; position < sequence; ++position) {
                size_t row = (batch * sequence + position) * features
                    + head * depth;
                for (size_t feature = 0; feature < depth; ++feature) {
                    grad_projected[row + feature] =
                        scale * head_gradient[position * depth + feature];
                }
            }

            result_status = uray_matmul_ex(
                sequence, sequence, depth,
                head_grad_scores, head_queries, 1, 0, head_gradient
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t position = 0; position < sequence; ++position) {
                size_t row = input_count
                    + (batch * sequence + position) * features
                    + head * depth;
                for (size_t feature = 0; feature < depth; ++feature) {
                    grad_projected[row + feature] =
                        scale * head_gradient[position * depth + feature];
                }
            }
        }
    }

    const double *projection_weights[3] = {
        weight_q, weight_k, weight_v
    };
    double *projection_weight_grads[3] = {
        grad_weight_q, grad_weight_k, grad_weight_v
    };
    double *projection_bias_grads[3] = {
        grad_bias_q, grad_bias_k, grad_bias_v
    };
    for (size_t projection = 0; projection < 3; ++projection) {
        const double *projected_gradient =
            grad_projected + projection * input_count;
        for (size_t batch = 0; batch < batches; ++batch) {
            size_t batch_offset = batch * sequence * features;
            const double *batch_input = input + batch_offset;
            const double *batch_gradient =
                projected_gradient + batch_offset;

            result_status = uray_matmul_ex(
                features, sequence, features,
                batch_input, batch_gradient, 1, 0, scratch_matrix
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t index = 0; index < matrix_count; ++index) {
                projection_weight_grads[projection][index] +=
                    scratch_matrix[index];
            }

            result_status = uray_matmul_ex(
                sequence, features, features,
                batch_gradient, projection_weights[projection], 0, 1,
                scratch_input + batch_offset
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            result_status = uray_reduce_sum_rows(
                sequence, features, batch_gradient, bias_scratch
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
            for (size_t index = 0; index < sequence * features; ++index) {
                grad_input[batch_offset + index] +=
                    scratch_input[batch_offset + index];
            }
            for (size_t feature = 0; feature < features; ++feature) {
                projection_bias_grads[projection][feature] +=
                    bias_scratch[feature];
            }
        }
    }

attention_backward_cleanup:
    free(grad_context);
    free(grad_probabilities);
    free(grad_scores);
    free(grad_projected);
    free(head_context);
    free(head_gradient);
    free(scratch_matrix);
    free(scratch_input);
    free(bias_scratch);
    return result_status;
}

int uray_layer_norm_forward(
    size_t rows, size_t features,
    const double *input, const double *weight, const double *bias,
    double epsilon, double *normalized, double *inverse_std, double *output
) {
    if (rows == 0 || features == 0 || features > SIZE_MAX / rows ||
        rows * features > SIZE_MAX / sizeof(double) ||
        input == NULL || weight == NULL || bias == NULL ||
        normalized == NULL || inverse_std == NULL || output == NULL ||
        !(epsilon > 0.0)) {
        return 1;
    }

    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * features;
        double mean = 0.0;
        for (size_t feature = 0; feature < features; ++feature) {
            mean += input[offset + feature];
        }
        mean /= (double)features;

        double variance = 0.0;
        for (size_t feature = 0; feature < features; ++feature) {
            double centered = input[offset + feature] - mean;
            variance += centered * centered;
        }
        variance /= (double)features;
        double inv_std = 1.0 / sqrt(variance + epsilon);
        inverse_std[row] = inv_std;

        for (size_t feature = 0; feature < features; ++feature) {
            size_t index = offset + feature;
            double value = (input[index] - mean) * inv_std;
            normalized[index] = value;
            output[index] = value * weight[feature] + bias[feature];
        }
    }
    return 0;
}

int uray_layer_norm_backward(
    size_t rows, size_t features,
    const double *gradient, const double *normalized,
    const double *inverse_std, const double *weight,
    double *grad_input, double *grad_weight, double *grad_bias
) {
    if (rows == 0 || features == 0 || features > SIZE_MAX / rows ||
        rows * features > SIZE_MAX / sizeof(double) ||
        gradient == NULL || normalized == NULL || inverse_std == NULL ||
        weight == NULL || grad_input == NULL || grad_weight == NULL ||
        grad_bias == NULL) {
        return 1;
    }

    memset(grad_input, 0, rows * features * sizeof(double));
    memset(grad_weight, 0, features * sizeof(double));
    memset(grad_bias, 0, features * sizeof(double));
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * features;
        double grad_sum = 0.0;
        double normalized_grad_sum = 0.0;
        for (size_t feature = 0; feature < features; ++feature) {
            size_t index = offset + feature;
            double grad = gradient[index];
            grad_sum += grad;
            normalized_grad_sum += grad * normalized[index];
            grad_weight[feature] += grad * normalized[index];
            grad_bias[feature] += grad;
        }
        double scale = inverse_std[row] / (double)features;
        for (size_t feature = 0; feature < features; ++feature) {
            size_t index = offset + feature;
            double grad = gradient[index];
            grad_input[index] = weight[feature] * scale *
                ((double)features * grad - grad_sum -
                 normalized[index] * normalized_grad_sum);
        }
    }
    return 0;
}

static int conv2d_dimensions(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t *out_h, size_t *out_w,
    size_t *rows, size_t *reduction
) {
    if (batches == 0 || in_channels == 0 || height == 0 || width == 0 ||
        out_channels == 0 || kernel_h == 0 || kernel_w == 0 || stride == 0 ||
        padding > (SIZE_MAX - height) / 2 ||
        padding > (SIZE_MAX - width) / 2) {
        return 0;
    }
    size_t padded_h = height + 2 * padding;
    size_t padded_w = width + 2 * padding;
    if (kernel_h > padded_h || kernel_w > padded_w) return 0;
    *out_h = (padded_h - kernel_h) / stride + 1;
    *out_w = (padded_w - kernel_w) / stride + 1;
    size_t spatial, kernel_size;
    if (!checked_product(*out_h, *out_w, &spatial) ||
        !checked_product(batches, spatial, rows) ||
        !checked_product(in_channels, kernel_h, &kernel_size) ||
        !checked_product(kernel_size, kernel_w, reduction)) {
        return 0;
    }
    size_t im2col_count, weights_col_count;
    size_t input_count, output_count, weight_count;
    return checked_product(*rows, *reduction, &im2col_count) &&
        checked_product(*reduction, out_channels, &weights_col_count) &&
        checked_product(batches, in_channels, &input_count) &&
        checked_product(input_count, height, &input_count) &&
        checked_product(input_count, width, &input_count) &&
        checked_product(batches, out_channels, &output_count) &&
        checked_product(output_count, *out_h, &output_count) &&
        checked_product(output_count, *out_w, &output_count) &&
        checked_product(out_channels, *reduction, &weight_count) &&
        im2col_count <= SIZE_MAX / sizeof(double) &&
        weights_col_count <= SIZE_MAX / sizeof(double) &&
        input_count <= SIZE_MAX / sizeof(double) &&
        output_count <= SIZE_MAX / sizeof(double) &&
        weight_count <= SIZE_MAX / sizeof(double);
}

int uray_conv2d_forward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding,
    const double *input, const double *weights, const double *bias,
    double *output_nchw, double *im2col, double *weights_col
) {
    size_t out_h, out_w, rows, reduction;
    if (!conv2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding,
            &out_h, &out_w, &rows, &reduction) ||
        input == NULL || weights == NULL || output_nchw == NULL ||
        im2col == NULL || weights_col == NULL) {
        return 1;
    }

    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / (out_h * out_w);
        size_t position = row % (out_h * out_w);
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        size_t column = 0;
        for (size_t channel = 0; channel < in_channels; ++channel) {
            for (size_t ky = 0; ky < kernel_h; ++ky) {
                size_t in_y = out_y * stride + ky;
                for (size_t kx = 0; kx < kernel_w; ++kx, ++column) {
                    size_t in_x = out_x * stride + kx;
                    if (in_y < padding || in_x < padding ||
                        in_y - padding >= height ||
                        in_x - padding >= width) {
                        im2col[row * reduction + column] = 0.0;
                    } else {
                        size_t input_index =
                            ((batch * in_channels + channel) * height +
                             (in_y - padding)) * width + (in_x - padding);
                        im2col[row * reduction + column] = input[input_index];
                    }
                }
            }
        }
    }

    for (size_t channel = 0; channel < in_channels; ++channel) {
        for (size_t ky = 0; ky < kernel_h; ++ky) {
            for (size_t kx = 0; kx < kernel_w; ++kx) {
                size_t column =
                    (channel * kernel_h + ky) * kernel_w + kx;
                for (size_t out = 0; out < out_channels; ++out) {
                    size_t weight_index =
                        ((out * in_channels + channel) * kernel_h + ky) *
                            kernel_w + kx;
                    weights_col[column * out_channels + out] =
                        weights[weight_index];
                }
            }
        }
    }

    size_t matrix_size;
    if (!checked_product(rows, out_channels, &matrix_size) ||
        matrix_size > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    double *matrix = (double *)malloc(matrix_size * sizeof(double));
    if (matrix == NULL) return 2;
    uray_matmul(rows, reduction, out_channels, im2col, weights_col, matrix);
    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / (out_h * out_w);
        size_t position = row % (out_h * out_w);
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        for (size_t out = 0; out < out_channels; ++out) {
            double value = matrix[row * out_channels + out];
            if (bias != NULL) value += bias[out];
            size_t output_index =
                ((batch * out_channels + out) * out_h + out_y) * out_w + out_x;
            output_nchw[output_index] = value;
        }
    }
    free(matrix);
    return 0;
}

int uray_conv2d_backward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding,
    const double *grad_nchw, const double *im2col, const double *weights_col,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t out_h, out_w, rows, reduction;
    if (!conv2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding,
            &out_h, &out_w, &rows, &reduction) ||
        grad_nchw == NULL || im2col == NULL || weights_col == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL) {
        return 1;
    }

    size_t grad_size, transposed_size, input_size, weight_size;
    if (!checked_product(rows, out_channels, &grad_size) ||
        !checked_product(out_channels, rows, &transposed_size) ||
        !checked_product(batches, in_channels, &input_size) ||
        !checked_product(input_size, height, &input_size) ||
        !checked_product(input_size, width, &input_size) ||
        !checked_product(out_channels, reduction, &weight_size) ||
        grad_size > SIZE_MAX / sizeof(double) ||
        transposed_size > SIZE_MAX / sizeof(double) ||
        input_size > SIZE_MAX / sizeof(double) ||
        weight_size > SIZE_MAX / sizeof(double) ||
        rows > SIZE_MAX / reduction ||
        rows * reduction > SIZE_MAX / sizeof(double)) {
        return 1;
    }

    double *grad_rows = (double *)malloc(grad_size * sizeof(double));
    double *grad_transposed =
        (double *)malloc(transposed_size * sizeof(double));
    double *weights_transposed =
        (double *)malloc(weight_size * sizeof(double));
    double *weight_rows = (double *)malloc(weight_size * sizeof(double));
    double *grad_columns =
        (double *)malloc(rows * reduction * sizeof(double));
    if (grad_rows == NULL || grad_transposed == NULL ||
        weights_transposed == NULL || weight_rows == NULL ||
        grad_columns == NULL) {
        free(grad_rows);
        free(grad_transposed);
        free(weights_transposed);
        free(weight_rows);
        free(grad_columns);
        return 2;
    }

    memset(grad_input, 0, input_size * sizeof(double));
    memset(grad_weights, 0, weight_size * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));
    memset(grad_transposed, 0, transposed_size * sizeof(double));
    size_t spatial = out_h * out_w;
    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / spatial;
        size_t position = row % spatial;
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        for (size_t out = 0; out < out_channels; ++out) {
            size_t nchw_index =
                ((batch * out_channels + out) * out_h + out_y) * out_w + out_x;
            double value = grad_nchw[nchw_index];
            grad_rows[row * out_channels + out] = value;
            grad_transposed[out * rows + row] = value;
            grad_bias[out] += value;
        }
    }

    for (size_t column = 0; column < reduction; ++column) {
        for (size_t out = 0; out < out_channels; ++out) {
            weights_transposed[out * reduction + column] =
                weights_col[column * out_channels + out];
        }
    }
    uray_matmul(
        out_channels, rows, reduction,
        grad_transposed, im2col, weight_rows
    );
    uray_matmul(
        rows, out_channels, reduction,
        grad_rows, weights_transposed, grad_columns
    );

    for (size_t out = 0; out < out_channels; ++out) {
        for (size_t column = 0; column < reduction; ++column) {
            size_t channel = column / (kernel_h * kernel_w);
            size_t kernel_offset = column % (kernel_h * kernel_w);
            size_t ky = kernel_offset / kernel_w;
            size_t kx = kernel_offset % kernel_w;
            size_t weight_index =
                ((out * in_channels + channel) * kernel_h + ky) *
                    kernel_w + kx;
            grad_weights[weight_index] =
                weight_rows[out * reduction + column];
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / spatial;
        size_t position = row % spatial;
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        size_t column = 0;
        for (size_t channel = 0; channel < in_channels; ++channel) {
            for (size_t ky = 0; ky < kernel_h; ++ky) {
                size_t in_y = out_y * stride + ky;
                for (size_t kx = 0; kx < kernel_w; ++kx, ++column) {
                    size_t in_x = out_x * stride + kx;
                    if (in_y < padding || in_x < padding ||
                        in_y - padding >= height ||
                        in_x - padding >= width) {
                        continue;
                    }
                    size_t input_index =
                        ((batch * in_channels + channel) * height +
                         (in_y - padding)) * width + (in_x - padding);
                    grad_input[input_index] +=
                        grad_columns[row * reduction + column];
                }
            }
        }
    }

    free(grad_rows);
    free(grad_transposed);
    free(weights_transposed);
    free(weight_rows);
    free(grad_columns);
    return 0;
}

int uray_max_pool2d_forward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t kernel, size_t stride, const double *input, double *output,
    size_t *indices
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        kernel == 0 || stride == 0 || kernel > height || kernel > width ||
        input == NULL || output == NULL || indices == NULL) {
        return 1;
    }
    size_t out_h = (height - kernel) / stride + 1;
    size_t out_w = (width - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(size_t) ||
        kernel > SIZE_MAX / kernel) {
        return 1;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    size_t best_index = 0;
                    size_t in_y = out_y * stride;
                    size_t in_x = out_x * stride;
                    double best = input[
                        ((batch * channels + channel) * height + in_y) *
                            width + in_x
                    ];
                    for (size_t ky = 0; ky < kernel; ++ky) {
                        for (size_t kx = 0; kx < kernel; ++kx) {
                            size_t index = ky * kernel + kx;
                            double value = input[
                                ((batch * channels + channel) * height +
                                 in_y + ky) * width + in_x + kx
                            ];
                            if (value > best) {
                                best = value;
                                best_index = index;
                            }
                        }
                    }
                    size_t output_index =
                        ((batch * channels + channel) * out_h + out_y) *
                            out_w + out_x;
                    output[output_index] = best;
                    indices[output_index] = best_index;
                }
            }
        }
    }
    return 0;
}

int uray_max_pool2d_backward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t kernel, size_t stride, const double *grad_output,
    const size_t *indices, double *grad_input
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        kernel == 0 || stride == 0 || kernel > height || kernel > width ||
        grad_output == NULL || indices == NULL || grad_input == NULL) {
        return 1;
    }
    size_t out_h = (height - kernel) / stride + 1;
    size_t out_w = (width - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(size_t) ||
        kernel > SIZE_MAX / kernel) {
        return 1;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    size_t output_index =
                        ((batch * channels + channel) * out_h + out_y) *
                            out_w + out_x;
                    size_t best_index = indices[output_index];
                    if (best_index >= kernel * kernel) return 1;
                    size_t in_y = out_y * stride + best_index / kernel;
                    size_t in_x = out_x * stride + best_index % kernel;
                    size_t input_index =
                        ((batch * channels + channel) * height + in_y) *
                            width + in_x;
                    grad_input[input_index] += grad_output[output_index];
                }
            }
        }
    }
    return 0;
}

void uray_relu_forward(
    size_t count, const double *input, double *output
) {
    if (count == 0 || input == NULL || output == NULL) return;
    for (size_t index = 0; index < count; ++index) {
        output[index] = input[index] > 0.0 ? input[index] : 0.0;
    }
}

void uray_relu_backward(
    size_t count, const double *input, const double *grad_output,
    double *grad_input
) {
    if (count == 0 || input == NULL || grad_output == NULL ||
        grad_input == NULL) {
        return;
    }
    for (size_t index = 0; index < count; ++index) {
        grad_input[index] = input[index] > 0.0 ? grad_output[index] : 0.0;
    }
}
