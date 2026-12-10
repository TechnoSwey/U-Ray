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

int uray_all_finite(size_t count, const double *values);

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

static int uray_embedding_index(
    double value, size_t vocabulary_size, size_t *index
) {
    if (
        index == NULL || !isfinite(value) || value < 0.0 ||
        value >= (double)vocabulary_size
    ) return 0;
    size_t converted = (size_t)value;
    if ((double)converted != value) return 0;
    *index = converted;
    return 1;
}

int uray_embedding_lookup(
    size_t vocabulary_size, size_t embedding_dim, size_t index_count,
    const double *weights, const double *indices, double *output
) {
    if (
        vocabulary_size == 0 || embedding_dim == 0 || index_count == 0 ||
        weights == NULL || indices == NULL || output == NULL ||
        vocabulary_size > SIZE_MAX / sizeof(double) / embedding_dim ||
        index_count > SIZE_MAX / sizeof(double) / embedding_dim
    ) return 1;
    for (size_t row = 0; row < index_count; ++row) {
        size_t token = 0;
        if (!uray_embedding_index(indices[row], vocabulary_size, &token)) {
            return 2;
        }
        size_t source_offset = token * embedding_dim;
        if (!uray_all_finite(embedding_dim, weights + source_offset)) return 2;
    }
    for (size_t row = 0; row < index_count; ++row) {
        size_t token = (size_t)indices[row];
        memcpy(
            output + row * embedding_dim,
            weights + token * embedding_dim,
            embedding_dim * sizeof(double)
        );
    }
    return 0;
}

int uray_embedding_backward(
    size_t vocabulary_size, size_t embedding_dim, size_t index_count,
    const double *indices, const double *output_gradient,
    double *weight_gradient
) {
    if (
        vocabulary_size == 0 || embedding_dim == 0 || index_count == 0 ||
        indices == NULL || output_gradient == NULL || weight_gradient == NULL ||
        vocabulary_size > SIZE_MAX / sizeof(double) / embedding_dim ||
        index_count > SIZE_MAX / sizeof(double) / embedding_dim
    ) return 1;
    size_t gradient_count = index_count * embedding_dim;
    if (!uray_all_finite(gradient_count, output_gradient)) return 2;
    for (size_t row = 0; row < index_count; ++row) {
        size_t token = 0;
        if (!uray_embedding_index(indices[row], vocabulary_size, &token)) {
            return 2;
        }
    }
    memset(
        weight_gradient, 0,
        vocabulary_size * embedding_dim * sizeof(double)
    );
    for (size_t row = 0; row < index_count; ++row) {
        size_t token = (size_t)indices[row];
        size_t target_offset = token * embedding_dim;
        size_t source_offset = row * embedding_dim;
        for (size_t feature = 0; feature < embedding_dim; ++feature) {
            weight_gradient[target_offset + feature] +=
                output_gradient[source_offset + feature];
        }
    }
    return uray_all_finite(
        vocabulary_size * embedding_dim, weight_gradient
    ) ? 0 : 2;
}

static int uray_index_layout(
    size_t outer_count, size_t axis_size, size_t inner_count,
    size_t index_count, size_t *input_count, size_t *output_count
) {
    if (input_count == NULL || output_count == NULL) return 0;
    if (outer_count != 0 && axis_size > SIZE_MAX / outer_count) return 0;
    size_t input_rows = outer_count * axis_size;
    if (input_rows != 0 && inner_count > SIZE_MAX / input_rows) return 0;
    if (outer_count != 0 && index_count > SIZE_MAX / outer_count) return 0;
    size_t output_rows = outer_count * index_count;
    if (output_rows != 0 && inner_count > SIZE_MAX / output_rows) return 0;
    *input_count = input_rows * inner_count;
    *output_count = output_rows * inner_count;
    if (
        *input_count > SIZE_MAX / sizeof(double) ||
        *output_count > SIZE_MAX / sizeof(double)
    ) return 0;
    return 1;
}

int uray_index_select(
    size_t outer_count, size_t axis_size, size_t inner_count,
    size_t index_count, const double *input, const size_t *indices,
    double *output
) {
    size_t input_count = 0;
    size_t output_count = 0;
    if (!uray_index_layout(
        outer_count, axis_size, inner_count, index_count,
        &input_count, &output_count
    )) return 1;
    if (
        (input_count != 0 && input == NULL) ||
        (index_count != 0 && indices == NULL) ||
        (output_count != 0 && output == NULL)
    ) return 1;
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t index = 0; index < index_count; ++index) {
        if (indices[index] >= axis_size) return 2;
    }
    for (size_t outer = 0; outer < outer_count; ++outer) {
        for (size_t index = 0; index < index_count; ++index) {
            size_t source = (outer * axis_size + indices[index]) * inner_count;
            size_t target = (outer * index_count + index) * inner_count;
            if (inner_count != 0) {
                memcpy(
                    output + target, input + source,
                    inner_count * sizeof(double)
                );
            }
        }
    }
    return 0;
}

int uray_index_add(
    size_t outer_count, size_t axis_size, size_t inner_count,
    size_t index_count, const double *base, const size_t *indices,
    const double *updates, double *output
) {
    size_t base_count = 0;
    size_t update_count = 0;
    if (!uray_index_layout(
        outer_count, axis_size, inner_count, index_count,
        &base_count, &update_count
    )) return 1;
    if (
        (base_count != 0 && (base == NULL || output == NULL)) ||
        (index_count != 0 && indices == NULL) ||
        (update_count != 0 && updates == NULL)
    ) return 1;
    if (
        !uray_all_finite(base_count, base) ||
        !uray_all_finite(update_count, updates)
    ) return 2;
    for (size_t index = 0; index < index_count; ++index) {
        if (indices[index] >= axis_size) return 2;
    }
    if (base_count != 0) {
        memcpy(output, base, base_count * sizeof(double));
    }
    for (size_t outer = 0; outer < outer_count; ++outer) {
        for (size_t index = 0; index < index_count; ++index) {
            size_t target = (outer * axis_size + indices[index]) * inner_count;
            size_t source = (outer * index_count + index) * inner_count;
            for (size_t inner = 0; inner < inner_count; ++inner) {
                double value = output[target + inner] + updates[source + inner];
                if (!isfinite(value)) return 2;
                output[target + inner] = value;
            }
        }
    }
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

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int softmax_max_avx512(
    const double *logits, size_t classes, double *maximum_out
) {
    const __m512d minimum = _mm512_set1_pd(-DBL_MAX);
    const __m512d maximum = _mm512_set1_pd(DBL_MAX);
    __m512d max_vector = _mm512_set1_pd(-INFINITY);
    size_t column = 0;
    for (; column + 8 <= classes; column += 8) {
        __m512d values = _mm512_loadu_pd(logits + column);
        __mmask8 finite =
            _mm512_cmp_pd_mask(values, minimum, _CMP_GE_OQ) &
            _mm512_cmp_pd_mask(values, maximum, _CMP_LE_OQ);
        if (finite != 0xFF) return 0;
        max_vector = _mm512_max_pd(max_vector, values);
    }
    double result = _mm512_reduce_max_pd(max_vector);
    for (; column < classes; ++column) {
        double value = logits[column];
        if (!isfinite(value)) return 0;
        if (value > result) result = value;
    }
    *maximum_out = result;
    return 1;
}

__attribute__((target("avx512f,fma")))
static double softmax_exp_sum_avx512(
    const double *logits, double maximum, double *probabilities,
    size_t classes
) {
    const __m512d lower_bound = _mm512_set1_pd(-745.0);
    const __m512d inverse_ln2 = _mm512_set1_pd(1.4426950408889634074);
    const __m512d ln2 = _mm512_set1_pd(0.6931471805599453094);
    __m512d vector_sum = _mm512_setzero_pd();
    size_t column = 0;

    for (; column + 8 <= classes; column += 8) {
        __m512d x = _mm512_sub_pd(
            _mm512_loadu_pd(logits + column), _mm512_set1_pd(maximum)
        );
        x = _mm512_max_pd(x, lower_bound);
        __m512d exponent = _mm512_roundscale_pd(
            _mm512_mul_pd(x, inverse_ln2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
        );
        __m512d remainder = _mm512_fnmadd_pd(exponent, ln2, x);

        __m512d polynomial = _mm512_set1_pd(2.0876756987868100188e-9);
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(2.5052108385441718775e-8)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(2.7557319223985892511e-7)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(2.7557319223985890653e-6)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(2.4801587301587301584e-5)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(1.9841269841269841270e-4)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(1.3888888888888888889e-3)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(8.3333333333333333333e-3)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(4.1666666666666666667e-2)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(1.6666666666666666667e-1)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(0.5)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(1.0)
        );
        polynomial = _mm512_fmadd_pd(
            polynomial, remainder, _mm512_set1_pd(1.0)
        );

        __m512d value = _mm512_scalef_pd(polynomial, exponent);
        _mm512_storeu_pd(probabilities + column, value);
        vector_sum = _mm512_add_pd(vector_sum, value);
    }

    double total = _mm512_reduce_add_pd(vector_sum);
    for (; column < classes; ++column) {
        double value = exp(logits[column] - maximum);
        probabilities[column] = value;
        total += value;
    }
    return total;
}

__attribute__((target("avx512f")))
static void softmax_normalize_avx512(
    double *probabilities, size_t classes, double total
) {
    const __m512d denominator = _mm512_set1_pd(total);
    size_t column = 0;
    for (; column + 8 <= classes; column += 8) {
        __m512d value = _mm512_loadu_pd(probabilities + column);
        _mm512_storeu_pd(
            probabilities + column, _mm512_div_pd(value, denominator)
        );
    }
    for (; column < classes; ++column) {
        probabilities[column] /= total;
    }
}

#endif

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

    int use_avx512 = 0;
#if URAY_X86_GNU
    __builtin_cpu_init();
    use_avx512 = classes >= 8 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma");
#endif

    double total_loss = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * classes;
        double maximum = -INFINITY;
        if (use_avx512) {
#if URAY_X86_GNU
            if (!softmax_max_avx512(logits + offset, classes, &maximum)) {
                return 2;
            }
#endif
        } else {
            for (size_t column = 0; column < classes; ++column) {
                double value = logits[offset + column];
                if (!isfinite(value)) return 2;
                if (value > maximum) maximum = value;
            }
        }

        double total = 0.0;
        if (use_avx512) {
#if URAY_X86_GNU
            total = softmax_exp_sum_avx512(
                logits + offset, maximum, probabilities + offset, classes
            );
#endif
        } else {
            for (size_t column = 0; column < classes; ++column) {
                double value = exp(logits[offset + column] - maximum);
                if (!isfinite(value)) return 2;
                probabilities[offset + column] = value;
                total += value;
            }
        }
        if (!isfinite(total) || total <= 0.0) return 2;

#if URAY_X86_GNU
        if (use_avx512) {
            softmax_normalize_avx512(
                probabilities + offset, classes, total
            );
        } else {
            for (size_t column = 0; column < classes; ++column) {
                probabilities[offset + column] /= total;
            }
        }
#else
        for (size_t column = 0; column < classes; ++column) {
            probabilities[offset + column] /= total;
        }
#endif
        double probability = probabilities[offset + targets[row]];
        total_loss -= log(probability > 1e-12 ? probability : 1e-12);
    }

    *loss = total_loss / (double)rows;
    return isfinite(*loss) ? 0 : 2;
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int softmax_cross_entropy_indices_backward_avx512(
    size_t rows, size_t classes, const double *probabilities,
    const size_t *targets, double scale, double *result
) {
    size_t count = rows * classes;
    if (!uray_all_finite(count, probabilities)) return 2;
    const __m512i lanes = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d scale_vector = _mm512_set1_pd(scale);
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * classes;
        __m512i target = _mm512_set1_epi64((long long)targets[row]);
        size_t column = 0;
        for (; column + 8 <= classes; column += 8) {
            __m512i columns = _mm512_add_epi64(
                lanes, _mm512_set1_epi64((long long)column)
            );
            __mmask8 target_mask =
                _mm512_cmpeq_epi64_mask(columns, target);
            __m512d probability = _mm512_loadu_pd(
                probabilities + offset + column
            );
            __m512d difference = _mm512_mask_sub_pd(
                probability, target_mask, probability, one
            );
            _mm512_storeu_pd(
                result + offset + column,
                _mm512_mul_pd(difference, scale_vector)
            );
        }
        for (; column < classes; ++column) {
            double probability = probabilities[offset + column];
            result[offset + column] =
                (probability - (column == targets[row] ? 1.0 : 0.0))
                * scale;
        }
    }
    return uray_all_finite(count, result) ? 0 : 2;
}
#endif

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
#if URAY_X86_GNU
    __builtin_cpu_init();
    if (classes >= 8 && __builtin_cpu_supports("avx512f")) {
        return softmax_cross_entropy_indices_backward_avx512(
            rows, classes, probabilities, targets, scale, result
        );
    }
#endif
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
static void gemm_avx512_8x24_31(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
        __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
        __m512d c02 = _mm512_setzero_pd();
        __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
        __m512d c12 = _mm512_setzero_pd();
        __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
        __m512d c22 = _mm512_setzero_pd();
        __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
        __m512d c32 = _mm512_setzero_pd();
        __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
        __m512d c42 = _mm512_setzero_pd();
        __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
        __m512d c52 = _mm512_setzero_pd();
        __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
        __m512d c62 = _mm512_setzero_pd();
        __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();
        __m512d c72 = _mm512_setzero_pd();

        for (size_t p = 0; p < k; ++p) {
            const double *b_row = b + p * n;
            __m512d b0 = _mm512_loadu_pd(b_row);
            __m512d b1 = _mm512_loadu_pd(b_row + 8);
            __m512d b2 = _mm512_loadu_pd(b_row + 16);
#define URAY_FMA_ROW(r) \
            do { \
                __m512d a_value = \
                    _mm512_set1_pd(a[(i + r) * k + p]); \
                c##r##0 = _mm512_fmadd_pd(a_value, b0, c##r##0); \
                c##r##1 = _mm512_fmadd_pd(a_value, b1, c##r##1); \
                c##r##2 = _mm512_fmadd_pd(a_value, b2, c##r##2); \
            } while (0)
            URAY_FMA_ROW(0);
            URAY_FMA_ROW(1);
            URAY_FMA_ROW(2);
            URAY_FMA_ROW(3);
            URAY_FMA_ROW(4);
            URAY_FMA_ROW(5);
            URAY_FMA_ROW(6);
            URAY_FMA_ROW(7);
#undef URAY_FMA_ROW
        }

#define URAY_STORE_ROW(r) \
        do { \
            _mm512_storeu_pd(c + (i + r) * n, c##r##0); \
            _mm512_storeu_pd(c + (i + r) * n + 8, c##r##1); \
            _mm512_storeu_pd(c + (i + r) * n + 16, c##r##2); \
        } while (0)
        URAY_STORE_ROW(0);
        URAY_STORE_ROW(1);
        URAY_STORE_ROW(2);
        URAY_STORE_ROW(3);
        URAY_STORE_ROW(4);
        URAY_STORE_ROW(5);
        URAY_STORE_ROW(6);
        URAY_STORE_ROW(7);
#undef URAY_STORE_ROW

        if (n > 24) {
            __mmask8 tail_mask =
                (__mmask8)((1u << (n - 24)) - 1u);
            __m512d tail0 = _mm512_setzero_pd();
            __m512d tail1 = _mm512_setzero_pd();
            __m512d tail2 = _mm512_setzero_pd();
            __m512d tail3 = _mm512_setzero_pd();
            __m512d tail4 = _mm512_setzero_pd();
            __m512d tail5 = _mm512_setzero_pd();
            __m512d tail6 = _mm512_setzero_pd();
            __m512d tail7 = _mm512_setzero_pd();
            for (size_t p = 0; p < k; ++p) {
                __m512d tail_values = _mm512_maskz_loadu_pd(
                    tail_mask, b + p * n + 24
                );
#define URAY_TAIL_FMA_ROW(r) \
                tail##r = _mm512_fmadd_pd( \
                    _mm512_set1_pd(a[(i + (r)) * k + p]), \
                    tail_values, tail##r \
                )
                URAY_TAIL_FMA_ROW(0);
                URAY_TAIL_FMA_ROW(1);
                URAY_TAIL_FMA_ROW(2);
                URAY_TAIL_FMA_ROW(3);
                URAY_TAIL_FMA_ROW(4);
                URAY_TAIL_FMA_ROW(5);
                URAY_TAIL_FMA_ROW(6);
                URAY_TAIL_FMA_ROW(7);
#undef URAY_TAIL_FMA_ROW
            }
#define URAY_TAIL_STORE_ROW(r) \
            _mm512_mask_storeu_pd( \
                c + (i + (r)) * n + 24, tail_mask, tail##r \
            )
            URAY_TAIL_STORE_ROW(0);
            URAY_TAIL_STORE_ROW(1);
            URAY_TAIL_STORE_ROW(2);
            URAY_TAIL_STORE_ROW(3);
            URAY_TAIL_STORE_ROW(4);
            URAY_TAIL_STORE_ROW(5);
            URAY_TAIL_STORE_ROW(6);
            URAY_TAIL_STORE_ROW(7);
#undef URAY_TAIL_STORE_ROW
        }
    }

    if (i < m) {
        gemm_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}

__attribute__((target("avx512f,fma")))
static void gemm_avx512_8x24(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
        size_t j = 0;
        for (; j + 24 <= n; j += 24) {
            __m512d accum[8][3];
            for (size_t row = 0; row < 8; ++row) {
                accum[row][0] = _mm512_setzero_pd();
                accum[row][1] = _mm512_setzero_pd();
                accum[row][2] = _mm512_setzero_pd();
            }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (size_t p = 0; p < k; ++p) {
                const double *b_row = b + p * n + j;
                __m512d b0 = _mm512_loadu_pd(b_row);
                __m512d b1 = _mm512_loadu_pd(b_row + 8);
                __m512d b2 = _mm512_loadu_pd(b_row + 16);
#define URAY_GEMM24_UPDATE_ROW(r) \
                do { \
                    __m512d a_value = \
                        _mm512_set1_pd(a[(i + (r)) * k + p]); \
                    accum[r][0] = _mm512_fmadd_pd( \
                        a_value, b0, accum[r][0] \
                    ); \
                    accum[r][1] = _mm512_fmadd_pd( \
                        a_value, b1, accum[r][1] \
                    ); \
                    accum[r][2] = _mm512_fmadd_pd( \
                        a_value, b2, accum[r][2] \
                    ); \
                } while (0)
                URAY_GEMM24_UPDATE_ROW(0);
                URAY_GEMM24_UPDATE_ROW(1);
                URAY_GEMM24_UPDATE_ROW(2);
                URAY_GEMM24_UPDATE_ROW(3);
                URAY_GEMM24_UPDATE_ROW(4);
                URAY_GEMM24_UPDATE_ROW(5);
                URAY_GEMM24_UPDATE_ROW(6);
                URAY_GEMM24_UPDATE_ROW(7);
#undef URAY_GEMM24_UPDATE_ROW
            }
            for (size_t row = 0; row < 8; ++row) {
                double *output = c + (i + row) * n + j;
                _mm512_storeu_pd(output, accum[row][0]);
                _mm512_storeu_pd(output + 8, accum[row][1]);
                _mm512_storeu_pd(output + 16, accum[row][2]);
            }
        }
        for (; j < n; j += 8) {
            size_t remaining = n - j;
            __mmask8 tail_mask = remaining >= 8
                ? (__mmask8)0xFF
                : (__mmask8)((1u << remaining) - 1u);
            __m512d accum[8];
            for (size_t row = 0; row < 8; ++row) {
                accum[row] = _mm512_setzero_pd();
            }
            for (size_t p = 0; p < k; ++p) {
                __m512d b_values = _mm512_maskz_loadu_pd(
                    tail_mask, b + p * n + j
                );
#define URAY_GEMM24_TAIL_ROW(r) \
                accum[r] = _mm512_fmadd_pd( \
                    _mm512_set1_pd(a[(i + (r)) * k + p]), \
                    b_values, accum[r] \
                )
                URAY_GEMM24_TAIL_ROW(0);
                URAY_GEMM24_TAIL_ROW(1);
                URAY_GEMM24_TAIL_ROW(2);
                URAY_GEMM24_TAIL_ROW(3);
                URAY_GEMM24_TAIL_ROW(4);
                URAY_GEMM24_TAIL_ROW(5);
                URAY_GEMM24_TAIL_ROW(6);
                URAY_GEMM24_TAIL_ROW(7);
#undef URAY_GEMM24_TAIL_ROW
            }
            for (size_t row = 0; row < 8; ++row) {
                _mm512_mask_storeu_pd(
                    c + (i + row) * n + j, tail_mask, accum[row]
                );
            }
        }
    }
    if (i < m) {
        gemm_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}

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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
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
        for (; j + 8 <= n; j += 8) {
            __m512d c0 = _mm512_setzero_pd();
            __m512d c1 = _mm512_setzero_pd();
            __m512d c2 = _mm512_setzero_pd();
            __m512d c3 = _mm512_setzero_pd();
            __m512d c4 = _mm512_setzero_pd();
            __m512d c5 = _mm512_setzero_pd();
            __m512d c6 = _mm512_setzero_pd();
            __m512d c7 = _mm512_setzero_pd();
            for (size_t p = 0; p < k; ++p) {
                __m512d b0 = _mm512_loadu_pd(b + p * n + j);
                c0 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 0) * k + p]), b0, c0
                );
                c1 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 1) * k + p]), b0, c1
                );
                c2 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 2) * k + p]), b0, c2
                );
                c3 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 3) * k + p]), b0, c3
                );
                c4 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 4) * k + p]), b0, c4
                );
                c5 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 5) * k + p]), b0, c5
                );
                c6 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 6) * k + p]), b0, c6
                );
                c7 = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[(i + 7) * k + p]), b0, c7
                );
            }
            _mm512_storeu_pd(c + (i + 0) * n + j, c0);
            _mm512_storeu_pd(c + (i + 1) * n + j, c1);
            _mm512_storeu_pd(c + (i + 2) * n + j, c2);
            _mm512_storeu_pd(c + (i + 3) * n + j, c3);
            _mm512_storeu_pd(c + (i + 4) * n + j, c4);
            _mm512_storeu_pd(c + (i + 5) * n + j, c5);
            _mm512_storeu_pd(c + (i + 6) * n + j, c6);
            _mm512_storeu_pd(c + (i + 7) * n + j, c7);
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

/*
 * Reuse a narrow B panel across all row tiles before advancing N.
 * Existing large GEMMs use 128 columns; the validated D=384 FFN projection
 * uses 64 columns. Other shapes keep the general kernel below.
 */
__attribute__((target("avx512f,fma")))
static void gemm_avx512_nblocked(
    size_t m, size_t k, size_t n,
    size_t n_block,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    for (size_t j_base = 0; j_base < n; j_base += n_block) {
        size_t j_end = j_base + n_block;
        if (j_end > n) j_end = n;
        for (size_t i = 0; i + 8 <= m; i += 8) {
            for (size_t j = j_base; j + 16 <= j_end; j += 16) {
                __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
                __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
                __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
                __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
                __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
                __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
                __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
                __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
                for (size_t p = 0; p < k; ++p) {
                    __m512d b0 = _mm512_loadu_pd(b + p * n + j);
                    __m512d b1 = _mm512_loadu_pd(b + p * n + j + 8);
#define URAY_NBLOCK_FMA_ROW(r) \
                    do { \
                        __m512d a_value = \
                            _mm512_set1_pd(a[(i + (r)) * k + p]); \
                        c##r##0 = _mm512_fmadd_pd(a_value, b0, c##r##0); \
                        c##r##1 = _mm512_fmadd_pd(a_value, b1, c##r##1); \
                    } while (0)
                    URAY_NBLOCK_FMA_ROW(0);
                    URAY_NBLOCK_FMA_ROW(1);
                    URAY_NBLOCK_FMA_ROW(2);
                    URAY_NBLOCK_FMA_ROW(3);
                    URAY_NBLOCK_FMA_ROW(4);
                    URAY_NBLOCK_FMA_ROW(5);
                    URAY_NBLOCK_FMA_ROW(6);
                    URAY_NBLOCK_FMA_ROW(7);
#undef URAY_NBLOCK_FMA_ROW
                }

#define URAY_NBLOCK_STORE_ROW(r) \
                do { \
                    _mm512_storeu_pd(c + (i + (r)) * n + j, c##r##0); \
                    _mm512_storeu_pd(c + (i + (r)) * n + j + 8, c##r##1); \
                } while (0)
                URAY_NBLOCK_STORE_ROW(0);
                URAY_NBLOCK_STORE_ROW(1);
                URAY_NBLOCK_STORE_ROW(2);
                URAY_NBLOCK_STORE_ROW(3);
                URAY_NBLOCK_STORE_ROW(4);
                URAY_NBLOCK_STORE_ROW(5);
                URAY_NBLOCK_STORE_ROW(6);
                URAY_NBLOCK_STORE_ROW(7);
#undef URAY_NBLOCK_STORE_ROW
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void gemm_avx512_transpose_a(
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
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (size_t p = 0; p < k; ++p) {
                __m512d b0 = _mm512_loadu_pd(b + p * n + j);
                __m512d b1 = _mm512_loadu_pd(b + p * n + j + 8);
#define URAY_TRANSPOSE_UPDATE_ROW(r) \
                __m512d a##r = _mm512_set1_pd(a[p * m + i + (r)]); \
                c##r##0 = _mm512_fmadd_pd(a##r, b0, c##r##0); \
                c##r##1 = _mm512_fmadd_pd(a##r, b1, c##r##1)
                URAY_TRANSPOSE_UPDATE_ROW(0);
                URAY_TRANSPOSE_UPDATE_ROW(1);
                URAY_TRANSPOSE_UPDATE_ROW(2);
                URAY_TRANSPOSE_UPDATE_ROW(3);
                URAY_TRANSPOSE_UPDATE_ROW(4);
                URAY_TRANSPOSE_UPDATE_ROW(5);
                URAY_TRANSPOSE_UPDATE_ROW(6);
                URAY_TRANSPOSE_UPDATE_ROW(7);
#undef URAY_TRANSPOSE_UPDATE_ROW
            }
#define URAY_TRANSPOSE_STORE_ROW(r) \
            _mm512_storeu_pd(c + (i + (r)) * n + j, c##r##0); \
            _mm512_storeu_pd(c + (i + (r)) * n + j + 8, c##r##1)
            URAY_TRANSPOSE_STORE_ROW(0);
            URAY_TRANSPOSE_STORE_ROW(1);
            URAY_TRANSPOSE_STORE_ROW(2);
            URAY_TRANSPOSE_STORE_ROW(3);
            URAY_TRANSPOSE_STORE_ROW(4);
            URAY_TRANSPOSE_STORE_ROW(5);
            URAY_TRANSPOSE_STORE_ROW(6);
            URAY_TRANSPOSE_STORE_ROW(7);
#undef URAY_TRANSPOSE_STORE_ROW
        }
        for (; j < n; ++j) {
            for (size_t row = 0; row < 8; ++row) {
                double total = 0.0;
                for (size_t p = 0; p < k; ++p) {
                    total += a[p * m + i + row] * b[p * n + j];
                }
                c[(i + row) * n + j] = total;
            }
        }
        j = 0;
    }
    for (; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            double total = 0.0;
            for (size_t p = 0; p < k; ++p) {
                total += a[p * m + i] * b[p * n + j];
            }
            c[i * n + j] = total;
        }
    }
}

__attribute__((target("avx512f,fma")))
static void gemm_avx512_transpose_a_8x24(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
        size_t j = 0;
        for (; j + 24 <= n; j += 24) {
            __m512d accum[8][3];
            for (size_t row = 0; row < 8; ++row) {
                accum[row][0] = _mm512_setzero_pd();
                accum[row][1] = _mm512_setzero_pd();
                accum[row][2] = _mm512_setzero_pd();
            }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (size_t p = 0; p < k; ++p) {
                const double *b_row = b + p * n + j;
                __m512d b0 = _mm512_loadu_pd(b_row);
                __m512d b1 = _mm512_loadu_pd(b_row + 8);
                __m512d b2 = _mm512_loadu_pd(b_row + 16);
#define URAY_TRANSPOSE_GEMM24_UPDATE_ROW(r) \
                do { \
                    __m512d a_value = \
                        _mm512_set1_pd(a[p * m + i + (r)]); \
                    accum[r][0] = _mm512_fmadd_pd( \
                        a_value, b0, accum[r][0] \
                    ); \
                    accum[r][1] = _mm512_fmadd_pd( \
                        a_value, b1, accum[r][1] \
                    ); \
                    accum[r][2] = _mm512_fmadd_pd( \
                        a_value, b2, accum[r][2] \
                    ); \
                } while (0)
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(0);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(1);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(2);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(3);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(4);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(5);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(6);
                URAY_TRANSPOSE_GEMM24_UPDATE_ROW(7);
#undef URAY_TRANSPOSE_GEMM24_UPDATE_ROW
            }
            for (size_t row = 0; row < 8; ++row) {
                double *output = c + (i + row) * n + j;
                _mm512_storeu_pd(output, accum[row][0]);
                _mm512_storeu_pd(output + 8, accum[row][1]);
                _mm512_storeu_pd(output + 16, accum[row][2]);
            }
        }
        for (; j < n; j += 8) {
            size_t remaining = n - j;
            __mmask8 tail_mask = remaining >= 8
                ? (__mmask8)0xFF
                : (__mmask8)((1u << remaining) - 1u);
            __m512d accum[8];
            for (size_t row = 0; row < 8; ++row) {
                accum[row] = _mm512_setzero_pd();
            }
            for (size_t p = 0; p < k; ++p) {
                __m512d b_values = _mm512_maskz_loadu_pd(
                    tail_mask, b + p * n + j
                );
#define URAY_TRANSPOSE_GEMM24_TAIL_ROW(r) \
                accum[r] = _mm512_fmadd_pd( \
                    _mm512_set1_pd(a[p * m + i + (r)]), \
                    b_values, accum[r] \
                )
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(0);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(1);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(2);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(3);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(4);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(5);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(6);
                URAY_TRANSPOSE_GEMM24_TAIL_ROW(7);
#undef URAY_TRANSPOSE_GEMM24_TAIL_ROW
            }
            for (size_t row = 0; row < 8; ++row) {
                _mm512_mask_storeu_pd(
                    c + (i + row) * n + j, tail_mask, accum[row]
                );
            }
        }
    }
    for (; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double total = 0.0;
            for (size_t p = 0; p < k; ++p) {
                total += a[p * m + i] * b[p * n + j];
            }
            c[i * n + j] = total;
        }
    }
}

/*
 * Keep a 128-column B panel hot while multiplying an implicitly transposed A.
 * This avoids packing A and is selected only for large aligned GEMMs.
 */
__attribute__((target("avx512f,fma")))
static void gemm_avx512_transpose_a_nblocked128(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c
) {
    const size_t n_block = 128;
    for (size_t j_base = 0; j_base < n; j_base += n_block) {
        size_t j_end = j_base + n_block;
        if (j_end > n) j_end = n;
        for (size_t i = 0; i + 8 <= m; i += 8) {
            for (size_t j = j_base; j + 16 <= j_end; j += 16) {
                __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
                __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
                __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
                __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
                __m512d c40 = _mm512_setzero_pd(), c41 = _mm512_setzero_pd();
                __m512d c50 = _mm512_setzero_pd(), c51 = _mm512_setzero_pd();
                __m512d c60 = _mm512_setzero_pd(), c61 = _mm512_setzero_pd();
                __m512d c70 = _mm512_setzero_pd(), c71 = _mm512_setzero_pd();

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
                for (size_t p = 0; p < k; ++p) {
                    __m512d b0 = _mm512_loadu_pd(b + p * n + j);
                    __m512d b1 = _mm512_loadu_pd(b + p * n + j + 8);
#define URAY_TRANSPOSE_NBLOCK_FMA_ROW(r) \
                    do { \
                        __m512d a_value = \
                            _mm512_set1_pd(a[p * m + i + (r)]); \
                        c##r##0 = _mm512_fmadd_pd(a_value, b0, c##r##0); \
                        c##r##1 = _mm512_fmadd_pd(a_value, b1, c##r##1); \
                    } while (0)
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(0);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(1);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(2);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(3);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(4);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(5);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(6);
                    URAY_TRANSPOSE_NBLOCK_FMA_ROW(7);
#undef URAY_TRANSPOSE_NBLOCK_FMA_ROW
                }

#define URAY_TRANSPOSE_NBLOCK_STORE_ROW(r) \
                do { \
                    _mm512_storeu_pd(c + (i + (r)) * n + j, c##r##0); \
                    _mm512_storeu_pd(c + (i + (r)) * n + j + 8, c##r##1); \
                } while (0)
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(0);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(1);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(2);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(3);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(4);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(5);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(6);
                URAY_TRANSPOSE_NBLOCK_STORE_ROW(7);
#undef URAY_TRANSPOSE_NBLOCK_STORE_ROW
            }
        }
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

#if URAY_X86_GNU
static void gemm_avx512_blocked_columns(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, double *c,
    size_t panel_max, double *packed_panel, double *scratch
);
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
    if (m >= 64 && m % 8 == 0 &&
        ((k == 2048 && n == 512) || (k == 512 && n == 2048)) &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        size_t panel_max = k == 2048 && n == 512 ? 64 : 192;
        if (
            panel_max >= 24 && panel_max <= 2048 &&
            panel_max % 8 == 0 &&
            k <= SIZE_MAX / (panel_max * sizeof(double)) &&
            m <= SIZE_MAX / (panel_max * sizeof(double))
        ) {
            double *packed_panel =
                malloc(k * panel_max * sizeof(double));
            double *scratch =
                malloc(m * panel_max * sizeof(double));
            if (packed_panel != NULL && scratch != NULL) {
                gemm_avx512_blocked_columns(
                    m, k, n, a, b, c, panel_max,
                    packed_panel, scratch
                );
                free(packed_panel);
                free(scratch);
                return;
            }
            free(packed_panel);
            free(scratch);
        }
    }
    if (m >= 64 && k >= 512 && n >= 512 && m % 8 == 0 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx512_8x24(m, k, n, a, b, c);
        return;
    }
    if (m >= 8 && n >= 24 && n <= 31 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx512_8x24_31(m, k, n, a, b, c);
        return;
    }
    if (m >= 128 && k >= 128 && n >= 1024 &&
        m % 8 == 0 && n % 128 == 0 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx512_nblocked(m, k, n, 128, a, b, c);
        return;
    }
    if (m >= 128 && m % 8 == 0 && k == 1536 && n == 384 &&
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")) {
        gemm_avx512_nblocked(m, k, n, 64, a, b, c);
        return;
    }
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

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static void transpose_pack_right_avx512(
    size_t k, size_t n,
    const double *restrict source,
    double *restrict packed
) {
    const __m512i offsets = _mm512_set_epi64(
        (long long)(7 * k), (long long)(6 * k),
        (long long)(5 * k), (long long)(4 * k),
        (long long)(3 * k), (long long)(2 * k),
        (long long)k, 0
    );
    for (size_t row_base = 0; row_base < k; row_base += 8) {
        for (size_t column_base = 0; column_base < n; column_base += 8) {
            const double *column_start =
                source + column_base * k + row_base;
            for (size_t row = 0; row < 8; ++row) {
                __m512d values = _mm512_i64gather_pd(
                    offsets, column_start + row, sizeof(double)
                );
                _mm512_storeu_pd(
                    packed + (row_base + row) * n + column_base, values
                );
            }
        }
    }
}
#endif

static void transpose_pack_right(
    size_t k, size_t n,
    const double *restrict source,
    double *restrict packed
) {
#if URAY_X86_GNU
    if (k % 8 == 0 && n % 8 == 0) {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) {
            transpose_pack_right_avx512(k, n, source, packed);
            return;
        }
    }
#endif
    for (size_t row = 0; row < k; ++row) {
        for (size_t column = 0; column < n; ++column) {
            packed[row * n + column] = source[column * k + row];
        }
    }
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static void transpose_pack_right_panel_192(
    size_t k, size_t panel_width,
    const double *restrict source,
    double *restrict packed
) {
    const __m512i offsets = _mm512_set_epi64(
        (long long)(7 * k), (long long)(6 * k),
        (long long)(5 * k), (long long)(4 * k),
        (long long)(3 * k), (long long)(2 * k),
        (long long)k, 0
    );
    for (size_t row_base = 0; row_base + 8 <= k; row_base += 8) {
        for (size_t local_column = 0;
             local_column + 8 <= panel_width; local_column += 8) {
            const double *column_start =
                source + local_column * k + row_base;
            for (size_t row = 0; row < 8; ++row) {
                __m512d values = _mm512_i64gather_pd(
                    offsets, column_start + row, sizeof(double)
                );
                _mm512_storeu_pd(
                    packed + (row_base + row) * panel_width + local_column,
                    values
                );
            }
        }
    }
}

static void transpose_pack_right_blocked_192(
    size_t k, size_t n,
    const double *restrict source,
    double *restrict packed
) {
    size_t panel_offset = 0;
    for (size_t column_base = 0; column_base < n; column_base += 192) {
        size_t panel_width = n - column_base;
        if (panel_width > 192) panel_width = 192;
        transpose_pack_right_panel_192(
            k, panel_width, source + column_base * k,
            packed + panel_offset
        );
        panel_offset += k * panel_width;
    }
}

static void gemm_avx512_blocked_pack_192(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict packed_b,
    double *restrict c,
    double *restrict scratch
) {
    size_t panel_offset = 0;
    for (size_t column_base = 0; column_base < n; column_base += 192) {
        size_t panel_width = n - column_base;
        if (panel_width > 192) panel_width = 192;
        gemm_avx512_8x24(
            m, k, panel_width, a, packed_b + panel_offset, scratch
        );
        for (size_t row = 0; row < m; ++row) {
            memcpy(
                c + row * n + column_base,
                scratch + row * panel_width,
                panel_width * sizeof(double)
            );
        }
        panel_offset += k * panel_width;
    }
}

static void gemm_avx512_transpose_b_blocked_64(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict b,
    double *restrict c,
    double *restrict packed_panel,
    double *restrict scratch
) {
    const size_t panel_max = 64;
    for (size_t column_base = 0; column_base < n;
         column_base += panel_max) {
        size_t panel_width = n - column_base;
        if (panel_width > panel_max) panel_width = panel_max;
        transpose_pack_right_panel_192(
            k, panel_width, b + column_base * k, packed_panel
        );
        gemm_avx512_8x24(
            m, k, panel_width, a, packed_panel, scratch
        );
        for (size_t row = 0; row < m; ++row) {
            memcpy(
                c + row * n + column_base,
                scratch + row * panel_width,
                panel_width * sizeof(double)
            );
        }
    }
}

static void gemm_avx512_blocked_columns(
    size_t m, size_t k, size_t n,
    const double *restrict a, const double *restrict b,
    double *restrict c, size_t panel_max,
    double *restrict packed_panel,
    double *restrict scratch
) {
    for (size_t column_base = 0; column_base < n;
         column_base += panel_max) {
        size_t panel_width = n - column_base;
        if (panel_width > panel_max) panel_width = panel_max;
        for (size_t row = 0; row < k; ++row) {
            memcpy(
                packed_panel + row * panel_width,
                b + row * n + column_base,
                panel_width * sizeof(double)
            );
        }
        gemm_avx512_8x24(
            m, k, panel_width, a, packed_panel, scratch
        );
        for (size_t row = 0; row < m; ++row) {
            memcpy(
                c + row * n + column_base,
                scratch + row * panel_width,
                panel_width * sizeof(double)
            );
        }
    }
}

static int gemm_avx512_blocked_pack_bias(
    size_t m, size_t k, size_t n,
    const double *restrict a,
    const double *restrict source_b,
    const double *restrict bias,
    double *restrict c,
    size_t panel_max,
    double *restrict packed_panel,
    double *restrict scratch
) {
    for (size_t column_base = 0; column_base < n;
         column_base += panel_max) {
        size_t panel_width = n - column_base;
        if (panel_width > panel_max) panel_width = panel_max;
        transpose_pack_right_panel_192(
            k, panel_width, source_b + column_base * k, packed_panel
        );
        gemm_avx512_8x24(
            m, k, panel_width, a, packed_panel, scratch
        );
        for (size_t row = 0; row < m; ++row) {
            for (size_t local_column = 0;
                 local_column < panel_width; ++local_column) {
                size_t column = column_base + local_column;
                double value =
                    scratch[row * panel_width + local_column] + bias[column];
                if (!isfinite(value)) return 2;
                c[row * n + column] = value;
            }
        }
    }
    return 0;
}

#endif

static int uray_matmul_ex_impl(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c,
    int validate_inputs
) {
    if (
        m == 0 || k == 0 || n == 0 || a == NULL || b == NULL || c == NULL ||
        (transpose_a != 0 && transpose_a != 1) ||
        (transpose_b != 0 && transpose_b != 1) ||
        m > SIZE_MAX / k || k > SIZE_MAX / n || m > SIZE_MAX / n
    ) return 1;
    if (validate_inputs &&
        (!uray_all_finite(m * k, a) || !uray_all_finite(k * n, b))) {
        return 2;
    }
    /* Avoid the scalar tail of the direct transpose kernel for long reductions. */
    if (transpose_a && !transpose_b && n >= 16 &&
        !((m % 8) >= 3 && k >= 8192)) {
#if URAY_X86_GNU
        __builtin_cpu_init();
        if (m >= 256 && k >= 256 && n >= 1024 &&
            m % 8 == 0 && n % 128 == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            gemm_avx512_transpose_a(m, k, n, a, b, c);
            return 0;
        }
        if (m >= 256 && k >= 64 && k <= 128 && n >= 512 &&
            m % 8 == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            gemm_avx512_transpose_a_nblocked128(m, k, n, a, b, c);
            return 0;
        }
        if (m >= 256 && k >= 64 && n >= 512 && m % 8 == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            gemm_avx512_transpose_a_8x24(m, k, n, a, b, c);
            return 0;
        }
        if (m >= 256 && k >= 512 && n >= 24 && n <= 256 &&
            m % 8 == 0 && n % 8 == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            gemm_avx512_transpose_a_8x24(m, k, n, a, b, c);
            return 0;
        }
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            gemm_avx512_transpose_a(m, k, n, a, b, c);
            return 0;
        }
#endif
    }

#if URAY_X86_GNU
    if (!transpose_a && transpose_b && m >= 64 && m % 8 == 0 &&
        k >= 2048 && k % 8 == 0 && n >= 512 && n % 8 == 0) {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            const size_t panel_width = 64;
            if (
                k > SIZE_MAX / (panel_width * sizeof(double)) ||
                m > SIZE_MAX / (panel_width * sizeof(double))
            ) return 3;
            double *packed_panel =
                malloc(k * panel_width * sizeof(double));
            double *scratch =
                malloc(m * panel_width * sizeof(double));
            if (packed_panel != NULL && scratch != NULL) {
                gemm_avx512_transpose_b_blocked_64(
                    m, k, n, a, b, c, packed_panel, scratch
                );
                free(packed_panel);
                free(scratch);
                return 0;
            }
            free(packed_panel);
            free(scratch);
        }
    }

    /* Compact B panels keep each 192-column slice in a cache-friendly block. */
    if (m >= 64 && m % 8 == 0 && k == 512 &&
        n == 2048 && !transpose_a && transpose_b) {
        if (k * n > SIZE_MAX / sizeof(double) ||
            m > SIZE_MAX / (192 * sizeof(double))) return 3;
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            double *packed = malloc(k * n * sizeof(double));
            double *scratch = malloc(m * 192 * sizeof(double));
            if (packed == NULL || scratch == NULL) {
                free(packed);
                free(scratch);
                return 3;
            }
            transpose_pack_right_blocked_192(k, n, b, packed);
            gemm_avx512_blocked_pack_192(
                m, k, n, a, packed, c, scratch
            );
            free(packed);
            free(scratch);
            return 0;
        }
    }
#endif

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
        transpose_pack_right(k, n, b, packed_b);
        matrix_b = packed_b;
    }
    uray_matmul(m, k, n, matrix_a, matrix_b, c);
    free(packed_a);
    free(packed_b);
    return 0;
}

int uray_matmul_ex(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c
) {
    return uray_matmul_ex_impl(
        m, k, n, a, b, transpose_a, transpose_b, c, 1
    );
}

static int uray_matmul_ex_validated(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c
) {
    return uray_matmul_ex_impl(
        m, k, n, a, b, transpose_a, transpose_b, c, 0
    );
}

static void gemm_float_scalar(
    size_t m, size_t k, size_t n,
    const float *restrict a, const float *restrict b,
    float *restrict c
) {
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float total = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                total += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = total;
        }
    }
}

#if URAY_X86_GNU
__attribute__((target("avx512f,fma")))
static void gemm_float_avx512(
    size_t m, size_t k, size_t n,
    const float *restrict a, const float *restrict b,
    float *restrict c
) {
    size_t i = 0;
    size_t j = 0;
    for (; i + 8 <= m; i += 8) {
        for (j = 0; j + 32 <= n; j += 32) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
            __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
            __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
            for (size_t p = 0; p < k; ++p) {
                __m512 b0 = _mm512_loadu_ps(b + p * n + j);
                __m512 b1 = _mm512_loadu_ps(b + p * n + j + 16);
#define URAY_F32_UPDATE_ROW(r) \
                __m512 a##r = _mm512_set1_ps(a[(i + r) * k + p]); \
                c##r##0 = _mm512_fmadd_ps(a##r, b0, c##r##0); \
                c##r##1 = _mm512_fmadd_ps(a##r, b1, c##r##1)
                URAY_F32_UPDATE_ROW(0);
                URAY_F32_UPDATE_ROW(1);
                URAY_F32_UPDATE_ROW(2);
                URAY_F32_UPDATE_ROW(3);
                URAY_F32_UPDATE_ROW(4);
                URAY_F32_UPDATE_ROW(5);
                URAY_F32_UPDATE_ROW(6);
                URAY_F32_UPDATE_ROW(7);
#undef URAY_F32_UPDATE_ROW
            }
#define URAY_F32_STORE_ROW(r) \
            _mm512_storeu_ps(c + (i + r) * n + j, c##r##0); \
            _mm512_storeu_ps(c + (i + r) * n + j + 16, c##r##1)
            URAY_F32_STORE_ROW(0);
            URAY_F32_STORE_ROW(1);
            URAY_F32_STORE_ROW(2);
            URAY_F32_STORE_ROW(3);
            URAY_F32_STORE_ROW(4);
            URAY_F32_STORE_ROW(5);
            URAY_F32_STORE_ROW(6);
            URAY_F32_STORE_ROW(7);
#undef URAY_F32_STORE_ROW
        }
        for (; j < n; ++j) {
            for (size_t row = 0; row < 8; ++row) {
                float total = 0.0f;
                for (size_t p = 0; p < k; ++p) {
                    total += a[(i + row) * k + p] * b[p * n + j];
                }
                c[(i + row) * n + j] = total;
            }
        }
        j = 0;
    }
    if (i < m) {
        gemm_float_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}

__attribute__((target("avx2,fma")))
static void gemm_float_avx2(
    size_t m, size_t k, size_t n,
    const float *restrict a, const float *restrict b,
    float *restrict c
) {
    size_t i = 0;
    size_t j = 0;
    for (; i + 4 <= m; i += 4) {
        for (j = 0; j + 16 <= n; j += 16) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            for (size_t p = 0; p < k; ++p) {
                __m256 b0 = _mm256_loadu_ps(b + p * n + j);
                __m256 b1 = _mm256_loadu_ps(b + p * n + j + 8);
#define URAY_F32_UPDATE_ROW_AVX2(r) \
                __m256 a##r = _mm256_set1_ps(a[(i + r) * k + p]); \
                c##r##0 = _mm256_fmadd_ps(a##r, b0, c##r##0); \
                c##r##1 = _mm256_fmadd_ps(a##r, b1, c##r##1)
                URAY_F32_UPDATE_ROW_AVX2(0);
                URAY_F32_UPDATE_ROW_AVX2(1);
                URAY_F32_UPDATE_ROW_AVX2(2);
                URAY_F32_UPDATE_ROW_AVX2(3);
#undef URAY_F32_UPDATE_ROW_AVX2
            }
#define URAY_F32_STORE_ROW_AVX2(r) \
            _mm256_storeu_ps(c + (i + r) * n + j, c##r##0); \
            _mm256_storeu_ps(c + (i + r) * n + j + 8, c##r##1)
            URAY_F32_STORE_ROW_AVX2(0);
            URAY_F32_STORE_ROW_AVX2(1);
            URAY_F32_STORE_ROW_AVX2(2);
            URAY_F32_STORE_ROW_AVX2(3);
#undef URAY_F32_STORE_ROW_AVX2
        }
        for (; j < n; ++j) {
            for (size_t row = 0; row < 4; ++row) {
                float total = 0.0f;
                for (size_t p = 0; p < k; ++p) {
                    total += a[(i + row) * k + p] * b[p * n + j];
                }
                c[(i + row) * n + j] = total;
            }
        }
        j = 0;
    }
    if (i < m) {
        gemm_float_scalar(m - i, k, n, a + i * k, b, c + i * n);
    }
}
#endif

static int uray_matmul_float32_impl(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, const double *bias,
    int transpose_a, int transpose_b, double *c
) {
    if (
        m == 0 || k == 0 || n == 0 || a == NULL || b == NULL || c == NULL ||
        (transpose_a != 0 && transpose_a != 1) ||
        (transpose_b != 0 && transpose_b != 1) ||
        m > SIZE_MAX / k || k > SIZE_MAX / n || m > SIZE_MAX / n
    ) return 1;
    size_t a_count = m * k;
    size_t b_count = k * n;
    size_t output_count = m * n;
    if (
        a_count > SIZE_MAX / sizeof(float) ||
        b_count > SIZE_MAX / sizeof(float) ||
        a_count > SIZE_MAX / sizeof(double) ||
        b_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(float) ||
        output_count > SIZE_MAX / sizeof(double) ||
        (bias != NULL && (
            n > SIZE_MAX / sizeof(float) ||
            n > SIZE_MAX / sizeof(double)
        ))
    ) return 1;
    if (
        !uray_all_finite(a_count, a) ||
        !uray_all_finite(b_count, b) ||
        (bias != NULL && !uray_all_finite(n, bias))
    ) return 2;

    float *a_float = malloc(a_count * sizeof(float));
    float *b_float = malloc(b_count * sizeof(float));
    float *output_float = malloc(output_count * sizeof(float));
    float *bias_float = bias == NULL ? NULL : malloc(n * sizeof(float));
    if (
        a_float == NULL || b_float == NULL || output_float == NULL ||
        (bias != NULL && bias_float == NULL)
    ) {
        free(a_float);
        free(b_float);
        free(output_float);
        free(bias_float);
        return 3;
    }

    for (size_t row = 0; row < m; ++row) {
        for (size_t column = 0; column < k; ++column) {
            double value = transpose_a
                ? a[column * m + row]
                : a[row * k + column];
            a_float[row * k + column] = (float)value;
        }
    }
    for (size_t row = 0; row < k; ++row) {
        for (size_t column = 0; column < n; ++column) {
            double value = transpose_b
                ? b[column * k + row]
                : b[row * n + column];
            b_float[row * n + column] = (float)value;
        }
    }
    if (bias != NULL) {
        for (size_t column = 0; column < n; ++column) {
            bias_float[column] = (float)bias[column];
        }
    }
    for (size_t index = 0; index < a_count; ++index) {
        if (!isfinite(a_float[index])) {
            free(a_float); free(b_float); free(output_float); free(bias_float);
            return 2;
        }
    }
    for (size_t index = 0; index < b_count; ++index) {
        if (!isfinite(b_float[index])) {
            free(a_float); free(b_float); free(output_float); free(bias_float);
            return 2;
        }
    }
    if (bias_float != NULL) {
        for (size_t column = 0; column < n; ++column) {
            if (!isfinite(bias_float[column])) {
                free(a_float); free(b_float); free(output_float); free(bias_float);
                return 2;
            }
        }
    }

#if URAY_X86_GNU
    __builtin_cpu_init();
    if (
        n >= 32 && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")
    ) {
        gemm_float_avx512(m, k, n, a_float, b_float, output_float);
    } else if (
        n >= 16 && __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma")
    ) {
        gemm_float_avx2(m, k, n, a_float, b_float, output_float);
    } else
#endif
    {
        gemm_float_scalar(m, k, n, a_float, b_float, output_float);
    }

    int status = 0;
    for (size_t row = 0; row < m && status == 0; ++row) {
        for (size_t column = 0; column < n; ++column) {
            size_t index = row * n + column;
            float value = output_float[index];
            if (bias_float != NULL) value += bias_float[column];
            if (!isfinite(value)) {
                status = 2;
                break;
            }
            c[index] = (double)value;
        }
    }
    free(a_float);
    free(b_float);
    free(output_float);
    free(bias_float);
    return status;
}

int uray_matmul_f32_ex(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c
) {
    return uray_matmul_float32_impl(
        m, k, n, a, b, NULL, transpose_a, transpose_b, c
    );
}

int uray_matmul_bias_f32(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, const double *bias,
    int transpose_right, double *c
) {
    if (transpose_right != 0 && transpose_right != 1) return 1;
    return uray_matmul_float32_impl(
        m, k, n, a, b, bias, 0, transpose_right, c
    );
}

static int uray_matmul_precision(
    size_t m, size_t k, size_t n,
    const double *a, const double *b,
    int transpose_a, int transpose_b, double *c,
    int use_float32
) {
    if (use_float32) {
        return uray_matmul_float32_impl(
            m, k, n, a, b, NULL, transpose_a, transpose_b, c
        );
    }
    return uray_matmul_ex(
        m, k, n, a, b, transpose_a, transpose_b, c
    );
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static int reduce_sum_rows_avx512(
    size_t rows, size_t features, const double *input, double *output
) {
    size_t feature = 0;
    for (; feature + 8 <= features; feature += 8) {
        __m512d total = _mm512_setzero_pd();
        for (size_t row = 0; row < rows; ++row) {
            total = _mm512_add_pd(
                total, _mm512_loadu_pd(input + row * features + feature)
            );
        }
        _mm512_storeu_pd(output + feature, total);
        if (!uray_all_finite(8, output + feature)) return 2;
    }
    for (; feature < features; ++feature) {
        double total = 0.0;
        for (size_t row = 0; row < rows; ++row) {
            total += input[row * features + feature];
        }
        if (!isfinite(total)) return 2;
        output[feature] = total;
    }
    return 0;
}
#endif

int uray_reduce_sum_rows(
    size_t rows, size_t features, const double *input, double *output
) {
    if (rows == 0 || features == 0 || input == NULL || output == NULL) return 1;
    if (!uray_all_finite(rows * features, input)) return 2;
#if URAY_X86_GNU
    if (features >= 8 && __builtin_cpu_supports("avx512f")) {
        return reduce_sum_rows_avx512(rows, features, input, output);
    }
#endif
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
#if URAY_X86_GNU
    int use_blocked_pack =
        m >= 64 && m % 8 == 0 && k >= 512 && n >= 512;
    if (transpose_right && use_blocked_pack) {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
            size_t panel_max =
                k == 2048 && n == 512 ? 64
                : (k == 512 && n == 2048 ? 128 : 192);
            if (
                panel_max < 24 || panel_max > 2048 || panel_max % 8 != 0 ||
                k > SIZE_MAX / (panel_max * sizeof(double)) ||
                m > SIZE_MAX / (panel_max * sizeof(double))
            ) return 3;
            double *packed_panel =
                malloc(k * panel_max * sizeof(double));
            double *scratch =
                malloc(m * panel_max * sizeof(double));
            if (packed_panel != NULL && scratch != NULL) {
                int status = gemm_avx512_blocked_pack_bias(
                    m, k, n, a, b, bias, c, panel_max,
                    packed_panel, scratch
                );
                free(packed_panel);
                free(scratch);
                return status;
            }
            free(packed_panel);
            free(scratch);
        }
    }
#endif
    if (transpose_right) {
        if (k > SIZE_MAX / n || k * n > SIZE_MAX / sizeof(double)) return 3;
        size_t packed_count = k * n;
        double *packed = malloc(packed_count * sizeof(double));
        if (packed == NULL) return 3;
        transpose_pack_right(k, n, b, packed);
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

int uray_multiply(
    size_t count, const double *left, const double *right, double *result
) {
    if (count == 0 || left == NULL || right == NULL || result == NULL) {
        return 1;
    }
    if (!uray_all_finite(count, left) || !uray_all_finite(count, right)) {
        return 2;
    }
    for (size_t index = 0; index < count; ++index) {
        result[index] = left[index] * right[index];
        if (!isfinite(result[index])) return 2;
    }
    return 0;
}

int uray_scale(
    size_t count, const double *values, double scalar, double *result
) {
    if (count == 0 || values == NULL || result == NULL) return 1;
    if (!isfinite(scalar) || !uray_all_finite(count, values)) return 2;
    for (size_t index = 0; index < count; ++index) {
        result[index] = values[index] * scalar;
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
    __builtin_cpu_init();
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
__attribute__((target("avx512f,fma")))
static int uray_adam_update_avx512(
    size_t count, double *parameters, const double *gradient,
    double *first_moment, double *second_moment,
    double learning_rate, double beta1, double beta2, double epsilon,
    double correction1, double correction2
) {
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d beta1_vector = _mm512_set1_pd(beta1);
    const __m512d beta2_vector = _mm512_set1_pd(beta2);
    const __m512d one_minus_beta1 = _mm512_set1_pd(1.0 - beta1);
    const __m512d one_minus_beta2 = _mm512_set1_pd(1.0 - beta2);
    const __m512d epsilon_vector = _mm512_set1_pd(epsilon);
    const double rate_over_correction1 = learning_rate / correction1;
    const double inverse_correction2 = 1.0 / correction2;
    const __m512d rate_over_correction1_vector =
        _mm512_set1_pd(rate_over_correction1);
    const __m512d inverse_correction2_vector =
        _mm512_set1_pd(inverse_correction2);
    const __m512d minimum = _mm512_set1_pd(-DBL_MAX);
    const __m512d maximum = _mm512_set1_pd(DBL_MAX);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d grad = _mm512_loadu_pd(gradient + index);
        __m512d first = _mm512_fmadd_pd(
            beta1_vector, _mm512_loadu_pd(first_moment + index),
            _mm512_mul_pd(one_minus_beta1, grad)
        );
        __m512d second = _mm512_fmadd_pd(
            beta2_vector, _mm512_loadu_pd(second_moment + index),
            _mm512_mul_pd(one_minus_beta2, _mm512_mul_pd(grad, grad))
        );
        __m512d corrected2 =
            _mm512_mul_pd(second, inverse_correction2_vector);
        __m512d denominator = _mm512_add_pd(
            _mm512_sqrt_pd(corrected2), epsilon_vector
        );
        __m512d numerator =
            _mm512_mul_pd(first, rate_over_correction1_vector);
        __m512d update;
        __mmask8 normal_denominators = _mm512_cmp_pd_mask(
            denominator, _mm512_set1_pd(DBL_MIN), _CMP_GE_OQ
        );
        if (normal_denominators == 0xFF) {
            __m512d inverse_denominator =
                _mm512_rcp14_pd(denominator);
            inverse_denominator = _mm512_mul_pd(
                inverse_denominator,
                _mm512_fnmadd_pd(
                    denominator, inverse_denominator, two
                )
            );
            inverse_denominator = _mm512_mul_pd(
                inverse_denominator,
                _mm512_fnmadd_pd(
                    denominator, inverse_denominator, two
                )
            );
            update = _mm512_mul_pd(numerator, inverse_denominator);
        } else {
            update = _mm512_div_pd(numerator, denominator);
        }
        __m512d parameter = _mm512_sub_pd(
            _mm512_loadu_pd(parameters + index), update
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
    __builtin_cpu_init();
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
    const __m512d reciprocal_minimum = _mm512_set1_pd(DBL_MIN);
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
        __m512d numerator = _mm512_mul_pd(scale_vector, first);
        __mmask8 reciprocal_safe =
            _mm512_cmp_pd_mask(
                denominator, reciprocal_minimum, _CMP_GE_OQ
            ) &
            _mm512_cmp_pd_mask(denominator, maximum, _CMP_LE_OQ);
        __m512d update;
        if (reciprocal_safe == 0xFF) {
            const __m512d two = _mm512_set1_pd(2.0);
            __m512d reciprocal = _mm512_rcp14_pd(denominator);
            reciprocal = _mm512_mul_pd(
                reciprocal,
                _mm512_fnmadd_pd(denominator, reciprocal, two)
            );
            reciprocal = _mm512_mul_pd(
                reciprocal,
                _mm512_fnmadd_pd(denominator, reciprocal, two)
            );
            update = _mm512_mul_pd(numerator, reciprocal);
        } else {
            update = _mm512_div_pd(numerator, denominator);
        }
        __m512d parameter = _mm512_sub_pd(
            _mm512_loadu_pd(parameters + index),
            update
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

static int attention_simd_level(void) {
#if URAY_X86_GNU
    __builtin_cpu_init();
    if (
        __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma")
    ) return 2;
    if (
        __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma")
    ) return 1;
#endif
    return 0;
}

static void attention_head_gemm_scalar(
    size_t m, size_t k, size_t n, const double *a, const double *b,
    int transpose_a, double *c
) {
    for (size_t row = 0; row < m; ++row) {
        for (size_t column = 0; column < n; ++column) {
            double total = 0.0;
            for (size_t inner = 0; inner < k; ++inner) {
                double left = transpose_a
                    ? a[inner * m + row] : a[row * k + inner];
                total += left * b[inner * n + column];
            }
            c[row * n + column] = total;
        }
    }
}

#if URAY_X86_GNU
__attribute__((target("avx512f,fma")))
static void attention_head_gemm_avx512(
    size_t m, size_t k, size_t n, const double *a, const double *b,
    int transpose_a, double *c
) {
    size_t row = 0;
    for (; row + 8 <= m; row += 8) {
        for (size_t column = 0; column + 8 <= n; column += 8) {
            __m512d sums[8] = {
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
            };
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (size_t inner = 0; inner < k; ++inner) {
                __m512d right = _mm512_loadu_pd(
                    b + inner * n + column
                );
                size_t a_index = transpose_a
                    ? inner * m + row : row * k + inner;
#define UPDATE_ROW(r) \
                sums[r] = _mm512_fmadd_pd( \
                    _mm512_set1_pd(a[a_index + \
                        (transpose_a ? (r) : (r) * k)]), \
                    right, sums[r] \
                )
                UPDATE_ROW(0);
                UPDATE_ROW(1);
                UPDATE_ROW(2);
                UPDATE_ROW(3);
                UPDATE_ROW(4);
                UPDATE_ROW(5);
                UPDATE_ROW(6);
                UPDATE_ROW(7);
#undef UPDATE_ROW
            }
            for (size_t row_offset = 0; row_offset < 8; ++row_offset) {
                _mm512_storeu_pd(
                    c + (row + row_offset) * n + column,
                    sums[row_offset]
                );
            }
        }
        for (size_t column = n - n % 8; column < n; ++column) {
            for (size_t row_offset = 0; row_offset < 8; ++row_offset) {
                double total = 0.0;
                for (size_t inner = 0; inner < k; ++inner) {
                    size_t output_row = row + row_offset;
                    double left = transpose_a
                        ? a[inner * m + output_row]
                        : a[output_row * k + inner];
                    total += left * b[inner * n + column];
                }
                c[(row + row_offset) * n + column] = total;
            }
        }
    }
    for (; row < m; ++row) {
        for (size_t column = 0; column < n; ++column) {
            double total = 0.0;
            for (size_t inner = 0; inner < k; ++inner) {
                double left = transpose_a
                    ? a[inner * m + row] : a[row * k + inner];
                total += left * b[inner * n + column];
            }
            c[row * n + column] = total;
        }
    }
}

__attribute__((target("avx512f,fma")))
static void attention_head_gemm_causal_transpose_a_avx512(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, double *c
) {
    size_t row = 0;
    for (; row + 8 <= m; row += 8) {
        for (size_t column = 0; column + 8 <= n; column += 8) {
            __m512d sums[8] = {
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
                _mm512_setzero_pd(), _mm512_setzero_pd(),
            };
            for (size_t inner = row; inner < k; ++inner) {
                __m512d right = _mm512_loadu_pd(
                    b + inner * n + column
                );
                size_t active_rows = inner - row + 1;
                if (active_rows > 8) active_rows = 8;
                for (size_t offset = 0; offset < active_rows; ++offset) {
                    sums[offset] = _mm512_fmadd_pd(
                        _mm512_set1_pd(a[inner * m + row + offset]),
                        right,
                        sums[offset]
                    );
                }
            }
            for (size_t offset = 0; offset < 8; ++offset) {
                _mm512_storeu_pd(
                    c + (row + offset) * n + column, sums[offset]
                );
            }
        }
        for (size_t column = n - n % 8; column < n; ++column) {
            for (size_t offset = 0; offset < 8; ++offset) {
                double total = 0.0;
                size_t output_row = row + offset;
                for (size_t inner = output_row; inner < k; ++inner) {
                    total += a[inner * m + output_row]
                        * b[inner * n + column];
                }
                c[output_row * n + column] = total;
            }
        }
    }
    for (; row < m; ++row) {
        for (size_t column = 0; column + 8 <= n; column += 8) {
            __m512d sum = _mm512_setzero_pd();
            for (size_t inner = row; inner < k; ++inner) {
                sum = _mm512_fmadd_pd(
                    _mm512_set1_pd(a[inner * m + row]),
                    _mm512_loadu_pd(b + inner * n + column),
                    sum
                );
            }
            _mm512_storeu_pd(c + row * n + column, sum);
        }
        for (size_t column = n - n % 8; column < n; ++column) {
            double total = 0.0;
            for (size_t inner = row; inner < k; ++inner) {
                total += a[inner * m + row] * b[inner * n + column];
            }
            c[row * n + column] = total;
        }
    }
}

#endif

static int uray_attention_head_matmul(
    size_t m, size_t k, size_t n,
    const double *a, const double *b, int transpose_a, double *c,
    int causal, int use_float32, int use_specialized, int simd_level
) {
    if (!use_specialized || use_float32 || m < 8 || n < 8 || n > 24 ||
        n % 8 != 0 || simd_level < 2) {
        return uray_matmul_precision(
            m, k, n, a, b, transpose_a, 0, c, use_float32
        );
    }
    size_t a_count, b_count, c_count;
    if (m == 0 || k == 0 || n == 0 || a == NULL || b == NULL || c == NULL ||
        (transpose_a != 0 && transpose_a != 1) ||
        !checked_product(m, k, &a_count) ||
        !checked_product(k, n, &b_count) ||
        !checked_product(m, n, &c_count) ||
        a_count > SIZE_MAX / sizeof(double) ||
        b_count > SIZE_MAX / sizeof(double) ||
        c_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(a_count, a) || !uray_all_finite(b_count, b)) {
        return 2;
    }
#if URAY_X86_GNU
    if (causal && transpose_a && m == k && (m % 8) == 0) {
        attention_head_gemm_causal_transpose_a_avx512(
            m, k, n, a, b, c
        );
    } else {
        attention_head_gemm_avx512(m, k, n, a, b, transpose_a, c);
    }
    return 0;
#else
    (void)simd_level;
#endif
    attention_head_gemm_scalar(m, k, n, a, b, transpose_a, c);
    return 0;
}

static double attention_dot_scalar(
    const double *left, const double *right, size_t count
) {
    double sum = 0.0;
    for (size_t index = 0; index < count; ++index) {
        sum += left[index] * right[index];
    }
    return sum;
}

#if URAY_X86_GNU
__attribute__((target("avx512f,fma")))
static double attention_dot_avx512(
    const double *left, const double *right, size_t count
) {
    __m512d sum = _mm512_setzero_pd();
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d a = _mm512_loadu_pd(left + index);
        __m512d b = _mm512_loadu_pd(right + index);
        sum = _mm512_fmadd_pd(a, b, sum);
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, sum);
    double total = 0.0;
    for (size_t lane = 0; lane < 8; ++lane) total += lanes[lane];
    for (; index < count; ++index) total += left[index] * right[index];
    return total;
}

__attribute__((target("avx2,fma")))
static double attention_dot_avx2(
    const double *left, const double *right, size_t count
) {
    __m256d sum = _mm256_setzero_pd();
    size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        __m256d a = _mm256_loadu_pd(left + index);
        __m256d b = _mm256_loadu_pd(right + index);
        sum = _mm256_fmadd_pd(a, b, sum);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, sum);
    double total = 0.0;
    for (size_t lane = 0; lane < 4; ++lane) total += lanes[lane];
    for (; index < count; ++index) total += left[index] * right[index];
    return total;
}

__attribute__((target("avx512f,fma")))
static void attention_softmax_backward_avx512(
    size_t sequence, int causal, const double *probabilities,
    double *grad_scores
) {
    for (size_t query = 0; query < sequence; ++query) {
        size_t row = query * sequence;
        size_t active_keys = causal ? query + 1 : sequence;
        double softmax_dot = attention_dot_avx512(
            grad_scores + row, probabilities + row, sequence
        );
        __m512d dot = _mm512_set1_pd(softmax_dot);
        size_t key = 0;
        for (; key + 8 <= active_keys; key += 8) {
            __m512d probability = _mm512_loadu_pd(
                probabilities + row + key
            );
            __m512d grad_probability = _mm512_loadu_pd(
                grad_scores + row + key
            );
            __m512d grad_score = _mm512_mul_pd(
                probability, _mm512_sub_pd(grad_probability, dot)
            );
            _mm512_storeu_pd(grad_scores + row + key, grad_score);
        }
        for (; key < active_keys; ++key) {
            grad_scores[row + key] = probabilities[row + key]
                * (grad_scores[row + key] - softmax_dot);
        }
        for (; key < sequence; ++key) {
            grad_scores[row + key] = 0.0;
        }
    }
}

__attribute__((target("avx512f,fma")))
static void attention_weighted_sum_avx512(
    size_t sequence, size_t depth, const double *probabilities,
    const double *values, double *output
) {
    size_t feature = 0;
    for (; feature + 8 <= depth; feature += 8) {
        __m512d sum = _mm512_setzero_pd();
        for (size_t key = 0; key < sequence; ++key) {
            __m512d probability = _mm512_set1_pd(probabilities[key]);
            __m512d value = _mm512_loadu_pd(values + key * depth + feature);
            sum = _mm512_fmadd_pd(probability, value, sum);
        }
        _mm512_storeu_pd(output + feature, sum);
    }
    for (; feature < depth; ++feature) {
        double sum = 0.0;
        for (size_t key = 0; key < sequence; ++key) {
            sum += probabilities[key] * values[key * depth + feature];
        }
        output[feature] = sum;
    }
}

__attribute__((target("avx2,fma")))
static void attention_weighted_sum_avx2(
    size_t sequence, size_t depth, const double *probabilities,
    const double *values, double *output
) {
    size_t feature = 0;
    for (; feature + 4 <= depth; feature += 4) {
        __m256d sum = _mm256_setzero_pd();
        for (size_t key = 0; key < sequence; ++key) {
            __m256d probability = _mm256_set1_pd(probabilities[key]);
            __m256d value = _mm256_loadu_pd(values + key * depth + feature);
            sum = _mm256_fmadd_pd(probability, value, sum);
        }
        _mm256_storeu_pd(output + feature, sum);
    }
    for (; feature < depth; ++feature) {
        double sum = 0.0;
        for (size_t key = 0; key < sequence; ++key) {
            sum += probabilities[key] * values[key * depth + feature];
        }
        output[feature] = sum;
    }
}
#endif

static int attention_fused_softmax_context(
    size_t sequence, size_t depth, int causal, int simd_level,
    const double *queries, const double *keys, const double *values,
    double *probabilities, double *context
) {
    size_t vector_count;
    if (!checked_product(sequence, depth, &vector_count)) return 1;
    if (
        !uray_all_finite(vector_count, queries) ||
        !uray_all_finite(vector_count, keys) ||
        !uray_all_finite(vector_count, values)
    ) return 2;
    double scale = 1.0 / sqrt((double)depth);
    for (size_t query = 0; query < sequence; ++query) {
        double *probability_row = probabilities + query * sequence;
        const double *query_row = queries + query * depth;
        double maximum = -INFINITY;
        for (size_t key = 0; key < sequence; ++key) {
            if (causal && key > query) {
                probability_row[key] = 0.0;
                continue;
            }
            const double *key_row = keys + key * depth;
            double score;
#if URAY_X86_GNU
            score = simd_level == 2
                ? attention_dot_avx512(query_row, key_row, depth)
                : simd_level == 1
                    ? attention_dot_avx2(query_row, key_row, depth)
                    : attention_dot_scalar(query_row, key_row, depth);
#else
            (void)simd_level;
            score = attention_dot_scalar(query_row, key_row, depth);
#endif
            score *= scale;
            if (!isfinite(score)) return 2;
            probability_row[key] = score;
            if (score > maximum) maximum = score;
        }
        size_t active_keys = causal ? query + 1 : sequence;
        double total = 0.0;
#if URAY_X86_GNU
        if (simd_level == 2 && active_keys >= 8) {
            total = softmax_exp_sum_avx512(
                probability_row, maximum, probability_row, active_keys
            );
        } else
#endif
        {
            for (size_t key = 0; key < active_keys; ++key) {
                double probability = exp(probability_row[key] - maximum);
                if (!isfinite(probability)) return 2;
                probability_row[key] = probability;
                total += probability;
            }
        }
        if (!(total > 0.0) || !isfinite(total)) return 2;
#if URAY_X86_GNU
        if (simd_level == 2 && active_keys >= 8) {
            softmax_normalize_avx512(
                probability_row, active_keys, total
            );
        } else
#endif
        {
            for (size_t key = 0; key < sequence; ++key) {
                probability_row[key] /= total;
            }
        }
        double *context_row = context + query * depth;
#if URAY_X86_GNU
        if (simd_level == 2) {
            attention_weighted_sum_avx512(
                active_keys, depth, probability_row, values, context_row
            );
        } else if (simd_level == 1) {
            attention_weighted_sum_avx2(
                active_keys, depth, probability_row, values, context_row
            );
        } else
#endif
        {
            for (size_t feature = 0; feature < depth; ++feature) {
                double sum = 0.0;
                for (size_t key = 0; key < active_keys; ++key) {
                    sum += probability_row[key] *
                        values[key * depth + feature];
                }
                context_row[feature] = sum;
            }
        }
        if (!uray_all_finite(depth, context_row)) return 2;
    }
    return 0;
}

int uray_attention_forward(
    size_t batches, size_t sequence, size_t features, size_t heads, int causal,
    const double *input,
    const double *weight_q, const double *weight_k,
    const double *weight_v, const double *weight_o,
    const double *bias_q, const double *bias_k,
    const double *bias_v, const double *bias_o,
    double *output, double *queries, double *keys, double *values,
    double *probabilities, double *merged,
    int use_float32_matmul, int use_fused_attention
) {
    size_t input_count, attention_count, score_count, matrix_count;
    if (causal < 0 || causal > 1 ||
        (use_float32_matmul != 0 && use_float32_matmul != 1) ||
        (use_fused_attention != 0 && use_fused_attention != 1) ||
        (use_float32_matmul && use_fused_attention) ||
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
    size_t depth = features / heads;
    double scale = 1.0 / sqrt((double)depth);
    size_t rows = input_count / features;
    size_t scratch_count;
    if (!checked_product(sequence, features, &scratch_count) ||
        scratch_count > SIZE_MAX / sizeof(double) ||
        input_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    double *projected = malloc(input_count * sizeof(double));
    double *key_transposed =
        use_fused_attention ? NULL : malloc(attention_count * sizeof(double));
    double *context = malloc(scratch_count * sizeof(double));
    if (
        projected == NULL ||
        (!use_fused_attention && key_transposed == NULL) ||
        context == NULL
    ) {
        free(projected);
        free(key_transposed);
        free(context);
        return 2;
    }
    int result_status = 0;
    int attention_level = attention_simd_level();
    int fused_simd_level =
        use_fused_attention ? attention_level : 0;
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
        result_status = uray_matmul_precision(
            rows, features, features, input,
            projection_weights[projection], 0, 0, projected,
            use_float32_matmul
        );
        if (result_status) {
            free(projected);
            free(key_transposed);
            free(context);
            return result_status;
        }
        for (size_t batch = 0; batch < batches; ++batch) {
            for (size_t position = 0; position < sequence; ++position) {
                size_t projected_row =
                    (batch * sequence + position) * features;
                for (size_t head = 0; head < heads; ++head) {
                    for (size_t feature = 0; feature < depth; ++feature) {
                        size_t output_feature = head * depth + feature;
                        projection_outputs[projection][attention_qkv_index(
                            batch, head, position, feature,
                            heads, sequence, depth
                        )] = projected[projected_row + output_feature]
                            + projection_biases[projection][output_feature];
                    }
                }
            }
        }
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t head = 0; head < heads; ++head) {
            double *head_probabilities = probabilities +
                (batch * heads + head) * sequence * sequence;
            const double *head_queries = queries +
                (batch * heads + head) * sequence * depth;
            const double *head_keys = keys +
                (batch * heads + head) * sequence * depth;
            const double *head_values = values +
                (batch * heads + head) * sequence * depth;
            if (use_fused_attention) {
                result_status = attention_fused_softmax_context(
                    sequence, depth, causal, fused_simd_level,
                    head_queries, head_keys, head_values,
                    head_probabilities, context
                );
                if (result_status) {
                    free(projected);
                    free(context);
                    return result_status;
                }
            } else {
                for (size_t key = 0; key < sequence; ++key) {
                    for (size_t feature = 0; feature < depth; ++feature) {
                        key_transposed[feature * sequence + key] =
                            head_keys[key * depth + feature];
                    }
                }
                result_status = uray_matmul_precision(
                    sequence, depth, sequence, head_queries, key_transposed,
                    0, 0, head_probabilities, use_float32_matmul
                );
                if (result_status) {
                    free(projected);
                    free(key_transposed);
                    free(context);
                    return result_status;
                }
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
                    size_t active_keys = causal ? query + 1 : sequence;
                    double maximum = -INFINITY;
                    for (size_t key = 0; key < active_keys; ++key) {
                        if (head_probabilities[row + key] > maximum)
                            maximum = head_probabilities[row + key];
                    }
                    double total = 0.0;
#if URAY_X86_GNU
                    if (attention_level == 2 && active_keys >= 8) {
                        total = softmax_exp_sum_avx512(
                            head_probabilities + row, maximum,
                            head_probabilities + row, active_keys
                        );
                        for (size_t key = active_keys; key < sequence; ++key) {
                            head_probabilities[row + key] = 0.0;
                        }
                    } else
#endif
                    {
                    for (size_t key = 0; key < sequence; ++key) {
                        double value = head_probabilities[row + key];
                        value = (causal && key > query)
                            ? 0.0 : exp(value - maximum);
                        head_probabilities[row + key] = value;
                        total += value;
                    }
                    }
                    if (!(total > 0.0) || !isfinite(total)) {
                        free(projected);
                        free(key_transposed);
                        free(context);
                        return 2;
                    }
#if URAY_X86_GNU
                    if (attention_level == 2 && active_keys >= 8) {
                        softmax_normalize_avx512(
                            head_probabilities + row, active_keys, total
                        );
                    } else
#endif
                    {
                    for (size_t key = 0; key < sequence; ++key) {
                        head_probabilities[row + key] /= total;
                    }
                    }
                }
                result_status = uray_matmul_precision(
                    sequence, sequence, depth, head_probabilities,
                    head_values, 0, 0, context, use_float32_matmul
                );
                if (result_status) {
                    free(projected);
                    free(key_transposed);
                    free(context);
                    return result_status;
                }
            }
            for (size_t position = 0; position < sequence; ++position) {
                for (size_t feature = 0; feature < depth; ++feature) {
                    merged[(batch * sequence + position) * features +
                           head * depth + feature] =
                        context[position * depth + feature];
                }
            }
        }
    }
    result_status = uray_matmul_precision(
        rows, features, features, merged, weight_o, 0, 0,
        output, use_float32_matmul
    );
    if (result_status) {
        free(projected);
        free(key_transposed);
        free(context);
        return result_status;
    }
    for (size_t row = 0; row < rows; ++row) {
        size_t offset = row * features;
        for (size_t out = 0; out < features; ++out) {
            output[offset + out] += bias_o[out];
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
    double *grad_bias_v, double *grad_bias_o,
    int use_float32_matmul, int use_specialized_head_gemm
) {
    size_t input_count, attention_count, score_count, matrix_count;
    if (causal < 0 || causal > 1 ||
        (use_float32_matmul != 0 && use_float32_matmul != 1) ||
        (use_specialized_head_gemm != 0 &&
         use_specialized_head_gemm != 1) ||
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
    double *grad_context = malloc(attention_count * sizeof(double));
    double *grad_probabilities = malloc(score_count * sizeof(double));
    double *grad_projected = malloc(projected_count * sizeof(double));
    size_t head_scratch_count;
    if (!checked_product(sequence, depth, &head_scratch_count) ||
        head_scratch_count > SIZE_MAX / sizeof(double)) {
        free(grad_context);
        free(grad_probabilities);
        free(grad_projected);
        return 1;
    }
    double *head_context = malloc(head_scratch_count * sizeof(double));
    double *head_gradient = malloc(head_scratch_count * sizeof(double));
    double *scratch_matrix = malloc(matrix_count * sizeof(double));
    double *bias_scratch = malloc(features * sizeof(double));
    if (grad_context == NULL || grad_probabilities == NULL ||
        grad_projected == NULL ||
        head_context == NULL || head_gradient == NULL ||
        scratch_matrix == NULL || bias_scratch == NULL) {
        free(grad_context);
        free(grad_probabilities);
        free(grad_projected);
        free(head_context);
        free(head_gradient);
        free(scratch_matrix);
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
    int head_simd_level = attention_simd_level();
    size_t rows = input_count / features;

    result_status = uray_matmul_precision(
        features, rows, features,
        merged, grad_output, 1, 0, scratch_matrix, use_float32_matmul
    );
    if (result_status) {
        result_status += 2;
        goto attention_backward_cleanup;
    }
    memcpy(grad_weight_o, scratch_matrix, matrix_count * sizeof(double));

    result_status = uray_matmul_precision(
        rows, features, features, grad_output, weight_o, 0, 1,
        grad_context, use_float32_matmul
    );
    if (result_status) {
        result_status += 2;
        goto attention_backward_cleanup;
    }
    result_status = uray_reduce_sum_rows(
        rows, features, grad_output, bias_scratch
    );
    if (result_status) {
        result_status += 2;
        goto attention_backward_cleanup;
    }
    memcpy(grad_bias_o, bias_scratch, features * sizeof(double));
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
            double *head_grad_scores = head_grad_probabilities;

            for (size_t query = 0; query < sequence; ++query) {
                for (size_t feature = 0; feature < depth; ++feature) {
                    head_context[query * depth + feature] =
                        grad_context[
                            (batch * sequence + query) * features +
                            head * depth + feature
                        ];
                }
            }

            result_status = uray_attention_head_matmul(
                sequence, sequence, depth,
                head_probabilities, head_context, 1, head_gradient,
                causal, use_float32_matmul, use_specialized_head_gemm,
                head_simd_level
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

            result_status = uray_matmul_precision(
                sequence, depth, sequence,
                head_context, head_values, 0, 1,
                head_grad_probabilities, use_float32_matmul
            );
            if (result_status) {
                result_status += 2;
                goto attention_backward_cleanup;
            }
#if URAY_X86_GNU
            if (head_simd_level == 2) {
                attention_softmax_backward_avx512(
                    sequence, causal, head_probabilities,
                    head_grad_probabilities
                );
            } else
#endif
            {
                for (size_t query = 0; query < sequence; ++query) {
                    size_t row = query * sequence;
                    size_t active_keys = causal ? query + 1 : sequence;
                    double softmax_dot = attention_dot_scalar(
                        head_grad_probabilities + row,
                        head_probabilities + row, sequence
                    );
                    for (size_t key = 0; key < active_keys; ++key) {
                        head_grad_scores[row + key] =
                            head_probabilities[row + key]
                            * (head_grad_probabilities[row + key]
                                - softmax_dot);
                    }
                    for (size_t key = active_keys; key < sequence; ++key) {
                        head_grad_scores[row + key] = 0.0;
                    }
                }
            }
            result_status = uray_attention_head_matmul(
                sequence, sequence, depth,
                head_grad_scores, head_keys, 0, head_gradient,
                0, use_float32_matmul, use_specialized_head_gemm,
                head_simd_level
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

            result_status = uray_attention_head_matmul(
                sequence, sequence, depth,
                head_grad_scores, head_queries, 1, head_gradient,
                causal, use_float32_matmul, use_specialized_head_gemm,
                head_simd_level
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
        result_status = uray_matmul_precision(
            features, rows, features,
            input, projected_gradient, 1, 0, scratch_matrix,
            use_float32_matmul
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        memcpy(
            projection_weight_grads[projection], scratch_matrix,
            matrix_count * sizeof(double)
        );

        result_status = uray_matmul_precision(
            rows, features, features,
            projected_gradient, projection_weights[projection], 0, 1,
            grad_context, use_float32_matmul
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        for (size_t index = 0; index < input_count; ++index) {
            grad_input[index] += grad_context[index];
        }
        result_status = uray_reduce_sum_rows(
            rows, features, projected_gradient, bias_scratch
        );
        if (result_status) {
            result_status += 2;
            goto attention_backward_cleanup;
        }
        memcpy(
            projection_bias_grads[projection], bias_scratch,
            features * sizeof(double)
        );
    }
attention_backward_cleanup:
    free(grad_context);
    free(grad_probabilities);
    free(grad_projected);
    free(head_context);
    free(head_gradient);
    free(scratch_matrix);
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

    int use_3x3_interior =
        kernel_h == 3 && kernel_w == 3 && stride == 1 && padding == 1 &&
        height >= 3 && width >= 3;
    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / (out_h * out_w);
        size_t position = row % (out_h * out_w);
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        if (use_3x3_interior && out_y > 0 && out_y + 1 < height &&
            out_x > 0 && out_x + 1 < width) {
            for (size_t channel = 0; channel < in_channels; ++channel) {
                const double *input_plane =
                    input + (batch * in_channels + channel) * height * width;
                double *columns =
                    im2col + row * reduction + channel * 9;
                size_t input_offset = (out_y - 1) * width + out_x - 1;
                memcpy(columns, input_plane + input_offset, 3 * sizeof(double));
                memcpy(
                    columns + 3, input_plane + input_offset + width,
                    3 * sizeof(double)
                );
                memcpy(
                    columns + 6, input_plane + input_offset + 2 * width,
                    3 * sizeof(double)
                );
            }
        } else {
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
    size_t spatial = out_h * out_w;
    const size_t position_tile = 32;
    for (size_t batch = 0; batch < batches; ++batch) {
        size_t row_base = batch * spatial;
        for (size_t position_base = 0; position_base < spatial;
             position_base += position_tile) {
            size_t position_end = position_base + position_tile;
            if (position_end > spatial) position_end = spatial;
            for (size_t out = 0; out < out_channels; ++out) {
                const double *source =
                    matrix + row_base * out_channels + out;
                double *destination =
                    output_nchw + (batch * out_channels + out) * spatial +
                    position_base;
                double bias_value = bias != NULL ? bias[out] : 0.0;
                for (size_t position = position_base;
                     position < position_end; ++position) {
                    destination[position - position_base] =
                        source[position * out_channels] + bias_value;
                }
            }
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

    memset(grad_input, 0, input_size * sizeof(double));
    memset(grad_weights, 0, weight_size * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));

    double *grad_rows = (double *)malloc(grad_size * sizeof(double));
    double *grad_transposed =
        (double *)malloc(transposed_size * sizeof(double));
    double *weights_transposed = (double *)malloc(weight_size * sizeof(double));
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
    size_t spatial = out_h * out_w;
    const size_t position_tile = 32;
    for (size_t batch = 0; batch < batches; ++batch) {
        size_t row_base = batch * spatial;
        for (size_t position_base = 0; position_base < spatial;
             position_base += position_tile) {
            size_t position_end = position_base + position_tile;
            if (position_end > spatial) position_end = spatial;
            for (size_t out = 0; out < out_channels; ++out) {
                const double *source =
                    grad_nchw + (batch * out_channels + out) * spatial +
                    position_base;
                for (size_t position = position_base;
                     position < position_end; ++position) {
                    size_t row = row_base + position;
                    double value = source[position - position_base];
                    grad_rows[row * out_channels + out] = value;
                    grad_transposed[out * rows + row] = value;
                    grad_bias[out] += value;
                }
            }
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

    uray_matmul(
        rows, out_channels, reduction,
        grad_rows, weights_transposed, grad_columns
    );

    int use_3x3_interior =
        kernel_h == 3 && kernel_w == 3 && stride == 1 && padding == 1 &&
        height >= 3 && width >= 3;
    for (size_t row = 0; row < rows; ++row) {
        size_t batch = row / spatial;
        size_t position = row % spatial;
        size_t out_y = position / out_w;
        size_t out_x = position % out_w;
        if (use_3x3_interior && out_y > 0 && out_y + 1 < height &&
            out_x > 0 && out_x + 1 < width) {
            for (size_t channel = 0; channel < in_channels; ++channel) {
                size_t input_offset =
                    ((batch * in_channels + channel) * height + out_y - 1) *
                        width + out_x - 1;
                const double *columns =
                    grad_columns + row * reduction + channel * 9;
                for (size_t ky = 0; ky < 3; ++ky) {
                    size_t input_row = input_offset + ky * width;
                    size_t column_row = ky * 3;
                    grad_input[input_row] += columns[column_row];
                    grad_input[input_row + 1] += columns[column_row + 1];
                    grad_input[input_row + 2] += columns[column_row + 2];
                }
            }
        } else {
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
    }

    free(grad_rows);
    free(grad_transposed);
    free(weights_transposed);
    free(weight_rows);
    free(grad_columns);
    return 0;
}

static int conv_transpose1d_dimensions(
    size_t batches, size_t in_channels, size_t length, size_t out_channels,
    size_t kernel, size_t stride, size_t padding, size_t output_padding,
    size_t *output_length, size_t *input_count,
    size_t *weight_count, size_t *output_count
) {
    if (batches == 0 || in_channels == 0 || length == 0 ||
        out_channels == 0 || kernel == 0 || stride == 0 ||
        output_padding >= stride || (length - 1) > SIZE_MAX / stride ||
        padding > SIZE_MAX / 2) {
        return 0;
    }
    size_t expanded = (length - 1) * stride;
    if (expanded > SIZE_MAX - kernel ||
        expanded + kernel > SIZE_MAX - output_padding) {
        return 0;
    }
    size_t full_length = expanded + kernel + output_padding;
    size_t crop = 2 * padding;
    if (full_length <= crop) return 0;
    *output_length = full_length - crop;
    return checked_product(batches, in_channels, input_count) &&
        checked_product(*input_count, length, input_count) &&
        checked_product(in_channels, out_channels, weight_count) &&
        checked_product(*weight_count, kernel, weight_count) &&
        checked_product(batches, out_channels, output_count) &&
        checked_product(*output_count, *output_length, output_count) &&
        *input_count <= SIZE_MAX / sizeof(double) &&
        *weight_count <= SIZE_MAX / sizeof(double) &&
        *output_count <= SIZE_MAX / sizeof(double);
}

int uray_conv_transpose1d_forward(
    size_t batches, size_t in_channels, size_t length, size_t out_channels,
    size_t kernel, size_t stride, size_t padding, size_t output_padding,
    const double *input, const double *weights, const double *bias,
    double *output
) {
    size_t output_length, input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || output == NULL ||
        !conv_transpose1d_dimensions(
            batches, in_channels, length, out_channels, kernel, stride,
            padding, output_padding, &output_length, &input_count,
            &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        (bias != NULL && !uray_all_finite(out_channels, bias))) {
        return 2;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            double *output_channel =
                output + (batch * out_channels + out) * output_length;
            double value = bias != NULL ? bias[out] : 0.0;
            for (size_t position = 0; position < output_length; ++position) {
                output_channel[position] = value;
            }
        }
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t position = 0; position < length; ++position) {
                size_t expanded = position * stride;
                size_t input_index = (batch * in_channels + in) * length + position;
                double input_value = input[input_index];
                for (size_t out = 0; out < out_channels; ++out) {
                    for (size_t offset = 0; offset < kernel; ++offset) {
                        size_t padded = expanded + offset;
                        if (padded < padding || padded - padding >= output_length) {
                            continue;
                        }
                        size_t output_index =
                            (batch * out_channels + out) * output_length +
                            padded - padding;
                        size_t weight_index =
                            (in * out_channels + out) * kernel + offset;
                        output[output_index] +=
                            input_value * weights[weight_index];
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_conv_transpose1d_backward(
    size_t batches, size_t in_channels, size_t length, size_t out_channels,
    size_t kernel, size_t stride, size_t padding, size_t output_padding,
    const double *input, const double *weights, const double *grad_output,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t output_length, input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL ||
        !conv_transpose1d_dimensions(
            batches, in_channels, length, out_channels, kernel, stride,
            padding, output_padding, &output_length, &input_count,
            &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        !uray_all_finite(output_count, grad_output)) {
        return 2;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            for (size_t position = 0; position < output_length; ++position) {
                grad_bias[out] +=
                    grad_output[(batch * out_channels + out) * output_length +
                                position];
            }
        }
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t position = 0; position < length; ++position) {
                size_t expanded = position * stride;
                size_t input_index = (batch * in_channels + in) * length + position;
                double input_value = input[input_index];
                for (size_t out = 0; out < out_channels; ++out) {
                    for (size_t offset = 0; offset < kernel; ++offset) {
                        size_t padded = expanded + offset;
                        if (padded < padding || padded - padding >= output_length) {
                            continue;
                        }
                        size_t output_index =
                            (batch * out_channels + out) * output_length +
                            padded - padding;
                        size_t weight_index =
                            (in * out_channels + out) * kernel + offset;
                        double value = grad_output[output_index];
                        grad_input[input_index] += value * weights[weight_index];
                        grad_weights[weight_index] += input_value * value;
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) &&
        uray_all_finite(weight_count, grad_weights) &&
        uray_all_finite(out_channels, grad_bias) ? 0 : 2;
}

static int conv_transpose2d_dimensions(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t output_padding,
    size_t *out_h, size_t *out_w, size_t *input_count,
    size_t *weight_count, size_t *output_count
) {
    if (batches == 0 || in_channels == 0 || height == 0 || width == 0 ||
        out_channels == 0 || kernel_h == 0 || kernel_w == 0 ||
        stride == 0 || output_padding >= stride ||
        (height - 1) > SIZE_MAX / stride ||
        (width - 1) > SIZE_MAX / stride ||
        padding > SIZE_MAX / 2) {
        return 0;
    }
    size_t full_h = (height - 1) * stride;
    size_t full_w = (width - 1) * stride;
    if (full_h > SIZE_MAX - kernel_h ||
        full_h + kernel_h > SIZE_MAX - output_padding ||
        full_w > SIZE_MAX - kernel_w ||
        full_w + kernel_w > SIZE_MAX - output_padding) {
        return 0;
    }
    full_h += kernel_h + output_padding;
    full_w += kernel_w + output_padding;
    size_t crop = 2 * padding;
    if (full_h <= crop || full_w <= crop) return 0;
    *out_h = full_h - crop;
    *out_w = full_w - crop;
    return checked_product(batches, in_channels, input_count) &&
        checked_product(*input_count, height, input_count) &&
        checked_product(*input_count, width, input_count) &&
        checked_product(in_channels, out_channels, weight_count) &&
        checked_product(*weight_count, kernel_h, weight_count) &&
        checked_product(*weight_count, kernel_w, weight_count) &&
        checked_product(batches, out_channels, output_count) &&
        checked_product(*output_count, *out_h, output_count) &&
        checked_product(*output_count, *out_w, output_count) &&
        *input_count <= SIZE_MAX / sizeof(double) &&
        *weight_count <= SIZE_MAX / sizeof(double) &&
        *output_count <= SIZE_MAX / sizeof(double);
}

int uray_conv_transpose2d_forward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t output_padding,
    const double *input, const double *weights, const double *bias,
    double *output
) {
    size_t out_h, out_w, input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || output == NULL ||
        !conv_transpose2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, output_padding,
            &out_h, &out_w, &input_count, &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        (bias != NULL && !uray_all_finite(out_channels, bias))) {
        return 2;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            double value = bias != NULL ? bias[out] : 0.0;
            double *plane =
                output + (batch * out_channels + out) * out_h * out_w;
            for (size_t index = 0; index < out_h * out_w; ++index) {
                plane[index] = value;
            }
        }
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t iy = 0; iy < height; ++iy) {
                size_t expanded_y = iy * stride;
                for (size_t ix = 0; ix < width; ++ix) {
                    size_t expanded_x = ix * stride;
                    size_t input_index =
                        ((batch * in_channels + in) * height + iy) * width + ix;
                    double input_value = input[input_index];
                    for (size_t out = 0; out < out_channels; ++out) {
                        for (size_t ky = 0; ky < kernel_h; ++ky) {
                            size_t padded_y = expanded_y + ky;
                            if (padded_y < padding ||
                                padded_y - padding >= out_h) {
                                continue;
                            }
                            size_t oy = padded_y - padding;
                            for (size_t kx = 0; kx < kernel_w; ++kx) {
                                size_t padded_x = expanded_x + kx;
                                if (padded_x < padding ||
                                    padded_x - padding >= out_w) {
                                    continue;
                                }
                                size_t ox = padded_x - padding;
                                size_t weight_index =
                                    ((in * out_channels + out) * kernel_h + ky) *
                                        kernel_w + kx;
                                size_t output_index =
                                    ((batch * out_channels + out) * out_h + oy) *
                                        out_w + ox;
                                output[output_index] +=
                                    input_value * weights[weight_index];
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_conv_transpose2d_backward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t output_padding,
    const double *input, const double *weights, const double *grad_output,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t out_h, out_w, input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL ||
        !conv_transpose2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, output_padding,
            &out_h, &out_w, &input_count, &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        !uray_all_finite(output_count, grad_output)) {
        return 2;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            for (size_t oy = 0; oy < out_h; ++oy) {
                for (size_t ox = 0; ox < out_w; ++ox) {
                    size_t output_index =
                        ((batch * out_channels + out) * out_h + oy) * out_w + ox;
                    grad_bias[out] += grad_output[output_index];
                }
            }
        }
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t iy = 0; iy < height; ++iy) {
                size_t expanded_y = iy * stride;
                for (size_t ix = 0; ix < width; ++ix) {
                    size_t expanded_x = ix * stride;
                    size_t input_index =
                        ((batch * in_channels + in) * height + iy) * width + ix;
                    double input_value = input[input_index];
                    for (size_t out = 0; out < out_channels; ++out) {
                        for (size_t ky = 0; ky < kernel_h; ++ky) {
                            size_t padded_y = expanded_y + ky;
                            if (padded_y < padding ||
                                padded_y - padding >= out_h) {
                                continue;
                            }
                            size_t oy = padded_y - padding;
                            for (size_t kx = 0; kx < kernel_w; ++kx) {
                                size_t padded_x = expanded_x + kx;
                                if (padded_x < padding ||
                                    padded_x - padding >= out_w) {
                                    continue;
                                }
                                size_t ox = padded_x - padding;
                                size_t weight_index =
                                    ((in * out_channels + out) * kernel_h + ky) *
                                        kernel_w + kx;
                                size_t output_index =
                                    ((batch * out_channels + out) * out_h + oy) *
                                        out_w + ox;
                                double value = grad_output[output_index];
                                grad_input[input_index] +=
                                    value * weights[weight_index];
                                grad_weights[weight_index] += input_value * value;
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) &&
        uray_all_finite(weight_count, grad_weights) &&
        uray_all_finite(out_channels, grad_bias) ? 0 : 2;
}

static int conv_transpose3d_dimensions(
    size_t batches, size_t in_channels, size_t depth, size_t height,
    size_t width, size_t out_channels, size_t kernel_depth,
    size_t kernel_height, size_t kernel_width, size_t stride, size_t padding,
    size_t output_padding, size_t *output_depth, size_t *output_height,
    size_t *output_width, size_t *input_count, size_t *weight_count,
    size_t *output_count
) {
    if (batches == 0 || in_channels == 0 || depth == 0 || height == 0 ||
        width == 0 || out_channels == 0 || kernel_depth == 0 ||
        kernel_height == 0 || kernel_width == 0 || stride == 0 ||
        output_padding >= stride || padding > SIZE_MAX / 2 ||
        depth - 1 > SIZE_MAX / stride ||
        height - 1 > SIZE_MAX / stride ||
        width - 1 > SIZE_MAX / stride) {
        return 0;
    }
    size_t crop = 2 * padding;
    size_t expanded_depth = (depth - 1) * stride;
    size_t expanded_height = (height - 1) * stride;
    size_t expanded_width = (width - 1) * stride;
    if (expanded_depth > SIZE_MAX - kernel_depth ||
        expanded_height > SIZE_MAX - kernel_height ||
        expanded_width > SIZE_MAX - kernel_width ||
        expanded_depth + kernel_depth > SIZE_MAX - output_padding ||
        expanded_height + kernel_height > SIZE_MAX - output_padding ||
        expanded_width + kernel_width > SIZE_MAX - output_padding) {
        return 0;
    }
    size_t full_depth = expanded_depth + kernel_depth + output_padding;
    size_t full_height = expanded_height + kernel_height + output_padding;
    size_t full_width = expanded_width + kernel_width + output_padding;
    if (full_depth <= crop || full_height <= crop || full_width <= crop) {
        return 0;
    }
    *output_depth = full_depth - crop;
    *output_height = full_height - crop;
    *output_width = full_width - crop;
    return checked_product(batches, in_channels, input_count) &&
        checked_product(*input_count, depth, input_count) &&
        checked_product(*input_count, height, input_count) &&
        checked_product(*input_count, width, input_count) &&
        checked_product(in_channels, out_channels, weight_count) &&
        checked_product(*weight_count, kernel_depth, weight_count) &&
        checked_product(*weight_count, kernel_height, weight_count) &&
        checked_product(*weight_count, kernel_width, weight_count) &&
        checked_product(batches, out_channels, output_count) &&
        checked_product(*output_count, *output_depth, output_count) &&
        checked_product(*output_count, *output_height, output_count) &&
        checked_product(*output_count, *output_width, output_count) &&
        *input_count <= SIZE_MAX / sizeof(double) &&
        *weight_count <= SIZE_MAX / sizeof(double) &&
        *output_count <= SIZE_MAX / sizeof(double);
}

int uray_conv_transpose3d_forward(
    size_t batches, size_t in_channels, size_t depth, size_t height,
    size_t width, size_t out_channels, size_t kernel_depth,
    size_t kernel_height, size_t kernel_width, size_t stride, size_t padding,
    size_t output_padding, const double *input, const double *weights,
    const double *bias, double *output
) {
    size_t output_depth, output_height, output_width;
    size_t input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || output == NULL ||
        !conv_transpose3d_dimensions(
            batches, in_channels, depth, height, width, out_channels,
            kernel_depth, kernel_height, kernel_width, stride, padding,
            output_padding, &output_depth, &output_height, &output_width,
            &input_count, &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        (bias != NULL && !uray_all_finite(out_channels, bias))) {
        return 2;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            double value = bias != NULL ? bias[out] : 0.0;
            for (size_t od = 0; od < output_depth; ++od) {
                for (size_t oh = 0; oh < output_height; ++oh) {
                    for (size_t ow = 0; ow < output_width; ++ow) {
                        size_t output_index =
                            (((batch * out_channels + out) * output_depth + od)
                             * output_height + oh) * output_width + ow;
                        output[output_index] = value;
                    }
                }
            }
        }
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t id = 0; id < depth; ++id) {
                for (size_t ih = 0; ih < height; ++ih) {
                    for (size_t iw = 0; iw < width; ++iw) {
                        size_t input_index =
                            (((batch * in_channels + in) * depth + id)
                             * height + ih) * width + iw;
                        double input_value = input[input_index];
                        size_t expanded_depth = id * stride;
                        size_t expanded_height = ih * stride;
                        size_t expanded_width = iw * stride;
                        for (size_t out = 0; out < out_channels; ++out) {
                            for (size_t kd = 0; kd < kernel_depth; ++kd) {
                                size_t pd = expanded_depth + kd;
                                if (pd < padding || pd - padding >= output_depth) {
                                    continue;
                                }
                                for (size_t kh = 0; kh < kernel_height; ++kh) {
                                    size_t ph = expanded_height + kh;
                                    if (ph < padding || ph - padding >= output_height) {
                                        continue;
                                    }
                                    for (size_t kw = 0; kw < kernel_width; ++kw) {
                                        size_t pw = expanded_width + kw;
                                        if (pw < padding || pw - padding >= output_width) {
                                            continue;
                                        }
                                        size_t output_index =
                                            (((batch * out_channels + out) *
                                              output_depth + pd - padding) *
                                             output_height + ph - padding) *
                                            output_width + pw - padding;
                                        size_t weight_index =
                                            (((in * out_channels + out) *
                                              kernel_depth + kd) *
                                             kernel_height + kh) *
                                            kernel_width + kw;
                                        output[output_index] +=
                                            input_value * weights[weight_index];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_conv_transpose3d_backward(
    size_t batches, size_t in_channels, size_t depth, size_t height,
    size_t width, size_t out_channels, size_t kernel_depth,
    size_t kernel_height, size_t kernel_width, size_t stride, size_t padding,
    size_t output_padding, const double *input, const double *weights,
    const double *grad_output, double *grad_input, double *grad_weights,
    double *grad_bias
) {
    size_t output_depth, output_height, output_width;
    size_t input_count, weight_count, output_count;
    if (input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL ||
        !conv_transpose3d_dimensions(
            batches, in_channels, depth, height, width, out_channels,
            kernel_depth, kernel_height, kernel_width, stride, padding,
            output_padding, &output_depth, &output_height, &output_width,
            &input_count, &weight_count, &output_count)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        !uray_all_finite(output_count, grad_output)) {
        return 2;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            for (size_t od = 0; od < output_depth; ++od) {
                for (size_t oh = 0; oh < output_height; ++oh) {
                    for (size_t ow = 0; ow < output_width; ++ow) {
                        size_t output_index =
                            (((batch * out_channels + out) * output_depth + od)
                             * output_height + oh) * output_width + ow;
                        grad_bias[out] += grad_output[output_index];
                    }
                }
            }
        }
        for (size_t in = 0; in < in_channels; ++in) {
            for (size_t id = 0; id < depth; ++id) {
                for (size_t ih = 0; ih < height; ++ih) {
                    for (size_t iw = 0; iw < width; ++iw) {
                        size_t input_index =
                            (((batch * in_channels + in) * depth + id)
                             * height + ih) * width + iw;
                        double input_value = input[input_index];
                        size_t expanded_depth = id * stride;
                        size_t expanded_height = ih * stride;
                        size_t expanded_width = iw * stride;
                        for (size_t out = 0; out < out_channels; ++out) {
                            for (size_t kd = 0; kd < kernel_depth; ++kd) {
                                size_t pd = expanded_depth + kd;
                                if (pd < padding || pd - padding >= output_depth) {
                                    continue;
                                }
                                for (size_t kh = 0; kh < kernel_height; ++kh) {
                                    size_t ph = expanded_height + kh;
                                    if (ph < padding || ph - padding >= output_height) {
                                        continue;
                                    }
                                    for (size_t kw = 0; kw < kernel_width; ++kw) {
                                        size_t pw = expanded_width + kw;
                                        if (pw < padding || pw - padding >= output_width) {
                                            continue;
                                        }
                                        size_t output_index =
                                            (((batch * out_channels + out) *
                                              output_depth + pd - padding) *
                                             output_height + ph - padding) *
                                            output_width + pw - padding;
                                        size_t weight_index =
                                            (((in * out_channels + out) *
                                              kernel_depth + kd) *
                                             kernel_height + kh) *
                                            kernel_width + kw;
                                        double value = grad_output[output_index];
                                        grad_input[input_index] +=
                                            value * weights[weight_index];
                                        grad_weights[weight_index] +=
                                            input_value * value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) &&
        uray_all_finite(weight_count, grad_weights) &&
        uray_all_finite(out_channels, grad_bias) ? 0 : 2;
}

static int grouped_conv2d_dimensions(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t groups,
    size_t *out_h, size_t *out_w, size_t *in_per_group,
    size_t *out_per_group
) {
    if (batches == 0 || in_channels == 0 || height == 0 || width == 0 ||
        out_channels == 0 || kernel_h == 0 || kernel_w == 0 || stride == 0 ||
        groups == 0 || in_channels % groups != 0 ||
        out_channels % groups != 0 ||
        padding > (SIZE_MAX - height) / 2 ||
        padding > (SIZE_MAX - width) / 2) {
        return 0;
    }
    size_t padded_h = height + 2 * padding;
    size_t padded_w = width + 2 * padding;
    if (kernel_h > padded_h || kernel_w > padded_w) return 0;
    *out_h = (padded_h - kernel_h) / stride + 1;
    *out_w = (padded_w - kernel_w) / stride + 1;
    *in_per_group = in_channels / groups;
    *out_per_group = out_channels / groups;

    size_t input_count, weight_count, output_count, partial;
    return checked_product(batches, in_channels, &input_count) &&
        checked_product(input_count, height, &input_count) &&
        checked_product(input_count, width, &input_count) &&
        checked_product(out_channels, *in_per_group, &weight_count) &&
        checked_product(weight_count, kernel_h, &weight_count) &&
        checked_product(weight_count, kernel_w, &weight_count) &&
        checked_product(batches, out_channels, &output_count) &&
        checked_product(output_count, *out_h, &output_count) &&
        checked_product(output_count, *out_w, &output_count) &&
        checked_product(*out_h, *out_w, &partial) &&
        input_count <= SIZE_MAX / sizeof(double) &&
        weight_count <= SIZE_MAX / sizeof(double) &&
        output_count <= SIZE_MAX / sizeof(double);
}

int uray_grouped_conv2d_forward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t groups,
    const double *input, const double *weights, const double *bias,
    double *output
) {
    size_t out_h, out_w, in_per_group, out_per_group;
    if (!grouped_conv2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, groups,
            &out_h, &out_w, &in_per_group, &out_per_group) ||
        input == NULL || weights == NULL || output == NULL) {
        return 1;
    }

    const size_t spatial = out_h * out_w;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out_channel = 0; out_channel < out_channels; ++out_channel) {
            const size_t group = out_channel / out_per_group;
            const size_t input_channel_start = group * in_per_group;
            const size_t weight_base =
                out_channel * in_per_group * kernel_h * kernel_w;
            const double bias_value = bias != NULL ? bias[out_channel] : 0.0;
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    double value = bias_value;
                    for (size_t local_channel = 0;
                         local_channel < in_per_group; ++local_channel) {
                        const size_t input_channel =
                            input_channel_start + local_channel;
                        for (size_t ky = 0; ky < kernel_h; ++ky) {
                            const size_t padded_y = out_y * stride + ky;
                            if (padded_y < padding ||
                                padded_y - padding >= height) {
                                continue;
                            }
                            for (size_t kx = 0; kx < kernel_w; ++kx) {
                                const size_t padded_x = out_x * stride + kx;
                                if (padded_x < padding ||
                                    padded_x - padding >= width) {
                                    continue;
                                }
                                const size_t input_index =
                                    ((batch * in_channels + input_channel) *
                                         height +
                                     (padded_y - padding)) * width +
                                    (padded_x - padding);
                                const size_t weight_index =
                                    weight_base +
                                    ((local_channel * kernel_h + ky) *
                                         kernel_w +
                                     kx);
                                value += input[input_index] * weights[weight_index];
                            }
                        }
                    }
                    output[(batch * out_channels + out_channel) * spatial +
                           out_y * out_w + out_x] = value;
                }
            }
        }
    }
    return 0;
}

int uray_grouped_conv2d_backward(
    size_t batches, size_t in_channels, size_t height, size_t width,
    size_t out_channels, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding, size_t groups,
    const double *input, const double *weights, const double *grad_output,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t out_h, out_w, in_per_group, out_per_group;
    if (!grouped_conv2d_dimensions(
            batches, in_channels, height, width, out_channels,
            kernel_h, kernel_w, stride, padding, groups,
            &out_h, &out_w, &in_per_group, &out_per_group) ||
        input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL) {
        return 1;
    }

    size_t input_count = batches * in_channels * height * width;
    size_t weight_count = out_channels * in_per_group * kernel_h * kernel_w;
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));

    const size_t spatial = out_h * out_w;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out_channel = 0; out_channel < out_channels; ++out_channel) {
            const size_t group = out_channel / out_per_group;
            const size_t input_channel_start = group * in_per_group;
            const size_t weight_base =
                out_channel * in_per_group * kernel_h * kernel_w;
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    const size_t output_index =
                        (batch * out_channels + out_channel) * spatial +
                        out_y * out_w + out_x;
                    const double grad = grad_output[output_index];
                    grad_bias[out_channel] += grad;
                    for (size_t local_channel = 0;
                         local_channel < in_per_group; ++local_channel) {
                        const size_t input_channel =
                            input_channel_start + local_channel;
                        for (size_t ky = 0; ky < kernel_h; ++ky) {
                            const size_t padded_y = out_y * stride + ky;
                            if (padded_y < padding ||
                                padded_y - padding >= height) {
                                continue;
                            }
                            for (size_t kx = 0; kx < kernel_w; ++kx) {
                                const size_t padded_x = out_x * stride + kx;
                                if (padded_x < padding ||
                                    padded_x - padding >= width) {
                                    continue;
                                }
                                const size_t input_index =
                                    ((batch * in_channels + input_channel) *
                                         height +
                                     (padded_y - padding)) * width +
                                    (padded_x - padding);
                                const size_t weight_index =
                                    weight_base +
                                    ((local_channel * kernel_h + ky) *
                                         kernel_w +
                                     kx);
                                grad_weights[weight_index] +=
                                    input[input_index] * grad;
                                grad_input[input_index] +=
                                    weights[weight_index] * grad;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int conv3d_dimensions(
    size_t batches, size_t in_channels,
    size_t depth, size_t height, size_t width,
    size_t out_channels, size_t kernel_d, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding,
    size_t *out_d, size_t *out_h, size_t *out_w,
    size_t *input_count, size_t *weight_count, size_t *output_count
) {
    if (batches == 0 || in_channels == 0 || depth == 0 || height == 0 ||
        width == 0 || out_channels == 0 || kernel_d == 0 || kernel_h == 0 ||
        kernel_w == 0 || stride == 0 ||
        padding > (SIZE_MAX - depth) / 2 ||
        padding > (SIZE_MAX - height) / 2 ||
        padding > (SIZE_MAX - width) / 2) {
        return 0;
    }
    const size_t padded_d = depth + 2 * padding;
    const size_t padded_h = height + 2 * padding;
    const size_t padded_w = width + 2 * padding;
    if (kernel_d > padded_d || kernel_h > padded_h || kernel_w > padded_w) {
        return 0;
    }
    *out_d = (padded_d - kernel_d) / stride + 1;
    *out_h = (padded_h - kernel_h) / stride + 1;
    *out_w = (padded_w - kernel_w) / stride + 1;
    size_t weight_elements;
    return checked_product(batches, in_channels, input_count) &&
        checked_product(*input_count, depth, input_count) &&
        checked_product(*input_count, height, input_count) &&
        checked_product(*input_count, width, input_count) &&
        checked_product(out_channels, in_channels, &weight_elements) &&
        checked_product(weight_elements, kernel_d, &weight_elements) &&
        checked_product(weight_elements, kernel_h, &weight_elements) &&
        checked_product(weight_elements, kernel_w, weight_count) &&
        checked_product(batches, out_channels, output_count) &&
        checked_product(*output_count, *out_d, output_count) &&
        checked_product(*output_count, *out_h, output_count) &&
        checked_product(*output_count, *out_w, output_count) &&
        *input_count <= SIZE_MAX / sizeof(double) &&
        *weight_count <= SIZE_MAX / sizeof(double) &&
        *output_count <= SIZE_MAX / sizeof(double);
}

int uray_conv3d_forward(
    size_t batches, size_t in_channels,
    size_t depth, size_t height, size_t width,
    size_t out_channels, size_t kernel_d, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding,
    const double *input, const double *weights, const double *bias,
    double *output
) {
    size_t out_d, out_h, out_w, input_count, weight_count, output_count;
    if (!conv3d_dimensions(
            batches, in_channels, depth, height, width, out_channels,
            kernel_d, kernel_h, kernel_w, stride, padding,
            &out_d, &out_h, &out_w,
            &input_count, &weight_count, &output_count) ||
        input == NULL || weights == NULL || output == NULL) {
        return 1;
    }
    (void)input_count;
    (void)weight_count;
    (void)output_count;

    const size_t output_volume = out_d * out_h * out_w;
    const size_t input_plane = height * width;
    const size_t input_volume = depth * input_plane;
    const size_t kernel_plane = kernel_h * kernel_w;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out_channel = 0; out_channel < out_channels; ++out_channel) {
            const size_t weight_base =
                out_channel * in_channels * kernel_d * kernel_plane;
            const double bias_value = bias != NULL ? bias[out_channel] : 0.0;
            for (size_t out_z = 0; out_z < out_d; ++out_z) {
                for (size_t out_y = 0; out_y < out_h; ++out_y) {
                    for (size_t out_x = 0; out_x < out_w; ++out_x) {
                        double value = bias_value;
                        for (size_t in_channel = 0;
                             in_channel < in_channels; ++in_channel) {
                            const size_t input_base =
                                (batch * in_channels + in_channel) *
                                input_volume;
                            const size_t channel_weight_base =
                                weight_base + in_channel * kernel_d *
                                    kernel_plane;
                            for (size_t kz = 0; kz < kernel_d; ++kz) {
                                const size_t padded_z = out_z * stride + kz;
                                if (padded_z < padding ||
                                    padded_z - padding >= depth) continue;
                                for (size_t ky = 0; ky < kernel_h; ++ky) {
                                    const size_t padded_y = out_y * stride + ky;
                                    if (padded_y < padding ||
                                        padded_y - padding >= height) continue;
                                    for (size_t kx = 0; kx < kernel_w; ++kx) {
                                        const size_t padded_x =
                                            out_x * stride + kx;
                                        if (padded_x < padding ||
                                            padded_x - padding >= width) continue;
                                        const size_t input_index =
                                            input_base +
                                            (padded_z - padding) * input_plane +
                                            (padded_y - padding) * width +
                                            (padded_x - padding);
                                        const size_t weight_index =
                                            channel_weight_base +
                                            kz * kernel_plane +
                                            ky * kernel_w + kx;
                                        value +=
                                            input[input_index] *
                                            weights[weight_index];
                                    }
                                }
                            }
                        }
                        const size_t output_index =
                            (batch * out_channels + out_channel) *
                                output_volume +
                            out_z * out_h * out_w + out_y * out_w + out_x;
                        output[output_index] = value;
                    }
                }
            }
        }
    }
    return 0;
}

int uray_conv3d_backward(
    size_t batches, size_t in_channels,
    size_t depth, size_t height, size_t width,
    size_t out_channels, size_t kernel_d, size_t kernel_h, size_t kernel_w,
    size_t stride, size_t padding,
    const double *input, const double *weights, const double *grad_output,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t out_d, out_h, out_w, input_count, weight_count, output_count;
    if (!conv3d_dimensions(
            batches, in_channels, depth, height, width, out_channels,
            kernel_d, kernel_h, kernel_w, stride, padding,
            &out_d, &out_h, &out_w,
            &input_count, &weight_count, &output_count) ||
        input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL || grad_bias == NULL) {
        return 1;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    memset(grad_bias, 0, out_channels * sizeof(double));

    const size_t output_volume = out_d * out_h * out_w;
    const size_t input_plane = height * width;
    const size_t input_volume = depth * input_plane;
    const size_t kernel_plane = kernel_h * kernel_w;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out_channel = 0; out_channel < out_channels; ++out_channel) {
            const size_t weight_base =
                out_channel * in_channels * kernel_d * kernel_plane;
            for (size_t out_z = 0; out_z < out_d; ++out_z) {
                for (size_t out_y = 0; out_y < out_h; ++out_y) {
                    for (size_t out_x = 0; out_x < out_w; ++out_x) {
                        const size_t output_index =
                            (batch * out_channels + out_channel) *
                                output_volume +
                            out_z * out_h * out_w + out_y * out_w + out_x;
                        const double grad = grad_output[output_index];
                        grad_bias[out_channel] += grad;
                        for (size_t in_channel = 0;
                             in_channel < in_channels; ++in_channel) {
                            const size_t input_base =
                                (batch * in_channels + in_channel) *
                                input_volume;
                            const size_t channel_weight_base =
                                weight_base + in_channel * kernel_d *
                                    kernel_plane;
                            for (size_t kz = 0; kz < kernel_d; ++kz) {
                                const size_t padded_z = out_z * stride + kz;
                                if (padded_z < padding ||
                                    padded_z - padding >= depth) continue;
                                for (size_t ky = 0; ky < kernel_h; ++ky) {
                                    const size_t padded_y = out_y * stride + ky;
                                    if (padded_y < padding ||
                                        padded_y - padding >= height) continue;
                                    for (size_t kx = 0; kx < kernel_w; ++kx) {
                                        const size_t padded_x =
                                            out_x * stride + kx;
                                        if (padded_x < padding ||
                                            padded_x - padding >= width) continue;
                                        const size_t input_index =
                                            input_base +
                                            (padded_z - padding) * input_plane +
                                            (padded_y - padding) * width +
                                            (padded_x - padding);
                                        const size_t weight_index =
                                            channel_weight_base +
                                            kz * kernel_plane +
                                            ky * kernel_w + kx;
                                        grad_weights[weight_index] +=
                                            input[input_index] * grad;
                                        grad_input[input_index] +=
                                            weights[weight_index] * grad;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int conv1d_dimensions(
    size_t batches, size_t in_channels, size_t length,
    size_t out_channels, size_t kernel_size, size_t stride, size_t padding,
    size_t dilation,
    size_t *output_length, size_t *input_count, size_t *weight_count,
    size_t *output_count
) {
    size_t padded_length, effective_kernel;
    if (batches == 0 || in_channels == 0 || length == 0 ||
        out_channels == 0 || kernel_size == 0 || stride == 0 || dilation == 0 ||
        (kernel_size > 1 &&
         dilation > (SIZE_MAX - 1) / (kernel_size - 1)) ||
        padding > (SIZE_MAX - length) / 2) {
        return 0;
    }
    padded_length = length + padding * 2;
    effective_kernel = (kernel_size - 1) * dilation + 1;
    if (effective_kernel > padded_length) return 0;
    *output_length = (padded_length - effective_kernel) / stride + 1;
    if (!checked_product(batches, in_channels, input_count) ||
        !checked_product(*input_count, length, input_count) ||
        !checked_product(out_channels, in_channels, weight_count) ||
        !checked_product(*weight_count, kernel_size, weight_count) ||
        !checked_product(batches, out_channels, output_count) ||
        !checked_product(*output_count, *output_length, output_count) ||
        *input_count > SIZE_MAX / sizeof(double) ||
        *weight_count > SIZE_MAX / sizeof(double) ||
        *output_count > SIZE_MAX / sizeof(double)) {
        return 0;
    }
    return 1;
}

static void conv1d_pack(
    size_t batches, size_t in_channels, size_t length,
    size_t out_channels, size_t kernel_size, size_t output_length,
    size_t stride, size_t padding, size_t dilation, const double *input,
    const double *weights, double *im2col, double *weights_col
) {
    size_t reduction = in_channels * kernel_size;
    size_t row = 0;
    if (padding == 0 && dilation == 1) {
        for (size_t batch = 0; batch < batches; ++batch) {
            for (size_t position = 0; position < output_length; ++position) {
                double *row_values = im2col + row * reduction;
                size_t input_start = position * stride;
                for (size_t channel = 0; channel < in_channels; ++channel) {
                    const double *input_channel =
                        input + (batch * in_channels + channel) * length;
                    memcpy(
                        row_values + channel * kernel_size,
                        input_channel + input_start,
                        kernel_size * sizeof(double)
                    );
                }
                ++row;
            }
        }
    } else if (padding == 0) {
        for (size_t batch = 0; batch < batches; ++batch) {
            for (size_t position = 0; position < output_length; ++position) {
                size_t input_start = position * stride;
                size_t column = 0;
                for (size_t channel = 0; channel < in_channels; ++channel) {
                    const double *input_channel =
                        input + (batch * in_channels + channel) * length;
                    for (size_t kernel_index = 0;
                         kernel_index < kernel_size;
                         ++kernel_index, ++column) {
                        im2col[row * reduction + column] =
                            input_channel[input_start + kernel_index * dilation];
                    }
                }
                ++row;
            }
        }
    } else {
        for (size_t batch = 0; batch < batches; ++batch) {
            for (size_t position = 0; position < output_length; ++position) {
                size_t padded_start = position * stride;
                size_t column = 0;
                for (size_t channel = 0; channel < in_channels; ++channel) {
                    const double *input_channel =
                        input + (batch * in_channels + channel) * length;
                    for (size_t kernel_index = 0;
                         kernel_index < kernel_size;
                         ++kernel_index, ++column) {
                        size_t padded_position =
                            padded_start + kernel_index * dilation;
                        double value = 0.0;
                        if (padded_position >= padding) {
                            size_t input_position = padded_position - padding;
                            if (input_position < length) {
                                value = input_channel[input_position];
                            }
                        }
                        im2col[row * reduction + column] = value;
                    }
                }
                ++row;
            }
        }
    }
    for (size_t channel = 0; channel < in_channels; ++channel) {
        for (size_t kernel_index = 0; kernel_index < kernel_size;
             ++kernel_index) {
            size_t reduction_index = channel * kernel_size + kernel_index;
            for (size_t out = 0; out < out_channels; ++out) {
                weights_col[reduction_index * out_channels + out] =
                    weights[
                        (out * in_channels + channel) * kernel_size +
                        kernel_index
                    ];
            }
        }
    }
}

int uray_conv1d_forward(
    size_t batches, size_t in_channels, size_t length,
    size_t out_channels, size_t kernel_size, size_t stride, size_t padding,
    size_t dilation,
    const double *input, const double *weights, const double *bias,
    double *output, double *im2col, double *weights_col
) {
    size_t output_length, input_count, weight_count, output_count;
    if (!conv1d_dimensions(
            batches, in_channels, length, out_channels, kernel_size,
            stride, padding, dilation, &output_length, &input_count, &weight_count,
            &output_count) ||
        input == NULL || weights == NULL || output == NULL) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        (bias != NULL && !uray_all_finite(out_channels, bias))) {
        return 2;
    }
    size_t rows, reduction;
    if (!checked_product(batches, output_length, &rows) ||
        !checked_product(in_channels, kernel_size, &reduction)) {
        return 1;
    }
    int use_im2col = reduction != 0 && output_count > 32768 / reduction;
    if (use_im2col) {
        size_t im2col_count, weights_col_count;
        if (!checked_product(rows, reduction, &im2col_count) ||
            !checked_product(reduction, out_channels, &weights_col_count) ||
            im2col_count > SIZE_MAX / sizeof(double) ||
            weights_col_count > SIZE_MAX / sizeof(double) ||
            im2col == NULL || weights_col == NULL) {
            return 1;
        }
        double *matrix = malloc(output_count * sizeof(double));
        if (matrix == NULL) {
            free(matrix);
            return 2;
        }
        conv1d_pack(
            batches, in_channels, length, out_channels, kernel_size,
            output_length, stride, padding, dilation, input, weights, im2col,
            weights_col
        );
        int status = uray_matmul_ex_validated(
            rows, reduction, out_channels, im2col, weights_col,
            0, 0, matrix
        );
        if (status == 0) {
            for (size_t batch = 0; batch < batches; ++batch) {
                for (size_t position = 0; position < output_length; ++position) {
                    size_t row = batch * output_length + position;
                    for (size_t out = 0; out < out_channels; ++out) {
                        double value = matrix[row * out_channels + out];
                        if (bias != NULL) value += bias[out];
                        output[(batch * out_channels + out) * output_length +
                               position] = value;
                    }
                }
            }
            if (!uray_all_finite(output_count, output)) status = 2;
        }
        free(matrix);
        return status;
    }
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            for (size_t position = 0; position < output_length; ++position) {
                double sum = bias != NULL ? bias[out] : 0.0;
                size_t padded_start = position * stride;
                for (size_t channel = 0; channel < in_channels; ++channel) {
                    const double *input_channel =
                        input + (batch * in_channels + channel) * length;
                    const double *weight_kernel =
                        weights + (out * in_channels + channel) * kernel_size;
                    for (size_t kernel_index = 0;
                         kernel_index < kernel_size; ++kernel_index) {
                        size_t padded_position =
                            padded_start + kernel_index * dilation;
                        if (padded_position >= padding) {
                            size_t input_position = padded_position - padding;
                            if (input_position < length) {
                                sum += input_channel[input_position] *
                                    weight_kernel[kernel_index];
                            }
                        }
                    }
                }
                output[(batch * out_channels + out) * output_length +
                       position] = sum;
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_conv1d_backward(
    size_t batches, size_t in_channels, size_t length,
    size_t out_channels, size_t kernel_size, size_t stride, size_t padding,
    size_t dilation,
    const double *input, const double *weights, const double *grad_output,
    const double *im2col, const double *weights_col,
    double *grad_input, double *grad_weights, double *grad_bias
) {
    size_t output_length, input_count, weight_count, output_count;
    if (!conv1d_dimensions(
            batches, in_channels, length, out_channels, kernel_size,
            stride, padding, dilation, &output_length, &input_count, &weight_count,
            &output_count) ||
        input == NULL || weights == NULL || grad_output == NULL ||
        grad_input == NULL || grad_weights == NULL) {
        return 1;
    }
    if (!uray_all_finite(input_count, input) ||
        !uray_all_finite(weight_count, weights) ||
        !uray_all_finite(output_count, grad_output)) {
        return 2;
    }
    memset(grad_input, 0, input_count * sizeof(double));
    memset(grad_weights, 0, weight_count * sizeof(double));
    if (grad_bias != NULL) {
        memset(grad_bias, 0, out_channels * sizeof(double));
    }
    size_t rows, reduction;
    if (!checked_product(batches, output_length, &rows) ||
        !checked_product(in_channels, kernel_size, &reduction)) {
        return 1;
    }
    int use_im2col = reduction != 0 && output_count > 32768 / reduction;
    if (use_im2col) {
        size_t im2col_count, weights_col_count;
        if (!checked_product(rows, reduction, &im2col_count) ||
            !checked_product(reduction, out_channels, &weights_col_count) ||
            im2col_count > SIZE_MAX / sizeof(double) ||
            weights_col_count > SIZE_MAX / sizeof(double) ||
            im2col == NULL || weights_col == NULL) {
            return 1;
        }
        double *grad_matrix = malloc(output_count * sizeof(double));
        double *grad_weights_col =
            malloc(weights_col_count * sizeof(double));
        double *grad_columns = malloc(im2col_count * sizeof(double));
        if (grad_matrix == NULL || grad_weights_col == NULL ||
            grad_columns == NULL) {
            free(grad_matrix);
            free(grad_weights_col);
            free(grad_columns);
            return 2;
        }
        for (size_t batch = 0; batch < batches; ++batch) {
            for (size_t position = 0; position < output_length; ++position) {
                size_t row = batch * output_length + position;
                for (size_t out = 0; out < out_channels; ++out) {
                    grad_matrix[row * out_channels + out] =
                        grad_output[
                            (batch * out_channels + out) * output_length +
                            position
                        ];
                }
            }
        }

        int status = uray_matmul_ex_validated(
            reduction, rows, out_channels, im2col, grad_matrix,
            1, 0, grad_weights_col
        );
        if (status == 0) {
            status = uray_matmul_ex_validated(
                rows, out_channels, reduction, grad_matrix, weights_col,
                0, 1, grad_columns
            );
        }
        if (status == 0 && grad_bias != NULL) {
            status = uray_reduce_sum_rows(rows, out_channels, grad_matrix, grad_bias);
        }
        if (status == 0) {
            for (size_t channel = 0; channel < in_channels; ++channel) {
                for (size_t kernel_index = 0; kernel_index < kernel_size;
                     ++kernel_index) {
                    size_t reduction_index =
                        channel * kernel_size + kernel_index;
                    for (size_t out = 0; out < out_channels; ++out) {
                        grad_weights[
                            (out * in_channels + channel) * kernel_size +
                            kernel_index
                        ] = grad_weights_col[
                            reduction_index * out_channels + out
                        ];
                    }
                }
            }
            if (padding == 0) {
                for (size_t batch = 0; batch < batches; ++batch) {
                    for (size_t position = 0; position < output_length;
                         ++position) {
                        size_t row = batch * output_length + position;
                        size_t input_start = position * stride;
                        for (size_t channel = 0; channel < in_channels;
                             ++channel) {
                            const double *gradient_column =
                                grad_columns + row * reduction +
                                channel * kernel_size;
                            double *input_gradient =
                                grad_input + (batch * in_channels + channel) *
                                    length + input_start;
                            for (size_t kernel_index = 0;
                                 kernel_index < kernel_size; ++kernel_index) {
                                input_gradient[kernel_index * dilation] +=
                                    gradient_column[kernel_index];
                            }
                        }
                    }
                }
            } else {
                for (size_t batch = 0; batch < batches; ++batch) {
                    for (size_t position = 0; position < output_length;
                         ++position) {
                        size_t row = batch * output_length + position;
                        size_t padded_start = position * stride;
                        for (size_t channel = 0; channel < in_channels;
                             ++channel) {
                            for (size_t kernel_index = 0;
                                 kernel_index < kernel_size; ++kernel_index) {
                                size_t padded_position =
                                    padded_start + kernel_index * dilation;
                                if (padded_position >= padding) {
                                    size_t input_position =
                                        padded_position - padding;
                                    if (input_position < length) {
                                        size_t reduction_index =
                                            channel * kernel_size +
                                            kernel_index;
                                        grad_input[
                                            (batch * in_channels + channel) *
                                                length + input_position
                                        ] += grad_columns[
                                            row * reduction + reduction_index
                                        ];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!uray_all_finite(input_count, grad_input) ||
                !uray_all_finite(weight_count, grad_weights) ||
                (grad_bias != NULL &&
                 !uray_all_finite(out_channels, grad_bias))) {
                status = 2;
            }
        }
        free(grad_matrix);
        free(grad_weights_col);
        free(grad_columns);
        return status;
    }

    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t out = 0; out < out_channels; ++out) {
            for (size_t position = 0; position < output_length; ++position) {
                double gradient =
                    grad_output[(batch * out_channels + out) * output_length +
                                position];
                size_t padded_start = position * stride;
                if (grad_bias != NULL) grad_bias[out] += gradient;
                for (size_t channel = 0; channel < in_channels; ++channel) {
                    const double *input_channel =
                        input + (batch * in_channels + channel) * length;
                    const double *weight_kernel =
                        weights + (out * in_channels + channel) * kernel_size;
                    double *weight_gradient =
                        grad_weights +
                        (out * in_channels + channel) * kernel_size;
                    double *input_gradient =
                        grad_input + (batch * in_channels + channel) * length;
                    for (size_t kernel_index = 0;
                         kernel_index < kernel_size; ++kernel_index) {
                        size_t padded_position =
                            padded_start + kernel_index * dilation;
                        if (padded_position >= padding) {
                            size_t input_position = padded_position - padding;
                            if (input_position < length) {
                                input_gradient[input_position] +=
                                    gradient * weight_kernel[kernel_index];
                                weight_gradient[kernel_index] +=
                                    gradient * input_channel[input_position];
                            }
                        }
                    }
                }
            }
        }
    }
    if (!uray_all_finite(input_count, grad_input) ||
        !uray_all_finite(weight_count, grad_weights) ||
        (grad_bias != NULL && !uray_all_finite(out_channels, grad_bias))) {
        return 2;
    }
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

int uray_avg_pool2d_forward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t kernel, size_t stride, const double *input, double *output
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        kernel == 0 || stride == 0 || kernel > height || kernel > width ||
        kernel > SIZE_MAX / kernel || input == NULL || output == NULL) {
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
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    double scale = 1.0 / (double)(kernel * kernel);
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                size_t start_y = out_y * stride;
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    size_t start_x = out_x * stride;
                    double total = 0.0;
                    for (size_t kernel_y = 0; kernel_y < kernel;
                         ++kernel_y) {
                        const double *input_row =
                            input + ((batch * channels + channel) * height +
                                     start_y + kernel_y) * width + start_x;
                        for (size_t kernel_x = 0; kernel_x < kernel;
                             ++kernel_x) {
                            total += input_row[kernel_x];
                        }
                    }
                    size_t output_index =
                        ((batch * channels + channel) * out_h + out_y) *
                            out_w + out_x;
                    output[output_index] = total * scale;
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_avg_pool2d_backward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t kernel, size_t stride, const double *grad_output,
    double *grad_input
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        kernel == 0 || stride == 0 || kernel > height || kernel > width ||
        kernel > SIZE_MAX / kernel || grad_output == NULL ||
        grad_input == NULL) {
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
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    double scale = 1.0 / (double)(kernel * kernel);
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t out_y = 0; out_y < out_h; ++out_y) {
                size_t start_y = out_y * stride;
                for (size_t out_x = 0; out_x < out_w; ++out_x) {
                    size_t output_index =
                        ((batch * channels + channel) * out_h + out_y) *
                            out_w + out_x;
                    double contribution = grad_output[output_index] * scale;
                    size_t start_x = out_x * stride;
                    for (size_t kernel_y = 0; kernel_y < kernel;
                         ++kernel_y) {
                        double *input_gradient_row =
                            grad_input +
                            ((batch * channels + channel) * height +
                             start_y + kernel_y) * width + start_x;
                        for (size_t kernel_x = 0; kernel_x < kernel;
                             ++kernel_x) {
                            input_gradient_row[kernel_x] += contribution;
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_upsample_nearest1d_forward(
    size_t batches, size_t channels, size_t length, size_t scale,
    const double *input, double *output
) {
    if (batches == 0 || channels == 0 || length == 0 || scale == 0 ||
        length > SIZE_MAX / scale || input == NULL || output == NULL) {
        return 1;
    }
    size_t out_length = length * scale;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t position = 0; position < length; ++position) {
                double value =
                    input[(batch * channels + channel) * length + position];
                for (size_t offset = 0; offset < scale; ++offset) {
                    output[
                        (batch * channels + channel) * out_length +
                        position * scale + offset
                    ] = value;
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_upsample_nearest1d_backward(
    size_t batches, size_t channels, size_t length, size_t scale,
    const double *grad_output, double *grad_input
) {
    if (batches == 0 || channels == 0 || length == 0 || scale == 0 ||
        length > SIZE_MAX / scale || grad_output == NULL ||
        grad_input == NULL) {
        return 1;
    }
    size_t out_length = length * scale;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t position = 0; position < length; ++position) {
                double total = 0.0;
                for (size_t offset = 0; offset < scale; ++offset) {
                    total += grad_output[
                        (batch * channels + channel) * out_length +
                        position * scale + offset
                    ];
                }
                grad_input[
                    (batch * channels + channel) * length + position
                ] = total;
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_upsample_nearest2d_forward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t scale_h, size_t scale_w, const double *input, double *output
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        scale_h == 0 || scale_w == 0 || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || input == NULL || output == NULL) {
        return 1;
    }
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t ih = 0; ih < height; ++ih) {
                for (size_t iw = 0; iw < width; ++iw) {
                    double value = input[
                        ((batch * channels + channel) * height + ih) * width + iw
                    ];
                    for (size_t sh = 0; sh < scale_h; ++sh) {
                        for (size_t sw = 0; sw < scale_w; ++sw) {
                            size_t oh = ih * scale_h + sh;
                            size_t ow = iw * scale_w + sw;
                            output[
                                ((batch * channels + channel) * out_h + oh) *
                                    out_w + ow
                            ] = value;
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_upsample_nearest2d_backward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t scale_h, size_t scale_w, const double *grad_output,
    double *grad_input
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        scale_h == 0 || scale_w == 0 || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || grad_output == NULL || grad_input == NULL) {
        return 1;
    }
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t ih = 0; ih < height; ++ih) {
                for (size_t iw = 0; iw < width; ++iw) {
                    double total = 0.0;
                    for (size_t sh = 0; sh < scale_h; ++sh) {
                        for (size_t sw = 0; sw < scale_w; ++sw) {
                            size_t oh = ih * scale_h + sh;
                            size_t ow = iw * scale_w + sw;
                            total += grad_output[
                                ((batch * channels + channel) * out_h + oh) *
                                    out_w + ow
                            ];
                        }
                    }
                    grad_input[
                        ((batch * channels + channel) * height + ih) * width + iw
                    ] = total;
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

static void bilinear_source_coordinates(
    size_t out_y, size_t out_x, size_t height, size_t width,
    size_t out_h, size_t out_w, int align_corners,
    size_t *y0, size_t *y1, size_t *x0, size_t *x1,
    double *wy, double *wx
) {
    double source_y;
    double source_x;
    if (align_corners) {
        source_y = out_h <= 1 ? 0.0 :
            (double)out_y * (double)(height - 1) / (double)(out_h - 1);
        source_x = out_w <= 1 ? 0.0 :
            (double)out_x * (double)(width - 1) / (double)(out_w - 1);
    } else {
        source_y =
            ((double)out_y + 0.5) * (double)height / (double)out_h - 0.5;
        source_x =
            ((double)out_x + 0.5) * (double)width / (double)out_w - 0.5;
        if (source_y < 0.0) source_y = 0.0;
        if (source_x < 0.0) source_x = 0.0;
        if (source_y > (double)(height - 1)) source_y = (double)(height - 1);
        if (source_x > (double)(width - 1)) source_x = (double)(width - 1);
    }
    *y0 = (size_t)source_y;
    *x0 = (size_t)source_x;
    *y1 = *y0 + 1 < height ? *y0 + 1 : *y0;
    *x1 = *x0 + 1 < width ? *x0 + 1 : *x0;
    *wy = source_y - (double)(*y0);
    *wx = source_x - (double)(*x0);
}

int uray_upsample_bilinear2d_forward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t scale_h, size_t scale_w, int align_corners,
    const double *input, double *output
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        scale_h == 0 || scale_w == 0 || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || (align_corners != 0 && align_corners != 1) ||
        input == NULL || output == NULL) {
        return 1;
    }
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    size_t y0, y1, x0, x1;
                    double wy, wx;
                    bilinear_source_coordinates(
                        oh, ow, height, width, out_h, out_w, align_corners,
                        &y0, &y1, &x0, &x1, &wy, &wx
                    );
                    size_t plane = (batch * channels + channel) * height * width;
                    double top_left = input[plane + y0 * width + x0];
                    double top_right = input[plane + y0 * width + x1];
                    double bottom_left = input[plane + y1 * width + x0];
                    double bottom_right = input[plane + y1 * width + x1];
                    double top = top_left * (1.0 - wx) + top_right * wx;
                    double bottom =
                        bottom_left * (1.0 - wx) + bottom_right * wx;
                    output[
                        ((batch * channels + channel) * out_h + oh) * out_w + ow
                    ] = top * (1.0 - wy) + bottom * wy;
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_upsample_bilinear2d_backward(
    size_t batches, size_t channels, size_t height, size_t width,
    size_t scale_h, size_t scale_w, int align_corners,
    const double *grad_output, double *grad_input
) {
    if (batches == 0 || channels == 0 || height == 0 || width == 0 ||
        scale_h == 0 || scale_w == 0 || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || (align_corners != 0 && align_corners != 1) ||
        grad_output == NULL || grad_input == NULL) {
        return 1;
    }
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            size_t input_plane = (batch * channels + channel) * height * width;
            size_t output_plane = (batch * channels + channel) * out_h * out_w;
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    size_t y0, y1, x0, x1;
                    double wy, wx;
                    bilinear_source_coordinates(
                        oh, ow, height, width, out_h, out_w, align_corners,
                        &y0, &y1, &x0, &x1, &wy, &wx
                    );
                    double value = grad_output[output_plane + oh * out_w + ow];
                    grad_input[input_plane + y0 * width + x0] +=
                        value * (1.0 - wy) * (1.0 - wx);
                    grad_input[input_plane + y0 * width + x1] +=
                        value * (1.0 - wy) * wx;
                    grad_input[input_plane + y1 * width + x0] +=
                        value * wy * (1.0 - wx);
                    grad_input[input_plane + y1 * width + x1] +=
                        value * wy * wx;
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_upsample_nearest3d_forward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t scale_d, size_t scale_h, size_t scale_w,
    const double *input, double *output
) {
    if (batches == 0 || channels == 0 || depth == 0 || height == 0 ||
        width == 0 || scale_d == 0 || scale_h == 0 || scale_w == 0 ||
        depth > SIZE_MAX / scale_d || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || input == NULL || output == NULL) {
        return 1;
    }
    size_t out_d = depth * scale_d;
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, depth, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_d, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t id = 0; id < depth; ++id) {
                for (size_t ih = 0; ih < height; ++ih) {
                    for (size_t iw = 0; iw < width; ++iw) {
                        double value =
                            input[(((batch * channels + channel) * depth + id)
                                   * height + ih) * width + iw];
                        for (size_t sd = 0; sd < scale_d; ++sd) {
                            for (size_t sh = 0; sh < scale_h; ++sh) {
                                for (size_t sw = 0; sw < scale_w; ++sw) {
                                    size_t od = id * scale_d + sd;
                                    size_t oh = ih * scale_h + sh;
                                    size_t ow = iw * scale_w + sw;
                                    output[
                                        (((batch * channels + channel) * out_d + od)
                                         * out_h + oh) * out_w + ow
                                    ] = value;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_upsample_nearest3d_backward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t scale_d, size_t scale_h, size_t scale_w,
    const double *grad_output, double *grad_input
) {
    if (batches == 0 || channels == 0 || depth == 0 || height == 0 ||
        width == 0 || scale_d == 0 || scale_h == 0 || scale_w == 0 ||
        depth > SIZE_MAX / scale_d || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || grad_output == NULL ||
        grad_input == NULL) {
        return 1;
    }
    size_t out_d = depth * scale_d;
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, depth, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_d, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t id = 0; id < depth; ++id) {
                for (size_t ih = 0; ih < height; ++ih) {
                    for (size_t iw = 0; iw < width; ++iw) {
                        double total = 0.0;
                        for (size_t sd = 0; sd < scale_d; ++sd) {
                            for (size_t sh = 0; sh < scale_h; ++sh) {
                                for (size_t sw = 0; sw < scale_w; ++sw) {
                                    size_t od = id * scale_d + sd;
                                    size_t oh = ih * scale_h + sh;
                                    size_t ow = iw * scale_w + sw;
                                    total += grad_output[
                                        (((batch * channels + channel) * out_d + od)
                                         * out_h + oh) * out_w + ow
                                    ];
                                }
                            }
                        }
                        grad_input[
                            (((batch * channels + channel) * depth + id)
                             * height + ih) * width + iw
                        ] = total;
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

static void trilinear_source_coordinates(
    size_t out_d, size_t out_h, size_t out_w, size_t depth, size_t height,
    size_t width, size_t result_d, size_t result_h, size_t result_w,
    int align_corners, size_t *d0, size_t *d1, size_t *h0, size_t *h1,
    size_t *w0, size_t *w1, double *wd, double *wh, double *ww
) {
    double source_d, source_h, source_w;
    if (align_corners) {
        source_d = result_d <= 1 ? 0.0 :
            (double)out_d * (double)(depth - 1) / (double)(result_d - 1);
        source_h = result_h <= 1 ? 0.0 :
            (double)out_h * (double)(height - 1) / (double)(result_h - 1);
        source_w = result_w <= 1 ? 0.0 :
            (double)out_w * (double)(width - 1) / (double)(result_w - 1);
    } else {
        source_d =
            ((double)out_d + 0.5) * (double)depth / (double)result_d - 0.5;
        source_h =
            ((double)out_h + 0.5) * (double)height / (double)result_h - 0.5;
        source_w =
            ((double)out_w + 0.5) * (double)width / (double)result_w - 0.5;
        if (source_d < 0.0) source_d = 0.0;
        if (source_h < 0.0) source_h = 0.0;
        if (source_w < 0.0) source_w = 0.0;
        if (source_d > (double)(depth - 1)) source_d = (double)(depth - 1);
        if (source_h > (double)(height - 1)) source_h = (double)(height - 1);
        if (source_w > (double)(width - 1)) source_w = (double)(width - 1);
    }
    *d0 = (size_t)source_d;
    *h0 = (size_t)source_h;
    *w0 = (size_t)source_w;
    *d1 = *d0 + 1 < depth ? *d0 + 1 : *d0;
    *h1 = *h0 + 1 < height ? *h0 + 1 : *h0;
    *w1 = *w0 + 1 < width ? *w0 + 1 : *w0;
    *wd = source_d - (double)(*d0);
    *wh = source_h - (double)(*h0);
    *ww = source_w - (double)(*w0);
}

int uray_upsample_trilinear3d_forward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t scale_d, size_t scale_h, size_t scale_w, int align_corners,
    const double *input, double *output
) {
    if (batches == 0 || channels == 0 || depth == 0 || height == 0 ||
        width == 0 || scale_d == 0 || scale_h == 0 || scale_w == 0 ||
        depth > SIZE_MAX / scale_d || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || (align_corners != 0 && align_corners != 1) ||
        input == NULL || output == NULL) {
        return 1;
    }
    size_t out_d = depth * scale_d;
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, depth, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_d, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            size_t input_plane = (batch * channels + channel) * depth * height * width;
            size_t output_plane = (batch * channels + channel) * out_d * out_h * out_w;
            for (size_t od = 0; od < out_d; ++od) {
                for (size_t oh = 0; oh < out_h; ++oh) {
                    for (size_t ow = 0; ow < out_w; ++ow) {
                        size_t d0, d1, h0, h1, w0, w1;
                        double wd, wh, ww;
                        trilinear_source_coordinates(
                            od, oh, ow, depth, height, width, out_d, out_h,
                            out_w, align_corners, &d0, &d1, &h0, &h1,
                            &w0, &w1, &wd, &wh, &ww
                        );
                        double value = 0.0;
                        for (size_t zd = 0; zd < 2; ++zd) {
                            size_t id = zd ? d1 : d0;
                            double weight_d = zd ? wd : 1.0 - wd;
                            for (size_t yh = 0; yh < 2; ++yh) {
                                size_t ih = yh ? h1 : h0;
                                double weight_h = yh ? wh : 1.0 - wh;
                                for (size_t xw = 0; xw < 2; ++xw) {
                                    size_t iw = xw ? w1 : w0;
                                    double weight_w = xw ? ww : 1.0 - ww;
                                    value += input[
                                        input_plane +
                                        (id * height + ih) * width + iw
                                    ] * weight_d * weight_h * weight_w;
                                }
                            }
                        }
                        output[output_plane + (od * out_h + oh) * out_w + ow] =
                            value;
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_upsample_trilinear3d_backward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t scale_d, size_t scale_h, size_t scale_w, int align_corners,
    const double *grad_output, double *grad_input
) {
    if (batches == 0 || channels == 0 || depth == 0 || height == 0 ||
        width == 0 || scale_d == 0 || scale_h == 0 || scale_w == 0 ||
        depth > SIZE_MAX / scale_d || height > SIZE_MAX / scale_h ||
        width > SIZE_MAX / scale_w || (align_corners != 0 && align_corners != 1) ||
        grad_output == NULL || grad_input == NULL) {
        return 1;
    }
    size_t out_d = depth * scale_d;
    size_t out_h = height * scale_h;
    size_t out_w = width * scale_w;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, depth, &input_count) ||
        !checked_product(input_count, height, &input_count) ||
        !checked_product(input_count, width, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, out_d, &output_count) ||
        !checked_product(output_count, out_h, &output_count) ||
        !checked_product(output_count, out_w, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            size_t input_plane = (batch * channels + channel) * depth * height * width;
            size_t output_plane = (batch * channels + channel) * out_d * out_h * out_w;
            for (size_t od = 0; od < out_d; ++od) {
                for (size_t oh = 0; oh < out_h; ++oh) {
                    for (size_t ow = 0; ow < out_w; ++ow) {
                        size_t d0, d1, h0, h1, w0, w1;
                        double wd, wh, ww;
                        trilinear_source_coordinates(
                            od, oh, ow, depth, height, width, out_d, out_h,
                            out_w, align_corners, &d0, &d1, &h0, &h1,
                            &w0, &w1, &wd, &wh, &ww
                        );
                        double value =
                            grad_output[output_plane + (od * out_h + oh) * out_w + ow];
                        for (size_t zd = 0; zd < 2; ++zd) {
                            size_t id = zd ? d1 : d0;
                            double weight_d = zd ? wd : 1.0 - wd;
                            for (size_t yh = 0; yh < 2; ++yh) {
                                size_t ih = yh ? h1 : h0;
                                double weight_h = yh ? wh : 1.0 - wh;
                                for (size_t xw = 0; xw < 2; ++xw) {
                                    size_t iw = xw ? w1 : w0;
                                    double weight_w = xw ? ww : 1.0 - ww;
                                    grad_input[
                                        input_plane +
                                        (id * height + ih) * width + iw
                                    ] += value * weight_d * weight_h * weight_w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

static int pool3d_dimensions(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t kernel, size_t stride,
    size_t *out_d, size_t *out_h, size_t *out_w,
    size_t *input_count, size_t *output_count, size_t *kernel_volume
) {
    if (batches == 0 || channels == 0 || depth == 0 || height == 0 ||
        width == 0 || kernel == 0 || stride == 0 || kernel > depth ||
        kernel > height || kernel > width ||
        kernel > SIZE_MAX / kernel) {
        return 1;
    }
    size_t kernel_area = kernel * kernel;
    if (kernel_area > SIZE_MAX / kernel) return 1;
    *kernel_volume = kernel_area * kernel;
    *out_d = (depth - kernel) / stride + 1;
    *out_h = (height - kernel) / stride + 1;
    *out_w = (width - kernel) / stride + 1;
    if (!checked_product(batches, channels, input_count) ||
        !checked_product(*input_count, depth, input_count) ||
        !checked_product(*input_count, height, input_count) ||
        !checked_product(*input_count, width, input_count) ||
        !checked_product(batches, channels, output_count) ||
        !checked_product(*output_count, *out_d, output_count) ||
        !checked_product(*output_count, *out_h, output_count) ||
        !checked_product(*output_count, *out_w, output_count) ||
        *input_count > SIZE_MAX / sizeof(double) ||
        *output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    return 0;
}

int uray_max_pool3d_forward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t kernel, size_t stride, const double *input, double *output,
    size_t *indices
) {
    if (input == NULL || output == NULL || indices == NULL) return 1;
    size_t out_d, out_h, out_w, input_count, output_count, kernel_volume;
    if (pool3d_dimensions(
            batches, channels, depth, height, width, kernel, stride,
            &out_d, &out_h, &out_w, &input_count, &output_count,
            &kernel_volume) ||
        output_count > SIZE_MAX / sizeof(size_t)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t oz = 0; oz < out_d; ++oz) {
                for (size_t oy = 0; oy < out_h; ++oy) {
                    for (size_t ox = 0; ox < out_w; ++ox) {
                        size_t start_z = oz * stride;
                        size_t start_y = oy * stride;
                        size_t start_x = ox * stride;
                        size_t best_index = 0;
                        size_t input_base =
                            ((batch * channels + channel) * depth + start_z) *
                                height * width +
                            start_y * width + start_x;
                        double best = input[input_base];
                        for (size_t kz = 0; kz < kernel; ++kz) {
                            for (size_t ky = 0; ky < kernel; ++ky) {
                                for (size_t kx = 0; kx < kernel; ++kx) {
                                    size_t window_index =
                                        (kz * kernel + ky) * kernel + kx;
                                    size_t input_index =
                                        input_base + kz * height * width +
                                        ky * width + kx;
                                    if (input[input_index] > best) {
                                        best = input[input_index];
                                        best_index = window_index;
                                    }
                                }
                            }
                        }
                        size_t output_index =
                            ((batch * channels + channel) * out_d + oz) *
                                out_h * out_w +
                            oy * out_w + ox;
                        output[output_index] = best;
                        indices[output_index] = best_index;
                    }
                }
            }
        }
    }
    (void)kernel_volume;
    return 0;
}

int uray_max_pool3d_backward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t kernel, size_t stride, const double *grad_output,
    const size_t *indices, double *grad_input
) {
    if (grad_output == NULL || indices == NULL || grad_input == NULL) return 1;
    size_t out_d, out_h, out_w, input_count, output_count, kernel_volume;
    if (pool3d_dimensions(
            batches, channels, depth, height, width, kernel, stride,
            &out_d, &out_h, &out_w, &input_count, &output_count,
            &kernel_volume) ||
        output_count > SIZE_MAX / sizeof(size_t)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t oz = 0; oz < out_d; ++oz) {
                for (size_t oy = 0; oy < out_h; ++oy) {
                    for (size_t ox = 0; ox < out_w; ++ox) {
                        size_t output_index =
                            ((batch * channels + channel) * out_d + oz) *
                                out_h * out_w +
                            oy * out_w + ox;
                        size_t best = indices[output_index];
                        if (best >= kernel_volume) return 1;
                        size_t kz = best / (kernel * kernel);
                        size_t ky = (best / kernel) % kernel;
                        size_t kx = best % kernel;
                        size_t input_index =
                            ((batch * channels + channel) * depth +
                             oz * stride + kz) * height * width +
                            (oy * stride + ky) * width + ox * stride + kx;
                        grad_input[input_index] += grad_output[output_index];
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_avg_pool3d_forward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t kernel, size_t stride, const double *input, double *output
) {
    if (input == NULL || output == NULL) return 1;
    size_t out_d, out_h, out_w, input_count, output_count, kernel_volume;
    if (pool3d_dimensions(
            batches, channels, depth, height, width, kernel, stride,
            &out_d, &out_h, &out_w, &input_count, &output_count,
            &kernel_volume)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    double scale = 1.0 / (double)kernel_volume;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t oz = 0; oz < out_d; ++oz) {
                for (size_t oy = 0; oy < out_h; ++oy) {
                    for (size_t ox = 0; ox < out_w; ++ox) {
                        size_t start_z = oz * stride;
                        size_t start_y = oy * stride;
                        size_t start_x = ox * stride;
                        double total = 0.0;
                        for (size_t kz = 0; kz < kernel; ++kz) {
                            for (size_t ky = 0; ky < kernel; ++ky) {
                                const double *row =
                                    input +
                                    ((batch * channels + channel) * depth +
                                     start_z + kz) * height * width +
                                    (start_y + ky) * width + start_x;
                                for (size_t kx = 0; kx < kernel; ++kx) {
                                    total += row[kx];
                                }
                            }
                        }
                        size_t output_index =
                            ((batch * channels + channel) * out_d + oz) *
                                out_h * out_w +
                            oy * out_w + ox;
                        output[output_index] = total * scale;
                    }
                }
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_avg_pool3d_backward(
    size_t batches, size_t channels, size_t depth, size_t height, size_t width,
    size_t kernel, size_t stride, const double *grad_output,
    double *grad_input
) {
    if (grad_output == NULL || grad_input == NULL) return 1;
    size_t out_d, out_h, out_w, input_count, output_count, kernel_volume;
    if (pool3d_dimensions(
            batches, channels, depth, height, width, kernel, stride,
            &out_d, &out_h, &out_w, &input_count, &output_count,
            &kernel_volume)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    double scale = 1.0 / (double)kernel_volume;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t oz = 0; oz < out_d; ++oz) {
                for (size_t oy = 0; oy < out_h; ++oy) {
                    for (size_t ox = 0; ox < out_w; ++ox) {
                        size_t start_z = oz * stride;
                        size_t start_y = oy * stride;
                        size_t start_x = ox * stride;
                        size_t output_index =
                            ((batch * channels + channel) * out_d + oz) *
                                out_h * out_w +
                            oy * out_w + ox;
                        double contribution = grad_output[output_index] * scale;
                        for (size_t kz = 0; kz < kernel; ++kz) {
                            for (size_t ky = 0; ky < kernel; ++ky) {
                                double *row =
                                    grad_input +
                                    ((batch * channels + channel) * depth +
                                     start_z + kz) * height * width +
                                    (start_y + ky) * width + start_x;
                                for (size_t kx = 0; kx < kernel; ++kx) {
                                    row[kx] += contribution;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_max_pool1d_forward(
    size_t batches, size_t channels, size_t length,
    size_t kernel, size_t stride, const double *input,
    double *output, size_t *indices
) {
    if (batches == 0 || channels == 0 || length == 0 ||
        kernel == 0 || stride == 0 || kernel > length ||
        input == NULL || output == NULL || indices == NULL) {
        return 1;
    }
    size_t output_length = (length - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, output_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(size_t)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            const double *input_channel =
                input + (batch * channels + channel) * length;
            for (size_t position = 0; position < output_length; ++position) {
                size_t start = position * stride;
                size_t best_index = 0;
                double best = input_channel[start];
                for (size_t offset = 1; offset < kernel; ++offset) {
                    double value = input_channel[start + offset];
                    if (value > best) {
                        best = value;
                        best_index = offset;
                    }
                }
                size_t output_index =
                    (batch * channels + channel) * output_length + position;
                output[output_index] = best;
                indices[output_index] = best_index;
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_max_pool1d_backward(
    size_t batches, size_t channels, size_t length,
    size_t kernel, size_t stride, const double *grad_output,
    const size_t *indices, double *grad_input
) {
    if (batches == 0 || channels == 0 || length == 0 ||
        kernel == 0 || stride == 0 || kernel > length ||
        grad_output == NULL || indices == NULL || grad_input == NULL) {
        return 1;
    }
    size_t output_length = (length - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, output_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(size_t)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t position = 0; position < output_length; ++position) {
                size_t output_index =
                    (batch * channels + channel) * output_length + position;
                size_t best_index = indices[output_index];
                if (best_index >= kernel) return 1;
                size_t input_index =
                    (batch * channels + channel) * length +
                    position * stride + best_index;
                grad_input[input_index] += grad_output[output_index];
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

int uray_avg_pool1d_forward(
    size_t batches, size_t channels, size_t length,
    size_t kernel, size_t stride, const double *input, double *output
) {
    if (batches == 0 || channels == 0 || length == 0 ||
        kernel == 0 || stride == 0 || kernel > length ||
        input == NULL || output == NULL) {
        return 1;
    }
    size_t output_length = (length - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, output_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(input_count, input)) return 2;
    double scale = 1.0 / (double)kernel;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            const double *input_channel =
                input + (batch * channels + channel) * length;
            double *output_channel =
                output + (batch * channels + channel) * output_length;
            for (size_t position = 0; position < output_length; ++position) {
                size_t start = position * stride;
                double total = 0.0;
                for (size_t offset = 0; offset < kernel; ++offset) {
                    total += input_channel[start + offset];
                }
                output_channel[position] = total * scale;
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_avg_pool1d_backward(
    size_t batches, size_t channels, size_t length,
    size_t kernel, size_t stride, const double *grad_output,
    double *grad_input
) {
    if (batches == 0 || channels == 0 || length == 0 ||
        kernel == 0 || stride == 0 || kernel > length ||
        grad_output == NULL || grad_input == NULL) {
        return 1;
    }
    size_t output_length = (length - kernel) / stride + 1;
    size_t input_count, output_count;
    if (!checked_product(batches, channels, &input_count) ||
        !checked_product(input_count, length, &input_count) ||
        !checked_product(batches, channels, &output_count) ||
        !checked_product(output_count, output_length, &output_count) ||
        input_count > SIZE_MAX / sizeof(double) ||
        output_count > SIZE_MAX / sizeof(double)) {
        return 1;
    }
    if (!uray_all_finite(output_count, grad_output)) return 2;
    memset(grad_input, 0, input_count * sizeof(double));
    double scale = 1.0 / (double)kernel;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t channel = 0; channel < channels; ++channel) {
            const double *gradient_channel =
                grad_output + (batch * channels + channel) * output_length;
            double *input_gradient =
                grad_input + (batch * channels + channel) * length;
            for (size_t position = 0; position < output_length; ++position) {
                double contribution = gradient_channel[position] * scale;
                size_t start = position * stride;
                for (size_t offset = 0; offset < kernel; ++offset) {
                    input_gradient[start + offset] += contribution;
                }
            }
        }
    }
    return uray_all_finite(input_count, grad_input) ? 0 : 2;
}

#if URAY_X86_GNU
__attribute__((target("avx512f")))
static void relu_forward_avx512(
    size_t count, const double *input, double *output
) {
    const __m512d zero = _mm512_setzero_pd();
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d values = _mm512_loadu_pd(input + index);
        __mmask8 positive = _mm512_cmp_pd_mask(
            values, zero, _CMP_GT_OQ
        );
        _mm512_storeu_pd(
            output + index, _mm512_maskz_mov_pd(positive, values)
        );
    }
    for (; index < count; ++index) {
        output[index] = input[index] > 0.0 ? input[index] : 0.0;
    }
}

__attribute__((target("avx512f")))
static void relu_backward_avx512(
    size_t count, const double *input, const double *grad_output,
    double *grad_input
) {
    const __m512d zero = _mm512_setzero_pd();
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        __m512d values = _mm512_loadu_pd(input + index);
        __m512d gradients = _mm512_loadu_pd(grad_output + index);
        __mmask8 positive = _mm512_cmp_pd_mask(
            values, zero, _CMP_GT_OQ
        );
        _mm512_storeu_pd(
            grad_input + index,
            _mm512_maskz_mov_pd(positive, gradients)
        );
    }
    for (; index < count; ++index) {
        grad_input[index] =
            input[index] > 0.0 ? grad_output[index] : 0.0;
    }
}
#endif

void uray_relu_forward(
    size_t count, const double *input, double *output
) {
    if (count == 0 || input == NULL || output == NULL) return;
#if URAY_X86_GNU
    if (count >= 8 && __builtin_cpu_supports("avx512f")) {
        relu_forward_avx512(count, input, output);
        return;
    }
#endif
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
#if URAY_X86_GNU
    if (count >= 8 && __builtin_cpu_supports("avx512f")) {
        relu_backward_avx512(count, input, grad_output, grad_input);
        return;
    }
#endif
    for (size_t index = 0; index < count; ++index) {
        grad_input[index] = input[index] > 0.0 ? grad_output[index] : 0.0;
    }
}

int uray_incremental_attention_forward(
    size_t batches, size_t features, size_t key_length, size_t heads,
    const double *queries, const double *keys, const double *values,
    const int *key_padding_mask, const double *output_weight,
    const double *output_bias, double *output
) {
    if (
        batches == 0 || features == 0 || key_length == 0 || heads == 0 ||
        features % heads != 0 || queries == NULL || keys == NULL ||
        values == NULL || key_padding_mask == NULL || output_weight == NULL ||
        output_bias == NULL || output == NULL ||
        batches > SIZE_MAX / features ||
        batches * features > SIZE_MAX / sizeof(double) ||
        features > SIZE_MAX / features ||
        features * features > SIZE_MAX / sizeof(double) ||
        key_length > SIZE_MAX / features ||
        batches > SIZE_MAX / (key_length * features) ||
        key_length > SIZE_MAX / sizeof(double)
    ) return 1;

    size_t query_count = batches * features;
    size_t context_count = batches * key_length * features;
    size_t weight_count = features * features;
    if (
        !uray_all_finite(query_count, queries) ||
        !uray_all_finite(context_count, keys) ||
        !uray_all_finite(context_count, values) ||
        !uray_all_finite(weight_count, output_weight) ||
        !uray_all_finite(features, output_bias)
    ) return 2;
    for (size_t index = 0; index < batches * key_length; ++index) {
        if (key_padding_mask[index] != 0 && key_padding_mask[index] != 1) {
            return 1;
        }
    }

    double *scores = (double *) malloc(key_length * sizeof(double));
    double *merged = (double *) malloc(features * sizeof(double));
    if (scores == NULL || merged == NULL) {
        free(scores);
        free(merged);
        return 4;
    }
    const size_t depth = features / heads;
    const double scale = 1.0 / sqrt((double) depth);
    int status = 0;

    for (size_t batch = 0; batch < batches && status == 0; ++batch) {
        const double *query = queries + batch * features;
        const double *batch_keys = keys + batch * key_length * features;
        const double *batch_values = values + batch * key_length * features;
        const int *mask = key_padding_mask + batch * key_length;
        memset(merged, 0, features * sizeof(double));

        for (size_t head = 0; head < heads && status == 0; ++head) {
            const size_t head_offset = head * depth;
            double maximum = -INFINITY;
            size_t allowed_count = 0;
            for (size_t key_index = 0; key_index < key_length; ++key_index) {
                if (mask[key_index]) {
                    scores[key_index] = -INFINITY;
                    continue;
                }
                double score = 0.0;
                const double *key =
                    batch_keys + key_index * features + head_offset;
                for (size_t feature = 0; feature < depth; ++feature) {
                    score += query[head_offset + feature] * key[feature];
                }
                score *= scale;
                if (!isfinite(score)) {
                    status = 2;
                    break;
                }
                scores[key_index] = score;
                if (score > maximum) maximum = score;
                allowed_count += 1;
            }
            if (status != 0) break;
            if (allowed_count == 0) {
                status = 3;
                break;
            }

            double denominator = 0.0;
            for (size_t key_index = 0; key_index < key_length; ++key_index) {
                if (mask[key_index]) {
                    scores[key_index] = 0.0;
                } else {
                    scores[key_index] = exp(scores[key_index] - maximum);
                    denominator += scores[key_index];
                }
            }
            if (!isfinite(denominator) || denominator <= 0.0) {
                status = 2;
                break;
            }
            for (size_t feature = 0; feature < depth; ++feature) {
                double total = 0.0;
                for (size_t key_index = 0; key_index < key_length; ++key_index) {
                    if (scores[key_index] == 0.0) continue;
                    total += (scores[key_index] / denominator) *
                        batch_values[key_index * features + head_offset + feature];
                }
                if (!isfinite(total)) {
                    status = 2;
                    break;
                }
                merged[head_offset + feature] = total;
            }
        }
        if (status != 0) break;

        for (size_t column = 0; column < features; ++column) {
            double total = output_bias[column];
            for (size_t row = 0; row < features; ++row) {
                total += merged[row] * output_weight[row * features + column];
            }
            if (!isfinite(total)) {
                status = 2;
                break;
            }
            output[batch * features + column] = total;
        }
    }

    free(scores);
    free(merged);
    return status;
}

int uray_linear_project_rows(
    size_t batches, size_t rows, size_t input_features,
    size_t output_features, const double *inputs, const double *weights,
    const double *bias, double *output
) {
    if (
        batches == 0 || rows == 0 || input_features == 0 ||
        output_features == 0 || inputs == NULL || weights == NULL ||
        bias == NULL || output == NULL ||
        batches > SIZE_MAX / rows ||
        batches * rows > SIZE_MAX / input_features ||
        batches * rows * input_features > SIZE_MAX / sizeof(double) ||
        input_features > SIZE_MAX / output_features ||
        input_features * output_features > SIZE_MAX / sizeof(double) ||
        batches * rows > SIZE_MAX / output_features ||
        batches * rows * output_features > SIZE_MAX / sizeof(double)
    ) return 1;

    size_t input_count = batches * rows * input_features;
    size_t weight_count = input_features * output_features;
    size_t output_count = batches * rows * output_features;
    if (
        !uray_all_finite(input_count, inputs) ||
        !uray_all_finite(weight_count, weights) ||
        !uray_all_finite(output_features, bias)
    ) return 2;

    for (size_t batch = 0; batch < batches; ++batch) {
        for (size_t row = 0; row < rows; ++row) {
            const double *input =
                inputs + (batch * rows + row) * input_features;
            double *result =
                output + (batch * rows + row) * output_features;
            for (size_t column = 0; column < output_features; ++column) {
                double total = bias[column];
                for (size_t feature = 0; feature < input_features; ++feature) {
                    total += input[feature]
                        * weights[feature * output_features + column];
                }
                if (!isfinite(total)) return 2;
                result[column] = total;
            }
        }
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}

int uray_attention_cache_append(
    size_t batches, size_t past_length, size_t features,
    const double *past, const double *current, double *output
) {
    if (
        batches == 0 || features == 0 || current == NULL || output == NULL ||
        (past_length > 0 && past == NULL) ||
        past_length == SIZE_MAX ||
        batches > SIZE_MAX / features ||
        batches * features > SIZE_MAX / sizeof(double) ||
        past_length + 1 > SIZE_MAX / features ||
        batches > SIZE_MAX / ((past_length + 1) * features) ||
        (past_length > 0 &&
            batches > SIZE_MAX / (past_length * features))
    ) return 1;
    size_t current_count = batches * features;
    size_t output_length = past_length + 1;
    size_t output_count = batches * output_length * features;
    if (
        !uray_all_finite(current_count, current) ||
        (past_length > 0 &&
            !uray_all_finite(batches * past_length * features, past))
    ) return 2;

    for (size_t batch = 0; batch < batches; ++batch) {
        double *destination =
            output + batch * output_length * features;
        if (past_length > 0) {
            memcpy(
                destination,
                past + batch * past_length * features,
                past_length * features * sizeof(double)
            );
        }
        memcpy(
            destination + past_length * features,
            current + batch * features,
            features * sizeof(double)
        );
    }
    return uray_all_finite(output_count, output) ? 0 : 2;
}
