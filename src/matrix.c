#include "matrix.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

Matrix matrix_create(int rows, int cols) {
    Matrix m = {rows, cols, calloc((size_t)rows * (size_t)cols, sizeof(double))};
    if (!m.data) {
        fprintf(stderr, "matrix_create: allocation failed\n");
        exit(1);
    }
    return m;
}

void matrix_free(Matrix *m) {
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

void matrix_fill_random(Matrix *m, double scale) {
    for (int i = 0; i < m->rows * m->cols; i++) {
        m->data[i] = ((double)rand() / RAND_MAX) * 2.0 * scale - scale;
    }
}

void matrix_zero(Matrix *m) {
    for (int i = 0; i < m->rows * m->cols; i++) {
        m->data[i] = 0.0;
    }
}

Matrix matrix_multiply(const Matrix *a, const Matrix *b) {
    Matrix result = matrix_create(a->rows, b->cols);
    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < a->cols; k++) {
                sum += a->data[i * a->cols + k] * b->data[k * b->cols + j];
            }
            result.data[i * result.cols + j] = sum;
        }
    }
    return result;
}

Matrix matrix_add(const Matrix *a, const Matrix *b) {
    Matrix result = matrix_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        result.data[i] = a->data[i] + b->data[i];
    }
    return result;
}

Matrix matrix_transpose(const Matrix *a) {
    Matrix result = matrix_create(a->cols, a->rows);
    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            result.data[j * result.cols + i] = a->data[i * a->cols + j];
        }
    }
    return result;
}

void matrix_print(const Matrix *m) {
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            printf("%8.4f ", m->data[i * m->cols + j]);
        }
        printf("\n");
    }
}
