#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    int rows;
    int cols;
    double *data;
} Matrix;

Matrix matrix_create(int rows, int cols);
void matrix_free(Matrix *m);
void matrix_fill_random(Matrix *m, double scale);
void matrix_zero(Matrix *m);
Matrix matrix_multiply(const Matrix *a, const Matrix *b);
Matrix matrix_add(const Matrix *a, const Matrix *b);
Matrix matrix_transpose(const Matrix *a);
void matrix_print(const Matrix *m);

#endif
