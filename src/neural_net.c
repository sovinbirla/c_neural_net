#include "neural_net.h"

#include <stdlib.h>

static Matrix apply_activation(const Matrix *m, Activation type) {
    Matrix result = matrix_create(m->rows, m->cols);
    for (int i = 0; i < m->rows * m->cols; i++) {
        result.data[i] = activation_forward(type, m->data[i]);
    }
    return result;
}

static Matrix apply_activation_derivative(const Matrix *pre_activation, Activation type) {
    Matrix result = matrix_create(pre_activation->rows, pre_activation->cols);
    for (int i = 0; i < pre_activation->rows * pre_activation->cols; i++) {
        result.data[i] = activation_derivative(type, pre_activation->data[i]);
    }
    return result;
}

static Matrix hadamard(const Matrix *a, const Matrix *b) {
    Matrix result = matrix_create(a->rows, a->cols);
    for (int i = 0; i < a->rows * a->cols; i++) {
        result.data[i] = a->data[i] * b->data[i];
    }
    return result;
}

static void subtract_inplace(Matrix *a, const Matrix *b, double scale) {
    for (int i = 0; i < a->rows * a->cols; i++) {
        a->data[i] -= scale * b->data[i];
    }
}

NeuralNet neural_net_create(int input_size, int hidden_size, int output_size,
                            Activation hidden_act, Activation output_act) {
    NeuralNet net = {
        input_size,
        hidden_size,
        output_size,
        hidden_act,
        output_act,
        matrix_create(input_size, hidden_size),
        matrix_create(1, hidden_size),
        matrix_create(hidden_size, output_size),
        matrix_create(1, output_size),
        matrix_create(0, 0),
        matrix_create(0, 0),
        matrix_create(0, 0),
        matrix_create(0, 0),
    };

    matrix_fill_random(&net.weights_input_hidden, 0.5);
    matrix_fill_random(&net.weights_hidden_output, 0.5);
    matrix_fill_random(&net.bias_hidden, 0.1);
    matrix_fill_random(&net.bias_output, 0.1);

    return net;
}

void neural_net_free(NeuralNet *net) {
    matrix_free(&net->weights_input_hidden);
    matrix_free(&net->bias_hidden);
    matrix_free(&net->weights_hidden_output);
    matrix_free(&net->bias_output);
    matrix_free(&net->hidden_pre);
    matrix_free(&net->hidden_out);
    matrix_free(&net->output_pre);
    matrix_free(&net->output_out);
}

Matrix neural_net_forward(NeuralNet *net, const Matrix *input) {
    matrix_free(&net->hidden_pre);
    matrix_free(&net->hidden_out);
    matrix_free(&net->output_pre);
    matrix_free(&net->output_out);

    Matrix hidden_linear = matrix_multiply(input, &net->weights_input_hidden);
    Matrix hidden_with_bias = matrix_add(&hidden_linear, &net->bias_hidden);
    matrix_free(&hidden_linear);

    net->hidden_pre = hidden_with_bias;
    net->hidden_out = apply_activation(&net->hidden_pre, net->hidden_act);

    Matrix output_linear = matrix_multiply(&net->hidden_out, &net->weights_hidden_output);
    Matrix output_with_bias = matrix_add(&output_linear, &net->bias_output);
    matrix_free(&output_linear);

    net->output_pre = output_with_bias;
    net->output_out = apply_activation(&net->output_pre, net->output_act);

    return net->output_out;
}

void neural_net_train(NeuralNet *net, const Matrix *input, const Matrix *target, double learning_rate) {
    Matrix prediction = neural_net_forward(net, input);

    Matrix output_error = matrix_create(prediction.rows, prediction.cols);
    for (int i = 0; i < output_error.rows * output_error.cols; i++) {
        output_error.data[i] = prediction.data[i] - target->data[i];
    }

    Matrix output_deriv = apply_activation_derivative(&net->output_pre, net->output_act);
    Matrix output_delta = hadamard(&output_error, &output_deriv);
    matrix_free(&output_error);
    matrix_free(&output_deriv);

    Matrix weights_hidden_output_t = matrix_transpose(&net->weights_hidden_output);
    Matrix hidden_error = matrix_multiply(&output_delta, &weights_hidden_output_t);
    matrix_free(&weights_hidden_output_t);

    Matrix hidden_deriv = apply_activation_derivative(&net->hidden_pre, net->hidden_act);
    Matrix hidden_delta = hadamard(&hidden_error, &hidden_deriv);
    matrix_free(&hidden_error);
    matrix_free(&hidden_deriv);

    Matrix hidden_out_t = matrix_transpose(&net->hidden_out);
    Matrix input_t = matrix_transpose(input);
    Matrix weight_hidden_output_grad = matrix_multiply(&hidden_out_t, &output_delta);
    Matrix weight_input_hidden_grad = matrix_multiply(&input_t, &hidden_delta);
    matrix_free(&hidden_out_t);
    matrix_free(&input_t);

    subtract_inplace(&net->weights_hidden_output, &weight_hidden_output_grad, learning_rate);
    subtract_inplace(&net->weights_input_hidden, &weight_input_hidden_grad, learning_rate);
    subtract_inplace(&net->bias_output, &output_delta, learning_rate);
    subtract_inplace(&net->bias_hidden, &hidden_delta, learning_rate);

    matrix_free(&output_delta);
    matrix_free(&hidden_delta);
    matrix_free(&weight_hidden_output_grad);
    matrix_free(&weight_input_hidden_grad);
}

double neural_net_loss(const Matrix *predicted, const Matrix *target) {
    double loss = 0.0;
    for (int i = 0; i < predicted->rows * predicted->cols; i++) {
        double diff = predicted->data[i] - target->data[i];
        loss += diff * diff;
    }
    return loss / (predicted->rows * predicted->cols);
}
