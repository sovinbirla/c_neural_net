#ifndef NEURAL_NET_H
#define NEURAL_NET_H

#include "activations.h"
#include "matrix.h"

typedef struct {
    int input_size;
    int hidden_size;
    int output_size;
    Activation hidden_act;
    Activation output_act;

    Matrix weights_input_hidden;
    Matrix bias_hidden;
    Matrix weights_hidden_output;
    Matrix bias_output;

    Matrix hidden_pre;
    Matrix hidden_out;
    Matrix output_pre;
    Matrix output_out;
} NeuralNet;

NeuralNet neural_net_create(int input_size, int hidden_size, int output_size,
                            Activation hidden_act, Activation output_act);
void neural_net_free(NeuralNet *net);
Matrix neural_net_forward(NeuralNet *net, const Matrix *input);
void neural_net_train(NeuralNet *net, const Matrix *input, const Matrix *target, double learning_rate);
double neural_net_loss(const Matrix *predicted, const Matrix *target);

#endif
