#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

typedef enum {
    ACTIVATION_SIGMOID,
    ACTIVATION_RELU
} Activation;

double activation_forward(Activation type, double x);
double activation_derivative(Activation type, double x);

#endif
