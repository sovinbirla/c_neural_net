#include "activations.h"

#include <math.h>

double activation_forward(Activation type, double x) {
    switch (type) {
    case ACTIVATION_SIGMOID:
        return 1.0 / (1.0 + exp(-x));
    case ACTIVATION_RELU:
        return x > 0.0 ? x : 0.0;
    }
    return x;
}

double activation_derivative(Activation type, double x) {
    switch (type) {
    case ACTIVATION_SIGMOID: {
        double s = activation_forward(ACTIVATION_SIGMOID, x);
        return s * (1.0 - s);
    }
    case ACTIVATION_RELU:
        return x > 0.0 ? 1.0 : 0.0;
    }
    return 1.0;
}
