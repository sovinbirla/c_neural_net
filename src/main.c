#include "matrix.h"
#include "neural_net.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static Matrix make_row(double a, double b) {
    Matrix row = matrix_create(1, 2);
    row.data[0] = a;
    row.data[1] = b;
    return row;
}

static Matrix make_target(double value) {
    Matrix target = matrix_create(1, 1);
    target.data[0] = value;
    return target;
}

int main(void) {
    srand((unsigned)time(NULL));

    /* XOR truth table */
    Matrix inputs[4] = {
        make_row(0, 0),
        make_row(0, 1),
        make_row(1, 0),
        make_row(1, 1),
    };
    double targets[4] = {0, 1, 1, 0};

    NeuralNet net = neural_net_create(2, 4, 1, ACTIVATION_RELU, ACTIVATION_SIGMOID);

    const int epochs = 10000;
    const double learning_rate = 0.1;

    printf("Training XOR network (%d epochs)...\n", epochs);
    for (int epoch = 0; epoch < epochs; epoch++) {
        double epoch_loss = 0.0;
        for (int i = 0; i < 4; i++) {
            Matrix target = make_target(targets[i]);
            neural_net_train(&net, &inputs[i], &target, learning_rate);
            Matrix prediction = neural_net_forward(&net, &inputs[i]);
            epoch_loss += neural_net_loss(&prediction, &target);
            matrix_free(&target);
        }

        if ((epoch + 1) % 1000 == 0) {
            printf("Epoch %5d  loss = %.6f\n", epoch + 1, epoch_loss / 4.0);
        }
    }

    printf("\nResults:\n");
    for (int i = 0; i < 4; i++) {
        Matrix prediction = neural_net_forward(&net, &inputs[i]);
        printf("  %d XOR %d = %.4f (expected %.0f)\n",
               (int)inputs[i].data[0],
               (int)inputs[i].data[1],
               prediction.data[0],
               targets[i]);
    }

    for (int i = 0; i < 4; i++) {
        matrix_free(&inputs[i]);
    }
    neural_net_free(&net);

    return 0;
}
