#include "nn.h"
#include <iostream>

int main()
{
    NeuralNetwork nn;

    std::cout << "Training XOR neural network (2‑2‑1)...\n";
    nn.train();

    nn.test();

    return 0;
}