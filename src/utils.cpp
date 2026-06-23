#include "utils.h"
#include <random>
#include <cmath>

/* --------------------------------------------------------------
 * Random weight generator – static RNG so the sequence is
 * deterministic across calls (mirrors the C `rand()` usage).
 * -------------------------------------------------------------- */
double rand_weight()
{
    static std::mt19937 rng{std::random_device{}()};
    static std::uniform_real_distribution<double> dist(-1.0, 1.0);
    return dist(rng);
}

/* --------------------------------------------------------------
 * Sigmoid and its derivative (identical formulas to the C code)
 * -------------------------------------------------------------- */
double sigmoid(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoid_derivative(double y)
{
    // y = sigmoid(x) already, so derivative = y * (1 - y)
    return y * (1.0 - y);
}