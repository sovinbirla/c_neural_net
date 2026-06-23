#ifndef UTILS_H
#define UTILS_H

/* --------------------------------------------------------------
 * Utility helpers – kept separate just like the C version.
 * -------------------------------------------------------------- */
double rand_weight(); // uniform random in [-1, 1]

double sigmoid(double x);            // sigmoid activation
double sigmoid_derivative(double y); // derivative given sigmoid(y)

#endif // UTILS_H