#include "nn.h"
#include "utils.h"
#include <iostream>
#include <iomanip>
#include <array>

/* -----------------------------------------------------------------
 * Constructor – initialise all weights & biases randomly.
 * ----------------------------------------------------------------- */
NeuralNetwork::NeuralNetwork()
{
    // Input → Hidden (2×2)
    for (auto &row : w_ih)
        for (double &w : row)
            w = rand_weight();

    // Hidden → Output (2×1)
    for (double &w : w_ho)
        w = rand_weight();

    // Biases
    for (double &b : b_h)
        b = rand_weight();
    b_o = rand_weight();
}

/* -----------------------------------------------------------------
 * Train on the four XOR patterns (online/back‑propagation)
 * ----------------------------------------------------------------- */
void NeuralNetwork::train()
{
    const std::array<std::array<double, 2>, 4> inputs = {{{{0.0, 0.0}},
                                                          {{0.0, 1.0}},
                                                          {{1.0, 0.0}},
                                                          {{1.0, 1.0}}}};
    const std::array<double, 4> targets = {{0.0, 1.0, 1.0, 0.0}};

    for (int epoch = 0; epoch < MAX_EPOCHS; ++epoch)
    {
        double total_error = 0.0;

        // ---- Loop over each training pattern (online update) ----
        for (size_t p = 0; p < inputs.size(); ++p)
        {
            // ------------------- Forward pass -------------------
            // Hidden layer
            for (int h = 0; h < 2; ++h)
            {
                double sum = b_h[h];
                for (int i = 0; i < 2; ++i)
                    sum += inputs[p][i] * w_ih[i][h];
                h_out[h] = sigmoid(sum);
            }

            // Output layer
            double sum_o = b_o;
            for (int h = 0; h < 2; ++h)
                sum_o += h_out[h] * w_ho[h];
            o_out = sigmoid(sum_o);

            // ------------------- Error & delta -------------------
            double error = targets[p] - o_out;
            total_error += error * error; // accumulate SSE

            double delta_o = error * sigmoid_derivative(o_out);

            std::array<double, 2> delta_h;
            for (int h = 0; h < 2; ++h)
            {
                double err_h = delta_o * w_ho[h];
                delta_h[h] = err_h * sigmoid_derivative(h_out[h]);
            }

            // ------------------- Weight updates -------------------
            // Hidden → Output
            for (int h = 0; h < 2; ++h)
                w_ho[h] += LEARNING_RATE * delta_o * h_out[h];
            b_o += LEARNING_RATE * delta_o;

            // Input → Hidden
            for (int i = 0; i < 2; ++i)
                for (int h = 0; h < 2; ++h)
                    w_ih[i][h] += LEARNING_RATE * delta_h[h] * inputs[p][i];
            for (int h = 0; h < 2; ++h)
                b_h[h] += LEARNING_RATE * delta_h[h];
        }

        // Mean‑squared error for this epoch
        double mse = total_error / inputs.size();

        // Early stopping if we hit the target error
        if (mse < TARGET_ERROR)
        {
            std::cout << "Converged after " << epoch + 1
                      << " epochs (MSE = " << mse << ")\n";
            break;
        }

        // Optional progress report every 1000 epochs
        if ((epoch + 1) % 1000 == 0)
        {
            std::cout << "Epoch " << std::setw(5) << epoch + 1
                      << " – MSE: " << mse << "\n";
        }
    }
}

/* -----------------------------------------------------------------
 * Forward pass used by the test routine (no weight updates)
 * ----------------------------------------------------------------- */
double NeuralNetwork::forward(const std::array<double, 2> &inp) const
{
    // Hidden layer
    std::array<double, 2> h{};
    for (int h_idx = 0; h_idx < 2; ++h_idx)
    {
        double sum = b_h[h_idx];
        for (int i = 0; i < 2; ++i)
            sum += inp[i] * w_ih[i][h_idx];
        h[h_idx] = sigmoid(sum);
    }

    // Output neuron
    double sum_o = b_o;
    for (int h_idx = 0; h_idx < 2; ++h_idx)
        sum_o += h[h_idx] * w_ho[h_idx];
    return sigmoid(sum_o);
}

/* -----------------------------------------------------------------
 * Test the trained network on the four XOR inputs
 * ----------------------------------------------------------------- */
void NeuralNetwork::test() const
{
    const std::array<std::array<double, 2>, 4> inputs = {{{{0.0, 0.0}},
                                                          {{0.0, 1.0}},
                                                          {{1.0, 0.0}},
                                                          {{1.0, 1.0}}}};

    std::cout << "\n=== XOR Test ===\n";
    std::cout << std::fixed << std::setprecision(4);
    for (const auto &inp : inputs)
    {
        double out = forward(inp);
        std::cout << inp[0] << " XOR " << inp[1] << " = " << out << "\n";
    }
}