#ifndef NN_H
#define NN_H

#include <array>
#include <cstddef>

/* ------------------------------------------------------------------
 * NeuralNetwork – 2‑2‑1 feed‑forward network (identical to the C version)
 * ------------------------------------------------------------------ */
class NeuralNetwork
{
public:
    // Hyper‑parameters – exactly the same values used in the C code
    static constexpr double LEARNING_RATE = 0.5;
    static constexpr int MAX_EPOCHS = 10000;
    static constexpr double TARGET_ERROR = 0.001;

    NeuralNetwork();   // ctor – randomises weights/biases
    void train();      // train on the four XOR patterns
    void test() const; // print the network’s predictions

private:
    // Forward pass used by the test routine (no weight updates)
    double forward(const std::array<double, 2> &inp) const;

    // -----------------------------------------------------------------
    // Network parameters (weights & biases)
    // -----------------------------------------------------------------
    // Input → Hidden weights: w_ih[input][hidden]
    std::array<std::array<double, 2>, 2> w_ih{};

    // Hidden → Output weights: w_ho[hidden]
    std::array<double, 2> w_ho{};

    // Biases for hidden layer and output neuron
    std::array<double, 2> b_h{};
    double b_o{};

    // Temporary storage for a forward pass during training
    std::array<double, 2> h_out{}; // hidden activations
    double o_out{};                // output activation
};

#endif // NN_H