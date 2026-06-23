from __future__ import annotations
from typing import List, Tuple
from utils import rand_weight, sigmoid, sigmoid_derivative

class NeuralNetwork:
    """2‑2‑1 feed‑forward network that learns XOR (exactly like the C version)."""

    # -----------------------------------------------------------------
    # Hyper‑parameters – identical to the C implementation
    # -----------------------------------------------------------------
    LEARNING_RATE: float = 0.5
    MAX_EPOCHS: int = 10000
    TARGET_ERROR: float = 0.001

    def __init__(self) -> None:
        # Input → Hidden weights (2×2)
        self.w_ih: List[List[float]] = [[rand_weight() for _ in range(2)] for _ in range(2)]

        # Hidden → Output weights (2×1)
        self.w_ho: List[float] = [rand_weight() for _ in range(2)]

        # Biases
        self.b_h: List[float] = [rand_weight() for _ in range(2)]
        self.b_o: float = rand_weight()

        # Temporary storage used during training (mirrors the C static arrays)
        self.h_out: List[float] = [0.0, 0.0]   # hidden activations
        self.o_out: float = 0.0               # output activation

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------
    def train(self) -> None:
        """Train on the four XOR patterns using online back‑propagation."""
        inputs: List[Tuple[float, float]] = [
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0)
        ]
        targets: List[float] = [0.0, 1.0, 1.0, 0.0]

        for epoch in range(self.MAX_EPOCHS):
            total_error = 0.0

            # ---- Online update: one pattern at a time ----
            for (x1, x2), target in zip(inputs, targets):
                # ------------------- Forward pass -------------------
                for h in range(2):
                    net = self.b_h[h] + x1 * self.w_ih[0][h] + x2 * self.w_ih[1][h]
                    self.h_out[h] = sigmoid(net)

                net_o = self.b_o + self.h_out[0] * self.w_ho[0] + self.h_out[1] * self.w_ho[1]
                self.o_out = sigmoid(net_o)

                # ------------------- Error & delta -------------------
                error = target - self.o_out
                total_error += error * error                     # accumulate SSE

                delta_o = error * sigmoid_derivative(self.o_out)

                delta_h = [0.0, 0.0]
                for h in range(2):
                    err_h = delta_o * self.w_ho[h]
                    delta_h[h] = err_h * sigmoid_derivative(self.h_out[h])

                # ------------------- Weight updates -------------------
                # Hidden → Output
                for h in range(2):
                    self.w_ho[h] += self.LEARNING_RATE * delta_o * self.h_out[h]
                self.b_o += self.LEARNING_RATE * delta_o

                # Input → Hidden
                for i, x in enumerate((x1, x2)):
                    for h in range(2):
                        self.w_ih[i][h] += self.LEARNING_RATE * delta_h[h] * x
                for h in range(2):
                    self.b_h[h] += self.LEARNING_RATE * delta_h[h]

            # Mean‑squared error for the epoch
            mse = total_error / len(inputs)

            # Early stopping
            if mse < self.TARGET_ERROR:
                print(f"Converged after {epoch + 1} epochs (MSE = {mse:.6f})")
                break

            # Optional progress report every 1000 epochs
            if (epoch + 1) % 1000 == 0:
                print(f"Epoch {epoch + 1:5d} – MSE: {mse:.6f}")

    def test(self) -> None:
        """Run the trained network on the four XOR inputs and print results."""
        inputs = [
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 1.0)
        ]

        print("\n=== XOR Test ===")
        for x1, x2 in inputs:
            out = self._forward((x1, x2))
            print(f"{x1:g} XOR {x2:g} = {out:.4f}")

    # -----------------------------------------------------------------
    # Private helper – forward pass without weight changes
    # -----------------------------------------------------------------
    def _forward(self, inp: Tuple[float, float]) -> float:
        x1, x2 = inp
        h = [0.0, 0.0]
        for idx in range(2):
            net = self.b_h[idx] + x1 * self.w_ih[0][idx] + x2 * self.w_ih[1][idx]
            h[idx] = sigmoid(net)

        net_o = self.b_o + h[0] * self.w_ho[0] + h[1] * self.w_ho[1]
        return sigmoid(net_o)