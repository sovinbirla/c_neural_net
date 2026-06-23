# --------------------------------------------------------------
# main.py – entry point for the XOR neural network
# --------------------------------------------------------------
# Option A – absolute import (works when you run the file directly)
from nn import NeuralNetwork          # <-- this line is the fix

# Option B – keep the relative import and run with `python -m src.main`
# from .nn import NeuralNetwork        # (original line, keep if you prefer option 1)

def main() -> None:
    nn = NeuralNetwork()
    print("Training XOR neural network (2‑2‑1)...")
    nn.train()
    nn.test()

if __name__ == "__main__":
    main()