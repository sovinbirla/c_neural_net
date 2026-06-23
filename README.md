# c_neural_net

A minimal feedforward neural network library written in C, with no external dependencies beyond the standard library and `libm`.

## Features

- Dense matrix operations
- ReLU and sigmoid activations
- Two-layer network with backpropagation
- XOR training demo

## Build & Run

```bash
make
make run
```

Expected output: the network learns XOR after ~10,000 epochs and prints predictions close to 0 or 1.

## Project Layout

```
src/
  matrix.c / matrix.h         Matrix math
  activations.c / activations.h   Activation functions
  neural_net.c / neural_net.h     Network forward pass & training
  main.c                      XOR demo
```

## License

MIT
