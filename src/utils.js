export function randWeight() {
    return Math.random() * 2 - 1;          // uniform in [-1, 1]
}

export function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

export function sigmoidDerivative(y) {
    return y * (1 - y);                   // y = sigmoid(x)
}