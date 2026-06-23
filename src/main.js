import { NeuralNetwork } from './nn.js';

function main() {
    const nn = new NeuralNetwork();
    console.log('Training XOR neural network (2‑2‑1)...');
    nn.train();
    nn.test();
}

main();