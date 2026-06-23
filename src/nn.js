import {
    randWeight,
    sigmoid,
    sigmoidDerivative
} from './utils.js';

export class NeuralNetwork {
    static LEARNING_RATE = 0.5;
    static MAX_EPOCHS = 10000;
    static TARGET_ERROR = 0.001;

    constructor() {
        this.w_ih = [
            [randWeight(), randWeight()],   // from input‑0 to hidden‑0/1
            [randWeight(), randWeight()]    // from input‑1 to hidden‑0/1
        ];
        this.w_ho = [randWeight(), randWeight()];
        this.b_h = [randWeight(), randWeight()];
        this.b_o = randWeight();

        this.h_out = [0, 0];
        this.o_out = 0;
    }

    train() {
        const inputs = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ];
        const targets = [0, 1, 1, 0];

        for (let epoch = 0; epoch < NeuralNetwork.MAX_EPOCHS; epoch++) {
            let totalError = 0;

            for (let p = 0; p < inputs.length; p++) {
                const [x1, x2] = inputs[p];
                const target = targets[p];

                // ---- forward ----
                for (let h = 0; h < 2; h++) {
                    const net = this.b_h[h] + x1 * this.w_ih[0][h] + x2 * this.w_ih[1][h];
                    this.h_out[h] = sigmoid(net);
                }
                const net_o = this.b_o + this.h_out[0] * this.w_ho[0] + this.h_out[1] * this.w_ho[1];
                this.o_out = sigmoid(net_o);

                // ---- error & delta ----
                const error = target - this.o_out;
                totalError += error * error;
                const delta_o = error * sigmoidDerivative(this.o_out);

                const delta_h = [0, 0];
                for (let h = 0; h < 2; h++) {
                    const err_h = delta_o * this.w_ho[h];
                    delta_h[h] = err_h * sigmoidDerivative(this.h_out[h]);
                }

                // ---- weight updates ----
                for (let h = 0; h < 2; h++) {
                    this.w_ho[h] += NeuralNetwork.LEARNING_RATE * delta_o * this.h_out[h];
                }
                this.b_o += NeuralNetwork.LEARNING_RATE * delta_o;

                const inputsArr = [x1, x2];
                for (let i = 0; i < 2; i++) {
                    for (let h = 0; h < 2; h++) {
                        this.w_ih[i][h] += NeuralNetwork.LEARNING_RATE * delta_h[h] * inputsArr[i];
                    }
                }
                for (let h = 0; h < 2; h++) {
                    this.b_h[h] += NeuralNetwork.LEARNING_RATE * delta_h[h];
                }
            }

            const mse = totalError / inputs.length;
            if (mse < NeuralNetwork.TARGET_ERROR) {
                console.log(`Converged after ${epoch + 1} epochs (MSE = ${mse.toFixed(6)})`);
                break;
            }
            if ((epoch + 1) % 1000 === 0) {
                console.log(`Epoch ${String(epoch + 1).padStart(5, ' ')} – MSE: ${mse.toFixed(6)}`);
            }
        }
    }

    test() {
        const inputs = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ];
        console.log('\n=== XOR Test ===');
        for (const [x1, x2] of inputs) {
            const out = this._forward([x1, x2]);
            console.log(`${x1} XOR ${x2} = ${out.toFixed(4)}`);
        }
    }

    _forward(inp) {
        const [x1, x2] = inp;
        const h = [0, 0];
        for (let idx = 0; idx < 2; idx++) {
            const net = this.b_h[idx] + x1 * this.w_ih[0][idx] + x2 * this.w_ih[1][idx];
            h[idx] = sigmoid(net);
        }
        const net_o = this.b_o + h[0] * this.w_ho[0] + h[1] * this.w_ho[1];
        return sigmoid(net_o);
    }
}