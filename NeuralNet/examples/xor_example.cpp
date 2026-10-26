// Trains a small network on XOR and checks that it learned it.
//
// Exit code 0 means every prediction is on the correct side of 0.5.
#include "neuralnet/Model.h"
#include "neuralnet/Layer.h"
#include "neuralnet/Activations.h"
#include "neuralnet/LossFunctions.h"
#include "neuralnet/Optimizers.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    Model model;

    // 2 inputs -> 4 hidden tanh units -> 1 sigmoid output.
    model.addLayer(Layer(4, 2, ActivationFunctions::tanh));
    model.addLayer(Layer(1, 4, ActivationFunctions::sigmoid));

    // Binary cross-entropy + Adam (own state, learning rate 0.05).
    model.compile(LossFunctions::binaryCrossEntropy, Adam(0.05));

    const std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const std::vector<std::vector<double>> Y = {{0}, {1}, {1}, {0}};

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Loss before training: " << model.evaluate(X, Y) << "\n";

    constexpr int kEpochs = 1000;
    model.fit(X, Y, kEpochs);

    std::cout << "Loss after " << kEpochs << " epochs: " << model.evaluate(X, Y) << "\n";

    bool learned = true;
    for (size_t i = 0; i < X.size(); ++i) {
        const double out = model.predict(X[i])[0];
        const bool correct = (out > 0.5) == (Y[i][0] > 0.5);
        learned = learned && correct;
        std::cout << "Input: " << X[i][0] << ", " << X[i][1] << " -> Output: " << out
                  << " (expected " << Y[i][0] << ")\n";
    }

    std::cout << "XOR learned: " << (learned ? "yes" : "no") << "\n";
    return learned ? 0 : 1;
}
