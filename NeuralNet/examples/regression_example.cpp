// Fits y = x^2 on [0, 1] with a small regression network.
//
// Shows: a custom (lambda) output activation with its derivative, mean squared
// error, an Adam optimiser instance, evaluate() and reproducible seeding.
#include "neuralnet/Layer.h"
#include "neuralnet/LossFunctions.h"
#include "neuralnet/Model.h"
#include "neuralnet/Neuron.h"
#include "neuralnet/Optimizers.h"
#include <cstdio>
#include <vector>

int main() {
    Neuron::seed(123); // same initial weights on every run

    Model model;
    model.addLayer(Layer(8, 1, ActivationFunctions::tanh));
    // Identity output layer for regression: f(z) = z, f'(z) = 1.
    model.addLayer(Layer(1, 8, [](double z) { return z; }, [](double) { return 1.0; }));
    model.compile(LossFunctions::meanSquaredError, Adam(0.01));

    std::vector<std::vector<double>> X, Y;
    // Note: on a range symmetric around 0 this tiny net (zero-initialised biases,
    // odd tanh units) starts at a saddle where it can only learn the mean of the
    // even function x^2, so we use [0, 1].
    for (int i = 0; i <= 20; ++i) {
        const double x = i / 20.0;
        X.push_back({x});
        Y.push_back({x * x});
    }

    std::printf("MSE before training: %.5f\n", model.evaluate(X, Y));
    model.fit(X, Y, 2000);
    const double mse = model.evaluate(X, Y);
    std::printf("MSE after training:  %.5f\n", mse);

    for (double x : {0.1, 0.5, 0.9}) {
        std::printf("f(%.1f) = %.4f   (x^2 = %.4f)\n", x, model.predict({x})[0], x * x);
    }
    return mse < 0.01 ? 0 : 1;
}
