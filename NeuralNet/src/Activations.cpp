#include "neuralnet/Activations.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

double ActivationFunctions::sigmoid(double x) noexcept {
    return 1.0 / (1.0 + std::exp(-x));
}

double ActivationFunctions::relu(double x) noexcept {
    return x > 0 ? x : 0.0;
}

double ActivationFunctions::tanh(double x) noexcept {
    return std::tanh(x);
}

double ActivationFunctions::softmax(const std::vector<double>& inputs, size_t index) {
    if (inputs.empty() || index >= inputs.size()) {
        throw std::invalid_argument("softmax: empty input or index out of range");
    }
    const double max_val = *std::max_element(inputs.begin(), inputs.end());
    double sum_exp = 0.0;
    for (double val : inputs) {
        sum_exp += std::exp(val - max_val);
    }
    return std::exp(inputs[index] - max_val) / sum_exp;
}

double ActivationFunctions::sigmoidDerivative(double x) noexcept {
    const double s = sigmoid(x);
    return s * (1.0 - s);
}

double ActivationFunctions::reluDerivative(double x) noexcept {
    return x > 0 ? 1.0 : 0.0;
}

double ActivationFunctions::tanhDerivative(double x) noexcept {
    const double t = std::tanh(x);
    return 1.0 - t * t;
}

double ActivationFunctions::softmaxDerivative(const std::vector<double>& inputs, size_t i, size_t j) {
    const double si = softmax(inputs, i);
    const double sj = softmax(inputs, j);
    return si * ((i == j ? 1.0 : 0.0) - sj);
}
