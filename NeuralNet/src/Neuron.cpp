#include "neuralnet/Neuron.h"

#include <random>
#include <stdexcept>

namespace {

constexpr unsigned int kDefaultSeed = 42u;

std::mt19937& generator() {
    static std::mt19937 gen(kDefaultSeed);
    return gen;
}

} // namespace

Neuron::Neuron(int num_inputs) : bias(0.0) {
    if (num_inputs < 0) {
        throw std::invalid_argument("Neuron: num_inputs must be >= 0");
    }
    weights.resize(static_cast<size_t>(num_inputs));
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (auto& w : weights) {
        w = dist(generator());
    }
}

double Neuron::preActivation(const std::vector<double>& inputs) const {
    if (inputs.size() != weights.size()) {
        throw std::invalid_argument("Neuron: input size does not match weight count");
    }
    double z = bias;
    for (size_t i = 0; i < inputs.size(); ++i) {
        z += weights[i] * inputs[i];
    }
    return z;
}

double Neuron::activate(const std::vector<double>& inputs, const std::function<double(double)>& activationFunc) const {
    return activationFunc(preActivation(inputs));
}

void Neuron::seed(unsigned int seed) {
    generator().seed(seed);
}
