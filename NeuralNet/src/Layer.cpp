#include "neuralnet/Layer.h"

#include <stdexcept>

namespace {

using PlainFn = double (*)(double);
using NoexceptFn = double (*)(double) noexcept;

// Matches the stored target of a std::function against a known function. In
// C++17 `noexcept` is part of the function type, so both spellings are tried.
bool isFunction(const std::function<double(double)>& f, NoexceptFn known) {
    if (const NoexceptFn* p = f.target<NoexceptFn>()) return *p == known;
    if (const PlainFn* p = f.target<PlainFn>()) return *p == known;
    return false;
}

std::function<double(double)> resolveDerivative(const std::function<double(double)>& f) {
    if (isFunction(f, &ActivationFunctions::sigmoid)) return ActivationFunctions::sigmoidDerivative;
    if (isFunction(f, &ActivationFunctions::relu)) return ActivationFunctions::reluDerivative;
    if (isFunction(f, &ActivationFunctions::tanh)) return ActivationFunctions::tanhDerivative;
    // Unknown activation: central finite difference.
    return [f](double x) {
        constexpr double h = 1e-6;
        return (f(x + h) - f(x - h)) / (2.0 * h);
    };
}

void validate(int num_neurons, int num_inputs, bool hasActivation) {
    if (num_neurons < 0 || num_inputs < 0) {
        throw std::invalid_argument("Layer: sizes must be >= 0");
    }
    if (!hasActivation) {
        throw std::invalid_argument("Layer: activation function must not be empty");
    }
}

} // namespace

Layer::Layer(int num_neurons, int num_inputs, std::function<double(double)> activationFunc)
    : numInputs(static_cast<size_t>(num_inputs < 0 ? 0 : num_inputs)),
      activationFunction(std::move(activationFunc)) {
    validate(num_neurons, num_inputs, static_cast<bool>(activationFunction));
    activationDerivative = resolveDerivative(activationFunction);
    neurons.reserve(static_cast<size_t>(num_neurons));
    for (int i = 0; i < num_neurons; ++i) {
        neurons.emplace_back(num_inputs);
    }
}

Layer::Layer(int num_neurons, int num_inputs, std::function<double(double)> activationFunc,
             std::function<double(double)> derivative)
    : numInputs(static_cast<size_t>(num_inputs < 0 ? 0 : num_inputs)),
      activationFunction(std::move(activationFunc)),
      activationDerivative(std::move(derivative)) {
    validate(num_neurons, num_inputs, static_cast<bool>(activationFunction));
    if (!activationDerivative) {
        throw std::invalid_argument("Layer: derivative must not be empty");
    }
    neurons.reserve(static_cast<size_t>(num_neurons));
    for (int i = 0; i < num_neurons; ++i) {
        neurons.emplace_back(num_inputs);
    }
}

std::vector<double> Layer::forward(const std::vector<double>& inputs) const {
    if (inputs.size() != numInputs) {
        throw std::invalid_argument("Layer::forward: input size does not match layer");
    }
    std::vector<double> outputs(neurons.size());
    const long long n = static_cast<long long>(neurons.size());

    // Sizes are validated above, so nothing inside the parallel region throws.
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 256)
#endif
    for (long long i = 0; i < n; ++i) {
        outputs[static_cast<size_t>(i)] = neurons[static_cast<size_t>(i)].activate(inputs, activationFunction);
    }
    return outputs;
}

std::vector<double> Layer::forwardTrain(const std::vector<double>& inputs, std::vector<double>& preActivations) const {
    if (inputs.size() != numInputs) {
        throw std::invalid_argument("Layer::forwardTrain: input size does not match layer");
    }
    preActivations.resize(neurons.size());
    std::vector<double> outputs(neurons.size());
    for (size_t i = 0; i < neurons.size(); ++i) {
        preActivations[i] = neurons[i].preActivation(inputs);
        outputs[i] = activationFunction(preActivations[i]);
    }
    return outputs;
}

std::vector<double> Layer::backward(const std::vector<double>& inputs,
                                    const std::vector<double>& preActivations,
                                    const std::vector<double>& outputGradient,
                                    std::vector<double>& parameterGradient) const {
    if (inputs.size() != numInputs || preActivations.size() != neurons.size() ||
        outputGradient.size() != neurons.size()) {
        throw std::invalid_argument("Layer::backward: argument size mismatch");
    }
    parameterGradient.assign(parameterCount(), 0.0);
    std::vector<double> inputGradient(numInputs, 0.0);

    for (size_t k = 0; k < neurons.size(); ++k) {
        const double delta = outputGradient[k] * activationDerivative(preActivations[k]);
        const size_t base = k * (numInputs + 1);
        for (size_t i = 0; i < numInputs; ++i) {
            parameterGradient[base + i] = delta * inputs[i];
            inputGradient[i] += delta * neurons[k].weights[i];
        }
        parameterGradient[base + numInputs] = delta; // bias
    }
    return inputGradient;
}

std::vector<double> Layer::parameters() const {
    std::vector<double> params;
    params.reserve(parameterCount());
    for (const Neuron& n : neurons) {
        params.insert(params.end(), n.weights.begin(), n.weights.end());
        params.push_back(n.bias);
    }
    return params;
}

void Layer::setParameters(const std::vector<double>& params) {
    if (params.size() != parameterCount()) {
        throw std::invalid_argument("Layer::setParameters: wrong parameter count");
    }
    size_t pos = 0;
    for (Neuron& n : neurons) {
        for (double& w : n.weights) w = params[pos++];
        n.bias = params[pos++];
    }
}
