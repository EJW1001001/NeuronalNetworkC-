#include "neuralnet/Model.h"

#include <stdexcept>

namespace {

using LossPtr = double (*)(const std::vector<double>&, const std::vector<double>&);

bool isLoss(const Model::LossFn& f, LossPtr known) {
    const LossPtr* p = f.target<LossPtr>();
    return p != nullptr && *p == known;
}

std::vector<double> numericLossGradient(const Model::LossFn& loss,
                                        const std::vector<double>& y_true,
                                        std::vector<double> y_pred) {
    constexpr double h = 1e-6;
    std::vector<double> grad(y_pred.size());
    for (size_t i = 0; i < y_pred.size(); ++i) {
        const double saved = y_pred[i];
        y_pred[i] = saved + h;
        const double up = loss(y_true, y_pred);
        y_pred[i] = saved - h;
        const double down = loss(y_true, y_pred);
        y_pred[i] = saved;
        grad[i] = (up - down) / (2.0 * h);
    }
    return grad;
}

} // namespace

Model::Model() = default;

void Model::addLayer(const Layer& layer) {
    if (!layers.empty() && layer.inputSize() != layers.back().size()) {
        throw std::invalid_argument("Model::addLayer: layer input size does not match previous layer output size");
    }
    layers.push_back(layer);
}

void Model::compile(LossFn loss, OptimizerFn opt) {
    if (!loss || !opt) {
        throw std::invalid_argument("Model::compile: loss and optimizer must not be empty");
    }
    lossFunction = std::move(loss);
    optimizer = std::move(opt);

    if (isLoss(lossFunction, &LossFunctions::meanSquaredError)) {
        lossGradient = LossFunctions::meanSquaredErrorGradient;
    } else if (isLoss(lossFunction, &LossFunctions::binaryCrossEntropy)) {
        lossGradient = LossFunctions::binaryCrossEntropyGradient;
    } else {
        LossFn f = lossFunction;
        lossGradient = [f](const std::vector<double>& t, const std::vector<double>& p) {
            return numericLossGradient(f, t, p);
        };
    }
}

double Model::computeGradients(const std::vector<double>& x, const std::vector<double>& y,
                               std::vector<double>& gradients) const {
    if (layers.empty()) throw std::logic_error("Model: no layers");
    if (!lossFunction) throw std::logic_error("Model: compile() must be called first");
    if (y.size() != layers.back().size()) {
        throw std::invalid_argument("Model: target size does not match output layer size");
    }

    // Forward pass, remembering each layer's input and pre-activations.
    std::vector<std::vector<double>> layerInputs;
    std::vector<std::vector<double>> preActivations(layers.size());
    layerInputs.reserve(layers.size());
    std::vector<double> current = x;
    for (size_t l = 0; l < layers.size(); ++l) {
        layerInputs.push_back(current);
        current = layers[l].forwardTrain(current, preActivations[l]);
    }
    const double loss = lossFunction(y, current);

    // Backward pass.
    std::vector<double> grad = lossGradient(y, current);
    std::vector<std::vector<double>> layerParamGrads(layers.size());
    for (size_t l = layers.size(); l-- > 0;) {
        grad = layers[l].backward(layerInputs[l], preActivations[l], grad, layerParamGrads[l]);
    }

    gradients.clear();
    gradients.reserve(parameterCount());
    for (const auto& g : layerParamGrads) {
        gradients.insert(gradients.end(), g.begin(), g.end());
    }
    return loss;
}

void Model::fit(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& Y, int epochs) {
    if (layers.empty()) throw std::logic_error("Model::fit: no layers");
    if (!lossFunction || !optimizer) throw std::logic_error("Model::fit: compile() must be called first");
    if (X.size() != Y.size()) throw std::invalid_argument("Model::fit: X and Y must have the same length");

    std::vector<double> params = parameters();
    std::vector<double> grads;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        for (size_t i = 0; i < X.size(); ++i) {
            computeGradients(X[i], Y[i], grads);
            optimizer(params, grads);
            setParameters(params);
        }
    }
}

std::vector<double> Model::predict(const std::vector<double>& input) const {
    std::vector<double> output = input;
    for (const auto& layer : layers) {
        output = layer.forward(output);
    }
    return output;
}

double Model::evaluate(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& Y) const {
    if (!lossFunction) throw std::logic_error("Model::evaluate: compile() must be called first");
    if (X.size() != Y.size()) throw std::invalid_argument("Model::evaluate: X and Y must have the same length");
    if (X.empty()) return 0.0;
    double total = 0.0;
    for (size_t i = 0; i < X.size(); ++i) {
        total += lossFunction(Y[i], predict(X[i]));
    }
    return total / static_cast<double>(X.size());
}

size_t Model::parameterCount() const noexcept {
    size_t n = 0;
    for (const auto& layer : layers) n += layer.parameterCount();
    return n;
}

std::vector<double> Model::parameters() const {
    std::vector<double> all;
    all.reserve(parameterCount());
    for (const auto& layer : layers) {
        const std::vector<double> p = layer.parameters();
        all.insert(all.end(), p.begin(), p.end());
    }
    return all;
}

void Model::setParameters(const std::vector<double>& params) {
    if (params.size() != parameterCount()) {
        throw std::invalid_argument("Model::setParameters: wrong parameter count");
    }
    size_t pos = 0;
    for (auto& layer : layers) {
        const size_t n = layer.parameterCount();
        layer.setParameters(std::vector<double>(params.begin() + static_cast<std::ptrdiff_t>(pos),
                                                params.begin() + static_cast<std::ptrdiff_t>(pos + n)));
        pos += n;
    }
}
