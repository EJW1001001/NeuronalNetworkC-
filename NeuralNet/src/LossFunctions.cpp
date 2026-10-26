#include "neuralnet/LossFunctions.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

constexpr double kProbEpsilon = 1e-12;

void checkSizes(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument("loss: y_true and y_pred must have the same size");
    }
}

double clampProbability(double p) {
    return std::min(1.0 - kProbEpsilon, std::max(kProbEpsilon, p));
}

} // namespace

double LossFunctions::binaryCrossEntropy(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    checkSizes(y_true, y_pred);
    if (y_true.empty()) return 0.0;
    double loss = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        const double p = clampProbability(y_pred[i]);
        loss += -y_true[i] * std::log(p) - (1.0 - y_true[i]) * std::log(1.0 - p);
    }
    return loss / static_cast<double>(y_true.size());
}

double LossFunctions::meanSquaredError(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    checkSizes(y_true, y_pred);
    if (y_true.empty()) return 0.0;
    double loss = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        const double d = y_true[i] - y_pred[i];
        loss += d * d;
    }
    return loss / static_cast<double>(y_true.size());
}

std::vector<double> LossFunctions::binaryCrossEntropyGradient(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    checkSizes(y_true, y_pred);
    std::vector<double> grad(y_true.size());
    const double n = static_cast<double>(y_true.size());
    for (size_t i = 0; i < y_true.size(); ++i) {
        const double p = clampProbability(y_pred[i]);
        grad[i] = (-y_true[i] / p + (1.0 - y_true[i]) / (1.0 - p)) / n;
    }
    return grad;
}

std::vector<double> LossFunctions::meanSquaredErrorGradient(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    checkSizes(y_true, y_pred);
    std::vector<double> grad(y_true.size());
    const double n = static_cast<double>(y_true.size());
    for (size_t i = 0; i < y_true.size(); ++i) {
        grad[i] = 2.0 * (y_pred[i] - y_true[i]) / n;
    }
    return grad;
}
