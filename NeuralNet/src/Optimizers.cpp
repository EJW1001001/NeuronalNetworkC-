#include "neuralnet/Optimizers.h"

#include <cmath>
#include <stdexcept>

namespace {

void checkSizes(const std::vector<double>& weights, const std::vector<double>& gradients) {
    if (weights.size() != gradients.size()) {
        throw std::invalid_argument("optimizer: weights and gradients must have the same size");
    }
}

// One Adam step. `t` is the 1-based step count (already incremented).
void adamStep(std::vector<double>& m, std::vector<double>& v, long long t,
              std::vector<double>& weights, const std::vector<double>& gradients,
              double lr, double beta1, double beta2, double eps) {
    const double bias1 = 1.0 - std::pow(beta1, static_cast<double>(t));
    const double bias2 = 1.0 - std::pow(beta2, static_cast<double>(t));
    for (size_t i = 0; i < weights.size(); ++i) {
        m[i] = beta1 * m[i] + (1.0 - beta1) * gradients[i];
        v[i] = beta2 * v[i] + (1.0 - beta2) * gradients[i] * gradients[i];
        const double m_hat = m[i] / bias1;
        const double v_hat = v[i] / bias2;
        weights[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
    }
}

void rmspropStep(std::vector<double>& cache, std::vector<double>& weights,
                 const std::vector<double>& gradients, double lr, double decay, double eps) {
    for (size_t i = 0; i < weights.size(); ++i) {
        cache[i] = decay * cache[i] + (1.0 - decay) * gradients[i] * gradients[i];
        weights[i] -= lr * gradients[i] / (std::sqrt(cache[i]) + eps);
    }
}

// Process-wide state behind Optimizers::adam / Optimizers::rmsprop.
struct SharedAdamState {
    std::vector<double> m, v;
    long long t = 0;
};

SharedAdamState& sharedAdam() {
    static SharedAdamState state;
    return state;
}

std::vector<double>& sharedRmspropCache() {
    static std::vector<double> cache;
    return cache;
}

} // namespace

// ---- Adam ------------------------------------------------------------------

Adam::Adam(double learningRate, double beta1, double beta2, double epsilon)
    : lr(learningRate), b1(beta1), b2(beta2), eps(epsilon), t(0) {}

void Adam::operator()(std::vector<double>& weights, std::vector<double>& gradients) {
    checkSizes(weights, gradients);
    if (m.empty()) {
        m.assign(weights.size(), 0.0);
        v.assign(weights.size(), 0.0);
    } else if (m.size() != weights.size()) {
        throw std::invalid_argument("Adam: parameter count changed between calls");
    }
    ++t;
    adamStep(m, v, t, weights, gradients, lr, b1, b2, eps);
}

void Adam::reset() {
    m.clear();
    v.clear();
    t = 0;
}

// ---- RMSProp ---------------------------------------------------------------

RMSProp::RMSProp(double learningRate, double decayRate, double epsilon)
    : lr(learningRate), decay(decayRate), eps(epsilon) {}

void RMSProp::operator()(std::vector<double>& weights, std::vector<double>& gradients) {
    checkSizes(weights, gradients);
    if (cache.empty()) {
        cache.assign(weights.size(), 0.0);
    } else if (cache.size() != weights.size()) {
        throw std::invalid_argument("RMSProp: parameter count changed between calls");
    }
    rmspropStep(cache, weights, gradients, lr, decay, eps);
}

void RMSProp::reset() {
    cache.clear();
}

// ---- Free functions --------------------------------------------------------

void Optimizers::adam(std::vector<double>& weights, std::vector<double>& gradients) {
    checkSizes(weights, gradients);
    SharedAdamState& s = sharedAdam();
    if (s.m.size() != weights.size()) { // new problem size: start from scratch
        s.m.assign(weights.size(), 0.0);
        s.v.assign(weights.size(), 0.0);
        s.t = 0;
    }
    ++s.t;
    adamStep(s.m, s.v, s.t, weights, gradients, 0.001, 0.9, 0.999, 1e-8);
}

void Optimizers::sgd(std::vector<double>& weights, std::vector<double>& gradients, double learningRate) {
    checkSizes(weights, gradients);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] -= learningRate * gradients[i];
    }
}

void Optimizers::rmsprop(std::vector<double>& weights, std::vector<double>& gradients, double learningRate) {
    checkSizes(weights, gradients);
    std::vector<double>& cache = sharedRmspropCache();
    if (cache.size() != weights.size()) {
        cache.assign(weights.size(), 0.0);
    }
    rmspropStep(cache, weights, gradients, learningRate, 0.9, 1e-8);
}

void Optimizers::resetState() {
    SharedAdamState& s = sharedAdam();
    s.m.clear();
    s.v.clear();
    s.t = 0;
    sharedRmspropCache().clear();
}

std::function<void(std::vector<double>&, std::vector<double>&)> Optimizers::makeSgd(double learningRate) {
    return [learningRate](std::vector<double>& w, std::vector<double>& g) { sgd(w, g, learningRate); };
}
