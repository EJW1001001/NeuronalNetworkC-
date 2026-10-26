#ifndef NEURALNET_OPTIMIZERS_H
#define NEURALNET_OPTIMIZERS_H

#include <cstddef>
#include <functional>
#include <vector>

/**
 * @brief Stateful Adam optimiser (Kingma & Ba, 2015) with bias correction.
 *
 * Each instance owns its moment estimates, so two models never share state.
 * It is a callable with the signature Model::compile expects:
 * `Adam adam(0.01); model.compile(loss, adam);` (the model stores a copy).
 * The first call fixes the parameter count; later calls must pass the same size.
 */
class Adam {
public:
    /**
     * @param learningRate Step size (default 0.001).
     * @param beta1 Decay of the first-moment estimate.
     * @param beta2 Decay of the second-moment estimate.
     * @param epsilon Numerical-stability constant added to the denominator.
     */
    explicit Adam(double learningRate = 0.001, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);

    /**
     * @brief Applies one update step in place: weights -= lr * m_hat / (sqrt(v_hat) + eps).
     * @param weights Parameters to update.
     * @param gradients dL/dweights; same size as weights.
     * @throws std::invalid_argument if sizes differ from each other or from the first call.
     */
    void operator()(std::vector<double>& weights, std::vector<double>& gradients);

    /// Forgets all accumulated moments and the step counter.
    void reset();

private:
    double lr, b1, b2, eps;
    std::vector<double> m, v;
    long long t;
};

/**
 * @brief Stateful RMSProp optimiser (decay 0.9) with per-instance state.
 *
 * Same calling convention as Adam.
 */
class RMSProp {
public:
    /**
     * @param learningRate Step size.
     * @param decayRate Decay of the running mean of squared gradients.
     * @param epsilon Numerical-stability constant.
     */
    explicit RMSProp(double learningRate = 0.001, double decayRate = 0.9, double epsilon = 1e-8);

    /**
     * @brief Applies one update step in place.
     * @param weights Parameters to update.
     * @param gradients dL/dweights; same size as weights.
     * @throws std::invalid_argument on size mismatch.
     */
    void operator()(std::vector<double>& weights, std::vector<double>& gradients);

    /// Clears the accumulated squared-gradient cache.
    void reset();

private:
    double lr, decay, eps;
    std::vector<double> cache;
};

/**
 * @brief Free-function optimisers. All update `weights` in place.
 *
 * adam() and rmsprop() keep their running statistics in process-wide static
 * storage (this is how the library originally worked). That state is shared by
 * every caller, is not thread-safe, and is silently re-initialised whenever the
 * parameter count changes. Prefer the Adam / RMSProp classes, or call
 * resetState() between independent training runs.
 */
class Optimizers {
public:
    /**
     * @brief Adam with lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, using shared static state.
     * @param weights Parameters to update.
     * @param gradients dL/dweights; same size as weights.
     * @throws std::invalid_argument if sizes differ.
     */
    static void adam(std::vector<double>& weights, std::vector<double>& gradients);

    /**
     * @brief Plain gradient descent: weights[i] -= learningRate * gradients[i].
     * @param weights Parameters to update.
     * @param gradients dL/dweights; same size as weights.
     * @param learningRate Step size.
     * @throws std::invalid_argument if sizes differ.
     */
    static void sgd(std::vector<double>& weights, std::vector<double>& gradients, double learningRate);

    /**
     * @brief RMSProp (decay 0.9, eps 1e-8) using shared static state.
     * @param weights Parameters to update.
     * @param gradients dL/dweights; same size as weights.
     * @param learningRate Step size.
     * @throws std::invalid_argument if sizes differ.
     */
    static void rmsprop(std::vector<double>& weights, std::vector<double>& gradients, double learningRate);

    /// Clears the static state used by adam() and rmsprop().
    static void resetState();

    /**
     * @brief Wraps sgd() with a fixed learning rate into the callable type Model::compile expects.
     * @param learningRate Step size.
     */
    static std::function<void(std::vector<double>&, std::vector<double>&)> makeSgd(double learningRate);
};

#endif // NEURALNET_OPTIMIZERS_H
