#ifndef NEURALNET_ACTIVATIONS_H
#define NEURALNET_ACTIVATIONS_H

#include <cstddef>
#include <vector>

/**
 * @brief Scalar activation functions and their derivatives.
 *
 * All functions are pure and stateless, so they are safe to call from several
 * threads (Layer::forward may do so when built with OpenMP). The plain
 * functions have the signature `double(double)` and can be passed directly to
 * Layer as an activation.
 */
class ActivationFunctions {
public:
    /**
     * @brief Logistic sigmoid, 1 / (1 + e^-x).
     * @param x Pre-activation value (any finite double; saturates to 0 or 1 without NaN).
     * @return A value in [0, 1].
     */
    static double sigmoid(double x) noexcept;

    /**
     * @brief Rectified linear unit, max(0, x).
     * @param x Pre-activation value.
     * @return x if x > 0, otherwise 0.
     */
    static double relu(double x) noexcept;

    /**
     * @brief Hyperbolic tangent.
     * @param x Pre-activation value.
     * @return A value in [-1, 1].
     */
    static double tanh(double x) noexcept;

    /**
     * @brief Softmax probability of one component of a vector.
     *
     * Uses the max-subtraction trick, so large inputs (e.g. 1000) do not
     * overflow. Cost is O(n) per call, hence O(n^2) to evaluate a whole vector.
     * Note: softmax depends on the whole vector and therefore cannot be used as
     * a per-neuron `double(double)` activation in Layer.
     *
     * @param inputs Logits; must not be empty.
     * @param index Component to evaluate; must be < inputs.size().
     * @return exp(inputs[index]) / sum_j exp(inputs[j]), in (0, 1].
     * @throws std::invalid_argument if inputs is empty or index is out of range.
     */
    static double softmax(const std::vector<double>& inputs, size_t index);

    /**
     * @brief Derivative of sigmoid: s(x) * (1 - s(x)).
     * @param x Pre-activation value (the argument given to sigmoid, not its output).
     */
    static double sigmoidDerivative(double x) noexcept;

    /**
     * @brief Derivative of ReLU: 1 for x > 0, otherwise 0 (sub-gradient 0 at x == 0).
     * @param x Pre-activation value.
     */
    static double reluDerivative(double x) noexcept;

    /**
     * @brief Derivative of tanh: 1 - tanh(x)^2.
     * @param x Pre-activation value.
     */
    static double tanhDerivative(double x) noexcept;

    /**
     * @brief Jacobian entry d softmax_i / d logit_j = s_i * (delta_ij - s_j).
     * @param inputs Logits; must not be empty.
     * @param i Output component.
     * @param j Input component.
     * @throws std::invalid_argument if inputs is empty or i / j is out of range.
     */
    static double softmaxDerivative(const std::vector<double>& inputs, size_t i, size_t j);
};

#endif // NEURALNET_ACTIVATIONS_H
