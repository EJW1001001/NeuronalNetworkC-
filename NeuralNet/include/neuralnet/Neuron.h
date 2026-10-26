#ifndef NEURALNET_NEURON_H
#define NEURALNET_NEURON_H

#include <functional>
#include <vector>
#include "neuralnet/Activations.h"

/**
 * @brief A single artificial neuron: a weight vector, a bias and (externally supplied) activation.
 *
 * Weights are initialised uniformly in [-0.5, 0.5) from a library-wide
 * pseudo-random generator that is seeded deterministically (see seed()), so
 * results are reproducible from run to run.
 */
class Neuron {
public:
    /// Input weights, one per input. Public so optimisers and tests can inspect them.
    std::vector<double> weights;
    /// Bias term, initialised to 0.
    double bias;

    /**
     * @brief Creates a neuron with random weights.
     * @param num_inputs Number of inputs; must be >= 0.
     * @throws std::invalid_argument if num_inputs is negative.
     */
    explicit Neuron(int num_inputs);

    /**
     * @brief Computes activationFunc(w . x + b).
     * @param inputs Input vector; its size must equal weights.size().
     * @param activationFunc Scalar activation to apply to the weighted sum.
     * @return The neuron output. Complexity O(inputs.size()).
     * @throws std::invalid_argument if inputs.size() != weights.size().
     */
    double activate(const std::vector<double>& inputs, const std::function<double(double)>& activationFunc) const;

    /**
     * @brief Computes only the weighted sum w . x + b (pre-activation value).
     * @param inputs Input vector; its size must equal weights.size().
     * @throws std::invalid_argument if inputs.size() != weights.size().
     */
    double preActivation(const std::vector<double>& inputs) const;

    /**
     * @brief Re-seeds the generator used for weight initialisation.
     *
     * Call before constructing layers to get a different (or the same)
     * initialisation. The default seed is a fixed constant. Not thread-safe.
     * @param seed New seed.
     */
    static void seed(unsigned int seed);
};

#endif // NEURALNET_NEURON_H
