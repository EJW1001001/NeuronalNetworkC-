#ifndef NEURALNET_LAYER_H
#define NEURALNET_LAYER_H

#include <cstddef>
#include <functional>
#include <vector>
#include "neuralnet/Neuron.h"

/**
 * @brief A fully connected (dense) layer: every neuron sees the whole input vector.
 *
 * Besides inference (forward()), the layer exposes the pieces Model needs for
 * back-propagation: forwardTrain(), backward() and a flat parameter view.
 *
 * Parameter layout used by parameters()/setParameters()/backward(): for each
 * neuron in order, its weights followed by its bias, i.e.
 * `[w0_0 .. w0_{n-1}, b0, w1_0 .. w1_{n-1}, b1, ...]`.
 */
class Layer {
private:
    std::vector<Neuron> neurons;
    size_t numInputs;
    std::function<double(double)> activationFunction;
    std::function<double(double)> activationDerivative;

public:
    /**
     * @brief Builds a layer whose activation derivative is resolved automatically.
     *
     * If @p activationFunc is exactly ActivationFunctions::sigmoid, relu or
     * tanh, the analytic derivative is used. For any other callable (e.g. a
     * lambda) a central finite difference (h = 1e-6) is used, which is slower
     * and less precise; pass an explicit derivative with the other constructor
     * to avoid that.
     *
     * @param num_neurons Number of neurons (outputs); must be >= 0.
     * @param num_inputs Inputs per neuron; must be >= 0.
     * @param activationFunc Scalar activation applied to every neuron.
     * @throws std::invalid_argument on negative sizes or an empty activationFunc.
     */
    Layer(int num_neurons, int num_inputs, std::function<double(double)> activationFunc);

    /**
     * @brief Builds a layer with an explicit activation derivative.
     * @param num_neurons Number of neurons; must be >= 0.
     * @param num_inputs Inputs per neuron; must be >= 0.
     * @param activationFunc Scalar activation f(z).
     * @param derivative Derivative f'(z), evaluated at the pre-activation z.
     * @throws std::invalid_argument on negative sizes or empty callables.
     */
    Layer(int num_neurons, int num_inputs, std::function<double(double)> activationFunc,
          std::function<double(double)> derivative);

    /// Number of neurons (= output size).
    size_t size() const noexcept { return neurons.size(); }

    /// Number of inputs each neuron expects.
    size_t inputSize() const noexcept { return numInputs; }

    /// Total number of trainable parameters: size() * (inputSize() + 1).
    size_t parameterCount() const noexcept { return neurons.size() * (numInputs + 1); }

    /**
     * @brief Forward pass.
     *
     * Neurons are evaluated in parallel when the library is built with OpenMP
     * and the layer is large (>= 256 neurons); otherwise serially.
     * @param inputs Input vector; size must equal inputSize().
     * @return One activated output per neuron. Complexity O(size() * inputSize()).
     * @throws std::invalid_argument if inputs.size() != inputSize().
     */
    std::vector<double> forward(const std::vector<double>& inputs) const;

    /**
     * @brief Forward pass that also reports the pre-activation values.
     * @param inputs Input vector; size must equal inputSize().
     * @param preActivations Output: resized to size() and filled with z = w.x + b.
     * @return The activated outputs f(z).
     * @throws std::invalid_argument if inputs.size() != inputSize().
     */
    std::vector<double> forwardTrain(const std::vector<double>& inputs, std::vector<double>& preActivations) const;

    /**
     * @brief Back-propagates a gradient through this layer.
     *
     * @param inputs The same input that was given to forwardTrain().
     * @param preActivations The z values reported by that forwardTrain() call.
     * @param outputGradient dL/d(output) for each neuron (size == size()).
     * @param parameterGradient Output: resized to parameterCount() and filled with
     *        dL/d(parameter) in the layout described in the class comment.
     * @return dL/d(inputs), size inputSize(), to hand to the previous layer.
     * @throws std::invalid_argument if any vector has the wrong size.
     */
    std::vector<double> backward(const std::vector<double>& inputs,
                                 const std::vector<double>& preActivations,
                                 const std::vector<double>& outputGradient,
                                 std::vector<double>& parameterGradient) const;

    /// Copies all weights and biases into one flat vector (layout in class comment).
    std::vector<double> parameters() const;

    /**
     * @brief Overwrites all weights and biases from a flat vector.
     * @param params Must have exactly parameterCount() entries.
     * @throws std::invalid_argument on size mismatch.
     */
    void setParameters(const std::vector<double>& params);
};

#endif // NEURALNET_LAYER_H
