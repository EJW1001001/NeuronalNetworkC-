#ifndef NEURALNET_MODEL_H
#define NEURALNET_MODEL_H

#include <cstddef>
#include <functional>
#include <vector>
#include "neuralnet/Activations.h"
#include "neuralnet/Layer.h"
#include "neuralnet/LossFunctions.h"

/**
 * @brief A feed-forward network: an ordered stack of dense Layers plus a loss and an optimiser.
 *
 * Training is online (one optimiser step per sample) back-propagation. All
 * parameters of all layers are flattened into one vector, in layer order and
 * using the layout documented in Layer, and handed to the optimiser together
 * with the matching gradient vector.
 */
class Model {
public:
    /// Loss signature: `loss(y_true, y_pred) -> scalar`.
    using LossFn = std::function<double(const std::vector<double>&, const std::vector<double>&)>;
    /// Optimiser signature: `optimizer(parameters, gradients)` updates `parameters` in place.
    using OptimizerFn = std::function<void(std::vector<double>&, std::vector<double>&)>;

private:
    std::vector<Layer> layers;
    LossFn lossFunction;
    OptimizerFn optimizer;
    std::function<std::vector<double>(const std::vector<double>&, const std::vector<double>&)> lossGradient;

public:
    /// Creates an empty model with no layers, loss or optimiser.
    Model();

    /**
     * @brief Appends a layer (copied into the model).
     * @param layer Layer whose inputSize() must equal the previous layer's size()
     *        (any size for the first layer).
     * @throws std::invalid_argument if the shapes do not chain.
     */
    void addLayer(const Layer& layer);

    /**
     * @brief Sets the loss and the optimiser.
     *
     * If @p lossFunction is exactly LossFunctions::meanSquaredError or
     * binaryCrossEntropy, the analytic gradient is used. For any other
     * callable the gradient with respect to the prediction is estimated with
     * central finite differences (correct, but slower).
     *
     * @param lossFunction Loss to minimise; must not be empty.
     * @param optimizer Update rule (e.g. an Adam instance or Optimizers::makeSgd(lr)); must not be empty.
     * @throws std::invalid_argument if either argument is empty.
     */
    void compile(LossFn lossFunction, OptimizerFn optimizer);

    /**
     * @brief Trains the network.
     *
     * For every epoch and every sample, in order (no shuffling): forward pass,
     * loss gradient, back-propagation, then one optimiser call on all parameters.
     * Complexity O(epochs * samples * parameters).
     *
     * @param X Input samples; each of size layers.front().inputSize().
     * @param Y Targets, one per sample; each of size layers.back().size().
     * @param epochs Number of passes over the data (>= 0).
     * @throws std::logic_error if the model has no layers or was not compiled.
     * @throws std::invalid_argument if X and Y differ in length or any sample has the wrong size.
     */
    void fit(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& Y, int epochs);

    /**
     * @brief Runs a forward pass.
     * @param input Input vector; with layers present its size must equal the first layer's inputSize().
     * @return The output of the last layer, or @p input itself if the model has no layers.
     * @throws std::invalid_argument on a wrong input size.
     */
    std::vector<double> predict(const std::vector<double>& input) const;

    /**
     * @brief Mean loss over a data set, using the compiled loss.
     * @param X Input samples.
     * @param Y Targets, same length as X.
     * @return Average of loss(Y[i], predict(X[i])); 0 for an empty data set.
     * @throws std::logic_error if not compiled.
     * @throws std::invalid_argument if X and Y differ in length.
     */
    double evaluate(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& Y) const;

    /**
     * @brief Loss and gradient for a single sample, without updating anything.
     *
     * This is the back-propagation core used by fit(); it is public so that
     * gradients can be verified against finite differences.
     *
     * @param x One input sample.
     * @param y Its target.
     * @param gradients Output: dL/dparameters, same layout as parameters().
     * @return The loss for this sample.
     * @throws std::logic_error if the model has no layers or was not compiled.
     * @throws std::invalid_argument on wrong sample sizes.
     */
    double computeGradients(const std::vector<double>& x, const std::vector<double>& y,
                            std::vector<double>& gradients) const;

    /// Total number of trainable parameters over all layers.
    size_t parameterCount() const noexcept;

    /// All parameters flattened in layer order (layout documented in Layer).
    std::vector<double> parameters() const;

    /**
     * @brief Overwrites all parameters from a flat vector.
     * @param params Must have exactly parameterCount() entries.
     * @throws std::invalid_argument on size mismatch.
     */
    void setParameters(const std::vector<double>& params);
};

#endif // NEURALNET_MODEL_H
