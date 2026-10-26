#ifndef NEURALNET_LOSS_FUNCTIONS_H
#define NEURALNET_LOSS_FUNCTIONS_H

#include <vector>

/**
 * @brief Loss functions and their gradients with respect to the predictions.
 *
 * Every loss is the mean over the output components, so the gradients carry a
 * 1/n factor. All functions throw std::invalid_argument when
 * `y_true.size() != y_pred.size()`, and return 0 for empty vectors.
 */
class LossFunctions {
public:
    /**
     * @brief Binary cross-entropy, mean of -[t log p + (1-t) log(1-p)].
     *
     * Predictions are clamped to [1e-12, 1 - 1e-12] so a saturated sigmoid
     * yields a large finite loss instead of inf / NaN.
     *
     * @param y_true Targets, normally 0 or 1.
     * @param y_pred Predicted probabilities, normally in (0, 1).
     * @return Mean loss. Complexity O(n).
     */
    static double binaryCrossEntropy(const std::vector<double>& y_true, const std::vector<double>& y_pred);

    /**
     * @brief Mean squared error, mean of (t - p)^2.
     * @param y_true Targets.
     * @param y_pred Predictions.
     * @return Mean loss. Complexity O(n).
     */
    static double meanSquaredError(const std::vector<double>& y_true, const std::vector<double>& y_pred);

    /**
     * @brief Gradient of binaryCrossEntropy with respect to y_pred.
     *
     * Uses the same clamping as the loss, so the gradient stays finite.
     * @param y_true Targets.
     * @param y_pred Predicted probabilities.
     * @return Vector g with g[i] = dL/dy_pred[i].
     */
    static std::vector<double> binaryCrossEntropyGradient(const std::vector<double>& y_true, const std::vector<double>& y_pred);

    /**
     * @brief Gradient of meanSquaredError with respect to y_pred: 2 (p - t) / n.
     * @param y_true Targets.
     * @param y_pred Predictions.
     * @return Vector g with g[i] = dL/dy_pred[i].
     */
    static std::vector<double> meanSquaredErrorGradient(const std::vector<double>& y_true, const std::vector<double>& y_pred);
};

#endif // NEURALNET_LOSS_FUNCTIONS_H
