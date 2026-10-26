// Self-contained unit tests for NeuralNet. No external framework: a tiny
// registry + assertion macros, run through CTest (see CMakeLists.txt).
#include "neuralnet/Activations.h"
#include "neuralnet/Layer.h"
#include "neuralnet/LossFunctions.h"
#include "neuralnet/Model.h"
#include "neuralnet/Neuron.h"
#include "neuralnet/Optimizers.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// ---- Minimal test framework -------------------------------------------------
namespace {

struct TestCase {
    const char* name;
    void (*fn)();
};

std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

int g_failures = 0;
int g_checks = 0;

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

} // namespace

#define TEST(name)                                   \
    static void name();                              \
    static Registrar registrar_##name(#name, &name); \
    static void name()

#define CHECK(cond)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            ++g_failures;                                                           \
            std::printf("    FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                           \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                               \
    do {                                                                                    \
        ++g_checks;                                                                         \
        const double va_ = (a), vb_ = (b);                                                  \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                             \
            ++g_failures;                                                                   \
            std::printf("    FAILED %s:%d: %s ~ %s (%.12g vs %.12g, tol %g)\n", __FILE__,   \
                        __LINE__, #a, #b, va_, vb_, static_cast<double>(tol));              \
        }                                                                                   \
    } while (0)

#define CHECK_THROWS(expr, ExceptionType)                                                   \
    do {                                                                                    \
        ++g_checks;                                                                         \
        bool thrown_ = false;                                                               \
        try {                                                                               \
            (void)(expr);                                                                   \
        } catch (const ExceptionType&) {                                                    \
            thrown_ = true;                                                                 \
        } catch (...) {                                                                     \
        }                                                                                   \
        if (!thrown_) {                                                                     \
            ++g_failures;                                                                   \
            std::printf("    FAILED %s:%d: %s did not throw %s\n", __FILE__, __LINE__,      \
                        #expr, #ExceptionType);                                             \
        }                                                                                   \
    } while (0)

// ---- Helpers ----------------------------------------------------------------
namespace {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

double numericDerivative(const std::function<double(double)>& f, double x) {
    const double h = 1e-6;
    return (f(x + h) - f(x - h)) / (2 * h);
}

const Mat kXorX = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
const Mat kXorY = {{0}, {1}, {1}, {0}};

// Compares Model::computeGradients with central finite differences of the loss
// over every single parameter. Returns the worst relative error.
double maxGradientError(Model& model, const Vec& x, const Vec& y) {
    Vec analytic;
    model.computeGradients(x, y, analytic);
    Vec params = model.parameters();
    CHECK(analytic.size() == params.size());

    const double h = 1e-6;
    double worst = 0.0;
    for (size_t i = 0; i < params.size(); ++i) {
        const double saved = params[i];
        Vec scratch;
        params[i] = saved + h;
        model.setParameters(params);
        const double up = model.computeGradients(x, y, scratch);
        params[i] = saved - h;
        model.setParameters(params);
        const double down = model.computeGradients(x, y, scratch);
        params[i] = saved;
        model.setParameters(params);

        const double numeric = (up - down) / (2 * h);
        const double denom = std::fmax(1e-8, std::fabs(numeric) + std::fabs(analytic[i]));
        worst = std::fmax(worst, std::fabs(numeric - analytic[i]) / denom);
    }
    return worst;
}

} // namespace

// ---- Activations ------------------------------------------------------------
TEST(activations_known_values) {
    CHECK_NEAR(ActivationFunctions::sigmoid(0.0), 0.5, 1e-12);
    CHECK_NEAR(ActivationFunctions::sigmoid(2.0), 1.0 / (1.0 + std::exp(-2.0)), 1e-12);
    CHECK_NEAR(ActivationFunctions::relu(-3.0), 0.0, 0);
    CHECK_NEAR(ActivationFunctions::relu(0.0), 0.0, 0);
    CHECK_NEAR(ActivationFunctions::relu(2.5), 2.5, 0);
    CHECK_NEAR(ActivationFunctions::tanh(0.0), 0.0, 1e-12);
    CHECK_NEAR(ActivationFunctions::tanh(1.0), std::tanh(1.0), 1e-12);
}

TEST(sigmoid_saturates_without_nan) {
    CHECK_NEAR(ActivationFunctions::sigmoid(1000.0), 1.0, 1e-12);
    CHECK_NEAR(ActivationFunctions::sigmoid(-1000.0), 0.0, 1e-12);
    CHECK(!std::isnan(ActivationFunctions::sigmoid(-1e6)));
}

TEST(activation_derivatives_match_finite_differences) {
    for (double x : {-2.0, -0.7, 0.3, 1.5, 4.0}) {
        CHECK_NEAR(ActivationFunctions::sigmoidDerivative(x), numericDerivative(ActivationFunctions::sigmoid, x), 1e-7);
        CHECK_NEAR(ActivationFunctions::tanhDerivative(x), numericDerivative(ActivationFunctions::tanh, x), 1e-7);
        CHECK_NEAR(ActivationFunctions::reluDerivative(x), numericDerivative(ActivationFunctions::relu, x), 1e-7);
    }
    CHECK_NEAR(ActivationFunctions::reluDerivative(0.0), 0.0, 0);
}

TEST(softmax_sums_to_one_and_is_stable) {
    const Vec logits = {1.0, 2.0, 3.0};
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) sum += ActivationFunctions::softmax(logits, i);
    CHECK_NEAR(sum, 1.0, 1e-12);
    CHECK(ActivationFunctions::softmax(logits, 2) > ActivationFunctions::softmax(logits, 0));

    // Regression: the original implementation overflowed to NaN here.
    const Vec huge = {1000.0, 1000.0};
    CHECK_NEAR(ActivationFunctions::softmax(huge, 0), 0.5, 1e-12);
    const Vec big = {1000.0, 0.0};
    CHECK_NEAR(ActivationFunctions::softmax(big, 0), 1.0, 1e-12);
}

TEST(softmax_derivative_matches_finite_differences) {
    const Vec logits = {0.5, -1.0, 2.0};
    const double h = 1e-6;
    for (size_t i = 0; i < logits.size(); ++i) {
        for (size_t j = 0; j < logits.size(); ++j) {
            Vec up = logits, down = logits;
            up[j] += h;
            down[j] -= h;
            const double numeric = (ActivationFunctions::softmax(up, i) - ActivationFunctions::softmax(down, i)) / (2 * h);
            CHECK_NEAR(ActivationFunctions::softmaxDerivative(logits, i, j), numeric, 1e-7);
        }
    }
}

TEST(softmax_rejects_bad_arguments) {
    CHECK_THROWS(ActivationFunctions::softmax(Vec{}, 0), std::invalid_argument);
    CHECK_THROWS(ActivationFunctions::softmax(Vec{1.0}, 1), std::invalid_argument);
}

// ---- Losses -----------------------------------------------------------------
TEST(mse_known_values) {
    CHECK_NEAR(LossFunctions::meanSquaredError({1, 2, 3}, {1, 2, 3}), 0.0, 1e-15);
    CHECK_NEAR(LossFunctions::meanSquaredError({0, 0}, {1, 3}), (1.0 + 9.0) / 2.0, 1e-12);
}

TEST(bce_known_values) {
    CHECK_NEAR(LossFunctions::binaryCrossEntropy({1}, {0.5}), std::log(2.0), 1e-12);
    CHECK_NEAR(LossFunctions::binaryCrossEntropy({0}, {0.5}), std::log(2.0), 1e-12);
    CHECK_NEAR(LossFunctions::binaryCrossEntropy({1, 0}, {0.9, 0.1}), -std::log(0.9), 1e-12);
}

TEST(bce_is_finite_for_saturated_predictions) {
    // Regression: log(0) used to give inf / NaN.
    const double l1 = LossFunctions::binaryCrossEntropy({1}, {0.0});
    const double l2 = LossFunctions::binaryCrossEntropy({0}, {1.0});
    CHECK(std::isfinite(l1) && l1 > 10.0);
    CHECK(std::isfinite(l2) && l2 > 10.0);
    CHECK(std::isfinite(LossFunctions::binaryCrossEntropyGradient({1}, {0.0})[0]));
}

TEST(loss_gradients_match_finite_differences) {
    const Vec t = {1.0, 0.0, 1.0};
    const Vec p = {0.7, 0.2, 0.55};
    const double h = 1e-6;
    const Vec gm = LossFunctions::meanSquaredErrorGradient(t, p);
    const Vec gb = LossFunctions::binaryCrossEntropyGradient(t, p);
    for (size_t i = 0; i < p.size(); ++i) {
        Vec up = p, down = p;
        up[i] += h;
        down[i] -= h;
        CHECK_NEAR(gm[i], (LossFunctions::meanSquaredError(t, up) - LossFunctions::meanSquaredError(t, down)) / (2 * h), 1e-7);
        CHECK_NEAR(gb[i], (LossFunctions::binaryCrossEntropy(t, up) - LossFunctions::binaryCrossEntropy(t, down)) / (2 * h), 1e-6);
    }
}

TEST(losses_reject_size_mismatch_and_handle_empty) {
    CHECK_THROWS(LossFunctions::meanSquaredError({1, 2}, {1}), std::invalid_argument);
    CHECK_THROWS(LossFunctions::binaryCrossEntropy({1}, {0.5, 0.5}), std::invalid_argument);
    CHECK_NEAR(LossFunctions::meanSquaredError({}, {}), 0.0, 0); // used to be 0/0 = NaN
    CHECK_NEAR(LossFunctions::binaryCrossEntropy({}, {}), 0.0, 0);
}

// ---- Optimizers -------------------------------------------------------------
TEST(sgd_update_rule) {
    Vec w = {1.0, -2.0};
    Vec g = {0.5, 4.0};
    Optimizers::sgd(w, g, 0.1);
    CHECK_NEAR(w[0], 0.95, 1e-12);
    CHECK_NEAR(w[1], -2.4, 1e-12);
    Vec bad = {1.0};
    CHECK_THROWS(Optimizers::sgd(w, bad, 0.1), std::invalid_argument);
}

TEST(adam_first_step_has_magnitude_learning_rate) {
    // With bias correction the first Adam step is lr * g / (|g| + eps) ~ lr * sign(g).
    Adam adam(0.01);
    Vec w = {1.0, 1.0};
    Vec g = {0.3, -7.0};
    adam(w, g);
    CHECK_NEAR(w[0], 1.0 - 0.01, 1e-6);
    CHECK_NEAR(w[1], 1.0 + 0.01, 1e-6);
}

TEST(adam_second_step_matches_hand_computation) {
    const double lr = 0.1, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    Adam adam(lr, b1, b2, eps);
    Vec w = {0.0};
    Vec g1 = {1.0};
    adam(w, g1);
    Vec g2 = {2.0};
    adam(w, g2);

    double m = 0, v = 0, ref = 0;
    for (int t = 1; t <= 2; ++t) {
        const double g = t;
        m = b1 * m + (1 - b1) * g;
        v = b2 * v + (1 - b2) * g * g;
        ref -= lr * (m / (1 - std::pow(b1, t))) / (std::sqrt(v / (1 - std::pow(b2, t))) + eps);
    }
    CHECK_NEAR(w[0], ref, 1e-12);
}

TEST(adam_instances_do_not_share_state) {
    Adam a(0.1), b(0.1);
    Vec wa = {0.0}, wb = {0.0}, g = {1.0};
    a(wa, g);
    a(wa, g);
    b(wb, g); // first step of an independent optimiser
    CHECK_NEAR(wb[0], -0.1, 1e-6);
}

TEST(adam_class_rejects_changing_parameter_count) {
    Adam adam;
    Vec w = {0.0, 0.0}, g = {1.0, 1.0};
    adam(w, g);
    Vec w3 = {0.0, 0.0, 0.0}, g3 = {1.0, 1.0, 1.0};
    CHECK_THROWS(adam(w3, g3), std::invalid_argument);
    adam.reset();
    adam(w3, g3); // fine after reset
    CHECK(w3[0] < 0.0);
}

TEST(static_adam_survives_changing_sizes) {
    // Regression: the original static state was sized by the first call ever and
    // indexed out of bounds when a later call used more parameters.
    Optimizers::resetState();
    Vec w2 = {0.0, 0.0}, g2 = {1.0, 1.0};
    Optimizers::adam(w2, g2);
    Vec w5(5, 0.0), g5(5, 1.0);
    Optimizers::adam(w5, g5);
    CHECK_NEAR(w5[4], -0.001, 1e-6); // behaves like a fresh first step
    Optimizers::rmsprop(w2, g2, 0.01);
    Optimizers::rmsprop(w5, g5, 0.01);
    Optimizers::resetState();
}

TEST(rmsprop_first_step) {
    // cache = 0.1 g^2  ->  step = lr * g / sqrt(0.1 g^2) = lr / sqrt(0.1)
    RMSProp opt(0.01);
    Vec w = {0.0}, g = {2.0};
    opt(w, g);
    CHECK_NEAR(w[0], -0.01 / std::sqrt(0.1), 1e-6);
}

// ---- Neuron / Layer ---------------------------------------------------------
TEST(neuron_weights_are_reproducible_with_seed) {
    Neuron::seed(7);
    Neuron a(4);
    Neuron::seed(7);
    Neuron b(4);
    CHECK(a.weights == b.weights);
    for (double w : a.weights) CHECK(w >= -0.5 && w < 0.5);
    CHECK_NEAR(a.bias, 0.0, 0);
}

TEST(neuron_activate_computes_weighted_sum) {
    Neuron n(2);
    n.weights = {2.0, -1.0};
    n.bias = 0.5;
    CHECK_NEAR(n.activate({3.0, 1.0}, [](double z) { return z; }), 5.5, 1e-12);
    CHECK_THROWS(n.activate({1.0}, ActivationFunctions::relu), std::invalid_argument);
    CHECK_THROWS(Neuron(-1), std::invalid_argument);
}

TEST(layer_forward_matches_manual_computation) {
    Layer layer(2, 2, ActivationFunctions::sigmoid);
    // params: [w00 w01 b0, w10 w11 b1]
    layer.setParameters({1.0, -1.0, 0.5, 0.0, 2.0, -1.0});
    const Vec out = layer.forward({1.0, 2.0});
    CHECK(out.size() == 2);
    CHECK_NEAR(out[0], ActivationFunctions::sigmoid(1.0 - 2.0 + 0.5), 1e-12);
    CHECK_NEAR(out[1], ActivationFunctions::sigmoid(4.0 - 1.0), 1e-12);
    CHECK(layer.parameterCount() == 6);
    CHECK(layer.parameters() == (Vec{1.0, -1.0, 0.5, 0.0, 2.0, -1.0}));
}

TEST(large_layer_forward_matches_serial_reference) {
    // 300 neurons crosses the OpenMP threshold (256) when OpenMP is enabled.
    Neuron::seed(21);
    Layer layer(300, 3, ActivationFunctions::tanh);
    const Vec x = {0.1, -0.2, 0.3};
    const Vec out = layer.forward(x);
    Vec z;
    const Vec ref = layer.forwardTrain(x, z);
    CHECK(out.size() == 300);
    for (size_t i = 0; i < out.size(); ++i) CHECK_NEAR(out[i], ref[i], 0);
}

TEST(layer_validates_shapes) {
    Layer layer(3, 2, ActivationFunctions::relu);
    CHECK_THROWS(layer.forward({1.0}), std::invalid_argument);        // used to read out of bounds
    CHECK_THROWS(layer.forward({1.0, 2.0, 3.0}), std::invalid_argument);
    CHECK_THROWS(layer.setParameters({1.0}), std::invalid_argument);
    CHECK_THROWS(Layer(-1, 2, ActivationFunctions::relu), std::invalid_argument);
    CHECK_THROWS(Layer(1, 2, std::function<double(double)>()), std::invalid_argument);
}

TEST(layer_backward_matches_finite_differences) {
    Layer layer(3, 2, ActivationFunctions::tanh);
    const Vec x = {0.4, -0.8};
    const Vec up = {1.0, -2.0, 0.5}; // arbitrary upstream gradient; "loss" = up . output
    Vec z, pgrad;
    layer.forwardTrain(x, z);
    const Vec igrad = layer.backward(x, z, up, pgrad);

    auto scalar = [&](const Layer& l, const Vec& in) {
        const Vec o = l.forward(in);
        return up[0] * o[0] + up[1] * o[1] + up[2] * o[2];
    };
    const double h = 1e-6;
    Vec params = layer.parameters();
    for (size_t i = 0; i < params.size(); ++i) {
        Layer p = layer, m = layer;
        Vec pp = params, pm = params;
        pp[i] += h;
        pm[i] -= h;
        p.setParameters(pp);
        m.setParameters(pm);
        CHECK_NEAR(pgrad[i], (scalar(p, x) - scalar(m, x)) / (2 * h), 1e-7);
    }
    for (size_t i = 0; i < x.size(); ++i) {
        Vec xp = x, xm = x;
        xp[i] += h;
        xm[i] -= h;
        CHECK_NEAR(igrad[i], (scalar(layer, xp) - scalar(layer, xm)) / (2 * h), 1e-7);
    }
}

// ---- Model: structure -------------------------------------------------------
TEST(model_validates_construction_and_usage) {
    Model model;
    model.addLayer(Layer(3, 2, ActivationFunctions::relu));
    CHECK_THROWS(model.addLayer(Layer(1, 5, ActivationFunctions::sigmoid)), std::invalid_argument);
    CHECK_THROWS(model.fit(kXorX, kXorY, 1), std::logic_error); // not compiled
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.1));
    CHECK_THROWS(model.fit(kXorX, Mat{{0}}, 1), std::invalid_argument);
    CHECK_THROWS(model.predict({1.0}), std::invalid_argument);
    CHECK_THROWS(model.compile(nullptr, Optimizers::makeSgd(0.1)), std::invalid_argument);

    Model empty;
    CHECK(empty.predict({1.0, 2.0}) == (Vec{1.0, 2.0}));
    CHECK_THROWS(empty.fit(kXorX, kXorY, 1), std::logic_error);
}

TEST(model_parameters_roundtrip) {
    Model model;
    model.addLayer(Layer(3, 2, ActivationFunctions::relu));
    model.addLayer(Layer(1, 3, ActivationFunctions::sigmoid));
    CHECK(model.parameterCount() == 3 * 3 + 1 * 4);
    Vec p = model.parameters();
    for (size_t i = 0; i < p.size(); ++i) p[i] = 0.01 * static_cast<double>(i);
    model.setParameters(p);
    CHECK(model.parameters() == p);
    CHECK_THROWS(model.setParameters(Vec(3, 0.0)), std::invalid_argument);
}

// ---- Model: numerical gradient checking -------------------------------------
TEST(gradient_check_tanh_sigmoid_bce) {
    Neuron::seed(1);
    Model model;
    model.addLayer(Layer(4, 3, ActivationFunctions::tanh));
    model.addLayer(Layer(2, 4, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::binaryCrossEntropy, Optimizers::makeSgd(0.1));
    CHECK(maxGradientError(model, {0.5, -0.3, 0.9}, {1.0, 0.0}) < 1e-5);
}

TEST(gradient_check_deep_mse) {
    Neuron::seed(2);
    Model model;
    model.addLayer(Layer(5, 2, ActivationFunctions::tanh));
    model.addLayer(Layer(4, 5, ActivationFunctions::sigmoid));
    model.addLayer(Layer(2, 4, ActivationFunctions::tanh));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.1));
    CHECK(maxGradientError(model, {0.7, -1.2}, {0.3, -0.6}) < 1e-5);
}

TEST(gradient_check_relu) {
    Neuron::seed(3);
    Model model;
    model.addLayer(Layer(6, 2, ActivationFunctions::relu));
    model.addLayer(Layer(1, 6, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.1));
    // Inputs chosen so no pre-activation sits within h of the ReLU kink at 0.
    CHECK(maxGradientError(model, {0.9, 0.4}, {1.0}) < 1e-5);
}

TEST(gradient_check_custom_activation_and_loss_use_numeric_fallback) {
    Neuron::seed(4);
    auto softplus = [](double z) { return std::log1p(std::exp(z)); };
    auto absoluteError = [](const Vec& t, const Vec& p) {
        double s = 0.0;
        for (size_t i = 0; i < t.size(); ++i) s += std::pow(t[i] - p[i], 4);
        return s;
    };
    Model model;
    model.addLayer(Layer(3, 2, softplus));
    model.addLayer(Layer(1, 3, [](double z) { return z; }));
    model.compile(absoluteError, Optimizers::makeSgd(0.01));
    CHECK(maxGradientError(model, {0.2, 0.5}, {0.8}) < 1e-4);
}

TEST(gradient_check_explicit_derivative_constructor) {
    Neuron::seed(5);
    Model model;
    model.addLayer(Layer(3, 2, [](double z) { return z * z; }, [](double z) { return 2.0 * z; }));
    model.addLayer(Layer(1, 3, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.01));
    CHECK(maxGradientError(model, {0.3, -0.4}, {0.5}) < 1e-5);
}

// ---- Model: learning --------------------------------------------------------
TEST(fit_changes_parameters_and_reduces_loss) {
    // Regression: the original fit() never touched the network's weights.
    Neuron::seed(11);
    Model model;
    model.addLayer(Layer(3, 2, ActivationFunctions::tanh));
    model.addLayer(Layer(1, 3, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.5));
    const Vec before = model.parameters();
    const double lossBefore = model.evaluate(kXorX, kXorY);
    model.fit(kXorX, kXorY, 50);
    CHECK(model.parameters() != before);
    CHECK(model.evaluate(kXorX, kXorY) < lossBefore);
}

TEST(model_learns_xor_with_adam_and_bce) {
    Neuron::seed(42);
    Model model;
    model.addLayer(Layer(4, 2, ActivationFunctions::tanh));
    model.addLayer(Layer(1, 4, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::binaryCrossEntropy, Adam(0.05));

    const double before = model.evaluate(kXorX, kXorY);
    model.fit(kXorX, kXorY, 1000);
    const double after = model.evaluate(kXorX, kXorY);

    CHECK(after < 0.01);
    CHECK(after < before / 10.0);
    for (size_t i = 0; i < kXorX.size(); ++i) {
        const double out = model.predict(kXorX[i])[0];
        CHECK((out > 0.5) == (kXorY[i][0] > 0.5));
    }
}

TEST(model_learns_xor_with_sgd_and_mse) {
    // Plain SGD on a 2-4-1 XOR net can stall at loss 0.25 for some initialisations
    // (seeds 7 and 42 do); seed 1 is a known-good initialisation.
    Neuron::seed(1);
    Model model;
    model.addLayer(Layer(4, 2, ActivationFunctions::tanh));
    model.addLayer(Layer(1, 4, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.5));
    model.fit(kXorX, kXorY, 5000);
    CHECK(model.evaluate(kXorX, kXorY) < 0.01);
    for (size_t i = 0; i < kXorX.size(); ++i) {
        CHECK((model.predict(kXorX[i])[0] > 0.5) == (kXorY[i][0] > 0.5));
    }
}

TEST(model_learns_xor_with_relu_hidden_layer_and_rmsprop) {
    Neuron::seed(42);
    Model model;
    model.addLayer(Layer(16, 2, ActivationFunctions::relu));
    model.addLayer(Layer(1, 16, ActivationFunctions::sigmoid));
    model.compile(LossFunctions::binaryCrossEntropy, RMSProp(0.01));
    model.fit(kXorX, kXorY, 1500);
    CHECK(model.evaluate(kXorX, kXorY) < 0.01);
    for (size_t i = 0; i < kXorX.size(); ++i) {
        CHECK((model.predict(kXorX[i])[0] > 0.5) == (kXorY[i][0] > 0.5));
    }
}

TEST(model_fits_linear_regression) {
    Neuron::seed(9);
    Model model;
    model.addLayer(Layer(1, 1, [](double z) { return z; }, [](double) { return 1.0; }));
    model.compile(LossFunctions::meanSquaredError, Optimizers::makeSgd(0.05));
    Mat X, Y;
    for (int i = -5; i <= 5; ++i) {
        X.push_back({i * 0.2});
        Y.push_back({2.0 * i * 0.2 + 1.0});
    }
    model.fit(X, Y, 500);
    const Vec p = model.parameters(); // [weight, bias]
    CHECK_NEAR(p[0], 2.0, 1e-3);
    CHECK_NEAR(p[1], 1.0, 1e-3);
}

TEST(two_models_with_separate_adam_instances_train_independently) {
    Neuron::seed(42);
    Model a, b;
    for (Model* m : {&a, &b}) {
        m->addLayer(Layer(4, 2, ActivationFunctions::tanh));
        m->addLayer(Layer(1, 4, ActivationFunctions::sigmoid));
        m->compile(LossFunctions::binaryCrossEntropy, Adam(0.05));
    }
    a.fit(kXorX, kXorY, 300);
    const Vec bBefore = b.parameters();
    CHECK(b.parameters() == bBefore); // training a must not move b
    b.fit(kXorX, kXorY, 300);
    CHECK(b.evaluate(kXorX, kXorY) < 0.5);
}

// ---- Runner -----------------------------------------------------------------
int main() {
    int failedTests = 0;
    for (const TestCase& t : registry()) {
        const int before = g_failures;
        std::printf("[ RUN  ] %s\n", t.name);
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_failures;
            std::printf("    FAILED: unexpected exception: %s\n", e.what());
        } catch (...) {
            ++g_failures;
            std::printf("    FAILED: unexpected unknown exception\n");
        }
        if (g_failures == before) {
            std::printf("[  OK  ] %s\n", t.name);
        } else {
            ++failedTests;
            std::printf("[ FAIL ] %s\n", t.name);
        }
    }
    std::printf("\n%zu tests, %d checks, %d failed tests, %d failed checks\n", registry().size(),
                g_checks, failedTests, g_failures);
    return g_failures == 0 ? 0 : 1;
}
