# NeuralNet: a small neural-network library in C++17

NeuralNet is a from-scratch feed-forward neural network library written in
modern C++ with no dependencies. You stack fully connected layers, pick an
activation per layer, a loss and an optimiser, and train with back-propagation.
It is a learning/portfolio project: small enough to read in an hour, tested
well enough (including numerical gradient checks) to trust.

## Features

- **Dense layers** with per-layer activation: `sigmoid`, `tanh`, `relu`, any
  lambda (with an optional explicit derivative); `softmax` is available as a
  standalone function.
- **Back-propagation** through any number of layers (online training: one
  optimiser step per sample).
- **Losses:** mean squared error, binary cross-entropy (numerically clamped), or
  any custom `loss(y_true, y_pred)` (gradient estimated by finite differences).
- **Optimisers:** SGD, Adam, RMSProp. `Adam` / `RMSProp` are stateful objects, so
  separate models never share optimiser state.
- **Reproducible:** weight initialisation uses a seeded `std::mt19937`
  (`Neuron::seed`).
- **Tested:** 37 unit tests, no framework needed, run by CTest.
- Optional **OpenMP** parallelism for layers with 256+ neurons.

## Build

Prerequisites: a C++17 compiler (GCC 9+, Clang 10+, MSVC 2019+) and CMake 3.10+.
OpenMP is optional and picked up automatically if present.

### Linux / macOS

```bash
git clone https://github.com/EJW1001001/neuronalnetworkc-.git
cd neuronalnetworkc-
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Windows (Visual Studio / MSVC)

```bat
cmake -S . -B build
cmake --build build --config Release
```

(`cmake -S NeuralNet -B build` also works: the library has its own
`CMakeLists.txt` and can be used as a sub-project.)

CMake options (all `ON`/`OFF`): `NEURALNET_BUILD_EXAMPLES`, `NEURALNET_BUILD_TESTS`,
`NEURALNET_WARNINGS` (default ON, `-Wall -Wextra -Wpedantic` or `/W4`),
`NEURALNET_SANITIZERS` (default OFF, AddressSanitizer + UBSan on GCC/Clang),
`NEURALNET_USE_OPENMP` (default ON).

## Run the examples

```bash
./build/NeuralNet/xor_example          # Windows: build\NeuralNet\Release\xor_example.exe
./build/NeuralNet/regression_example
```

Output of `xor_example` (deterministic, because the seed is fixed):

```text
Loss before training: 0.6960
Loss after 1000 epochs: 0.0002
Input: 0.0000, 0.0000 -> Output: 0.0002 (expected 0.0000)
Input: 0.0000, 1.0000 -> Output: 0.9998 (expected 1.0000)
Input: 1.0000, 0.0000 -> Output: 0.9999 (expected 1.0000)
Input: 1.0000, 1.0000 -> Output: 0.0001 (expected 0.0000)
XOR learned: yes
```

## Usage

This is `NeuralNet/examples/xor_example.cpp` (compiled and run by CTest):

```cpp
#include "neuralnet/Model.h"
#include "neuralnet/Optimizers.h"

Model model;
model.addLayer(Layer(4, 2, ActivationFunctions::tanh));    // 2 inputs -> 4 hidden
model.addLayer(Layer(1, 4, ActivationFunctions::sigmoid)); // 4 -> 1 output
model.compile(LossFunctions::binaryCrossEntropy, Adam(0.05));

std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
std::vector<std::vector<double>> Y = {{0}, {1}, {1}, {0}};
model.fit(X, Y, 1000);                      // 1000 epochs, one update per sample

double loss = model.evaluate(X, Y);         // mean loss over a data set
double p = model.predict({1, 0})[0];        // forward pass -> ~0.9999
```

Other useful calls: `Optimizers::makeSgd(0.1)` for plain SGD, `Neuron::seed(n)`
to change the initial weights, `model.parameters()` / `setParameters()` to read
or restore weights, and `model.computeGradients(x, y, grads)` for gradient
checking. See `examples/regression_example.cpp` for a regression network with a
custom identity output activation. All public classes carry Doxygen comments in
`NeuralNet/include/neuralnet/`.

## Architecture

```mermaid
classDiagram
    class Model {
        -vector~Layer~ layers
        -LossFn lossFunction
        -OptimizerFn optimizer
        +addLayer(Layer)
        +compile(loss, optimizer)
        +fit(X, Y, epochs)
        +predict(x) vector
        +evaluate(X, Y) double
        +computeGradients(x, y, grads) double
    }
    class Layer {
        -vector~Neuron~ neurons
        -function activation
        -function derivative
        +forward(x)
        +forwardTrain(x, z)
        +backward(x, z, dOut, dParams)
    }
    class Neuron {
        +vector~double~ weights
        +double bias
        +activate(x, f)
        +preActivation(x)
        +seed(n)$
    }
    class ActivationFunctions {
        <<static>>
        sigmoid / tanh / relu / softmax
        and their derivatives
    }
    class LossFunctions {
        <<static>>
        meanSquaredError
        binaryCrossEntropy
        and their gradients
    }
    class Optimizers {
        <<static>>
        sgd / adam / rmsprop / makeSgd
    }
    class Adam { +operator()(params, grads) }
    class RMSProp { +operator()(params, grads) }

    Model "1" *-- "1..*" Layer : owns, in order
    Layer "1" *-- "0..*" Neuron : owns
    Layer ..> ActivationFunctions : activation passed in (std::function)
    Model ..> LossFunctions : loss passed in (std::function)
    Model ..> Optimizers : optimizer passed in (std::function)
    Model ..> Adam : optimizer passed in (std::function)
    Model ..> RMSProp : optimizer passed in (std::function)
```

**Training step** (`Model::fit`, per sample): forward through every layer while
recording inputs and pre-activations -> loss and loss gradient on the output ->
`Layer::backward` from the last layer to the first -> concatenate all parameter
gradients -> one call `optimizer(parameters, gradients)` -> write parameters
back. The activation, loss and optimiser are plain `std::function`s; for the
built-in ones the library recognises them and uses analytic derivatives,
otherwise it falls back to finite differences.

```text
.
├── CMakeLists.txt             # root entry point (enable_testing + add_subdirectory)
├── NeuralNet/
│   ├── CMakeLists.txt         # neuralnet static library, examples, tests
│   ├── include/neuralnet/     # Activations.h Layer.h LossFunctions.h Model.h Neuron.h Optimizers.h
│   ├── src/                   # implementations
│   ├── examples/              # xor_example.cpp, regression_example.cpp
│   └── tests/test_neuralnet.cpp
└── REVIEW_REPORT.md           # what was reviewed/fixed and what is left
```

## Run the tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DNEURALNET_SANITIZERS=ON   # sanitizers optional
cmake --build build
ctest --test-dir build --output-on-failure      # or: cd build && ctest --output-on-failure
```

CTest runs `neuralnet_unit_tests` (37 tests: activations and derivatives, loss
values and gradients, optimiser update rules, shape validation, numerical
gradient checking of back-propagation, training XOR with Adam / SGD / RMSProp,
linear regression) plus both examples. You can also run
`build/NeuralNet/test_neuralnet` directly for per-test output.

## Limitations and roadmap

- Dense layers only; no convolution, dropout, batch normalisation or
  regularisation.
- Training is online (batch size 1, no shuffling); no mini-batches.
- Activations are scalar `double(double)`, so softmax cannot be a layer
  activation, and there is no categorical cross-entropy yet.
- Plain SGD has no momentum; Adam/RMSProp hyper-parameters are fixed in the
  static `Optimizers::adam` / `rmsprop` helpers (use the classes to tune them).
- Tiny nets can get stuck: e.g. SGD + MSE on a 2-4-1 XOR network stalls at loss
  0.25 for some seeds, and the original 2-2-1 ReLU network with Adam at lr 0.001 does not solve XOR in 1000
  epochs. Initialisation is plain uniform [-0.5, 0.5), not Xavier/He.
- No model save/load (serialization).
- Roadmap: mini-batches and shuffling, Xavier/He init, softmax + categorical
  cross-entropy layer, SGD momentum, serialization, optional GPU/BLAS backend.
