# Review report: NeuralNetworkC- (NeuralNet C++ library)

Branch: `claude/quality-review` (5 commits on top of `99f18dc`). Nothing was pushed.

## Summary

The repository as committed could not be built from CMake and, even when its
sources were compiled by hand, **the network could not learn**: `Model::fit`
passed the *output vector* and the *error* to the optimizer, so no weight was
ever changed (the XOR example printed ~0.5 for every input). There was also no
test file although CMake required one, 111 generated MSVC/CMake build files were
committed, and several numerical/safety bugs existed. All of this is fixed
while keeping the public API (existing calls such as
`model.compile(LossFunctions::binaryCrossEntropy, Optimizers::adam)` still
compile). The library now trains with real back-propagation, verified by
numerical gradient checks, and has 37 tests that pass under ASan/UBSan.

## How to run & test (verified commands)

Environment: Ubuntu 24.04, g++ 13.3.0, CMake 3.28.3, OpenMP (libgomp) found.

```bash
# Release
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/NeuralNet/xor_example
ctest --test-dir build --output-on-failure

# Debug + -Wall -Wextra -Wpedantic (default ON) + AddressSanitizer + UBSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DNEURALNET_SANITIZERS=ON
cmake --build build-asan
ctest --test-dir build-asan --output-on-failure

# Without OpenMP
cmake -S . -B build-noomp -DNEURALNET_USE_OPENMP=OFF && cmake --build build-noomp
```

Also run: `valgrind -q --leak-check=full test_neuralnet` (no errors; one
"possibly lost" block is libgomp's worker-thread stack, not library code) and
`clang-tidy` with `bugprone-*,performance-*,clang-analyzer-*` (no findings in
project code).

XOR example output (Release and Debug+ASan identical, fixed seed):

```text
Loss before training: 0.6960
Loss after 1000 epochs: 0.0002
Input: 0.0000, 0.0000 -> Output: 0.0002 (expected 0.0000)
Input: 0.0000, 1.0000 -> Output: 0.9998 (expected 1.0000)
Input: 1.0000, 0.0000 -> Output: 0.9999 (expected 1.0000)
Input: 1.0000, 1.0000 -> Output: 0.0001 (expected 0.0000)
XOR learned: yes
```

## Test results before / after

| | Before | After |
|---|---|---|
| `cmake -S NeuralNet -B build` | **fails**: `No SOURCES given to target: test_neuralnet` (`tests/test_neuralnet.cpp` did not exist) | configures and builds, 0 warnings (GCC, with and without OpenMP, Debug+sanitizers) |
| Existing tests | none | n/a |
| Original `xor_example` (compiled by hand with g++) | outputs 0.50, 0.54, 0.53, 0.57: **not learned**, also warning `-Wunknown-pragmas` | learns XOR |
| CTest | n/a | 3/3 pass (unit tests, XOR example, regression example): 37 tests, 443 checks, 0 failures; also clean under ASan+UBSan |

Mutation/sanity note: the gradient-check tests compare analytic gradients with
central finite differences for every parameter (tolerance 1e-5 relative) across
tanh/sigmoid/ReLU, MSE/BCE, 1-3 layers, custom activations and a custom loss.

## Bugs fixed

1. **Training never updated any weight** (`Model::fit`): there was no
   back-propagation and no link between optimizer and parameters. Implemented
   back-propagation (`Layer::forwardTrain/backward`, activation derivatives,
   loss gradients, flat parameter view). Tests: `fit_changes_parameters_and_reduces_loss`,
   all gradient-check tests, the XOR/regression learning tests.
2. **Optimizer state** (`Optimizers::adam/rmsprop`): `static` vectors sized by
   the very first call; any later call with more weights indexed out of bounds,
   and state/step counter was shared across models and runs. Static functions now
   resize/reset on size change; new per-instance `Adam` / `RMSProp` classes (the
   recommended path); `Optimizers::resetState()`. Tests: `static_adam_survives_changing_sizes`,
   `adam_instances_do_not_share_state`, update-rule tests (hand-computed Adam and RMSProp steps).
3. **Softmax overflow**: `exp(1000)` gave inf/NaN. Now uses max-subtraction. Test:
   `softmax_sums_to_one_and_is_stable`. Also range-checks `index`.
4. **Binary cross-entropy `log(0)`** gave inf/NaN for saturated outputs; predictions
   are clamped to [1e-12, 1-1e-12]. Test: `bce_is_finite_for_saturated_predictions`.
5. **Division by zero** for empty vectors in both losses (0/0 = NaN) now returns 0;
   size mismatch between `y_true` and `y_pred` (out-of-bounds read) now throws
   `std::invalid_argument`.
6. **Out-of-bounds read** in `Neuron::activate` / `Layer::forward` when the input
   was shorter than the weight vector; sizes are now validated (exceptions are
   thrown before the OpenMP region). Test: `layer_validates_shapes`.
7. **Non-reproducible/poor seeding**: `rand() % 100 / 100.0` (never seeded, 100
   distinct values, needs `<cstdlib>`) replaced by a seedable `std::mt19937` with
   uniform [-0.5, 0.5) and `Neuron::seed()`. Test: `neuron_weights_are_reproducible_with_seed`.
8. **OpenMP claims**: README advertised OpenMP, CMake never enabled it (pragma was
   ignored). Now optional via `find_package(OpenMP)`, guarded by `#ifdef _OPENMP`,
   and only used for layers with 256+ neurons (it only slows tiny layers).
   Test: `large_layer_forward_matches_serial_reference`.
9. **Build output committed** (see below) and **missing test target source** (see above).
10. `Model` shape errors (layer sizes not chaining, `fit` before `compile`, X/Y length
    mismatch, empty `std::function`) previously crashed (null `std::function` call);
    they now throw `std::logic_error` / `std::invalid_argument`.

Checked and found fine: sigmoid, tanh, ReLU values; no raw owning pointers or
leaks (valgrind/ASan clean); all classes are value types, so no virtual
destructors are needed; header guards existed but were generic (`LAYER_H`), now
`NEURALNET_*_H`.

## Quality changes

- **Generated build output was tracked**: 111 files under `NeuralNet/build/`
  (`CMakeCache.txt`, `NeuralNet.sln`, `*.vcxproj`, `*.obj`, `*.exe`, `*.pdb`,
  `*.ilk`, `*.tlog`...) were committed. Untracked with `git rm -r --cached`
  (commit `b5ff196`); files remain on disk in the clone, nothing was deleted from
  disk. Added a proper `.gitignore` (build dirs, CMake caches, VS files,
  binaries/objects, editor files). They still exist in git history; history was
  not rewritten.
- CMake: `neuralnet` static library target; examples and tests link to it (old
  setup compiled all sources three times); removed redundant `include/neuralnet`
  include path; `CMAKE_CXX_EXTENSIONS OFF`; default Release build type; options
  for warnings, sanitizers, OpenMP, examples, tests; root `CMakeLists.txt` so
  `cmake -S . -B build` works from the repository root; Spanish comments translated.
- `const`/`noexcept` added where applicable (`Model::predict`, `Layer::forward`,
  `Neuron::activate`, scalar activations); `explicit Neuron(int)`; callable
  parameters passed by `const&` where cheap.
- Documented public additions (all additive): `Layer` explicit-derivative
  constructor, `forwardTrain`, `backward`, `parameters`, `setParameters`,
  `Model::evaluate/computeGradients/parameters/setParameters`, `Adam`, `RMSProp`,
  `Optimizers::makeSgd/resetState`, `*Derivative` and `*Gradient` functions.
- `xor_example` now prints the loss and exits non-zero if XOR is not learned
  (so CTest guards it). Changed its architecture/optimizer (see "Behaviour
  notes"). Added `regression_example`.
- Lines of dead/commented code: none found. Leftover debug prints: none.

### Behaviour notes (please read)

- The bug fix necessarily changes behaviour of `fit` (it now trains). To find
  derivatives without changing the public `Layer(n, in, std::function)` and
  `Model::compile(std::function, std::function)` signatures, the library
  recognises the built-in functions by pointer and otherwise uses finite
  differences. Built-ins are therefore exact and fast; lambdas work but are
  slower/less precise unless an explicit derivative is given.
- The original XOR configuration (2 ReLU hidden units, Adam lr 0.001, 1000
  epochs) now trains correctly but **does not converge** (final loss 0.41,
  outputs 0.47/0.47/0.91/0.16: lr too small, few ReLU units). I changed the
  example to 4 tanh hidden units and `Adam(0.05)`, which gives loss 0.0002.
- Updates are applied per sample on the flattened parameter vector, so static
  `Optimizers::adam` sees one big parameter vector (it did not before; it was
  never actually used on weights).

## Documentation added

- Doxygen comments on every public class, function and constructor in all six
  headers (parameters, returns, throws, preconditions, parameter layout,
  complexity where it matters). The previous `.cpp` comments were moved into the
  headers.
- `README.md` at the repository root (renamed from `NeuralNet/README.MD` with
  `git mv`): summary, features, build for Linux/macOS/Windows, CMake options,
  verified XOR output, usage example (the same code as `xor_example.cpp`), mermaid
  class diagram that matches the code, training-step description, project tree,
  how to run tests, limitations and roadmap. Removed claims that were not true
  (e.g. "GPU", "unit tests" that did not exist, run paths like `./examples/xor_example`).
- No separate `docs/ARCHITECTURE.md`: the project has a single layer and the
  README architecture section covers it.

## Architecture notes

Structure matches the README now: `Model` owns ordered `Layer`s; `Layer` owns
`Neuron`s; loss, activation and optimizer are injected as `std::function`s;
`ActivationFunctions`, `LossFunctions`, `Optimizers` are stateless static
utility classes (except the shared static optimizer state, documented). No
cyclic dependencies. `Neuron.h` includes `Activations.h` without using it
(harmless, kept for source compatibility). Orphaned/half-finished items found:
the build directory and test target (fixed), the OpenMP claim (fixed),
`Activations.cpp`/`Neuron.cpp` were fine. Weights/bias are public members of
`Neuron` (kept, because removing them would break the API).

## Unfinished / TODO items found

No `TODO`/`FIXME` comments exist. Unfinished features implied by the code/docs:
tests (missing), OpenMP (not wired), "GPU acceleration" and "additional
activation functions and optimizers" (README future work), SGD momentum (not
present), serialization (not present), softmax cannot be used as a layer
activation (needs a vector-valued activation).

## Recommended, not done

- Mini-batch training, shuffling and a `fit` that returns/prints per-epoch loss
  (requires changing `fit`'s contract).
- Vector-valued activations/layer-level softmax with categorical cross-entropy
  (needs an interface change in `Layer`).
- Xavier/He initialisation (behaviour change; would help ReLU/XOR convergence).
- SGD with momentum / Nesterov; configurable hyper-parameters for the free
  `Optimizers::adam/rmsprop` (prefer deprecating them in favour of the classes).
- Model serialization (save/load weights).
- Replace `std::function` activations by an enum/strategy to avoid pointer
  matching, and make the tests use a CI workflow (GitHub Actions: Linux,
  macOS, Windows/MSVC, sanitizer job).
- Purge `NeuralNet/build/` from git history (`git filter-repo`) if repository
  size matters; I did not rewrite history.

## Anything I could not verify

- **MSVC / Windows and macOS builds**: only GCC 13 on Linux was available. The
  code uses standard C++17 and the OpenMP pragma is guarded, but MSVC's OpenMP
  (2.0) rejects unsigned loop variables - the loop uses `long long` for that
  reason - and `/W4` warnings were not checked.
- Clang compiler build (only clang-tidy was run).
- Performance claims (OpenMP speed-up) were not benchmarked; the 256-neuron
  threshold is a conservative guess.
- Exact results with other compilers/standard libraries: weight initialisation
  uses `std::mt19937` + `std::uniform_real_distribution`, whose output is not
  guaranteed bit-identical across standard libraries, so the seed-specific
  tests (e.g. SGD seed 1, RMSProp seed 42) could in principle behave
  differently elsewhere. They have large margins on GCC/libstdc++.
