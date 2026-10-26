cmake_minimum_required(VERSION 3.10)
project(NeuralNet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEURALNET_BUILD_EXAMPLES "Build the examples" ON)
option(NEURALNET_BUILD_TESTS "Build the test suite" ON)
option(NEURALNET_WARNINGS "Enable strict compiler warnings" ON)
option(NEURALNET_SANITIZERS "Build with AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
option(NEURALNET_USE_OPENMP "Use OpenMP for large layers when available" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- Library ---------------------------------------------------------------
add_library(neuralnet STATIC
    src/Neuron.cpp
    src/Layer.cpp
    src/Activations.cpp
    src/LossFunctions.cpp
    src/Optimizers.cpp
    src/Model.cpp
)
target_include_directories(neuralnet PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(NEURALNET_WARNINGS)
    if(MSVC)
        target_compile_options(neuralnet PUBLIC /W4)
    else()
        target_compile_options(neuralnet PUBLIC -Wall -Wextra -Wpedantic)
    endif()
endif()

if(NEURALNET_SANITIZERS AND NOT MSVC)
    target_compile_options(neuralnet PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(neuralnet PUBLIC -fsanitize=address,undefined)
endif()

if(NEURALNET_USE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(neuralnet PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

# ---- Example ---------------------------------------------------------------
if(NEURALNET_BUILD_EXAMPLES)
    add_executable(xor_example examples/xor_example.cpp)
    target_link_libraries(xor_example PRIVATE neuralnet)
    add_executable(regression_example examples/regression_example.cpp)
    target_link_libraries(regression_example PRIVATE neuralnet)
endif()

# ---- Tests (CTest) ---------------------------------------------------------
if(NEURALNET_BUILD_TESTS)
    enable_testing()
    add_executable(test_neuralnet tests/test_neuralnet.cpp)
    target_link_libraries(test_neuralnet PRIVATE neuralnet)
    add_test(NAME neuralnet_unit_tests COMMAND test_neuralnet)
    if(NEURALNET_BUILD_EXAMPLES)
        add_test(NAME xor_example_runs COMMAND xor_example)
        set_tests_properties(xor_example_runs PROPERTIES PASS_REGULAR_EXPRESSION "XOR learned: yes")
        add_test(NAME regression_example_runs COMMAND regression_example)
    endif()
endif()
