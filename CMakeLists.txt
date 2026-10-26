cmake_minimum_required(VERSION 3.10)
project(NeuralNetWorkspace LANGUAGES CXX)

# Convenience entry point so `cmake -S . -B build` works from the repository root.
enable_testing()
add_subdirectory(NeuralNet)
