#include "nnue/trainer.hpp"

#include <array>
#include <cmath>
#include <iostream>

int main() {
    nnue::TrainingWeights net{};
    net.weights[70][0] = 1.0f;
    net.output_weights[0] = 1.0f;

    const std::array<int, 1> active{70};
    const float loss_before = nnue::train_one(net, active, 0.0f, 0.1f);

    auto check = [](const char* name, float actual, float expected) {
        if (std::abs(actual - expected) < 1e-5f) return true;
        std::cerr << name << ": expected " << expected
                  << ", got " << actual << '\n';
        return false;
    };

    if (!check("initial loss",        loss_before,           0.5f)) return 1;
    if (!check("active input weight", net.weights[70][0],    0.9f)) return 1;
    if (!check("hidden bias",         net.hidden_bias[0],   -0.1f)) return 1;
    if (!check("output weight",       net.output_weights[0], 0.9f)) return 1;
    if (!check("output bias",         net.output_bias,      -0.1f)) return 1;
    if (!check("inactive weight",     net.weights[85][0],    0.0f)) return 1;

    // A zero learning rate measures the new loss without changing the weights.
    const float loss_after = nnue::train_one(net, active, 0.0f, 0.0f);
    if (!check("loss after one update", loss_after, 0.1922f)) return 1;

    return 0;
}