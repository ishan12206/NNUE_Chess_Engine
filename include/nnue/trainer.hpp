#pragma once

#include "nnue/evaluator.hpp"

#include <array>
#include <span>
#include<filesystem>

namespace nnue {

struct TrainingWeights {
    std::array<std::array<float, hidden_size>, feature_count> weights{};
    std::array<float, hidden_size> hidden_bias{};
    std::array<float, hidden_size> output_weights{};
    float output_bias{};
};

float train_one(TrainingWeights& net,
                std::span<const int> active_features,
                float target,
                float learning_rate);

float predict_pawns(const TrainingWeights& net,
    std::span<const int> active_features);

bool save_weights(const TrainingWeights& net, const std::filesystem::path& path);


bool load_weights(TrainingWeights& net, const std::filesystem::path& path);


inline constexpr int weight_scale = 256;
inline constexpr int output_scale = weight_scale * weight_scale;

void quantize_weights(const TrainingWeights& src, Evaluator& dst);

}  // namespace nnue