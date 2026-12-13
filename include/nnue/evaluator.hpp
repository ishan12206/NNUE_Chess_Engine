#pragma once

#include <array>
#include <span>
#include <cstdint>

namespace nnue {

inline constexpr int feature_count = 768;
inline constexpr int hidden_size = 128;

using Accumulator = std::array<int, hidden_size>;

struct Evaluator {
    std::array<std::array<int, hidden_size>, feature_count> weights{};
    std::array<int, hidden_size> bias{};
    std::array<int, hidden_size> output_weights{};
    int output_bias{};

    [[nodiscard]] std::int64_t score(const Accumulator& acc) const;

    Accumulator refresh(std::span<const int> active_features) const;

    void update(Accumulator& acc,
                std::span<const int> removed,
                std::span<const int> added) const;
};

}  // namespace nnue