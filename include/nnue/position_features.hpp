#pragma once
#include <span>
#include "chess/position.hpp"
#include "nnue/features.hpp"
#include "nnue/evaluator.hpp"

#include <array>
#include<cstddef>
#include <cassert>

namespace nnue {
constexpr int feature_index(chess::Piece piece, int square) {
    assert(piece != chess::Piece::empty);
    const int offset = static_cast<int>(piece) - 1;

    return feature_index(offset / 6, offset % 6, square);;
}

enum class UpdateDirection { forward, undo };

inline void apply_changes(const Evaluator& eval,
                          Accumulator& acc,
                          const chess::MoveChanges& changes,
                          UpdateDirection direction) {
    std::array<int, 2> removed{};
    std::array<int, 2> added{};

    for (std::size_t i = 0; i < changes.removed_count; ++i) {
        const auto& entry = changes.removed[i];
        removed[i] = feature_index(entry.piece, entry.square);
    }

    for (std::size_t i = 0; i < changes.added_count; ++i) {
        const auto& entry = changes.added[i];
        added[i] = feature_index(entry.piece, entry.square);
    }

    const auto removed_ids = std::span{removed}.first(changes.removed_count);
    const auto added_ids   = std::span{added}.first(changes.added_count);

    if (direction == UpdateDirection::forward) {
        eval.update(acc, removed_ids, added_ids);
    } else {
        eval.update(acc, added_ids, removed_ids);
    }
}

struct ActiveFeatures {
    std::array<int, 64> indices{};
    std::size_t count = 0;
};

inline ActiveFeatures active_features(const chess::Position& pos) {
    ActiveFeatures result;

    for (int square = 0; square < 64; ++square) {
        const auto piece = pos.piece_at(square);

        // Skip empty squares.
        // Append this piece's feature index and advance count.
        if (piece != chess::Piece::empty) {
            result.indices[result.count] = feature_index(piece, square);
            ++result.count;
        }
    }

    return result;
}


}  // namespace nnue