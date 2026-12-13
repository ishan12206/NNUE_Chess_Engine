#pragma once

namespace nnue {

// White = 0, Black = 1.
// Piece order: pawn, knight, bishop, rook, queen, king.
// Squares run from a1 = 0 to h8 = 63, rank by rank.
constexpr int feature_index(int color, int piece, int square) {
    return color * 384 + piece * 64 + square;
}

}  // namespace nnue