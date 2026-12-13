#include "nnue/features.hpp"
#include "nnue/position_features.hpp"
using nnue::feature_index;

static_assert(feature_index(0, 0, 0)  == 0);    // White pawn on a1
static_assert(feature_index(0, 1, 6)  == 70);   // White knight on g1
static_assert(feature_index(0, 1, 21) == 85);   // White knight on f3
static_assert(feature_index(0, 5, 63) == 383);  // White king on h8
static_assert(feature_index(1, 0, 0)  == 384);  // Black pawn on a1
static_assert(feature_index(1, 5, 63) == 767);  // Black king on h8

static_assert(nnue::feature_index(chess::Piece::white_knight, 6) == 70);
static_assert(nnue::feature_index(chess::Piece::black_pawn, 53) == 437);

int main() {
    std::array<chess::Piece, 64> board{};
    board[6]  = chess::Piece::white_knight;  // g1
    board[53] = chess::Piece::black_pawn;    // f7

    const chess::Position pos{board};
    const auto active = nnue::active_features(pos);

    if (active.count != 2) return 1;
    if (active.indices[0] != 70) return 1;
    if (active.indices[1] != 437) return 1;

    return 0;
}