#pragma once

#include <cstdint>

namespace chess {

enum class MoveKind : std::uint8_t {
    normal,
    promotion,
    en_passant,
    castling
};

enum class PromotionPiece : std::uint8_t {
    none,
    knight,
    bishop,
    rook,
    queen
};

// Write struct Move here.
struct Move{
    std::uint8_t from;
    std::uint8_t to;
    MoveKind kind = MoveKind::normal;
    PromotionPiece promotion = PromotionPiece::none;
};

}  // namespace chess