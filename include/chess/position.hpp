#pragma once

#include <cstdint>
#include<array>
#include<cstddef>
#include "chess/move.hpp"

namespace chess {

enum class Piece : std::uint8_t {
    empty = 0,

    white_pawn,
    white_knight,
    white_bishop,
    white_rook,
    white_queen,
    white_king,

    black_pawn,
    black_knight,
    black_bishop,
    black_rook,
    black_queen,
    black_king
};

struct PieceSquare {
    Piece piece;
    std::uint8_t square;
};

struct MoveChanges {
    std::array<PieceSquare, 2> removed{};
    std::array<PieceSquare, 2> added{};
    std::size_t removed_count = 0;
    std::size_t added_count = 0;
};



struct UndoState{
    Piece moved;
    Piece captured;
    MoveChanges changes{};
};

class Position{
    public:
        Position() = default;

        explicit Position(const std::array<Piece, 64>& board)
            : board_(board) {}
        
        [[nodiscard]] Piece piece_at(std::uint8_t square) const{
            return board_[square];
        }
        [[nodiscard]] UndoState make_move(const Move& move);
        void unmake_move(const Move& move, const UndoState& undo);
    private:
        std::array<Piece,64> board_{};
};

}  // namespace chess