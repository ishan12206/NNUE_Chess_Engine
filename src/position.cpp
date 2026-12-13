#include "chess/position.hpp"
#include<cassert>
namespace chess {

static Piece promoted_piece(Piece pawn, PromotionPiece choice){
    assert(pawn == Piece::white_pawn || pawn == Piece::black_pawn);
    assert(choice != PromotionPiece::none);

    const int code = static_cast<int>(pawn) + static_cast<int>(choice);
    return static_cast<Piece>(code);
}

static std::uint8_t capture_square(const Move& move) {
    if (move.kind != MoveKind::en_passant) {
        return move.to;
    }

    // The captured pawn is on the source rank and destination file.
    std::uint8_t rank = move.from/8;
    std::uint8_t file = move.to % 8;
    return 8*rank + file;
}

struct RookMove {
    int from;
    int to;
};

static RookMove castling_rook_move(const Move& move) {
    if (move.to > move.from) {
        return {move.to + 1, move.from + 1};
    }

    return {move.to - 2, move.from - 1};
}

UndoState Position::make_move(const Move& move) {
    // 1. Save the source and destination pieces in an UndoState.
    // 2. Move the piece on the board.
    // 3. Return the saved state.
    const auto captured_sq = capture_square(move);
    const Piece moved = piece_at(move.from);
    UndoState undo{moved, piece_at(captured_sq)};

    auto& changes = undo.changes;
    changes.removed[changes.removed_count++] = {moved, move.from};

    if (undo.captured != Piece::empty) {
        changes.removed[changes.removed_count++] = {undo.captured, captured_sq};
    }

    board_[move.from] = Piece::empty;
    board_[captured_sq] = Piece::empty;
    board_[move.to] = (move.kind == MoveKind::promotion)
        ? promoted_piece(moved, move.promotion)
        : moved;

    changes.added[changes.added_count++] = {board_[move.to], move.to};

    if (move.kind == MoveKind::castling) {
        const auto rook = castling_rook_move(move);
        const auto from = static_cast<std::uint8_t>(rook.from);
        const auto to = static_cast<std::uint8_t>(rook.to);
        const Piece rook_piece = board_[from];

        changes.removed[changes.removed_count++] = {rook_piece, from};
        changes.added[changes.added_count++]    = {rook_piece, to};

        board_[to] = rook_piece;
        board_[from] = Piece::empty;
    }

    return undo;
}

void Position::unmake_move(const Move&move, const UndoState& undo){
    const auto captured_sq = capture_square(move);
    board_[move.to] = Piece::empty;
    board_[move.from] = undo.moved;
    board_[captured_sq] = undo.captured;

    if(move.kind == MoveKind :: castling){
        const auto rook = castling_rook_move(move);
        board_[rook.from] = board_[rook.to];
        board_[rook.to] = Piece::empty; 
    }
}

}  // namespace chess