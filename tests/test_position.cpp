#include "chess/position.hpp"
#include "chess/fen.hpp"
#include <array>

int main() {
    using namespace chess;

    std::array<Piece, 64> board{};
    board[26] = Piece::white_bishop;  // c4
    board[53] = Piece::black_pawn;    // f7

    Position pos{board};
    const Move move{26, 53};
    const UndoState undo = pos.make_move(move);

    if (pos.piece_at(26) != Piece::empty ||
    pos.piece_at(53) != Piece::white_bishop) {
    return 1;
    }

    pos.unmake_move(move, undo);

    if (pos.piece_at(26) != Piece::white_bishop ||
        pos.piece_at(53) != Piece::black_pawn) {
        return 1;
    }
    // Black pawn on b2 captures the white bishop on a1 and promotes to a rook.
    std::array<Piece, 64> promotion_board{};
    promotion_board[9] = Piece::black_pawn;
    promotion_board[0] = Piece::white_bishop;

    Position promotion_pos{promotion_board};
    const Move promotion{9, 0, MoveKind::promotion, PromotionPiece::rook};
    const UndoState promotion_undo = promotion_pos.make_move(promotion);

    if (promotion_pos.piece_at(9) != Piece::empty ||
        promotion_pos.piece_at(0) != Piece::black_rook) {
        return 1;
    }

    promotion_pos.unmake_move(promotion, promotion_undo);

    if (promotion_pos.piece_at(9) != Piece::black_pawn ||
        promotion_pos.piece_at(0) != Piece::white_bishop) {
        return 1;
    }

    // White plays e5xd6 en passant, capturing the black pawn on d5.
    std::array<Piece, 64> ep_board{};
    ep_board[36] = Piece::white_pawn;  // e5
    ep_board[35] = Piece::black_pawn;  // d5

    Position ep_pos{ep_board};
    const Move ep_move{36, 43, MoveKind::en_passant};
    const UndoState ep_undo = ep_pos.make_move(ep_move);

    if (ep_pos.piece_at(36) != Piece::empty ||
        ep_pos.piece_at(35) != Piece::empty ||
        ep_pos.piece_at(43) != Piece::white_pawn) {
        return 1;
    }

    ep_pos.unmake_move(ep_move, ep_undo);

    if (ep_pos.piece_at(36) != Piece::white_pawn ||
        ep_pos.piece_at(35) != Piece::black_pawn ||
        ep_pos.piece_at(43) != Piece::empty) {
        return 1;
    }


    struct CastleCase {
    Move king_move;
    int rook_from;
    int rook_to;
    Piece king;
    Piece rook;
        };

    const std::array<CastleCase, 4> castles{{
        {{4, 6, MoveKind::castling},   7,  5, Piece::white_king, Piece::white_rook},
        {{4, 2, MoveKind::castling},   0,  3, Piece::white_king, Piece::white_rook},
        {{60, 62, MoveKind::castling}, 63, 61, Piece::black_king, Piece::black_rook},
        {{60, 58, MoveKind::castling}, 56, 59, Piece::black_king, Piece::black_rook},
    }};

    for (const auto& c : castles) {
        std::array<Piece, 64> start{};
        start[c.king_move.from] = c.king;
        start[c.rook_from] = c.rook;
        Position castle_pos{start};

        const UndoState undo_castle = castle_pos.make_move(c.king_move);

        if (castle_pos.piece_at(c.king_move.from) != Piece::empty ||
            castle_pos.piece_at(c.rook_from)      != Piece::empty ||
            castle_pos.piece_at(c.king_move.to)   != c.king ||
            castle_pos.piece_at(c.rook_to)        != c.rook) {
            return 1;
        }

        castle_pos.unmake_move(c.king_move, undo_castle);

        for (int sq = 0; sq < 64; ++sq) {
            if (castle_pos.piece_at(sq) != start[sq]) {
                return 1;
                }
            }
    }
    const auto parsed = chess::parse_piece_placement("4k3/5p2/8/8/8/8/8/4K1N1");
    if (!parsed ||
        parsed->piece_at(60) != chess::Piece::black_king ||
        parsed->piece_at(53) != chess::Piece::black_pawn ||
        parsed->piece_at(4)  != chess::Piece::white_king ||
        parsed->piece_at(6)  != chess::Piece::white_knight) {
        return 1;
    }

    if (chess::parse_piece_placement("8p/8/8/8/8/8/8/8")) return 1;  // Piece past h8
    if (chess::parse_piece_placement("7/8/8/8/8/8/8/8")) return 1;   // Short first rank
    if (chess::parse_piece_placement("8/8/8/8/8/8/8/8/8")) return 1; // Ninth rank

    return 0;

}