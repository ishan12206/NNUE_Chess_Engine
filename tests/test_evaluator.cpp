#include "nnue/evaluator.hpp"
#include "nnue/position_features.hpp"
#include <initializer_list>
#include <random>

#include <array>

static bool check_move(const nnue::Evaluator& eval,
                       std::initializer_list<chess::PieceSquare> pieces,
                       chess::Move move) {
    std::array<chess::Piece, 64> board{};
    for (const auto& entry : pieces) {
        board[entry.square] = entry.piece;
    }
    chess::Position pos{board};

    auto refresh_from_board = [&]() {
        const auto active = nnue::active_features(pos);
        return eval.refresh(std::span{active.indices}.first(active.count));
    };

    const auto original = refresh_from_board();
    auto incremental = original;

    const auto undo = pos.make_move(move);
    nnue::apply_changes(eval, incremental, undo.changes,
                        nnue::UpdateDirection::forward);

    if (incremental != refresh_from_board()) {
        return false;
    }

    pos.unmake_move(move, undo);
    nnue::apply_changes(eval, incremental, undo.changes,
                        nnue::UpdateDirection::undo);

    return incremental == original && refresh_from_board() == original;
}

int main() {
    nnue::Evaluator eval{};

    eval.bias[127] = 10;
    eval.weights[70][127] = -4;
    eval.weights[437][127] = 7;

    const std::array<int, 2> active_features{70, 437};

    const auto acc = eval.refresh(active_features);
    if(acc[127] != 13) return 1;

    for(std::size_t j = 0 ; j < acc.size() ; ++j){
        eval.weights[85][j] = static_cast<int>(j) + 1;
    }
    const std::array<int, 1> removed{70};
    const std::array<int, 1> added{85};
    const std::array<int, 2> after_move{85, 437};

    auto incremental = acc;

    eval.update(incremental, removed, added);
    const auto expected = eval.refresh(after_move);
    if (incremental != expected) return 1;

    std::mt19937 rng{42};
    std::uniform_int_distribution<int> weight{-20, 20};
    for (auto& row : eval.weights) {
        for (int& value : row) {
            value = weight(rng);
        }
    }

    using chess::MoveKind;
    using chess::Piece;
    using chess::PromotionPiece;

    // Quiet move: white knight g1-f3.
    if (!check_move(eval, {{Piece::white_knight, 6}}, {6, 21})) return 1;

    // Capture: white bishop c4xf7.
    if (!check_move(eval, {{Piece::white_bishop, 26}, {Piece::black_pawn, 53}},
                    {26, 53})) return 1;

    // Capture-promotion: black pawn b2xa1, promoting to a rook.
    if (!check_move(eval, {{Piece::black_pawn, 9}, {Piece::white_bishop, 0}},
                    {9, 0, MoveKind::promotion, PromotionPiece::rook})) return 1;

    // En passant: white pawn e5xd6, removing the black pawn on d5.
    if (!check_move(eval, {{Piece::white_pawn, 36}, {Piece::black_pawn, 35}},
                    {36, 43, MoveKind::en_passant})) return 1;

    // Castling: black king e8-c8 and rook a8-d8.
    if (!check_move(eval, {{Piece::black_king, 60}, {Piece::black_rook, 56}},
                    {60, 58, MoveKind::castling})) return 1;

    return 0;
}