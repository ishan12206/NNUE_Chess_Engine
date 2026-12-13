#include "chess/position.hpp"
#include "nnue/evaluator.hpp"
#include "nnue/position_features.hpp"

#include <array>
#include <iostream>
#include <span>
#include <string_view>

int main() {
    using chess::Move;
    using chess::Piece;

    nnue::Evaluator eval{};
    constexpr std::array material{100, 320, 330, 500, 900, 0};

    for (int color = 0; color < 2; ++color) {
        for (int piece = 0; piece < 6; ++piece) {
            for (int square = 0; square < 64; ++square) {
                const int feature = nnue::feature_index(color, piece, square);
                eval.weights[feature][color] = material[piece];
            }
        }
    }
    eval.output_weights[0] = 1;
    eval.output_weights[1] = -1;

    std::array<Piece, 64> board{};
    board[4]  = Piece::white_king;    // e1
    board[6]  = Piece::white_knight;  // g1
    board[12] = Piece::white_pawn;    // e2
    board[60] = Piece::black_king;    // e8
    board[45] = Piece::black_knight;  // f6
    board[51] = Piece::black_pawn;    // d7
    chess::Position pos{board};

    struct ReplayStep {
        std::string_view label;
        Move move;
        int expected_score;
    };

    constexpr std::array<ReplayStep, 4> game{{
        {"e2e4", {12, 28},   0},
        {"d7d5", {51, 35},   0},
        {"e4d5", {28, 35}, 100},  // White captures the black pawn.
        {"f6d5", {45, 35},   0},  // Black's knight recaptures.
    }};

    auto refresh_from_board = [&]() {
        const auto active = nnue::active_features(pos);
        return eval.refresh(std::span{active.indices}.first(active.count));
    };

    auto acc = refresh_from_board();

    for (const auto& step : game) {
        const auto undo = pos.make_move(step.move);
        nnue::apply_changes(eval, acc, undo.changes,
                            nnue::UpdateDirection::forward);

        if (acc != refresh_from_board()) {
            std::cerr << "Accumulator mismatch after " << step.label << '\n';
            return 1;
        }

        const auto score = eval.score(acc);
        if (score != step.expected_score) {
            std::cerr << step.label << ": expected " << step.expected_score
                      << " cp, got " << score << " cp\n";
            return 1;
        }

        std::cout << step.label << "  " << score << " cp\n";
    }
}