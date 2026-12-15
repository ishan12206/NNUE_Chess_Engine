#include "chess/fen.hpp"
#include "nnue/position_features.hpp"
#include "nnue/trainer.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <span>

#include<algorithm>
using chess::Move;
using chess::MoveKind;

constexpr std::array<Move, 20> opening{{
    {12, 28}, {52, 36},                     // e4 e5
    {6, 21},  {57, 42},                     // Nf3 Nc6
    {5, 33},  {48, 40},                     // Bb5 a6
    {33, 42}, {51, 42},                     // Bxc6 dxc6
    {4, 6, MoveKind::castling}, {61, 43},   // O-O Bd6
    {11, 27}, {36, 27},                     // d4 exd4
    {3, 27},  {59, 45},                     // Qxd4 Qf6
    {27, 45}, {62, 45},                     // Qxf6 Nxf6
    {28, 36}, {43, 36},                     // e5 Bxe5
    {21, 36}, {60, 62, MoveKind::castling}  // Nxe5 O-O
}};

nnue::Accumulator refresh_position(const nnue::Evaluator& eval,
                                   const chess::Position& pos) {
    const auto active = nnue::active_features(pos);
    return eval.refresh(std::span{active.indices}.first(active.count));
}

std::int64_t replay_once(chess::Position pos,
                         const nnue::Evaluator& eval,
                         nnue::Accumulator acc,
                         bool incremental) {
    std::int64_t checksum = 0;

    for (const Move& move : opening) {
        const auto undo = pos.make_move(move);

        if (incremental) {
            nnue::apply_changes(eval, acc, undo.changes,
                                nnue::UpdateDirection::forward);
        } else {
            acc = refresh_position(eval, pos);
        }

        checksum += eval.score(acc);
    }

    return checksum;
}


int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: nnue_bench <weights.nnue>\n";
        return 1;
    }

    nnue::TrainingWeights weights{};
    if (!nnue::load_weights(weights, argv[1])) {
        std::cerr << "Could not load " << argv[1] << '\n';
        return 1;
    }

    nnue::Evaluator eval{};
    nnue::quantize_weights(weights, eval);

    const auto start = chess::parse_piece_placement(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    );
    if (!start) {
        std::cerr << "Invalid starting position\n";
        return 1;
    }

    const auto initial_acc = refresh_position(eval, *start);

    // Verify every position before timing. A checksum alone could hide errors.
    auto pos = *start;
    auto acc = initial_acc;

    for (std::size_t i = 0; i < opening.size(); ++i) {
        const auto undo = pos.make_move(opening[i]);
        nnue::apply_changes(eval, acc, undo.changes,
                            nnue::UpdateDirection::forward);

        if (acc != refresh_position(eval, pos)) {
            std::cerr << "Accumulator mismatch at ply " << i + 1 << '\n';
            return 1;
        }
    }

    constexpr int repetitions = 2000;
    constexpr int trials = 11;
    constexpr auto moves_per_trial = repetitions * opening.size();

    struct Result {
        double ns_per_move;
        std::uint64_t checksum;
    };

    auto measure = [&](bool incremental) -> Result {
        std::uint64_t checksum = 0;
        const auto begin = std::chrono::steady_clock::now();

        for (int r = 0; r < repetitions; ++r) {
            checksum += static_cast<std::uint64_t>(
                replay_once(*start, eval, initial_acc, incremental)
            );
        }

        const auto end = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(end - begin).count();
        return {ns / moves_per_trial, checksum};
    };

    // One untimed-for-reporting batch per path warms up the workload.
    const auto warm_full = measure(false);
    const auto warm_incremental = measure(true);
    if (warm_full.checksum != warm_incremental.checksum) {
        std::cerr << "Warm-up checksum mismatch\n";
        return 1;
    }

    std::array<double, trials> full_times{};
    std::array<double, trials> incremental_times{};

    for (int t = 0; t < trials; ++t) {
        // Alternate which path runs first to reduce ordering bias.
        const bool incremental_first = (t % 2 != 0);
        const auto first = measure(incremental_first);
        const auto second = measure(!incremental_first);

        if (first.checksum != second.checksum) {
            std::cerr << "Checksum mismatch in trial " << t + 1 << '\n';
            return 1;
        }

        full_times[t] = incremental_first ? second.ns_per_move : first.ns_per_move;
        incremental_times[t] = incremental_first ? first.ns_per_move : second.ns_per_move;
    }

    std::sort(full_times.begin(), full_times.end());
    std::sort(incremental_times.begin(), incremental_times.end());

    const double full_ns = full_times[trials / 2];
    const double incremental_ns = incremental_times[trials / 2];

    std::cout << "Verified " << opening.size() << " plies\n"
              << "Moves per trial: " << moves_per_trial << '\n'
              << "Full refresh: " << full_ns << " ns/move\n"
              << "Incremental:  " << incremental_ns << " ns/move\n"
              << "Speedup:      " << full_ns / incremental_ns << "x\n"
              << "Checksum:     " << warm_full.checksum << '\n';
}