#include "chess/fen.hpp"
#include "nnue/position_features.hpp"
#include "nnue/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <span>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include<string_view>

struct TrainingExample {
    nnue::ActiveFeatures active;
    float target_pawns;
};


int main(int argc, char* argv[]) {
    const bool load_mode =
    argc == 4 && std::string_view{argv[2]} == "--load";

    if (argc != 2 && !load_mode) {
        std::cerr << "Usage: nnue_train <dataset.tsv> [--load <weights.nnue>]\n";
        return 1;
    }

    std::ifstream input{argv[1]};
    if (!input) {
        std::cerr << "Could not open " << argv[1] << '\n';
        return 1;
    }

    std::vector<TrainingExample> examples;
    std::string placement;
    int cp;

    // TODO: Read each placement and centipawn score.
    // Parse the placement and report any invalid board.
    // Store its active features and its score in pawns.
    while(input >> placement >> cp){
        auto pos = chess::parse_piece_placement(placement);
        if(!pos){
            std::cerr << "Invalid placement on row " << examples.size() + 1
          << ": " << placement << '\n';
            return 1;
        }
        examples.push_back({nnue::active_features(*pos),cp/100.0f});
    }

    if (examples.empty()) {
        std::cerr << "No training examples loaded\n";
        return 1;
    }

    const auto& first = examples.front();
    std::cout << "Loaded " << examples.size() << " examples\n"
              << "First position: " << first.active.count << " active features, "
              << first.target_pawns << " pawns\n";

    std::mt19937 split_rng{42};
    std::shuffle(examples.begin(), examples.end(), split_rng);

    const std::size_t train_size = examples.size() * 4 / 5;
    std::span<TrainingExample> all{examples};
    auto train = all.first(train_size);
    auto held_out = all.subspan(train_size);

    std::cout << "Train: " << train.size()
            << ", held out: " << held_out.size() << '\n';

    nnue::TrainingWeights net{};
    if(load_mode){
        if(!nnue::load_weights(net,argv[3])){
            std::cerr << "Could not load weight from " << argv[3] << "\n";
        }
        std::cout << "Loaded weights from " << argv[3] << '\n';
    }
    else{
    std::mt19937 weight_rng{123};
    std::uniform_real_distribution<float> init{-0.05f, 0.05f};

    for (auto& row : net.weights) {
        for (float& w : row) w = init(weight_rng);
    }
    for (float& w : net.output_weights) w = init(weight_rng);

    constexpr int epochs = 10;
    constexpr float learning_rate = 0.001f;
    std::mt19937 epoch_rng{456};

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(train.begin(), train.end(), epoch_rng);
        double total_loss = 0.0;

        for (const auto& example : train) {
            const auto ids = std::span{example.active.indices}
                                .first(example.active.count);

            const float loss = nnue::train_one(
                net, ids, example.target_pawns, learning_rate
            );

            if (!std::isfinite(loss)) {
                std::cerr << "Non-finite loss in epoch " << epoch << '\n';
                return 1;
            }
            total_loss += loss;
        }

        std::cout << "Epoch " << epoch
                << " | mean training loss: " << total_loss / train.size()
                << '\n';
    }

    }
    constexpr std::array<int, 6> material_cp{100, 320, 330, 500, 900, 0};
    double model_error_cp = 0.0;
    double material_error_cp = 0.0;
    nnue::Evaluator integer_net{};
    nnue::quantize_weights(net, integer_net);

    double total_quantization_gap_cp = 0.0;
    double worst_quantization_gap_cp = 0.0;
    double integer_error_cp = 0.0;

    std::size_t shown = 0;

    for (const auto& example : held_out) {
        const auto ids = std::span{example.active.indices}.first(example.active.count);

        const float prediction_cp = 100.0f * nnue::predict_pawns(net, ids);
        const float target_cp = 100.0f * example.target_pawns;

        const auto integer_acc = integer_net.refresh(ids);
        const auto raw_score = integer_net.score(integer_acc);
        const double integer_cp = 100.0 * raw_score / nnue::output_scale;

        const double gap_cp = std::abs(integer_cp - prediction_cp);
        total_quantization_gap_cp += gap_cp;
        worst_quantization_gap_cp = std::max(worst_quantization_gap_cp, gap_cp);
        integer_error_cp += std::abs(integer_cp - target_cp);

        model_error_cp += std::abs(prediction_cp - target_cp);

        if (shown < 5) {
            std::cout << "Float: " << prediction_cp
          << " cp | Integer: " << integer_cp
          << " cp | Stockfish: " << target_cp << " cp\n";
            ++shown;
        }

        int material_score = 0;
        for (int id : ids) {
            const int plane = id / 64;
            const int value = material_cp[plane % 6];
            material_score += (plane < 6) ? value : -value;
        }
        material_error_cp += std::abs(material_score - 100.0 * example.target_pawns);
    }

    std::cout << "Held-out model MAE:    "
            << model_error_cp / held_out.size() << " cp\n";
    std::cout << "Held-out material MAE: "
            << material_error_cp / held_out.size() << " cp\n";
    std::cout << "Mean integer-float gap: "
          << total_quantization_gap_cp / held_out.size() << " cp\n";
    std::cout << "Worst integer-float gap: "
            << worst_quantization_gap_cp << " cp\n";
    std::cout << "Held-out integer MAE: "
            << integer_error_cp / held_out.size() << " cp\n";   
    if (!nnue::save_weights(net, "pilot.nnue")) {
    std::cerr << "Could not save pilot.nnue\n";
    return 1;
}
}