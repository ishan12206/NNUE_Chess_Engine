#include "nnue/evaluator.hpp"
#include "nnue/trainer.hpp"
#include <array>
#include<span>
#include <filesystem>
#include<fstream>
#include<string_view>
#include<cmath>

namespace nnue {

std::array<float,hidden_size> train_output_step(const std::array<float, hidden_size>& h,
std::array<float, hidden_size>& w,
float& bias,  float target, float learning_rate, float &loss){
    std::array<float,hidden_size>dz{};
    float pred = bias;
    for(std::size_t j = 0 ; j < hidden_size ; ++j){
        pred += w[j]*h[j];
    }
    const float error = pred - target;
    loss = 0.5f*error*error;
    bias -= learning_rate*error;

    for(std::size_t j = 0 ; j < hidden_size ; ++j){
        dz[j] = (h[j] > 0.0f) ? error*w[j] : 0.0f;
        w[j] -= learning_rate*error*h[j];
    }

    return dz;

}

void train_hidden_step(
    std::span<const int> active_features,
    std::array<std::array<float, hidden_size>, feature_count>& weights,
    std::array<float, hidden_size>& hidden_bias,
    const std::array<float, hidden_size>& dz,
    float learning_rate) {
    // Your implementation
    for(std::size_t j = 0 ; j < hidden_size ; ++j){
        hidden_bias[j] -= learning_rate*dz[j];
    }
    for(int f : active_features){
        for(std::size_t j = 0 ; j < hidden_size ; j++){
            weights[f][j] -= learning_rate*dz[j];
        }
    }
}

float train_one(TrainingWeights& net,
                std::span<const int> active_features,
                float target,
                float learning_rate){
    
    auto h = net.hidden_bias;

    for (int f : active_features) {
        for (std::size_t j = 0; j < h.size(); ++j) {
            h[j] += net.weights[f][j];
        }
    }

    for (float& value : h) {
        value = (value > 0.0f) ? value : 0.0f;
    }
    float loss;
    std::array<float,hidden_size> dz = train_output_step(h,net.output_weights,net.output_bias,target,learning_rate,loss);

    train_hidden_step(active_features,net.weights,net.hidden_bias,dz,learning_rate);

    return loss;
    
}

float predict_pawns(const TrainingWeights&net, std::span<const int> active_features){
    auto h = net.hidden_bias;

    for (int f : active_features) {
        for (std::size_t j = 0; j < h.size(); ++j) {
            h[j] += net.weights[f][j];
        }
    }

    for (float& value : h) {
        value = (value > 0.0f) ? value : 0.0f;
    }

    float score = net.output_bias;

    for(std::size_t j = 0 ; j < hidden_size; ++j){
        score += net.output_weights[j]*h[j];
    }

    return score;

}

bool save_weights(const TrainingWeights& net, const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    out.write("NNU1", 4);

    auto write_floats = [&](std::span<const float> values) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size_bytes()));
    };

    for (const auto& row : net.weights) {
        write_floats(row);
    }

    write_floats(net.hidden_bias);
    write_floats(net.output_weights);
    write_floats(std::span<const float>{&net.output_bias, 1});

    out.close();
    return out.good();
}

bool load_weights(TrainingWeights& net, const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    char tag[4];
    if (!in.read(tag, 4) || std::string_view{tag, 4} != "NNU1") {
        return false;
    }

    TrainingWeights loaded{};

    auto read_floats = [&](std::span<float> values) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size_bytes()));
    };

    for (auto& row : loaded.weights) {
        read_floats(row);
    }

    read_floats(loaded.hidden_bias);
    read_floats(loaded.output_weights);
    read_floats(std::span<float>{&loaded.output_bias, 1});

    if (!in) return false;  // File ended before all weights were read.
    if (in.peek() != std::char_traits<char>::eof() || in.bad()) return false;

    net = loaded;
    return true;
}

void quantize_weights(const nnue::TrainingWeights& src, nnue::Evaluator& dst) {
    for (std::size_t f = 0; f < src.weights.size(); ++f) {
        for (std::size_t j = 0; j < src.weights[f].size(); ++j) {
            dst.weights[f][j] = static_cast<int>(
                std::lround(src.weights[f][j] * weight_scale)
            );
        }
    }

    for (std::size_t j = 0; j < src.hidden_bias.size(); ++j) {
        dst.bias[j] = static_cast<int>(
            std::lround(src.hidden_bias[j] * weight_scale)
        );
        dst.output_weights[j] = static_cast<int>(
            std::lround(src.output_weights[j] * weight_scale)
        );
    }

    dst.output_bias = static_cast<int>(
        std::lround(src.output_bias * output_scale)
    );
}


}  // namespace nnue