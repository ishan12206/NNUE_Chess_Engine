#include "nnue/evaluator.hpp"
#include<algorithm>
namespace nnue {

Accumulator Evaluator::refresh(std::span<const int> active_features) const {
    Accumulator acc = bias;

    // Add each active feature's weight row to acc.
    for(const int &f : active_features){
        for(std::size_t j = 0 ; j < acc.size() ; ++j){
            acc[j] += weights[f][j];
        }
    }

    return acc;
}

void Evaluator::update(Accumulator&acc, std::span<const int> removed, std::span<const int> added) const{
    for(int f : removed){
        for(std::size_t j = 0 ; j < acc.size() ; ++j){
            acc[j] = acc[j] - weights[f][j];
        }
    }

    for(int f : added){
        for(std::size_t j = 0 ; j < acc.size() ; ++j){
            acc[j] = acc[j] + weights[f][j];
        }
    }
}

std::int64_t Evaluator::score(const Accumulator& acc) const {
    std::int64_t total = output_bias;

    for (std::size_t j = 0; j < acc.size(); ++j) {
        const int activated = std::max(0, acc[j]);
        total += static_cast<std::int64_t>(output_weights[j]) * activated;
    }

    return total;
}

}  // namespace nnue