#pragma once

#include "chess/position.hpp"

#include <optional>
#include <string_view>

namespace chess {

std::optional<Position> parse_piece_placement(std::string_view placement);

}  // namespace chess