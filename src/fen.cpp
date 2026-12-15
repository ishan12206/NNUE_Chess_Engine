#include "chess/position.hpp"

#include <array>
#include <optional>
#include <string_view>

namespace chess {

static std::optional<Piece> piece_from_char(char ch) {
    switch (ch) {
        case 'P': return Piece::white_pawn;
        case 'N': return Piece::white_knight;
        case 'B': return Piece::white_bishop;
        case 'R': return Piece::white_rook;
        case 'Q': return Piece::white_queen;
        case 'K': return Piece::white_king;
        case 'p': return Piece::black_pawn;
        case 'n': return Piece::black_knight;
        case 'b': return Piece::black_bishop;
        case 'r': return Piece::black_rook;
        case 'q': return Piece::black_queen;
        case 'k': return Piece::black_king;
        default:  return std::nullopt;
    }
}

std::optional<Position> parse_piece_placement(std::string_view placement) {
    std::array<Piece, 64> board{};
    int rank = 7;
    int file = 0;

    for (char ch : placement) {
        // TODO: Handle '/', an empty-square count, or a piece letter.
        // Check bounds before writing to board[8 * rank + file].
        if(ch == '/'){
            if(file != 8 || rank == 0){
                return std::nullopt;
            }
            --rank;
            file = 0;
        }else if (ch >= '1' && ch <= '8') {
            file += ch - '0';
            if (file > 8) {
                return std::nullopt;
            }
        } else {
            const auto piece = piece_from_char(ch);
            if (!piece || file >= 8) {
                return std::nullopt;
            }
            board[8 * rank + file] = *piece;
            ++file;
        }
    }

    if (rank != 0 || file != 8) {
        return std::nullopt;
    }

    return Position{board};
}

}  // namespace chess