# NNUE Chess Evaluator

A C++23 chess position evaluator that updates a neural network’s hidden layer incrementally after each move. The current network uses hand-set material weights and produces a score in centipawns from White’s perspective.

## How it works

The network has 768 binary inputs, 128 hidden neurons, a ReLU activation, and one output. Each input represents one combination of color, piece type, and square.

Consider a white knight moving from g1 to f3. Feature 70 disappears and feature 85 appears. Every other piece stays where it was, so each hidden neuron needs only this update:

```cpp
acc[j] += weights[85][j] - weights[70][j];
```

The accumulator stores the hidden values **before ReLU**. A neuron with a negative value can become positive after a later move, so its signed value must be preserved. ReLU is applied when calculating the output score.

`Position::make_move()` records the piece-square pairs removed and added by a move. An ordinary capture removes two features and adds one. Castling removes two and adds two. En passant records the captured pawn on its actual square. To reverse an update, the evaluator swaps the removed and added lists.

## Build and run

From the repository root, with CMake 3.20 or newer and a C++23 compiler:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/nnue_replay
```

## Replay example

The replay starts from a position with equal material. White captures a pawn on d5 and goes up 100 centipawns. Black’s knight recaptures on d5, restoring material equality.

```text
e2e4  0 cp
d7d5  0 cp
e4d5  100 cp
f6d5  0 cp
```

After each move, the replay compares all 128 incremental accumulator entries with a fresh calculation from the board. It also checks the output against the expected material score. The tests cover feature indexing, captures, promotions, en passant, castling, and undo.

## Reading the code

| File | Purpose |
|---|---|
| `apps/replay.cpp` | Follow a complete move from board update to printed score |
| `include/chess/move.hpp` and `include/chess/position.hpp` | Move representation, board state, and undo information |
| `src/position.cpp` | Make and undo moves and record which pieces changed squares |
| `include/nnue/features.hpp` | Map a color, piece type, and square to a feature index |
| `include/nnue/position_features.hpp` | Convert a board or move’s piece changes into NNUE inputs |
| `include/nnue/evaluator.hpp` and `src/evaluator.cpp` | Weight layout, full refresh, incremental update, and output score |
| `tests/` | Check board state and evaluator results against known positions |

## Current scope

The evaluator accepts supplied legal moves. The replay demonstrates the full inference path with a material-based score. Training on labeled positions and benchmarking incremental updates against full refreshes on the same move sequences are the next milestones.
