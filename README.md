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

## v1.0.0 — trained evaluator and CPU benchmark

The material evaluator above is the baseline. This release adds a C++ trainer, a saved float checkpoint, and quantized integer inference. On the same 20-ply opening, updating the trained evaluator incrementally reduced move-and-score time from **916.376 ns to 114.852 ns per move**, a **7.98× speedup**. All 128 integer accumulator entries matched a full refresh after every ply.

### Prediction accuracy

I trained the 768 → 128 → 1 network on 7,233 distinct White-to-move piece placements from the [Lichess Stockfish evaluation database](https://database.lichess.org/#evals). For each position, I used the first principal variation from the deepest available evaluation and kept positions with a centipawn score. A fixed-seed shuffle assigned 5,786 positions to training and 1,447 to the held-out set. Training ran for 10 epochs with a learning rate of 0.001.

| Evaluator | Held-out mean absolute error |
|---|---:|
| Material baseline | 219.628 cp |
| Trained float network | 199.809 cp |
| Trained integer network | **199.853 cp** |

The integer network reduced mean absolute error by **19.775 cp (9.0%)** relative to material counting on this pilot. Quantization changed individual predictions by **1.154 cp on average** and at most **9.023 cp**. The increase in held-out MAE was **0.044 cp**. These figures measure agreement with Stockfish on the sampled positions. Playing strength has not been measured.

### Incremental evaluation benchmark

Both paths start from the standard opening position, play the same 20 plies, and score the board after every move. The opening includes captures and castling on both sides. Full refresh scans the board and rebuilds the hidden accumulator from the active feature rows. Incremental evaluation subtracts the removed rows and adds the new ones.

| Path | Median batch-average time per move |
|---|---:|
| Full board scan, refresh, and score | 916.376 ns |
| Incremental update and score | **114.852 ns** |

Each Release-mode trial scored **40,000 moves**. After warm-up, the benchmark ran 11 trials, alternating which path ran first. The table reports the median of the batch averages on this repeated opening. Model loading, quantization, correctness checks, and printing were outside the timed region. The run produced checksum `1802018000`.

### Reproduce the results

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# Compare float, integer, and material predictions on the held-out split.
./build/nnue_train data/pilot.tsv --load pilot.nnue

# Check trained incremental evaluation against full refresh after each move.
./build/nnue_replay pilot.nnue

# Measure both evaluation paths on your CPU.
./build/nnue_bench pilot.nnue
```

`pilot.nnue` contains the trained float parameters. The replay and benchmark quantize them once at startup. To retrain on the included data, run `./build/nnue_train data/pilot.tsv`; this writes a new `pilot.nnue` in the current directory.
