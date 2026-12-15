cmake_minimum_required(VERSION 3.20)
project(chess_nnue LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(nnue_core STATIC src/evaluator.cpp src/position.cpp src/trainer.cpp src/fen.cpp)
target_include_directories(nnue_core PUBLIC include)

add_executable(test_features tests/test_features.cpp)
target_link_libraries(test_features PRIVATE nnue_core)

enable_testing()
add_test(NAME feature_mapping COMMAND test_features)

add_executable(test_evaluator tests/test_evaluator.cpp)
target_link_libraries(test_evaluator PRIVATE nnue_core)
add_test(NAME evaluator_refresh COMMAND test_evaluator)

add_executable(test_position tests/test_position.cpp)
target_link_libraries(test_position PRIVATE nnue_core)
add_test(NAME position_capture_undo COMMAND test_position)

add_executable(nnue_replay apps/replay.cpp)
target_link_libraries(nnue_replay PRIVATE nnue_core)
add_test(NAME replay_scores COMMAND nnue_replay) 


add_executable(test_trainer tests/test_trainer.cpp)
target_link_libraries(test_trainer PRIVATE nnue_core)
add_test(NAME trainer_one_step COMMAND test_trainer)

add_executable(nnue_train apps/train.cpp)
target_link_libraries(nnue_train PRIVATE nnue_core)


add_executable(nnue_bench apps/bench.cpp)
target_link_libraries(nnue_bench PRIVATE nnue_core)