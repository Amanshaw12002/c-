cmake_minimum_required(VERSION 3.8)

project(CMakeProject2 LANGUAGES CXX CUDA)

add_executable(
    CMakeProject2

    src/main.cpp

    src/Tokenizer.cpp
    src/BPETrainer.cpp
    src/Embedding.cpp
    src/PositionalEncoding.cpp
    
    "src/Matrix.cu"
    
    src/TransformerBlock.cpp
    src/LayerNorm.cpp
    src/OutputLayer.cpp
    src/CrossEntropyLoss.cpp
    src/Model.cpp
    src/Trainer.cpp

    include/Tokenizer.h
    include/BPETrainer.h
    include/Embedding.h
    include/PositionalEncoding.h
    
    include/Matrix.h
    
    include/TransformerBlock.h
    include/LayerNorm.h
    include/OutputLayer.h
    include/CrossEntropyLoss.h
    include/Model.h
 include/Trainer.h
 "include/ModelConfig.h"
 "include/TrainingExample.h" "src/TrainingExample.cpp" "include/Dataset.h" "src/Dataset.cpp" "include/Debug.h" "include/MultiheadAttention.h" "src/MultiheadAttention.cpp" "include/FeedForwardNetwork.h" "src/FeedForwardNetwork.cpp"
    "include/DPOTrainer.h" "src/DPOTrainer.cpp")
 
set_property(TARGET CMakeProject2 PROPERTY CXX_STANDARD 20)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(CMakeProject2 PRIVATE CUDA::cublas)

