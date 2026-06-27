#pragma once
#include <vector>
#include "Matrix.h"

class OutputLayer {
public:
    OutputLayer(int vocabSize, int embeddingDim);

    std::vector<float>              forward(const std::vector<float>& input);
    std::vector<std::vector<float>> forwardAll(const std::vector<std::vector<float>>& inputs);

    std::vector<float> backward(const std::vector<float>& probabilities, int targetId);
    std::vector<float> backwardInput(const std::vector<float>& gradient);

    std::vector<std::vector<float>> backwardInputAll(const std::vector<std::vector<float>>& grads);

    void updateWeights(const std::vector<float>& gradient, float learningRate);
    void updateWeightsSeq(const std::vector<std::vector<float>>& grads,
                          const std::vector<float>& weights,
                          float learningRate);

    Matrix& getMatrix();

private:
    Matrix Wo;
    std::vector<float> lastInput;
    std::vector<std::vector<float>> lastInputAll;
};
