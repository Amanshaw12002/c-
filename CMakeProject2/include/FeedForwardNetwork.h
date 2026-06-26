#pragma once
#include <vector>
#include "Matrix.h"

class FeedForwardNetwork {
public:
    FeedForwardNetwork(int dimension);

    std::vector<std::vector<float>> forward(const std::vector<std::vector<float>>& inputs, bool training = false);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients, float learningRate);

    void setDropout(float p) { dropoutRate = p; }

    Matrix& getW1();
    Matrix& getW2();

private:
    int   dimension;
    int   hiddenDimension;
    float dropoutRate = 0.0f;

    Matrix W1;
    Matrix W2;

    std::vector<float> mW1, vW1;
    std::vector<float> mW2, vW2;
    int adamT = 0;

    std::vector<std::vector<float>> lastInputs;
    std::vector<std::vector<float>> lastHidden;
    std::vector<std::vector<float>> dropoutMask;
};
