#pragma once
#include <vector>
#include "Matrix.h"

class FeedForwardNetwork {
public:
    FeedForwardNetwork(int dimension);

    std::vector<std::vector<float>> forward(const std::vector<std::vector<float>>& inputs, bool training = false);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients, float learningRate);

    void setDropout(float p) { dropoutRate = p; }

    // Phase 10: gradient checkpointing support
    const std::vector<std::vector<float>>& getDropoutMask() const { return dropoutMask; }
    void restoreDropoutMask(std::vector<std::vector<float>> mask) { dropoutMask = std::move(mask); }

    Matrix& getW1();
    Matrix& getW2();
    Matrix& getW3();

private:
    int   dimension;
    int   hiddenDimension;
    float dropoutRate = 0.0f;

    Matrix W1;
    Matrix W2;
    Matrix W3;

    std::vector<std::vector<float>> lastInputs;
    std::vector<std::vector<float>> lastGate;
    std::vector<std::vector<float>> lastUp;
    std::vector<std::vector<float>> lastHidden;
    std::vector<std::vector<float>> dropoutMask;
};
