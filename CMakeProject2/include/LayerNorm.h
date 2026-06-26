#pragma once
#include "../include/LayerNorm.h"
#include <vector>
class LayerNorm {
private:
    std::vector<std::vector<float>> lastXhats;
    std::vector<float> lastStddevs;
    std::vector<float> lastInput;
    std::vector<float> lastNormalized;
    // Inside your private variables:
    float lastMean;
    float lastVariance;

public:
    std::vector<std::vector<float>> normalize(const std::vector<std::vector<float>>& input);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients);
};
