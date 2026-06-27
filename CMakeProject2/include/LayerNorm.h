#pragma once
#include <vector>

class LayerNorm {
private:
    std::vector<std::vector<float>> lastXhats;
    std::vector<float> lastRMS;
public:
    std::vector<std::vector<float>> normalize(const std::vector<std::vector<float>>& input);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients);
};
