#include "../include/LayerNorm.h"
#include <cmath>

std::vector<std::vector<float>> LayerNorm::normalize(const std::vector<std::vector<float>>& inputs)
{
    size_t seqLen = inputs.size();
    if (seqLen == 0) return {};
    size_t D = inputs[0].size();

    std::vector<std::vector<float>> out(seqLen, std::vector<float>(D));
    lastXhats.assign(seqLen, std::vector<float>(D));
    lastRMS.assign(seqLen, 0.0f);

    for (size_t i = 0; i < seqLen; i++) {
        float ms = 0.0f;
        for (float x : inputs[i]) ms += x * x;
        ms /= (float)D;
        lastRMS[i] = std::sqrt(ms + 1e-5f);
        for (size_t d = 0; d < D; d++) {
            out[i][d] = inputs[i][d] / lastRMS[i];
            lastXhats[i][d] = out[i][d];
        }
    }
    return out;
}

std::vector<std::vector<float>> LayerNorm::backward(const std::vector<std::vector<float>>& gradients)
{
    size_t seqLen = gradients.size();
    if (seqLen == 0) return {};
    size_t D = gradients[0].size();

    std::vector<std::vector<float>> dx(seqLen, std::vector<float>(D));
    for (size_t i = 0; i < seqLen; i++) {
        float dot = 0.0f;
        for (size_t d = 0; d < D; d++) dot += gradients[i][d] * lastXhats[i][d];
        float inv = 1.0f / lastRMS[i];
        for (size_t d = 0; d < D; d++)
            dx[i][d] = inv * (gradients[i][d] - lastXhats[i][d] * dot / (float)D);
    }
    return dx;
}
