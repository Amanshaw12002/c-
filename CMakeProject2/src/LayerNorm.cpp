#include "../include/LayerNorm.h"
#include <cmath>

std::vector<std::vector<float>> LayerNorm::normalize(const std::vector<std::vector<float>>& inputs)
{
    size_t seqLen = inputs.size();
    if (seqLen == 0) return {};
    size_t D = inputs[0].size();

    std::vector<std::vector<float>> outputs(seqLen, std::vector<float>(D, 0.0f));
    lastXhats.assign(seqLen, std::vector<float>(D, 0.0f));
    lastStddevs.assign(seqLen, 0.0f);

    for (size_t i = 0; i < seqLen; i++)
    {
        float mean = 0.0f;
        for (float x : inputs[i]) mean += x;
        mean /= D;

        float variance = 0.0f;
        for (float x : inputs[i]) {
            float diff = x - mean;
            variance += diff * diff;
        }
        variance /= D;

        lastStddevs[i] = std::sqrt(variance + 1e-5f);

        for (size_t d = 0; d < D; d++) {
            outputs[i][d] = (inputs[i][d] - mean) / lastStddevs[i];
            lastXhats[i][d] = outputs[i][d]; // Cache perfectly for this specific token
        }
    }
    return outputs;
}

std::vector<std::vector<float>> LayerNorm::backward(const std::vector<std::vector<float>>& gradients)
{
    size_t seqLen = gradients.size();
    if (seqLen == 0) return {};
    size_t D = gradients[0].size();

    std::vector<std::vector<float>> dx(seqLen, std::vector<float>(D, 0.0f));

    for (size_t i = 0; i < seqLen; i++)
    {
        float sum_dy = 0.0f;
        float sum_dy_xhat = 0.0f;

        for (size_t d = 0; d < D; d++) {
            sum_dy += gradients[i][d];
            sum_dy_xhat += gradients[i][d] * lastXhats[i][d];
        }

        for (size_t d = 0; d < D; d++) {
            dx[i][d] = (1.0f / lastStddevs[i]) * (gradients[i][d] - (sum_dy / D) - lastXhats[i][d] * (sum_dy_xhat / D));
        }
    }
    return dx;
}