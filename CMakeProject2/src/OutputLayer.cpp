#include "../include/OutputLayer.h"
#include <cmath>

static inline void adamUp(float& p, float& m, float& v, float g, float lr, int t)
{
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * g * g;
    float mh = m / (1.0f - std::pow(b1, (float)t));
    float vh = v / (1.0f - std::pow(b2, (float)t));
    p -= lr * mh / (std::sqrt(vh) + eps);
}

OutputLayer::OutputLayer(int vocabSize, int embeddingDim)
    : Wo(vocabSize, embeddingDim)
{
    mWo.assign(vocabSize * embeddingDim, 0.0f);
    vWo.assign(vocabSize * embeddingDim, 0.0f);
}

std::vector<float> OutputLayer::forward(const std::vector<float>& input)
{
    lastInput = input;
    return Wo.multiply(input);
}

std::vector<float> OutputLayer::backward(const std::vector<float>& probabilities, int targetId)
{
    auto gradient = probabilities;
    gradient[targetId] -= 1.0f;
    return gradient;
}

std::vector<float> OutputLayer::backwardInput(const std::vector<float>& gradient)
{
    return Wo.multiplyTranspose(gradient);
}

void OutputLayer::updateWeights(const std::vector<float>& gradient, float learningRate)
{
    int vocabSize    = Wo.getRows();
    int embeddingDim = Wo.getCols();
    adamT++;
    for (int i = 0; i < vocabSize; i++)
        for (int j = 0; j < embeddingDim; j++)
            adamUp(Wo.at(i, j), mWo[i * embeddingDim + j], vWo[i * embeddingDim + j],
                   gradient[i] * lastInput[j], learningRate, adamT);
}

Matrix& OutputLayer::getMatrix() { return Wo; }
