#include "../include/OutputLayer.h"

OutputLayer::OutputLayer(int vocabSize, int embeddingDim)
    : Wo(vocabSize, embeddingDim)
{
}

std::vector<float> OutputLayer::forward(const std::vector<float>& input)
{
    lastInput = input;
    return Wo.multiply(input);
}

std::vector<std::vector<float>> OutputLayer::forwardAll(
    const std::vector<std::vector<float>>& inputs)
{
    lastInputAll = inputs;
    std::vector<std::vector<float>> allLogits;
    allLogits.reserve(inputs.size());
    for (const auto& inp : inputs) {
        lastInput = inp;
        allLogits.push_back(Wo.multiply(inp));
    }
    return allLogits;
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

std::vector<std::vector<float>> OutputLayer::backwardInputAll(
    const std::vector<std::vector<float>>& grads)
{
    std::vector<std::vector<float>> result;
    result.reserve(grads.size());
    for (const auto& g : grads)
        result.push_back(Wo.multiplyTranspose(g));
    return result;
}

void OutputLayer::updateWeights(const std::vector<float>& gradient, float learningRate)
{
    int vocabSize    = Wo.getRows();
    int embeddingDim = Wo.getCols();
    std::vector<float> flatGrad((size_t)vocabSize * embeddingDim, 0.0f);
    for (int i = 0; i < vocabSize; i++)
        for (int j = 0; j < embeddingDim; j++)
            flatGrad[i * embeddingDim + j] = gradient[i] * lastInput[j];
    Wo.adamUpdate(flatGrad, learningRate);
}

void OutputLayer::updateWeightsSeq(
    const std::vector<std::vector<float>>& grads,
    const std::vector<float>& weights,
    float learningRate)
{
    int vocabSize    = Wo.getRows();
    int embeddingDim = Wo.getCols();
    int seqLen       = (int)grads.size();

    std::vector<float> flatGrad((size_t)vocabSize * embeddingDim, 0.0f);
    for (int t = 0; t < seqLen; t++) {
        if (weights[t] == 0.0f) continue;
        for (int i = 0; i < vocabSize; i++)
            for (int j = 0; j < embeddingDim; j++)
                flatGrad[i * embeddingDim + j] += grads[t][i] * lastInputAll[t][j];
    }
    Wo.adamUpdate(flatGrad, learningRate);
}

Matrix& OutputLayer::getMatrix() { return Wo; }
