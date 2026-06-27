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
    // Phase 13: outer product via GEMM (seqLen=1 case)
    Wo.adamUpdateGEMM({gradient}, {lastInput}, learningRate);
}

void OutputLayer::updateWeightsSeq(
    const std::vector<std::vector<float>>& grads,
    const std::vector<float>& weights,
    float learningRate)
{
    int seqLen = (int)grads.size();
    // Scale each token's gradient by its loss mask weight, then GEMM
    // Phase 13: replaces O(seqLen × vocabSize × embeddingDim) CPU triple-loop
    std::vector<std::vector<float>> scaledGrads = grads;
    for (int t = 0; t < seqLen; t++)
        if (weights[t] != 1.0f)
            for (auto& v : scaledGrads[t]) v *= weights[t];
    Wo.adamUpdateGEMM(scaledGrads, lastInputAll, learningRate);
}

Matrix& OutputLayer::getMatrix() { return Wo; }
