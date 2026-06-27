#include "../include/FeedForwardNetwork.h"
#include <cmath>
#include <random>

static inline float silu(float x)
{
    return x / (1.0f + std::exp(-x));
}

static inline float siluGrad(float x)
{
    float sig = 1.0f / (1.0f + std::exp(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

FeedForwardNetwork::FeedForwardNetwork(int dimension)
    : dimension(dimension),
      hiddenDimension(((int)(dimension * 8.0f / 3.0f) + 63) / 64 * 64),
      W1(hiddenDimension, dimension),
      W2(dimension, hiddenDimension),
      W3(hiddenDimension, dimension)
{
}

std::vector<std::vector<float>> FeedForwardNetwork::forward(
    const std::vector<std::vector<float>>& inputs, bool training)
{
    if (inputs.empty()) return {};
    lastInputs = inputs;
    size_t seqLen = inputs.size();

    lastGate = W1.multiplyBatch(inputs);
    lastUp   = W3.multiplyBatch(inputs);

    lastHidden.assign(seqLen, std::vector<float>(hiddenDimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++)
            lastHidden[i][j] = silu(lastGate[i][j]) * lastUp[i][j];

    dropoutMask.assign(seqLen, std::vector<float>(hiddenDimension, 1.0f));
    if (training && dropoutRate > 0.0f) {
        std::mt19937 rng(std::random_device{}());
        std::bernoulli_distribution dist(1.0f - dropoutRate);
        float scale = 1.0f / (1.0f - dropoutRate);
        for (size_t i = 0; i < seqLen; i++)
            for (int j = 0; j < hiddenDimension; j++) {
                dropoutMask[i][j] = dist(rng) ? scale : 0.0f;
                lastHidden[i][j] *= dropoutMask[i][j];
            }
    }

    return W2.multiplyBatch(lastHidden);
}

std::vector<std::vector<float>> FeedForwardNetwork::backward(
    const std::vector<std::vector<float>>& gradients, float learningRate)
{
    if (gradients.empty()) return {};
    size_t seqLen = gradients.size();

    // --- W2 gradient ---
    // Phase 12: one batched GEMM (W2^T × gradients) instead of seqLen separate calls
    auto dHidden = W2.multiplyBatchTranspose(gradients);

    std::vector<float> flatGradW2((size_t)dimension * hiddenDimension, 0.0f);
    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < dimension; r++)
            for (int c = 0; c < hiddenDimension; c++)
                flatGradW2[r * hiddenDimension + c] += gradients[i][r] * lastHidden[i][c];
    W2.adamUpdate(flatGradW2, learningRate);

    // --- dropout ---
    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++)
            dHidden[i][j] *= dropoutMask[i][j];

    // --- SwiGLU backward: dGate, dUp ---
    std::vector<std::vector<float>> dGate(seqLen, std::vector<float>(hiddenDimension));
    std::vector<std::vector<float>> dUp(seqLen, std::vector<float>(hiddenDimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++) {
            dGate[i][j] = dHidden[i][j] * lastUp[i][j]   * siluGrad(lastGate[i][j]);
            dUp[i][j]   = dHidden[i][j] * silu(lastGate[i][j]);
        }

    // --- W1 gradient ---
    std::vector<float> flatGradW1((size_t)hiddenDimension * dimension, 0.0f);
    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < hiddenDimension; r++)
            for (int c = 0; c < dimension; c++)
                flatGradW1[r * dimension + c] += dGate[i][r] * lastInputs[i][c];
    W1.adamUpdate(flatGradW1, learningRate);

    // --- W3 gradient ---
    std::vector<float> flatGradW3((size_t)hiddenDimension * dimension, 0.0f);
    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < hiddenDimension; r++)
            for (int c = 0; c < dimension; c++)
                flatGradW3[r * dimension + c] += dUp[i][r] * lastInputs[i][c];
    W3.adamUpdate(flatGradW3, learningRate);

    // --- input gradient ---
    // Phase 12: two batched GEMMs instead of 2×seqLen separate calls
    auto gq_batch = W1.multiplyBatchTranspose(dGate);
    auto g3_batch = W3.multiplyBatchTranspose(dUp);
    std::vector<std::vector<float>> gradInput(seqLen, std::vector<float>(dimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            gradInput[i][d] = gq_batch[i][d] + g3_batch[i][d];
    return gradInput;
}

Matrix& FeedForwardNetwork::getW1() { return W1; }
Matrix& FeedForwardNetwork::getW2() { return W2; }
Matrix& FeedForwardNetwork::getW3() { return W3; }
