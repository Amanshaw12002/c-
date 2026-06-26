#include "../include/FeedForwardNetwork.h"
#include <cmath>
#include <random>

static inline void adamUp(float& p, float& m, float& v, float g, float lr, int t)
{
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    m = b1 * m + (1.0f - b1) * g;
    v = b2 * v + (1.0f - b2) * g * g;
    float mh = m / (1.0f - std::pow(b1, (float)t));
    float vh = v / (1.0f - std::pow(b2, (float)t));
    p -= lr * mh / (std::sqrt(vh) + eps);
}

FeedForwardNetwork::FeedForwardNetwork(int dimension)
    : dimension(dimension),
      hiddenDimension(dimension * 4),
      W1(hiddenDimension, dimension),
      W2(dimension, hiddenDimension)
{
    mW1.assign(hiddenDimension * dimension, 0.0f);
    vW1.assign(hiddenDimension * dimension, 0.0f);
    mW2.assign(dimension * hiddenDimension, 0.0f);
    vW2.assign(dimension * hiddenDimension, 0.0f);
}

std::vector<std::vector<float>> FeedForwardNetwork::forward(
    const std::vector<std::vector<float>>& inputs, bool training)
{
    if (inputs.empty()) return {};
    lastInputs = inputs;

    auto hidden = W1.multiplyBatch(inputs);
    size_t seqLen = hidden.size();

    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++)
            if (hidden[i][j] < 0.0f) hidden[i][j] = 0.0f;

    dropoutMask.assign(seqLen, std::vector<float>(hiddenDimension, 1.0f));
    if (training && dropoutRate > 0.0f) {
        std::mt19937 rng(std::random_device{}());
        std::bernoulli_distribution dist(1.0f - dropoutRate);
        float scale = 1.0f / (1.0f - dropoutRate);
        for (size_t i = 0; i < seqLen; i++)
            for (int j = 0; j < hiddenDimension; j++) {
                dropoutMask[i][j] = dist(rng) ? scale : 0.0f;
                hidden[i][j] *= dropoutMask[i][j];
            }
    }

    lastHidden = hidden;
    return W2.multiplyBatch(hidden);
}

std::vector<std::vector<float>> FeedForwardNetwork::backward(
    const std::vector<std::vector<float>>& gradients, float learningRate)
{
    if (gradients.empty()) return {};
    size_t seqLen = gradients.size();
    adamT++;

    std::vector<std::vector<float>> gradHidden(seqLen, std::vector<float>(hiddenDimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        gradHidden[i] = W2.multiplyTranspose(gradients[i]);

    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < dimension; r++)
            for (int c = 0; c < hiddenDimension; c++)
                adamUp(W2.at(r, c), mW2[r * hiddenDimension + c], vW2[r * hiddenDimension + c],
                       gradients[i][r] * lastHidden[i][c], learningRate, adamT);

    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++)
            gradHidden[i][j] *= dropoutMask[i][j];

    for (size_t i = 0; i < seqLen; i++)
        for (int j = 0; j < hiddenDimension; j++)
            if (lastHidden[i][j] <= 0.0f) gradHidden[i][j] = 0.0f;

    std::vector<std::vector<float>> gradInput(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        gradInput[i] = W1.multiplyTranspose(gradHidden[i]);

    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < hiddenDimension; r++)
            for (int c = 0; c < dimension; c++)
                adamUp(W1.at(r, c), mW1[r * dimension + c], vW1[r * dimension + c],
                       gradHidden[i][r] * lastInputs[i][c], learningRate, adamT);

    return gradInput;
}

Matrix& FeedForwardNetwork::getW1() { return W1; }
Matrix& FeedForwardNetwork::getW2() { return W2; }
