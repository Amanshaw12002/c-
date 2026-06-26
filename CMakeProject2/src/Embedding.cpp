#include "../include/Embedding.h"
#include <random>
#include <cmath>
#include <iostream>

Embedding::Embedding(int vocabSize, int embeddingDim) : dim(embeddingDim)
{
    std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> dist(0.0f, 0.02f);

    table.resize(vocabSize, std::vector<float>(embeddingDim));
    for (auto& row : table)
        for (auto& val : row)
            val = dist(gen);

    m.assign(vocabSize, std::vector<float>(embeddingDim, 0.0f));
    v.assign(vocabSize, std::vector<float>(embeddingDim, 0.0f));
    adamStep.assign(vocabSize, 0);
}

std::vector<float> Embedding::getVector(int tokenId) const
{
    if (tokenId < 0 || tokenId >= (int)table.size()) {
        std::cerr << "[EMBEDDING ERROR] Token ID " << tokenId
                  << " out of bounds (vocab=" << table.size() << ")\n";
        exit(-1);
    }
    return table[tokenId];
}

void Embedding::setVector(int tokenId, const std::vector<float>& vec)
{
    if (tokenId < 0 || tokenId >= (int)table.size()) return;
    table[tokenId] = vec;
}

void Embedding::updateVector(int tokenId, const std::vector<float>& gradient, float learningRate)
{
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    int& t = adamStep[tokenId];
    t++;

    for (int i = 0; i < dim; i++) {
        float g = gradient[i];
        m[tokenId][i] = b1 * m[tokenId][i] + (1.0f - b1) * g;
        v[tokenId][i] = b2 * v[tokenId][i] + (1.0f - b2) * g * g;
        float mhat = m[tokenId][i] / (1.0f - std::pow(b1, (float)t));
        float vhat = v[tokenId][i] / (1.0f - std::pow(b2, (float)t));
        table[tokenId][i] -= learningRate * mhat / (std::sqrt(vhat) + eps);
    }
}
