#include "../include/TransformerBlock.h"
#include <cmath>
#include <algorithm>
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

TransformerBlock::TransformerBlock(int dimension, int numHeads, float dropout)
    : numHeads(numHeads),
      dimension(dimension),
      headDim(dimension / numHeads),
      dropoutRate(dropout),
      ffn(dimension),
      Wo(dimension, dimension)
{
    ffn.setDropout(dropout);

    int wSize = headDim * dimension;
    for (int h = 0; h < numHeads; h++) {
        Wqs.push_back(Matrix(headDim, dimension));
        Wks.push_back(Matrix(headDim, dimension));
        Wvs.push_back(Matrix(headDim, dimension));
        mWqs.push_back(std::vector<float>(wSize, 0.0f));
        vWqs.push_back(std::vector<float>(wSize, 0.0f));
        mWks.push_back(std::vector<float>(wSize, 0.0f));
        vWks.push_back(std::vector<float>(wSize, 0.0f));
        mWvs.push_back(std::vector<float>(wSize, 0.0f));
        vWvs.push_back(std::vector<float>(wSize, 0.0f));
    }
    mWo.assign(dimension * dimension, 0.0f);
    vWo.assign(dimension * dimension, 0.0f);

    lastQ.resize(numHeads);
    lastK.resize(numHeads);
    lastV.resize(numHeads);
    lastAttnWeights.resize(numHeads);
}

std::vector<std::vector<float>> TransformerBlock::forward(
    const std::vector<std::vector<float>>& inputs, bool training)
{
    size_t seqLen = inputs.size();
    lastInputs = inputs;

    lastNorm1Out = norm1.normalize(inputs);

    float scale = 1.0f / std::sqrt((float)headDim);
    std::vector<std::vector<float>> concat(seqLen, std::vector<float>(dimension, 0.0f));

    for (int h = 0; h < numHeads; h++) {
        int offset = h * headDim;
        auto Q = Wqs[h].multiplyBatch(lastNorm1Out);
        auto K = Wks[h].multiplyBatch(lastNorm1Out);
        auto V = Wvs[h].multiplyBatch(lastNorm1Out);
        lastQ[h] = Q; lastK[h] = K; lastV[h] = V;

        std::vector<std::vector<float>> scores(seqLen, std::vector<float>(seqLen, 0.0f));
        for (size_t i = 0; i < seqLen; i++)
            for (size_t j = 0; j < seqLen; j++) {
                if (j > i) { scores[i][j] = -1e9f; continue; }
                float dot = 0.0f;
                for (int d = 0; d < headDim; d++) dot += Q[i][d] * K[j][d];
                scores[i][j] = dot * scale;
            }

        for (size_t i = 0; i < seqLen; i++) {
            float maxS = *std::max_element(scores[i].begin(), scores[i].end());
            float sum = 0.0f;
            for (size_t j = 0; j < seqLen; j++) { scores[i][j] = std::exp(scores[i][j] - maxS); sum += scores[i][j]; }
            for (size_t j = 0; j < seqLen; j++) scores[i][j] /= (sum + 1e-9f);
        }
        lastAttnWeights[h] = scores;

        for (size_t i = 0; i < seqLen; i++)
            for (int d = 0; d < headDim; d++) {
                float ctx = 0.0f;
                for (size_t j = 0; j <= i; j++) ctx += scores[i][j] * V[j][d];
                concat[i][offset + d] = ctx;
            }
    }
    lastConcat = concat;

    auto proj = Wo.multiplyBatch(concat);

    attnDropoutMask.assign(seqLen, std::vector<float>(dimension, 1.0f));
    if (training && dropoutRate > 0.0f) {
        std::mt19937 rng(std::random_device{}());
        std::bernoulli_distribution dist(1.0f - dropoutRate);
        float sc = 1.0f / (1.0f - dropoutRate);
        for (size_t i = 0; i < seqLen; i++)
            for (int d = 0; d < dimension; d++) {
                attnDropoutMask[i][d] = dist(rng) ? sc : 0.0f;
                proj[i][d] *= attnDropoutMask[i][d];
            }
    }

    lastPostAttn.resize(seqLen, std::vector<float>(dimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            lastPostAttn[i][d] = inputs[i][d] + proj[i][d];

    lastNorm2Out = norm2.normalize(lastPostAttn);

    auto ffnOut = ffn.forward(lastNorm2Out, training);

    std::vector<std::vector<float>> output(seqLen, std::vector<float>(dimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            output[i][d] = lastPostAttn[i][d] + ffnOut[i][d];

    return output;
}

std::vector<std::vector<float>> TransformerBlock::backward(
    const std::vector<std::vector<float>>& gradients, float learningRate)
{
    size_t seqLen = gradients.size();
    if (seqLen == 0) return {};
    adamT++;

    auto dFFNOut = gradients;
    auto dNorm2Out = ffn.backward(dFFNOut, learningRate);
    auto dPostAttnFromNorm2 = norm2.backward(dNorm2Out);

    std::vector<std::vector<float>> dPostAttn(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dPostAttn[i][d] = gradients[i][d] + dPostAttnFromNorm2[i][d];

    auto dInputsDirect = dPostAttn;
    auto dProj = dPostAttn;

    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dProj[i][d] *= attnDropoutMask[i][d];

    std::vector<std::vector<float>> dConcat(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        dConcat[i] = Wo.multiplyTranspose(dProj[i]);

    for (size_t i = 0; i < seqLen; i++)
        for (int r = 0; r < dimension; r++)
            for (int c = 0; c < dimension; c++) {
                float g = dProj[i][r] * lastConcat[i][c];
                adamUp(Wo.at(r, c), mWo[r * dimension + c], vWo[r * dimension + c], g, learningRate, adamT);
            }

    float scale = 1.0f / std::sqrt((float)headDim);
    std::vector<std::vector<float>> dNorm1Out(seqLen, std::vector<float>(dimension, 0.0f));

    for (int h = 0; h < numHeads; h++) {
        int offset = h * headDim;
        const auto& Q = lastQ[h];
        const auto& K = lastK[h];
        const auto& V = lastV[h];
        const auto& A = lastAttnWeights[h];

        std::vector<std::vector<float>> dV(seqLen, std::vector<float>(headDim, 0.0f));
        std::vector<std::vector<float>> dA(seqLen, std::vector<float>(seqLen, 0.0f));

        for (size_t i = 0; i < seqLen; i++)
            for (size_t j = 0; j <= i; j++)
                for (int d = 0; d < headDim; d++) {
                    float dc = dConcat[i][offset + d];
                    dV[j][d] += A[i][j] * dc;
                    dA[i][j] += dc * V[j][d];
                }

        std::vector<std::vector<float>> dScores(seqLen, std::vector<float>(seqLen, 0.0f));
        for (size_t i = 0; i < seqLen; i++) {
            float dot = 0.0f;
            for (size_t k = 0; k <= i; k++) dot += dA[i][k] * A[i][k];
            for (size_t j = 0; j <= i; j++)
                dScores[i][j] = A[i][j] * (dA[i][j] - dot);
        }

        std::vector<std::vector<float>> dQ(seqLen, std::vector<float>(headDim, 0.0f));
        std::vector<std::vector<float>> dK(seqLen, std::vector<float>(headDim, 0.0f));

        for (size_t i = 0; i < seqLen; i++)
            for (size_t j = 0; j <= i; j++)
                for (int d = 0; d < headDim; d++) {
                    dQ[i][d] += dScores[i][j] * K[j][d] * scale;
                    dK[j][d] += dScores[i][j] * Q[i][d] * scale;
                }

        for (size_t i = 0; i < seqLen; i++)
            for (int r = 0; r < headDim; r++)
                for (int c = 0; c < dimension; c++) {
                    int idx = r * dimension + c;
                    adamUp(Wqs[h].at(r,c), mWqs[h][idx], vWqs[h][idx], dQ[i][r] * lastNorm1Out[i][c], learningRate, adamT);
                    adamUp(Wks[h].at(r,c), mWks[h][idx], vWks[h][idx], dK[i][r] * lastNorm1Out[i][c], learningRate, adamT);
                    adamUp(Wvs[h].at(r,c), mWvs[h][idx], vWvs[h][idx], dV[i][r] * lastNorm1Out[i][c], learningRate, adamT);
                }

        for (size_t i = 0; i < seqLen; i++) {
            auto gq = Wqs[h].multiplyTranspose(dQ[i]);
            auto gk = Wks[h].multiplyTranspose(dK[i]);
            auto gv = Wvs[h].multiplyTranspose(dV[i]);
            for (int d = 0; d < dimension; d++)
                dNorm1Out[i][d] += gq[d] + gk[d] + gv[d];
        }
    }

    auto dInputsFromNorm1 = norm1.backward(dNorm1Out);

    std::vector<std::vector<float>> dInputs(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dInputs[i][d] = dInputsDirect[i][d] + dInputsFromNorm1[i][d];

    return dInputs;
}

Matrix& TransformerBlock::getWq(int h) { return Wqs[h]; }
Matrix& TransformerBlock::getWk(int h) { return Wks[h]; }
Matrix& TransformerBlock::getWv(int h) { return Wvs[h]; }
Matrix& TransformerBlock::getWo()      { return Wo; }
FeedForwardNetwork& TransformerBlock::getFFN() { return ffn; }
