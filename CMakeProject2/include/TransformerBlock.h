#pragma once
#include <vector>
#include "Matrix.h"
#include "LayerNorm.h"
#include "FeedForwardNetwork.h"

class TransformerBlock {
public:
    TransformerBlock(int dimension, int numHeads, float dropout = 0.0f);

    std::vector<std::vector<float>> forward(const std::vector<std::vector<float>>& inputs, bool training = false);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients, float learningRate);

    Matrix& getWq(int head);
    Matrix& getWk(int head);
    Matrix& getWv(int head);
    Matrix& getWo();
    FeedForwardNetwork& getFFN();

private:
    int numHeads;
    int dimension;
    int headDim;
    float dropoutRate;

    LayerNorm norm1;
    LayerNorm norm2;
    FeedForwardNetwork ffn;

    std::vector<Matrix> Wqs, Wks, Wvs;
    Matrix Wo;

    std::vector<std::vector<float>> mWqs, vWqs;
    std::vector<std::vector<float>> mWks, vWks;
    std::vector<std::vector<float>> mWvs, vWvs;
    std::vector<float> mWo, vWo;
    int adamT = 0;

    std::vector<std::vector<float>> lastInputs;
    std::vector<std::vector<float>> lastNorm1Out;
    std::vector<std::vector<float>> lastPostAttn;
    std::vector<std::vector<float>> lastNorm2Out;
    std::vector<std::vector<std::vector<float>>> lastQ;
    std::vector<std::vector<std::vector<float>>> lastK;
    std::vector<std::vector<std::vector<float>>> lastV;
    std::vector<std::vector<std::vector<float>>> lastAttnWeights;
    std::vector<std::vector<float>> lastConcat;
    std::vector<std::vector<float>> attnDropoutMask;
};
