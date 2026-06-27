#pragma once
#include <vector>
#include "Matrix.h"
#include "LayerNorm.h"
#include "FeedForwardNetwork.h"

class TransformerBlock {
public:
    TransformerBlock(int dimension, int numHeads, int numKVHeads, float dropout = 0.0f);

    std::vector<std::vector<float>> forward(const std::vector<std::vector<float>>& inputs, bool training = false);
    std::vector<std::vector<float>> backward(const std::vector<std::vector<float>>& gradients, float learningRate);

    void clearKVCache();

    // Phase 9: enable FP16 compute for all weight matrices in this block
    void enableFP16();

    // Phase 10: gradient checkpointing — saves only the layer input during forward;
    // recomputes activations during backward to reduce peak activation memory.
    void setGradCheckpoint(bool enable) { useGradCheckpoint = enable; }
    bool getGradCheckpoint() const { return useGradCheckpoint; }

    // Phase 11: fused accessors — one matrix per projection, not one per head
    Matrix& getWq();
    Matrix& getWk();
    Matrix& getWv();
    Matrix& getWo();
    FeedForwardNetwork& getFFN();

    int getNumKVHeads() const { return numKVHeads; }

private:
    int numHeads;
    int numKVHeads;
    int dimension;
    int headDim;
    float dropoutRate;

    LayerNorm norm1;
    LayerNorm norm2;
    FeedForwardNetwork ffn;

    // Phase 11: fused projection matrices (single GEMM per projection, not one per head)
    // Wq: [dim, dim]              = [numHeads*headDim, dim]
    // Wk: [numKVHeads*headDim, dim]
    // Wv: [numKVHeads*headDim, dim]
    Matrix Wq;
    Matrix Wk;
    Matrix Wv;
    Matrix Wo;

    int adamT = 0;

    std::vector<std::vector<float>> ropeCosTbl;
    std::vector<std::vector<float>> ropeSinTbl;

    std::vector<std::vector<std::vector<float>>> kCache;
    std::vector<std::vector<std::vector<float>>> vCache;

    std::vector<std::vector<float>> lastInputs;
    std::vector<std::vector<float>> lastNorm1Out;
    std::vector<std::vector<float>> lastPostAttn;
    std::vector<std::vector<float>> lastNorm2Out;
    // lastQ stored fused [seqLen, dim]; lastK/lastV split per-KV-head for backward reuse
    std::vector<std::vector<float>>              lastQ;   // [seqLen, dim]
    std::vector<std::vector<std::vector<float>>> lastK;   // [numKVHeads, seqLen, headDim]
    std::vector<std::vector<std::vector<float>>> lastV;   // [numKVHeads, seqLen, headDim]
    // Phase 15: FA2 replaces O(N²) weight storage with O(N) log-sum-exp normaliser per head
    std::vector<std::vector<float>>              lastAttnL;    // [numHeads, seqLen]
    std::vector<std::vector<std::vector<float>>> lastAttnOut;  // [numHeads, seqLen, headDim]
    std::vector<std::vector<float>> lastConcat;
    std::vector<std::vector<float>> attnDropoutMask;

    // Phase 10: gradient checkpointing state
    bool useGradCheckpoint = false;
    std::vector<std::vector<float>> checkpointInput;
    std::vector<std::vector<float>> savedAttnMask;
    std::vector<std::vector<float>> savedFFNMask;

    // Apply RoPE to fused [seqLen, nH*headDim] tensor (all heads in one array)
    void applyRoPEFused(std::vector<std::vector<float>>& vecs, int nH, int startPos);
    void applyRoPEInverseFused(std::vector<std::vector<float>>& vecs, int nH, int startPos);
    // Per-head variant kept for KV-cache inference slices
    void applyRoPE(std::vector<std::vector<float>>& vecs, int startPos);
    void applyRoPEInverse(std::vector<std::vector<float>>& vecs, int startPos);
};
