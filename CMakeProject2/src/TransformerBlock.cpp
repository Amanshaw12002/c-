#include "../include/TransformerBlock.h"
#include <cmath>
#include <algorithm>
#include <random>

TransformerBlock::TransformerBlock(int dimension, int numHeads, int numKVHeads, float dropout)
    : numHeads(numHeads),
      numKVHeads(numKVHeads),
      dimension(dimension),
      headDim(dimension / numHeads),
      dropoutRate(dropout),
      ffn(dimension),
      // Phase 11: fused projection matrices — one GEMM per projection instead of one per head.
      // Cuts H2D/D2H transfers from (numHeads + 2*numKVHeads) per layer to 3.
      Wq(dimension,                   dimension),   // [dim, dim]
      Wk(numKVHeads * (dimension / numHeads), dimension),  // [kvDim, dim]
      Wv(numKVHeads * (dimension / numHeads), dimension),
      Wo(dimension, dimension)
{
    ffn.setDropout(dropout);

    kCache.resize(numKVHeads);
    vCache.resize(numKVHeads);

    constexpr int maxPos = 4096;
    ropeCosTbl.assign(maxPos, std::vector<float>(headDim));
    ropeSinTbl.assign(maxPos, std::vector<float>(headDim));
    for (int pos = 0; pos < maxPos; pos++) {
        for (int i = 0; i < headDim / 2; i++) {
            float theta = 1.0f / std::pow(10000.0f, 2.0f * i / (float)headDim);
            float angle = (float)pos * theta;
            ropeCosTbl[pos][2 * i]     = std::cos(angle);
            ropeCosTbl[pos][2 * i + 1] = std::cos(angle);
            ropeSinTbl[pos][2 * i]     = std::sin(angle);
            ropeSinTbl[pos][2 * i + 1] = std::sin(angle);
        }
    }
}

// Apply RoPE to a fused [seqLen, nH*headDim] tensor in-place.
// Each headDim-sized chunk is rotated independently.
void TransformerBlock::applyRoPEFused(
    std::vector<std::vector<float>>& vecs, int nH, int startPos)
{
    for (size_t i = 0; i < vecs.size(); i++) {
        int pos = startPos + (int)i;
        for (int h = 0; h < nH; h++) {
            int base = h * headDim;
            for (int k = 0; k < headDim / 2; k++) {
                float c  = ropeCosTbl[pos][2 * k];
                float s  = ropeSinTbl[pos][2 * k];
                float v0 = vecs[i][base + 2 * k];
                float v1 = vecs[i][base + 2 * k + 1];
                vecs[i][base + 2 * k]     = v0 * c - v1 * s;
                vecs[i][base + 2 * k + 1] = v0 * s + v1 * c;
            }
        }
    }
}

void TransformerBlock::applyRoPEInverseFused(
    std::vector<std::vector<float>>& vecs, int nH, int startPos)
{
    for (size_t i = 0; i < vecs.size(); i++) {
        int pos = startPos + (int)i;
        for (int h = 0; h < nH; h++) {
            int base = h * headDim;
            for (int k = 0; k < headDim / 2; k++) {
                float c  = ropeCosTbl[pos][2 * k];
                float s  = ropeSinTbl[pos][2 * k];
                float v0 = vecs[i][base + 2 * k];
                float v1 = vecs[i][base + 2 * k + 1];
                vecs[i][base + 2 * k]     =  v0 * c + v1 * s;
                vecs[i][base + 2 * k + 1] = -v0 * s + v1 * c;
            }
        }
    }
}

// Per-head variant (still used for inference KV cache when per-head is sliced)
void TransformerBlock::applyRoPE(std::vector<std::vector<float>>& vecs, int startPos)
{
    for (size_t i = 0; i < vecs.size(); i++) {
        int pos = startPos + (int)i;
        auto& v = vecs[i];
        for (int k = 0; k < headDim / 2; k++) {
            float c = ropeCosTbl[pos][2 * k];
            float s = ropeSinTbl[pos][2 * k];
            float v0 = v[2 * k], v1 = v[2 * k + 1];
            v[2 * k]     = v0 * c - v1 * s;
            v[2 * k + 1] = v0 * s + v1 * c;
        }
    }
}

void TransformerBlock::applyRoPEInverse(std::vector<std::vector<float>>& vecs, int startPos)
{
    for (size_t i = 0; i < vecs.size(); i++) {
        int pos = startPos + (int)i;
        auto& v = vecs[i];
        for (int k = 0; k < headDim / 2; k++) {
            float c = ropeCosTbl[pos][2 * k];
            float s = ropeSinTbl[pos][2 * k];
            float v0 = v[2 * k], v1 = v[2 * k + 1];
            v[2 * k]     =  v0 * c + v1 * s;
            v[2 * k + 1] = -v0 * s + v1 * c;
        }
    }
}

void TransformerBlock::clearKVCache()
{
    for (int kv = 0; kv < numKVHeads; kv++) {
        kCache[kv].clear();
        vCache[kv].clear();
    }
}

std::vector<std::vector<float>> TransformerBlock::forward(
    const std::vector<std::vector<float>>& inputs, bool training)
{
    size_t seqLen = inputs.size();
    lastInputs   = inputs;
    lastNorm1Out = norm1.normalize(inputs);

    std::vector<std::vector<float>> concat(seqLen, std::vector<float>(dimension, 0.0f));

    if (training) {
        // --- Phase 11: Fused Q/K/V projection (3 GEMMs instead of numHeads+2*numKVHeads) ---
        lastQ  = Wq.multiplyBatch(lastNorm1Out);  // [seqLen, dim]
        lastKf = Wk.multiplyBatch(lastNorm1Out);  // [seqLen, numKVHeads*headDim]
        lastVf = Wv.multiplyBatch(lastNorm1Out);

        // RoPE applied in fused format
        applyRoPEFused(lastQ,  numHeads,   0);
        applyRoPEFused(lastKf, numKVHeads, 0);

        // Phase 19: fused multi-head FA2 — one launch covers all heads, no per-head
        // split/concat loops or transfers; GQA mapping happens in-kernel
        auto fa = gpuFlashCausalAttentionFused(lastQ, lastKf, lastVf, numHeads, numKVHeads);
        lastAttnLf = std::move(fa.L);
        concat     = std::move(fa.context);
    } else {
        // Inference: build KV cache with fused projection
        int startPos = (int)kCache[0].size();

        auto fusedK = Wk.multiplyBatch(lastNorm1Out);
        auto fusedV = Wv.multiplyBatch(lastNorm1Out);
        applyRoPEFused(fusedK, numKVHeads, startPos);

        for (size_t j = 0; j < seqLen; j++) {
            for (int kv = 0; kv < numKVHeads; kv++) {
                std::vector<float> k_slice(headDim), v_slice(headDim);
                int kvOff = kv * headDim;
                std::copy(fusedK[j].begin() + kvOff, fusedK[j].begin() + kvOff + headDim, k_slice.begin());
                std::copy(fusedV[j].begin() + kvOff, fusedV[j].begin() + kvOff + headDim, v_slice.begin());
                kCache[kv].push_back(std::move(k_slice));
                vCache[kv].push_back(std::move(v_slice));
            }
        }

        // Fused Q projection + per-head attention over KV cache
        auto fusedQ = Wq.multiplyBatch(lastNorm1Out);
        applyRoPEFused(fusedQ, numHeads, startPos);

        float scale = 1.0f / std::sqrt((float)headDim);
        for (int h = 0; h < numHeads; h++) {
            int kv     = h * numKVHeads / numHeads;
            int offset = h * headDim;
            int cacheLen = (int)kCache[kv].size();

            for (size_t i = 0; i < seqLen; i++) {
                int maxJ = cacheLen - (int)seqLen + (int)i + 1;
                std::vector<float> scores(maxJ);
                for (int j = 0; j < maxJ; j++) {
                    float dot = 0.0f;
                    for (int d = 0; d < headDim; d++)
                        dot += fusedQ[i][offset + d] * kCache[kv][j][d];
                    scores[j] = dot * scale;
                }
                float maxS = *std::max_element(scores.begin(), scores.end());
                float sum  = 0.0f;
                for (float& s : scores) { s = std::exp(s - maxS); sum += s; }
                for (float& s : scores) s /= (sum + 1e-9f);
                for (int d = 0; d < headDim; d++) {
                    float ctx = 0.0f;
                    for (int j = 0; j < maxJ; j++) ctx += scores[j] * vCache[kv][j][d];
                    concat[i][offset + d] = ctx;
                }
            }
        }
    }

    lastConcat = concat;
    auto proj  = Wo.multiplyBatch(concat);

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
    auto ffnOut  = ffn.forward(lastNorm2Out, training);

    std::vector<std::vector<float>> output(seqLen, std::vector<float>(dimension));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            output[i][d] = lastPostAttn[i][d] + ffnOut[i][d];

    // Phase 10: gradient checkpointing — free heavy tensors, recompute in backward
    if (useGradCheckpoint && training) {
        checkpointInput = lastInputs;
        savedAttnMask   = attnDropoutMask;
        savedFFNMask    = ffn.getDropoutMask();

        lastNorm1Out = {};
        lastQ        = {};
        lastKf       = {};
        lastVf       = {};
        lastAttnLf   = {};
        lastConcat   = {};
        lastPostAttn = {};
        lastNorm2Out = {};
    }

    return output;
}

std::vector<std::vector<float>> TransformerBlock::backward(
    const std::vector<std::vector<float>>& gradients, float learningRate)
{
    size_t seqLen = gradients.size();
    if (seqLen == 0) return {};

    // Phase 10: recompute forward activations if checkpointing cleared them
    if (useGradCheckpoint && !checkpointInput.empty()) {
        forward(checkpointInput, true);
        attnDropoutMask = savedAttnMask;
        ffn.restoreDropoutMask(std::move(savedFFNMask));
        checkpointInput = {};
        savedAttnMask   = {};
        savedFFNMask    = {};
    }

    adamT++;

    // --- FFN backward ---
    auto dNorm2Out         = ffn.backward(gradients, learningRate);
    auto dPostAttnFromNorm2 = norm2.backward(dNorm2Out);

    std::vector<std::vector<float>> dPostAttn(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dPostAttn[i][d] = gradients[i][d] + dPostAttnFromNorm2[i][d];

    auto dInputsDirect = dPostAttn;
    auto dProj         = dPostAttn;

    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dProj[i][d] *= attnDropoutMask[i][d];

    // --- Wo backward ---
    // Phase 12: one batched GEMM instead of seqLen separate Wo^T × dProj[i] calls
    auto dConcat = Wo.multiplyBatchTranspose(dProj);

    // Phase 13: Wo weight gradient via GEMM (replaces O(seqLen×dim²) CPU loop)
    Wo.adamUpdateGEMM(dProj, lastConcat, learningRate);

    // --- Phase 19: fused multi-head FA2 backward — one launch for all heads.
    // dConcat is already the fused dO; lastConcat is the fused O. Gradients come
    // back in fused layout (dQ [N,dim], dK/dV [N,kvDim] GQA-reduced on device),
    // so they feed the weight/input GEMMs directly with no per-head assembly.
    auto g = gpuFlashCausalAttentionFusedBwd(lastQ, lastKf, lastVf,
                                             lastConcat, dConcat, lastAttnLf,
                                             numHeads, numKVHeads);

    // Inverse RoPE on dQ and dK (gradients are in rotated space)
    applyRoPEInverseFused(g.dQ, numHeads,   0);
    applyRoPEInverseFused(g.dK, numKVHeads, 0);

    std::vector<std::vector<float>> dNorm1Out(seqLen, std::vector<float>(dimension, 0.0f));

    // Phase 13: weight grads via GEMM; Phase 12: input grads via batched GEMMs
    Wq.adamUpdateGEMM(g.dQ, lastNorm1Out, learningRate);
    Wk.adamUpdateGEMM(g.dK, lastNorm1Out, learningRate);
    Wv.adamUpdateGEMM(g.dV, lastNorm1Out, learningRate);

    auto gq_batch = Wq.multiplyBatchTranspose(g.dQ);
    auto gk_batch = Wk.multiplyBatchTranspose(g.dK);
    auto gv_batch = Wv.multiplyBatchTranspose(g.dV);
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dNorm1Out[i][d] += gq_batch[i][d] + gk_batch[i][d] + gv_batch[i][d];

    auto dInputsFromNorm1 = norm1.backward(dNorm1Out);

    std::vector<std::vector<float>> dInputs(seqLen, std::vector<float>(dimension, 0.0f));
    for (size_t i = 0; i < seqLen; i++)
        for (int d = 0; d < dimension; d++)
            dInputs[i][d] = dInputsDirect[i][d] + dInputsFromNorm1[i][d];

    return dInputs;
}

// Phase 9: enable FP16 compute for all projection matrices
void TransformerBlock::enableFP16()
{
    Wq.enableFP16();
    Wk.enableFP16();
    Wv.enableFP16();
    Wo.enableFP16();
    ffn.getW1().enableFP16();
    ffn.getW2().enableFP16();
    ffn.getW3().enableFP16();
}

Matrix& TransformerBlock::getWq()           { return Wq; }
Matrix& TransformerBlock::getWk()           { return Wk; }
Matrix& TransformerBlock::getWv()           { return Wv; }
Matrix& TransformerBlock::getWo()           { return Wo; }
FeedForwardNetwork& TransformerBlock::getFFN() { return ffn; }
