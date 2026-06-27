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

    lastAttnWeights.resize(numHeads);
    kCache.resize(numKVHeads);
    vCache.resize(numKVHeads);
    lastK.resize(numKVHeads);
    lastV.resize(numKVHeads);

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
        lastQ = Wq.multiplyBatch(lastNorm1Out);  // [seqLen, dim]
        auto fusedK = Wk.multiplyBatch(lastNorm1Out);  // [seqLen, numKVHeads*headDim]
        auto fusedV = Wv.multiplyBatch(lastNorm1Out);

        // RoPE applied in fused format
        applyRoPEFused(lastQ, numHeads, 0);
        applyRoPEFused(fusedK, numKVHeads, 0);

        // Split K and V into per-KV-head storage for attention and backward
        for (int kv = 0; kv < numKVHeads; kv++) {
            lastK[kv].assign(seqLen, std::vector<float>(headDim));
            lastV[kv].assign(seqLen, std::vector<float>(headDim));
            int kvOff = kv * headDim;
            for (size_t t = 0; t < seqLen; t++)
                for (int d = 0; d < headDim; d++) {
                    lastK[kv][t][d] = fusedK[t][kvOff + d];
                    lastV[kv][t][d] = fusedV[t][kvOff + d];
                }
        }

        // Per-head attention (GPU kernels)
        for (int h = 0; h < numHeads; h++) {
            int kv     = h * numKVHeads / numHeads;
            int offset = h * headDim;

            // Extract Q for this head from the fused lastQ
            std::vector<std::vector<float>> Qh(seqLen, std::vector<float>(headDim));
            for (size_t t = 0; t < seqLen; t++)
                for (int d = 0; d < headDim; d++)
                    Qh[t][d] = lastQ[t][offset + d];

            auto attn = gpuScaledCausalAttention(Qh, lastK[kv], lastV[kv]);
            lastAttnWeights[h] = attn.weights;

            for (size_t i = 0; i < seqLen; i++)
                for (int d = 0; d < headDim; d++)
                    concat[i][offset + d] = attn.context[i][d];
        }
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
        lastK.assign(numKVHeads, {});
        lastV.assign(numKVHeads, {});
        lastAttnWeights.assign(numHeads, {});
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

    {
        std::vector<float> flatGradWo((size_t)dimension * dimension, 0.0f);
        for (size_t i = 0; i < seqLen; i++)
            for (int r = 0; r < dimension; r++)
                for (int c = 0; c < dimension; c++)
                    flatGradWo[r * dimension + c] += dProj[i][r] * lastConcat[i][c];
        Wo.adamUpdate(flatGradWo, learningRate);
    }

    // --- Attention backward (unchanged — still per-head) ---
    float scale = 1.0f / std::sqrt((float)headDim);

    std::vector<std::vector<std::vector<float>>> dQ_all(numHeads,
        std::vector<std::vector<float>>(seqLen, std::vector<float>(headDim, 0.0f)));
    std::vector<std::vector<std::vector<float>>> dK_kv(numKVHeads,
        std::vector<std::vector<float>>(seqLen, std::vector<float>(headDim, 0.0f)));
    std::vector<std::vector<std::vector<float>>> dV_kv(numKVHeads,
        std::vector<std::vector<float>>(seqLen, std::vector<float>(headDim, 0.0f)));

    for (int h = 0; h < numHeads; h++) {
        int kv     = h * numKVHeads / numHeads;
        int offset = h * headDim;

        // Extract per-head Q from fused lastQ
        std::vector<std::vector<float>> Qh(seqLen, std::vector<float>(headDim));
        for (size_t t = 0; t < seqLen; t++)
            for (int d = 0; d < headDim; d++)
                Qh[t][d] = lastQ[t][offset + d];

        const auto& K = lastK[kv];
        const auto& V = lastV[kv];
        const auto& A = lastAttnWeights[h];

        std::vector<std::vector<float>> dV_h(seqLen, std::vector<float>(headDim, 0.0f));
        std::vector<std::vector<float>> dA(seqLen, std::vector<float>(seqLen, 0.0f));

        for (size_t i = 0; i < seqLen; i++)
            for (size_t j = 0; j <= i; j++)
                for (int d = 0; d < headDim; d++) {
                    float dc = dConcat[i][offset + d];
                    dV_h[j][d] += A[i][j] * dc;
                    dA[i][j]   += dc * V[j][d];
                }

        std::vector<std::vector<float>> dScores(seqLen, std::vector<float>(seqLen, 0.0f));
        for (size_t i = 0; i < seqLen; i++) {
            float dot = 0.0f;
            for (size_t k2 = 0; k2 <= i; k2++) dot += dA[i][k2] * A[i][k2];
            for (size_t j = 0; j <= i; j++)
                dScores[i][j] = A[i][j] * (dA[i][j] - dot);
        }

        std::vector<std::vector<float>> dK_h(seqLen, std::vector<float>(headDim, 0.0f));
        for (size_t i = 0; i < seqLen; i++)
            for (size_t j = 0; j <= i; j++)
                for (int d = 0; d < headDim; d++) {
                    dQ_all[h][i][d] += dScores[i][j] * K[j][d] * scale;
                    dK_h[j][d]      += dScores[i][j] * Qh[i][d] * scale;
                }

        // Inverse RoPE on per-head dQ/dK
        applyRoPEInverse(dQ_all[h], 0);
        applyRoPEInverse(dK_h, 0);

        for (size_t i = 0; i < seqLen; i++)
            for (int d = 0; d < headDim; d++) {
                dK_kv[kv][i][d] += dK_h[i][d];
                dV_kv[kv][i][d] += dV_h[i][d];
            }
    }

    // --- Phase 11: Fused Wq/Wk/Wv gradient accumulation ---
    // Accumulate all head gradients into one fused weight gradient per matrix.
    // One adamUpdate per projection instead of numHeads/numKVHeads.
    int kvDim = numKVHeads * headDim;
    std::vector<std::vector<float>> dNorm1Out(seqLen, std::vector<float>(dimension, 0.0f));

    {
        std::vector<float> flatGradWq((size_t)dimension * dimension, 0.0f);
        for (int h = 0; h < numHeads; h++) {
            int offset = h * headDim;
            for (size_t i = 0; i < seqLen; i++)
                for (int r = 0; r < headDim; r++)
                    for (int c = 0; c < dimension; c++)
                        flatGradWq[(offset + r) * dimension + c] +=
                            dQ_all[h][i][r] * lastNorm1Out[i][c];
        }
        Wq.adamUpdate(flatGradWq, learningRate);
    }
    {
        std::vector<float> flatGradWk((size_t)kvDim * dimension, 0.0f);
        std::vector<float> flatGradWv((size_t)kvDim * dimension, 0.0f);
        for (int kv = 0; kv < numKVHeads; kv++) {
            int offset = kv * headDim;
            for (size_t i = 0; i < seqLen; i++)
                for (int r = 0; r < headDim; r++)
                    for (int c = 0; c < dimension; c++) {
                        flatGradWk[(offset + r) * dimension + c] +=
                            dK_kv[kv][i][r] * lastNorm1Out[i][c];
                        flatGradWv[(offset + r) * dimension + c] +=
                            dV_kv[kv][i][r] * lastNorm1Out[i][c];
                    }
        }
        Wk.adamUpdate(flatGradWk, learningRate);
        Wv.adamUpdate(flatGradWv, learningRate);
    }

    // dNorm1Out: Phase 12 — one batched GEMM per projection instead of seqLen separate calls
    {
        std::vector<std::vector<float>> dQ_flat(seqLen, std::vector<float>(dimension, 0.0f));
        for (int h = 0; h < numHeads; h++) {
            int offset = h * headDim;
            for (size_t i = 0; i < seqLen; i++)
                for (int d = 0; d < headDim; d++)
                    dQ_flat[i][offset + d] = dQ_all[h][i][d];
        }
        auto gq_batch = Wq.multiplyBatchTranspose(dQ_flat);
        for (size_t i = 0; i < seqLen; i++)
            for (int d = 0; d < dimension; d++) dNorm1Out[i][d] += gq_batch[i][d];
    }
    {
        std::vector<std::vector<float>> dK_flat(seqLen, std::vector<float>(kvDim, 0.0f));
        std::vector<std::vector<float>> dV_flat(seqLen, std::vector<float>(kvDim, 0.0f));
        for (int kv = 0; kv < numKVHeads; kv++) {
            int offset = kv * headDim;
            for (size_t i = 0; i < seqLen; i++)
                for (int d = 0; d < headDim; d++) {
                    dK_flat[i][offset + d] = dK_kv[kv][i][d];
                    dV_flat[i][offset + d] = dV_kv[kv][i][d];
                }
        }
        auto gk_batch = Wk.multiplyBatchTranspose(dK_flat);
        auto gv_batch = Wv.multiplyBatchTranspose(dV_flat);
        for (size_t i = 0; i < seqLen; i++)
            for (int d = 0; d < dimension; d++) dNorm1Out[i][d] += gk_batch[i][d] + gv_batch[i][d];
    }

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
