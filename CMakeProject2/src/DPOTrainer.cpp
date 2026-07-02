#include "../include/DPOTrainer.h"
#include "../include/Dataset.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <fstream>

DPOTrainer::DPOTrainer(ModelConfig config, const std::string& refModelPath, float beta)
    : cfg(config), policy(config), reference(config), beta(beta)
{
    bool safetensors = refModelPath.size() > 12 &&
                       refModelPath.compare(refModelPath.size() - 12, 12, ".safetensors") == 0;
    bool ok = safetensors ? reference.loadSafetensors(refModelPath) : reference.load(refModelPath);
    if (ok) ok = safetensors ? policy.loadSafetensors(refModelPath) : policy.load(refModelPath);
    if (ok) std::cout << "[DPO] Loaded reference and policy from " << refModelPath << "\n";
    else    std::cerr << "[DPO] Architecture mismatch — DPO cannot proceed without a compatible model.\n";
}

float DPOTrainer::getLR() const
{
    if (globalStep < cfg.warmupSteps)
        return cfg.peakLR * ((float)(globalStep + 1) / (float)cfg.warmupSteps);
    float progress = (float)(globalStep - cfg.warmupSteps)
                   / (float)std::max(1, cfg.totalSteps - cfg.warmupSteps);
    return cfg.minLR + 0.5f * (cfg.peakLR - cfg.minLR) * (1.0f + std::cos(3.14159265f * progress));
}

InstructExample DPOTrainer::makeSeqExample(
    const std::vector<int>& promptIds,
    const std::vector<int>& responseIds,
    int maxLen)
{
    return Dataset::makeInstructExample(promptIds, responseIds, 2, maxLen);
}

std::vector<std::vector<float>> DPOTrainer::seqForward(Model& model, const std::vector<int>& ids)
{
    model.clearKVCache();
    // Use inference (no dropout) but full-sequence (prefill) — clearing cache ensures fresh computation
    return model.forwardAll(ids, false);
}

float DPOTrainer::computeLogProb(
    Model& model,
    const std::vector<int>& inputIds,
    const std::vector<int>& targetIds,
    const std::vector<float>& weights)
{
    auto allLogits = seqForward(model, inputIds);
    int vocabSize = (int)allLogits[0].size();
    float logProb = 0.0f;

    for (int t = 0; t < (int)allLogits.size(); t++) {
        if (weights[t] == 0.0f) continue;
        float maxL = *std::max_element(allLogits[t].begin(), allLogits[t].end());
        float sumE = 0.0f;
        std::vector<float> probs(vocabSize);
        for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(allLogits[t][i] - maxL); sumE += probs[i]; }
        for (auto& p : probs) p /= (sumE + 1e-9f);
        logProb += std::log(std::max(probs[targetIds[t]], 1e-7f));
    }
    return logProb;
}

void DPOTrainer::trainSeq(const InstructExample& ex, float dpoWeight)
{
    float lr = getLR();

    policy.clearKVCache();
    auto allLogits = policy.forwardAll(ex.inputIds, true);

    int vocabSize = (int)allLogits[0].size();
    int seqLen    = (int)allLogits.size();

    std::vector<std::vector<float>> allGrads(seqLen, std::vector<float>(vocabSize, 0.0f));

    for (int t = 0; t < seqLen; t++) {
        if (ex.weights[t] == 0.0f) continue;
        float maxL = *std::max_element(allLogits[t].begin(), allLogits[t].end());
        float sumE = 0.0f;
        std::vector<float> probs(vocabSize);
        for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(allLogits[t][i] - maxL); sumE += probs[i]; }
        for (auto& p : probs) p /= (sumE + 1e-9f);

        allGrads[t] = probs;
        allGrads[t][ex.targetIds[t]] -= 1.0f;
        for (auto& g : allGrads[t]) g *= dpoWeight;
    }

    std::vector<float> wVec(seqLen, 0.0f);
    for (int t = 0; t < seqLen; t++) wVec[t] = (ex.weights[t] > 0.0f) ? std::abs(dpoWeight) : 0.0f;

    policy.getOutputLayer().updateWeightsSeq(allGrads, wVec, lr);

    auto hiddenGrads = policy.getOutputLayer().backwardInputAll(allGrads);
    float norm = 0.0f;
    for (auto& row : hiddenGrads) for (float v : row) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > 1.0f) { float s = 1.0f / norm; for (auto& row : hiddenGrads) for (auto& v : row) v *= s; }

    policy.backwardSeq(hiddenGrads, lr);
}

DPOResult DPOTrainer::trainStep(const PreferenceExample& ex)
{
    auto chosenEx   = makeSeqExample(ex.promptIds, ex.chosenIds,   cfg.contextLength);
    auto rejectedEx = makeSeqExample(ex.promptIds, ex.rejectedIds, cfg.contextLength);

    float logPiChosen   = computeLogProb(policy,    chosenEx.inputIds,   chosenEx.targetIds,   chosenEx.weights);
    float logPiRejected = computeLogProb(policy,    rejectedEx.inputIds, rejectedEx.targetIds, rejectedEx.weights);
    float logRefChosen  = computeLogProb(reference, chosenEx.inputIds,   chosenEx.targetIds,   chosenEx.weights);
    float logRefRej     = computeLogProb(reference, rejectedEx.inputIds, rejectedEx.targetIds, rejectedEx.weights);

    float margin = beta * ((logPiChosen - logRefChosen) - (logPiRejected - logRefRej));
    float sigma  = 1.0f / (1.0f + std::exp(-margin));
    float loss   = -std::log(sigma + 1e-7f);
    float w      = beta * (1.0f - sigma);

    trainSeq(chosenEx,   -w);
    trainSeq(rejectedEx, +w);

    globalStep++;
    return { loss, logPiChosen - logRefChosen, logPiRejected - logRefRej };
}

void DPOTrainer::saveCheckpoint(const std::string& dir)
{
    policy.save(dir + "/model_dpo.txt");
    std::ofstream meta(dir + "/step_dpo.txt");
    meta << globalStep << "\n";
    std::cout << "[DPO] Saved at step " << globalStep << "\n";
}

void DPOTrainer::loadCheckpoint(const std::string& dir)
{
    bool ok = policy.load(dir + "/model_dpo.txt");
    if (ok) {
        std::ifstream meta(dir + "/step_dpo.txt");
        if (meta.is_open()) meta >> globalStep;
        std::cout << "[DPO] Loaded from step " << globalStep << "\n";
    } else {
        std::cout << "[DPO] Architecture mismatch — starting DPO from step 0.\n";
    }
}
