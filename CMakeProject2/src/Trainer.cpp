#include "../include/Trainer.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <fstream>

Trainer::Trainer(ModelConfig config)
    : cfg(config), model(config)
{}

float Trainer::getLR() const
{
    if (globalStep < cfg.warmupSteps)
        return cfg.peakLR * (float(globalStep + 1) / float(cfg.warmupSteps));

    float progress = float(globalStep - cfg.warmupSteps)
                   / float(std::max(1, cfg.totalSteps - cfg.warmupSteps));
    return cfg.minLR + 0.5f * (cfg.peakLR - cfg.minLR) * (1.0f + std::cos(3.14159265f * progress));
}

static void clipGrad(std::vector<float>& g, float maxNorm = 1.0f)
{
    float norm = 0.0f;
    for (float v : g) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > maxNorm) { float s = maxNorm / norm; for (auto& v : g) v *= s; }
}

static void clipGrad2D(std::vector<std::vector<float>>& g, float maxNorm = 1.0f)
{
    float norm = 0.0f;
    for (auto& row : g) for (float v : row) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > maxNorm) { float s = maxNorm / norm; for (auto& row : g) for (auto& v : row) v *= s; }
}

float Trainer::trainStep(const std::vector<int>& ids, int targetId)
{
    float lr = getLR();

    auto logits = model.forward(ids, true);

    int vocabSize = (int)logits.size();
    std::vector<float> probs(vocabSize);
    float maxL = *std::max_element(logits.begin(), logits.end());
    float sumE = 0.0f;
    for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(logits[i] - maxL); sumE += probs[i]; }
    for (auto& p : probs) p /= (sumE + 1e-9f);

    auto outputGrad = model.getOutputLayer().backward(probs, targetId);
    clipGrad(outputGrad);

    auto hiddenGrad1D = model.getOutputLayer().backwardInput(outputGrad);
    clipGrad(hiddenGrad1D);

    std::vector<std::vector<float>> hiddenGrads(ids.size(), std::vector<float>(hiddenGrad1D.size(), 0.0f));
    hiddenGrads.back() = hiddenGrad1D;
    clipGrad2D(hiddenGrads);

    model.backward(hiddenGrads, outputGrad, lr);
    globalStep++;

    return lossFn.compute(probs, targetId);
}

float Trainer::trainStepSeq(const InstructExample& ex)
{
    float lr = getLR();

    auto allLogits = model.forwardAll(ex.inputIds, true);

    int vocabSize = (int)allLogits[0].size();
    int seqLen    = (int)allLogits.size();

    std::vector<std::vector<float>> allGrads(seqLen, std::vector<float>(vocabSize, 0.0f));
    float totalLoss   = 0.0f;
    float totalWeight = 0.0f;

    for (int t = 0; t < seqLen; t++) {
        if (ex.weights[t] == 0.0f) continue;

        float maxL = *std::max_element(allLogits[t].begin(), allLogits[t].end());
        float sumE = 0.0f;
        std::vector<float> probs(vocabSize);
        for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(allLogits[t][i] - maxL); sumE += probs[i]; }
        for (auto& p : probs) p /= (sumE + 1e-9f);

        allGrads[t] = probs;
        allGrads[t][ex.targetIds[t]] -= 1.0f;
        for (auto& g : allGrads[t]) g *= ex.weights[t];

        totalLoss   += -std::log(std::max(probs[ex.targetIds[t]], 1e-7f)) * ex.weights[t];
        totalWeight += ex.weights[t];
    }

    model.getOutputLayer().updateWeightsSeq(allGrads, ex.weights, lr);

    auto hiddenGrads = model.getOutputLayer().backwardInputAll(allGrads);
    clipGrad2D(hiddenGrads);
    model.backwardSeq(hiddenGrads, lr);

    globalStep++;
    return (totalWeight > 0.0f) ? totalLoss / totalWeight : 0.0f;
}

EpochResult Trainer::trainEpoch(
    const std::vector<TrainingExample>& trainSet,
    const std::vector<TrainingExample>& valSet)
{
    float totalLoss = 0.0f;
    for (const auto& ex : trainSet)
        totalLoss += trainStep(ex.inputIds, ex.targetId);

    float trainLoss = totalLoss / (float)trainSet.size();
    float vLoss     = evalLoss(valSet);
    float ppl       = std::exp(vLoss);

    return { trainLoss, vLoss, ppl };
}

EpochResult Trainer::trainInstructEpoch(
    const std::vector<InstructExample>& trainSet,
    const std::vector<InstructExample>& valSet)
{
    float totalLoss = 0.0f;
    for (const auto& ex : trainSet)
        totalLoss += trainStepSeq(ex);

    float trainLoss = totalLoss / (float)trainSet.size();
    float vLoss     = evalInstructLoss(valSet);
    float ppl       = std::exp(vLoss);

    return { trainLoss, vLoss, ppl };
}

float Trainer::evalLoss(const std::vector<TrainingExample>& examples)
{
    if (examples.empty()) return 0.0f;
    float total = 0.0f;
    for (const auto& ex : examples) {
        model.clearKVCache();  // eval uses the inference path — stale cache corrupts attention and overflows RoPE tables
        auto logits = model.forward(ex.inputIds, false);
        int vocabSize = (int)logits.size();
        std::vector<float> probs(vocabSize);
        float maxL = *std::max_element(logits.begin(), logits.end());
        float sumE = 0.0f;
        for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(logits[i] - maxL); sumE += probs[i]; }
        for (auto& p : probs) p /= (sumE + 1e-9f);
        total += lossFn.compute(probs, ex.targetId);
    }
    return total / (float)examples.size();
}

float Trainer::evalInstructLoss(const std::vector<InstructExample>& examples)
{
    if (examples.empty()) return 0.0f;
    float total = 0.0f;
    for (const auto& ex : examples) {
        model.clearKVCache();
        auto allLogits = model.forwardAll(ex.inputIds, false);
        int vocabSize = (int)allLogits[0].size();
        float loss = 0.0f, wt = 0.0f;
        for (int t = 0; t < (int)allLogits.size(); t++) {
            if (ex.weights[t] == 0.0f) continue;
            float maxL = *std::max_element(allLogits[t].begin(), allLogits[t].end());
            float sumE = 0.0f;
            std::vector<float> probs(vocabSize);
            for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(allLogits[t][i] - maxL); sumE += probs[i]; }
            for (auto& p : probs) p /= (sumE + 1e-9f);
            loss += -std::log(std::max(probs[ex.targetIds[t]], 1e-7f));
            wt   += 1.0f;
        }
        total += (wt > 0.0f) ? loss / wt : 0.0f;
    }
    return total / (float)examples.size();
}

Model& Trainer::getModel() { return model; }

void Trainer::saveCheckpoint(const std::string& dir)
{
    model.saveSafetensors(dir + "/model.safetensors");
    std::ofstream meta(dir + "/step.txt");
    meta << globalStep << "\n";
    std::cout << "[CHECKPOINT] Saved at step " << globalStep << "\n";
}

void Trainer::loadCheckpoint(const std::string& dir)
{
    // Try safetensors first, fall back to legacy text format
    bool ok = false;
    std::ifstream probe(dir + "/model.safetensors", std::ios::binary);
    if (probe.is_open()) {
        probe.close();
        ok = model.loadSafetensors(dir + "/model.safetensors");
    } else {
        ok = model.load(dir + "/model.txt");
    }
    if (ok) {
        std::ifstream meta(dir + "/step.txt");
        if (meta.is_open()) meta >> globalStep;
        std::cout << "[CHECKPOINT] Loaded from step " << globalStep << "\n";
    } else {
        std::cout << "[CHECKPOINT] Architecture mismatch — starting from step 0.\n";
    }
}
