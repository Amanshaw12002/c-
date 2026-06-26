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

float Trainer::evalLoss(const std::vector<TrainingExample>& examples)
{
    if (examples.empty()) return 0.0f;
    float total = 0.0f;
    for (const auto& ex : examples) {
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

Model& Trainer::getModel() { return model; }

void Trainer::saveCheckpoint(const std::string& dir)
{
    model.save(dir + "/model.txt");
    std::ofstream meta(dir + "/step.txt");
    meta << globalStep << "\n";
    std::cout << "[CHECKPOINT] Saved at step " << globalStep << "\n";
}

void Trainer::loadCheckpoint(const std::string& dir)
{
    model.load(dir + "/model.txt");
    std::ifstream meta(dir + "/step.txt");
    if (meta.is_open()) meta >> globalStep;
    std::cout << "[CHECKPOINT] Loaded from step " << globalStep << "\n";
}
