#include "../include/Model.h"
#include <cmath>
#include <random>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <unordered_set>
#include <iostream>

Model::Model(ModelConfig config)
    : cfg(config),
      embedding(config.vocabSize, config.dimension),
      outputLayer(config.vocabSize, config.dimension)
{
    for (int i = 0; i < config.numLayers; i++)
        transformers.emplace_back(config.dimension, config.numHeads, config.numKVHeads, config.dropout);
    if (config.useFP16)        enableFP16();
    if (config.gradCheckpoint) enableGradCheckpoint();
}

void Model::enableFP16()
{
    outputLayer.getMatrix().enableFP16();
    for (auto& block : transformers) block.enableFP16();
    // Embedding stays FP32: sparse Adam updates make FP16 embedding impractical here
    std::cout << "[MODEL] FP16 mixed-precision enabled (tensor-core GEMM, FP32 master weights)\n";
}

void Model::enableGradCheckpoint()
{
    for (auto& block : transformers) block.setGradCheckpoint(true);
    std::cout << "[MODEL] Gradient checkpointing enabled (saves ~" << cfg.numLayers
              << "× activation memory, adds one recompute forward per backward)\n";
}

std::vector<float> Model::forward(const std::vector<int>& tokenIds, bool training)
{
    lastTokenIds = tokenIds;
    std::vector<std::vector<float>> tokens;
    tokens.reserve(tokenIds.size());
    for (int id : tokenIds)
        tokens.push_back(embedding.getVector(id));
    for (auto& block : transformers)
        tokens = block.forward(tokens, training);
    lastTransformerOutputs = tokens;
    return outputLayer.forward(tokens.back());
}

std::vector<std::vector<float>> Model::forwardAll(const std::vector<int>& tokenIds, bool training)
{
    lastTokenIds = tokenIds;
    std::vector<std::vector<float>> tokens;
    tokens.reserve(tokenIds.size());
    for (int id : tokenIds)
        tokens.push_back(embedding.getVector(id));
    for (auto& block : transformers)
        tokens = block.forward(tokens, training);
    lastTransformerOutputs = tokens;
    return outputLayer.forwardAll(tokens);
}

void Model::backward(
    const std::vector<std::vector<float>>& hiddenGradients,
    const std::vector<float>& outputGradient,
    float learningRate)
{
    auto grad = hiddenGradients;
    for (int b = (int)transformers.size() - 1; b >= 0; b--)
        grad = transformers[b].backward(grad, learningRate);
    for (size_t i = 0; i < lastTokenIds.size() && i < grad.size(); i++)
        embedding.updateVector(lastTokenIds[i], grad[i], learningRate);
    outputLayer.updateWeights(outputGradient, learningRate);
}

void Model::backwardSeq(
    const std::vector<std::vector<float>>& hiddenGradients,
    float learningRate)
{
    auto grad = hiddenGradients;
    for (int b = (int)transformers.size() - 1; b >= 0; b--)
        grad = transformers[b].backward(grad, learningRate);
    for (size_t i = 0; i < lastTokenIds.size() && i < grad.size(); i++)
        embedding.updateVector(lastTokenIds[i], grad[i], learningRate);
}

int Model::predict(const std::vector<int>& ids)
{
    auto logits = forward(ids);
    return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

int Model::sampleToken(
    const std::vector<float>& logits,
    float temperature, int topK, float topP,
    float repPenalty, const std::vector<int>& context)
{
    int vocabSize = (int)logits.size();
    std::vector<float> scaled(vocabSize);
    for (int i = 0; i < vocabSize; i++) scaled[i] = logits[i] / temperature;

    if (repPenalty > 1.0f && !context.empty()) {
        std::unordered_set<int> seen(context.begin(), context.end());
        for (int id : seen)
            if (id >= 0 && id < vocabSize)
                scaled[id] = (scaled[id] < 0.0f) ? scaled[id] * repPenalty : scaled[id] / repPenalty;
    }

    if (topK > 0 && topK < vocabSize) {
        std::vector<float> sorted = scaled;
        std::partial_sort(sorted.begin(), sorted.begin() + topK, sorted.end(), std::greater<float>());
        float threshold = sorted[topK - 1];
        for (auto& s : scaled) if (s < threshold) s = -1e9f;
    }

    float maxS = *std::max_element(scaled.begin(), scaled.end());
    std::vector<float> probs(vocabSize);
    float sum = 0.0f;
    for (int i = 0; i < vocabSize; i++) { probs[i] = std::exp(scaled[i] - maxS); sum += probs[i]; }
    for (auto& p : probs) p /= sum;

    if (topP < 1.0f) {
        std::vector<int> idx(vocabSize);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b){ return probs[a] > probs[b]; });
        float cumsum = 0.0f;
        for (int i : idx) { cumsum += probs[i]; if (cumsum > topP) probs[i] = 0.0f; }
        float s2 = 0.0f;
        for (float p : probs) s2 += p;
        for (auto& p : probs) p /= (s2 + 1e-9f);
    }

    std::mt19937 rng(std::random_device{}());
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return dist(rng);
}

void Model::clearKVCache()
{
    for (auto& block : transformers)
        block.clearKVCache();
}

std::vector<int> Model::generate(
    const std::vector<int>& prompt, int maxTokens,
    float temperature, int topK, float topP, float repPenalty)
{
    clearKVCache();
    std::vector<int> result = prompt;
    auto logits = forward(prompt, false);
    for (int i = 0; i < maxTokens; i++) {
        int next = sampleToken(logits, temperature, topK, topP, repPenalty, result);
        if (next == 2) break;
        result.push_back(next);
        logits = forward({next}, false);
    }
    return result;
}

void Model::save(const std::string& path)
{
    std::ofstream out(path);
    if (!out.is_open()) { std::cerr << "[MODEL] Cannot open " << path << "\n"; return; }

    out << "DIM "     << cfg.dimension   << "\n"
        << "LAYERS "  << cfg.numLayers   << "\n"
        << "HEADS "   << cfg.numHeads    << "\n"
        << "KVHEADS " << cfg.numKVHeads  << "\n"
        << "VOCAB "   << cfg.vocabSize   << "\n";

    auto writeMatrix = [&](const std::string& tag, Matrix& M) {
        out << tag << " " << M.getRows() << " " << M.getCols() << "\n";
        for (int r = 0; r < M.getRows(); r++) {
            for (int c = 0; c < M.getCols(); c++) out << M.at(r, c) << " ";
            out << "\n";
        }
    };

    out << "EMBEDDING " << cfg.vocabSize << " " << cfg.dimension << "\n";
    for (int t = 0; t < cfg.vocabSize; t++) {
        auto vec = embedding.getVector(t);
        for (float v : vec) out << v << " ";
        out << "\n";
    }

    writeMatrix("OUTPUT_WO", outputLayer.getMatrix());

    for (int layer = 0; layer < cfg.numLayers; layer++) {
        auto& block = transformers[layer];
        out << "LAYER " << layer << "\n";
        // Phase 11: fused projection matrices (one matrix per projection)
        writeMatrix("WQ", block.getWq());
        writeMatrix("WK", block.getWk());
        writeMatrix("WV", block.getWv());
        writeMatrix("WO", block.getWo());
        writeMatrix("FFN_W1", block.getFFN().getW1());
        writeMatrix("FFN_W2", block.getFFN().getW2());
        writeMatrix("FFN_W3", block.getFFN().getW3());
    }

    std::cout << "[MODEL] Saved to " << path << "\n";
}

void Model::load(const std::string& path)
{
    std::ifstream in(path);
    if (!in.is_open()) { std::cerr << "[MODEL] Cannot open " << path << "\n"; return; }

    auto readMatrix = [&](Matrix& M) {
        std::string tag; int rows, cols;
        in >> tag >> rows >> cols;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                in >> M.at(r, c);
    };

    std::string tok; int val;
    in >> tok >> val;  // DIM
    in >> tok >> val;  // LAYERS
    in >> tok >> val;  // HEADS
    in >> tok >> val;  // KVHEADS
    in >> tok >> val;  // VOCAB

    std::string embTag; int embVocab, embDim;
    in >> embTag >> embVocab >> embDim;
    for (int t = 0; t < embVocab; t++) {
        std::vector<float> vec(embDim);
        for (float& f : vec) in >> f;
        embedding.setVector(t, vec);
    }

    readMatrix(outputLayer.getMatrix());

    for (int layer = 0; layer < cfg.numLayers; layer++) {
        std::string layerTag; int layerIdx;
        in >> layerTag >> layerIdx;
        auto& block = transformers[layer];
        readMatrix(block.getWq());
        readMatrix(block.getWk());
        readMatrix(block.getWv());
        readMatrix(block.getWo());
        readMatrix(block.getFFN().getW1());
        readMatrix(block.getFFN().getW2());
        readMatrix(block.getFFN().getW3());
    }

    std::cout << "[MODEL] Loaded from " << path << "\n";
}

OutputLayer&      Model::getOutputLayer()          { return outputLayer; }
Embedding&        Model::getEmbedding()             { return embedding; }
TransformerBlock& Model::getTransformer(size_t i)  { return transformers[i]; }
size_t            Model::getTransformerCount() const { return transformers.size(); }
