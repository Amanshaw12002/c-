#include "../include/Model.h"
#include <cmath>
#include <random>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <iostream>

Model::Model(ModelConfig config)
    : cfg(config),
      embedding(config.vocabSize, config.dimension),
      position(5000, config.dimension),
      outputLayer(config.vocabSize, config.dimension)
{
    for (int i = 0; i < config.numLayers; i++)
        transformers.emplace_back(config.dimension, config.numHeads, config.dropout);
}

std::vector<float> Model::forward(const std::vector<int>& tokenIds, bool training)
{
    lastTokenIds = tokenIds;

    std::vector<std::vector<float>> tokens;
    tokens.reserve(tokenIds.size());
    for (size_t i = 0; i < tokenIds.size(); i++) {
        auto e = embedding.getVector(tokenIds[i]);
        auto p = position.getPositionVector((int)i);
        for (size_t d = 0; d < e.size(); d++) e[d] += p[d];
        tokens.push_back(std::move(e));
    }

    for (auto& block : transformers)
        tokens = block.forward(tokens, training);

    lastTransformerOutputs = tokens;
    return outputLayer.forward(tokens.back());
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

int Model::predict(const std::vector<int>& ids)
{
    auto logits = forward(ids);
    return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

int Model::sampleToken(const std::vector<float>& logits, float temperature, int topK, float topP)
{
    int vocabSize = (int)logits.size();

    std::vector<float> scaled(vocabSize);
    for (int i = 0; i < vocabSize; i++) scaled[i] = logits[i] / temperature;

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
        for (int i : idx) {
            cumsum += probs[i];
            if (cumsum > topP) probs[i] = 0.0f;
        }
        float s2 = 0.0f;
        for (float p : probs) s2 += p;
        for (auto& p : probs) p /= (s2 + 1e-9f);
    }

    std::mt19937 rng(std::random_device{}());
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return dist(rng);
}

std::vector<int> Model::generate(
    const std::vector<int>& prompt, int maxTokens, float temperature, int topK, float topP)
{
    std::vector<int> result = prompt;

    for (int i = 0; i < maxTokens; i++) {
        std::vector<int> ctx = result;
        if ((int)ctx.size() > cfg.contextLength)
            ctx = std::vector<int>(ctx.end() - cfg.contextLength, ctx.end());

        auto logits = forward(ctx, false);
        int next = sampleToken(logits, temperature, topK, topP);
        if (next == 2) break;
        result.push_back(next);
    }
    return result;
}

void Model::save(const std::string& path)
{
    std::ofstream out(path);
    if (!out.is_open()) { std::cerr << "[MODEL] Cannot open " << path << "\n"; return; }

    out << "DIM "    << cfg.dimension  << "\n"
        << "LAYERS " << cfg.numLayers  << "\n"
        << "HEADS "  << cfg.numHeads   << "\n"
        << "VOCAB "  << cfg.vocabSize  << "\n";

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
        for (int h = 0; h < cfg.numHeads; h++) {
            writeMatrix("WQ_" + std::to_string(h), block.getWq(h));
            writeMatrix("WK_" + std::to_string(h), block.getWk(h));
            writeMatrix("WV_" + std::to_string(h), block.getWv(h));
        }
        writeMatrix("WO", block.getWo());
        writeMatrix("FFN_W1", block.getFFN().getW1());
        writeMatrix("FFN_W2", block.getFFN().getW2());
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
    in >> tok >> val;
    in >> tok >> val;
    in >> tok >> val;
    in >> tok >> val;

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
        for (int h = 0; h < cfg.numHeads; h++) {
            readMatrix(block.getWq(h));
            readMatrix(block.getWk(h));
            readMatrix(block.getWv(h));
        }
        readMatrix(block.getWo());
        readMatrix(block.getFFN().getW1());
        readMatrix(block.getFFN().getW2());
    }

    std::cout << "[MODEL] Loaded from " << path << "\n";
}

OutputLayer&      Model::getOutputLayer()            { return outputLayer; }
Embedding&        Model::getEmbedding()               { return embedding; }
TransformerBlock& Model::getTransformer(size_t i)    { return transformers[i]; }
size_t            Model::getTransformerCount() const { return transformers.size(); }
