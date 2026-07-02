#include "../include/Model.h"
#include "../include/json.hpp"
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <unordered_set>
#include <iostream>
#include <cstdint>
#include <cstring>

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
    auto normed = finalNorm.normalize(tokens);
    return outputLayer.forward(normed.back());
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
    return outputLayer.forwardAll(finalNorm.normalize(tokens));
}

void Model::backward(
    const std::vector<std::vector<float>>& hiddenGradients,
    const std::vector<float>& outputGradient,
    float learningRate)
{
    auto grad = finalNorm.backward(hiddenGradients);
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
    auto grad = finalNorm.backward(hiddenGradients);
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

bool Model::load(const std::string& path)
{
    std::ifstream in(path);
    if (!in.is_open()) { std::cerr << "[MODEL] Cannot open " << path << "\n"; return false; }

    auto readMatrix = [&](Matrix& M) {
        std::string tag; int rows, cols;
        in >> tag >> rows >> cols;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                in >> M.at(r, c);
    };

    std::string tok; int savedDim, savedLayers, savedHeads, savedKVHeads, savedVocab;
    in >> tok >> savedDim;       // DIM
    in >> tok >> savedLayers;    // LAYERS
    in >> tok >> savedHeads;     // HEADS
    in >> tok >> savedKVHeads;   // KVHEADS
    in >> tok >> savedVocab;     // VOCAB

    if (savedDim != cfg.dimension || savedLayers != cfg.numLayers || savedHeads != cfg.numHeads) {
        std::cerr << "[MODEL] Checkpoint architecture mismatch:\n"
                  << "  saved : dim=" << savedDim << " layers=" << savedLayers << " heads=" << savedHeads << "\n"
                  << "  current: dim=" << cfg.dimension << " layers=" << cfg.numLayers << " heads=" << cfg.numHeads << "\n"
                  << "[MODEL] Skipping load — training from scratch with current config.\n";
        return false;
    }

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
    return true;
}

OutputLayer&      Model::getOutputLayer()          { return outputLayer; }
Embedding&        Model::getEmbedding()             { return embedding; }
TransformerBlock& Model::getTransformer(size_t i)  { return transformers[i]; }
size_t            Model::getTransformerCount() const { return transformers.size(); }

// =============================================================================
// Phase 16: safetensors format
//   Layout: [uint64 header_len][JSON header][raw F32 data]
//   JSON: {"__metadata__":{...}, "name":{"dtype":"F32","shape":[r,c],"data_offsets":[s,e]}}
// =============================================================================
void Model::saveSafetensors(const std::string& path)
{
    using json = nlohmann::json;

    // Collect tensors in save order
    struct TInfo { std::string name; std::vector<float> data; int rows, cols; };
    std::vector<TInfo> tensors;

    auto addMatrix = [&](const std::string& name, Matrix& M) {
        int r = M.getRows(), c = M.getCols();
        std::vector<float> flat(r * c);
        auto w = M.getWeights();
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                flat[i*c+j] = w[i][j];
        tensors.push_back({name, std::move(flat), r, c});
    };

    // Embedding
    {
        std::vector<float> flat(cfg.vocabSize * cfg.dimension);
        for (int t = 0; t < cfg.vocabSize; t++) {
            auto v = embedding.getVector(t);
            for (int d = 0; d < cfg.dimension; d++)
                flat[t*cfg.dimension+d] = v[d];
        }
        tensors.push_back({"EMBEDDING", std::move(flat), cfg.vocabSize, cfg.dimension});
    }
    addMatrix("OUTPUT_WO", outputLayer.getMatrix());
    for (int layer = 0; layer < cfg.numLayers; layer++) {
        auto& block = transformers[layer];
        std::string p = "LAYER." + std::to_string(layer) + ".";
        addMatrix(p+"WQ",     block.getWq());
        addMatrix(p+"WK",     block.getWk());
        addMatrix(p+"WV",     block.getWv());
        addMatrix(p+"WO",     block.getWo());
        addMatrix(p+"FFN_W1", block.getFFN().getW1());
        addMatrix(p+"FFN_W2", block.getFFN().getW2());
        addMatrix(p+"FFN_W3", block.getFFN().getW3());
    }

    // Build JSON header
    json header;
    header["__metadata__"] = {
        {"format",    "pt"},
        {"dim",       cfg.dimension},
        {"layers",    cfg.numLayers},
        {"heads",     cfg.numHeads},
        {"kv_heads",  cfg.numKVHeads},
        {"vocab",     cfg.vocabSize}
    };

    uint64_t offset = 0;
    for (auto& t : tensors) {
        uint64_t nbytes = (uint64_t)t.data.size() * sizeof(float);
        header[t.name] = {
            {"dtype",        "F32"},
            {"shape",        {t.rows, t.cols}},
            {"data_offsets", {offset, offset + nbytes}}
        };
        offset += nbytes;
    }

    std::string hdrStr = header.dump();
    // Pad header to 8-byte alignment
    while (hdrStr.size() % 8 != 0) hdrStr += ' ';
    uint64_t hdrLen = (uint64_t)hdrStr.size();

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdrLen), sizeof(hdrLen));
    out.write(hdrStr.data(), (std::streamsize)hdrLen);
    for (auto& t : tensors)
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  (std::streamsize)(t.data.size() * sizeof(float)));

    std::cout << "[MODEL] Saved (safetensors) to " << path << "\n";
}

bool Model::loadSafetensors(const std::string& path)
{
    using json = nlohmann::json;

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) { std::cerr << "[MODEL] Cannot open " << path << "\n"; return false; }

    uint64_t hdrLen = 0;
    in.read(reinterpret_cast<char*>(&hdrLen), sizeof(hdrLen));

    std::string hdrStr(hdrLen, '\0');
    in.read(hdrStr.data(), (std::streamsize)hdrLen);

    json header = json::parse(hdrStr);
    uint64_t dataBase = sizeof(hdrLen) + hdrLen;  // byte offset of data section in file

    // Architecture validation
    auto& meta = header["__metadata__"];
    int savedDim     = meta.value("dim",      0);
    int savedLayers  = meta.value("layers",   0);
    int savedHeads   = meta.value("heads",    0);
    if (savedDim != cfg.dimension || savedLayers != cfg.numLayers || savedHeads != cfg.numHeads) {
        std::cerr << "[MODEL] Safetensors mismatch:\n"
                  << "  saved : dim=" << savedDim << " layers=" << savedLayers << " heads=" << savedHeads << "\n"
                  << "  current: dim=" << cfg.dimension << " layers=" << cfg.numLayers << " heads=" << cfg.numHeads << "\n"
                  << "[MODEL] Skipping load — starting from scratch.\n";
        return false;
    }

    auto loadTensor = [&](const std::string& name, std::vector<float>& dest, int rows, int cols) {
        if (!header.contains(name)) return;
        auto& info = header[name];
        uint64_t start = info["data_offsets"][0];
        in.seekg((std::streamoff)(dataBase + start));
        in.read(reinterpret_cast<char*>(dest.data()), (std::streamsize)(rows * cols * sizeof(float)));
    };

    // Embedding
    {
        std::vector<float> flat(cfg.vocabSize * cfg.dimension);
        loadTensor("EMBEDDING", flat, cfg.vocabSize, cfg.dimension);
        for (int t = 0; t < cfg.vocabSize; t++) {
            std::vector<float> v(flat.begin() + t*cfg.dimension,
                                 flat.begin() + (t+1)*cfg.dimension);
            embedding.setVector(t, v);
        }
    }

    auto loadMatrix = [&](const std::string& name, Matrix& M) {
        std::vector<float> flat(M.getRows() * M.getCols());
        loadTensor(name, flat, M.getRows(), M.getCols());
        for (int r = 0; r < M.getRows(); r++)
            for (int c = 0; c < M.getCols(); c++)
                M.at(r, c) = flat[r * M.getCols() + c];
    };

    loadMatrix("OUTPUT_WO", outputLayer.getMatrix());
    for (int layer = 0; layer < cfg.numLayers; layer++) {
        auto& block = transformers[layer];
        std::string p = "LAYER." + std::to_string(layer) + ".";
        loadMatrix(p+"WQ",     block.getWq());
        loadMatrix(p+"WK",     block.getWk());
        loadMatrix(p+"WV",     block.getWv());
        loadMatrix(p+"WO",     block.getWo());
        loadMatrix(p+"FFN_W1", block.getFFN().getW1());
        loadMatrix(p+"FFN_W2", block.getFFN().getW2());
        loadMatrix(p+"FFN_W3", block.getFFN().getW3());
    }

    std::cout << "[MODEL] Loaded (safetensors) from " << path << "\n";
    return true;
}
