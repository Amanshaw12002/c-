#pragma once
#include <vector>
#include <string>
#include "ModelConfig.h"
#include "Embedding.h"
#include "TransformerBlock.h"
#include "OutputLayer.h"
#include "LayerNorm.h"

class Model {
public:
    Model(ModelConfig config);

    std::vector<float>              forward(const std::vector<int>& tokenIds, bool training = false);
    std::vector<std::vector<float>> forwardAll(const std::vector<int>& tokenIds, bool training = false);

    void backward(
        const std::vector<std::vector<float>>& hiddenGradients,
        const std::vector<float>& outputGradient,
        float learningRate);

    void backwardSeq(
        const std::vector<std::vector<float>>& hiddenGradients,
        float learningRate);

    std::vector<int> generate(
        const std::vector<int>& prompt,
        int maxTokens,
        float temperature = 1.0f,
        int topK = 50,
        float topP = 0.9f,
        float repPenalty = 1.0f);

    int predict(const std::vector<int>& ids);

    void save(const std::string& path);
    bool load(const std::string& path);  // returns false if architecture mismatch, true on success

    // Phase 16: safetensors — binary format, exact precision, metadata-validated
    void saveSafetensors(const std::string& path);
    bool loadSafetensors(const std::string& path);  // false on mismatch

    void clearKVCache();

    // Phase 9: enable FP16 compute across all transformer blocks and output layer
    void enableFP16();
    // Phase 10: enable gradient checkpointing across all transformer blocks
    void enableGradCheckpoint();

    OutputLayer&      getOutputLayer();
    Embedding&        getEmbedding();
    TransformerBlock& getTransformer(size_t index);
    size_t            getTransformerCount() const;

    const ModelConfig& getConfig() const { return cfg; }

    std::vector<int>                lastTokenIds;
    std::vector<std::vector<float>> lastTransformerOutputs;

private:
    int sampleToken(const std::vector<float>& logits, float temperature, int topK, float topP,
                    float repPenalty, const std::vector<int>& context);

    ModelConfig cfg;
    Embedding embedding;
    std::vector<TransformerBlock> transformers;
    LayerNorm finalNorm;  // final RMSNorm — keeps residual-stream growth out of the logits (parameter-free)
    OutputLayer outputLayer;
};
