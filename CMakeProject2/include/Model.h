#pragma once
#include <vector>
#include <string>
#include "ModelConfig.h"
#include "Embedding.h"
#include "PositionalEncoding.h"
#include "TransformerBlock.h"
#include "OutputLayer.h"

class Model {
public:
    Model(ModelConfig config);

    std::vector<float> forward(const std::vector<int>& tokenIds, bool training = false);

    void backward(
        const std::vector<std::vector<float>>& hiddenGradients,
        const std::vector<float>& outputGradient,
        float learningRate);

    std::vector<int> generate(
        const std::vector<int>& prompt,
        int maxTokens,
        float temperature = 1.0f,
        int topK = 50,
        float topP = 0.9f);

    int predict(const std::vector<int>& ids);

    void save(const std::string& path);
    void load(const std::string& path);

    OutputLayer&      getOutputLayer();
    Embedding&        getEmbedding();
    TransformerBlock& getTransformer(size_t index);
    size_t            getTransformerCount() const;

    const ModelConfig& getConfig() const { return cfg; }

    std::vector<int>                lastTokenIds;
    std::vector<std::vector<float>> lastTransformerOutputs;

private:
    int sampleToken(const std::vector<float>& logits, float temperature, int topK, float topP);

    ModelConfig cfg;
    Embedding embedding;
    PositionalEncoding position;
    std::vector<TransformerBlock> transformers;
    OutputLayer outputLayer;
};
