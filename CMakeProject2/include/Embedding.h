#pragma once
#include <vector>

class Embedding {
public:
    Embedding(int vocabSize, int embeddingDim);

    std::vector<float> getVector(int tokenId) const;
    void setVector(int tokenId, const std::vector<float>& vec);
    void updateVector(int tokenId, const std::vector<float>& gradient, float learningRate);

    int getVocabSize() const { return (int)table.size(); }
    int getDim()       const { return dim; }

private:
    int dim;
    std::vector<std::vector<float>> table;
    std::vector<std::vector<float>> m;
    std::vector<std::vector<float>> v;
    std::vector<int>                adamStep;
};
