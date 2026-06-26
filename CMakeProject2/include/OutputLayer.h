#pragma once
#include <vector>
#include "Matrix.h"

class OutputLayer {
public:
    OutputLayer(int vocabSize, int embeddingDim);

    std::vector<float> forward(const std::vector<float>& input);
    std::vector<float> backward(const std::vector<float>& probabilities, int targetId);
    std::vector<float> backwardInput(const std::vector<float>& gradient);
    void               updateWeights(const std::vector<float>& gradient, float learningRate);

    Matrix& getMatrix();

private:
    Matrix             Wo;
    std::vector<float> lastInput;
    std::vector<float> mWo, vWo;
    int                adamT = 0;
};
