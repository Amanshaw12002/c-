#pragma once

#include <vector>

class CrossEntropyLoss
{
public:
    float compute(
        const std::vector<float>& probabilities,
        int targetId
    );
};