#pragma once

#include <vector>

struct TrainingExample
{
    std::vector<int> inputIds;
    int targetId;
};