#pragma once
#include <vector>
#include "TrainingExample.h"

struct DataSplit {
    std::vector<TrainingExample> train;
    std::vector<TrainingExample> val;
};

class Dataset {
public:
    std::vector<TrainingExample> createExamples(const std::vector<int>& ids, int contextLength = 32);
    DataSplit createSplit(const std::vector<int>& ids, int contextLength, float valFrac = 0.1f);
};
