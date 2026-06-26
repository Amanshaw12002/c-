#include "../include/Dataset.h"
#include <algorithm>
#include <random>

std::vector<TrainingExample> Dataset::createExamples(const std::vector<int>& ids, int contextLength)
{
    std::vector<TrainingExample> examples;
    for (size_t i = 1; i < ids.size(); i++) {
        size_t start = (i > (size_t)contextLength) ? (i - contextLength) : 0;
        TrainingExample ex;
        ex.inputIds = std::vector<int>(ids.begin() + start, ids.begin() + i);
        ex.targetId = ids[i];
        examples.push_back(ex);
    }
    return examples;
}

DataSplit Dataset::createSplit(const std::vector<int>& ids, int contextLength, float valFrac)
{
    auto all = createExamples(ids, contextLength);

    std::mt19937 rng(42);
    std::shuffle(all.begin(), all.end(), rng);

    size_t valCount = (size_t)(all.size() * valFrac);
    DataSplit split;
    split.val   = std::vector<TrainingExample>(all.begin(), all.begin() + valCount);
    split.train = std::vector<TrainingExample>(all.begin() + valCount, all.end());
    return split;
}
