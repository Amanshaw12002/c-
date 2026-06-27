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

InstructExample Dataset::makeInstructExample(
    const std::vector<int>& promptIds,
    const std::vector<int>& responseIds,
    int eosId, int maxLen)
{
    std::vector<int> seq;
    seq.insert(seq.end(), promptIds.begin(), promptIds.end());
    seq.insert(seq.end(), responseIds.begin(), responseIds.end());
    seq.push_back(eosId);

    if ((int)seq.size() > maxLen + 1) seq.resize(maxLen + 1);

    int seqLen = (int)seq.size() - 1;
    int responseStart = (int)promptIds.size();

    InstructExample ex;
    ex.inputIds.assign(seq.begin(), seq.begin() + seqLen);
    ex.targetIds.assign(seq.begin() + 1, seq.begin() + seqLen + 1);
    ex.weights.assign(seqLen, 0.0f);

    for (int i = 0; i < seqLen; i++)
        if (i + 1 >= responseStart) ex.weights[i] = 1.0f;

    return ex;
}

InstructSplit Dataset::splitInstruct(
    const std::vector<InstructExample>& examples, float valFrac)
{
    auto all = examples;
    std::mt19937 rng(42);
    std::shuffle(all.begin(), all.end(), rng);

    size_t valCount = (size_t)(all.size() * valFrac);
    InstructSplit split;
    split.val   = std::vector<InstructExample>(all.begin(), all.begin() + valCount);
    split.train = std::vector<InstructExample>(all.begin() + valCount, all.end());
    return split;
}
