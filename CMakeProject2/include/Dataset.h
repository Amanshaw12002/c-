#pragma once
#include <vector>
#include <string>
#include "TrainingExample.h"

struct DataSplit {
    std::vector<TrainingExample> train;
    std::vector<TrainingExample> val;
};

struct InstructExample {
    std::vector<int>   inputIds;
    std::vector<int>   targetIds;
    std::vector<float> weights;
};

struct InstructSplit {
    std::vector<InstructExample> train;
    std::vector<InstructExample> val;
};

struct PreferenceExample {
    std::vector<int> promptIds;
    std::vector<int> chosenIds;
    std::vector<int> rejectedIds;
};

class Dataset {
public:
    std::vector<TrainingExample> createExamples(const std::vector<int>& ids, int contextLength = 32);
    DataSplit createSplit(const std::vector<int>& ids, int contextLength, float valFrac = 0.1f);

    static InstructExample makeInstructExample(
        const std::vector<int>& promptIds,
        const std::vector<int>& responseIds,
        int eosId, int maxLen);

    static InstructSplit splitInstruct(
        const std::vector<InstructExample>& examples,
        float valFrac = 0.1f);
};
