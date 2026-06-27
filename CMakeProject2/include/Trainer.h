#pragma once
#include <vector>
#include <string>
#include "Model.h"
#include "CrossEntropyLoss.h"
#include "TrainingExample.h"
#include "Dataset.h"
#include "ModelConfig.h"

struct EpochResult {
    float trainLoss;
    float valLoss;
    float perplexity;
};

class Trainer {
public:
    Trainer(ModelConfig config);

    EpochResult trainEpoch(
        const std::vector<TrainingExample>& trainSet,
        const std::vector<TrainingExample>& valSet);

    EpochResult trainInstructEpoch(
        const std::vector<InstructExample>& trainSet,
        const std::vector<InstructExample>& valSet);

    float evalLoss(const std::vector<TrainingExample>& examples);
    float evalInstructLoss(const std::vector<InstructExample>& examples);

    Model& getModel();
    int    getStep() const { return globalStep; }

    void saveCheckpoint(const std::string& dir);
    void loadCheckpoint(const std::string& dir);

private:
    float trainStep(const std::vector<int>& ids, int targetId);
    float trainStepSeq(const InstructExample& ex);
    float getLR() const;

    ModelConfig      cfg;
    Model            model;
    CrossEntropyLoss lossFn;
    int              globalStep = 0;
};
