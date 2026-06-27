#pragma once
#include <vector>
#include <string>
#include "Model.h"
#include "Dataset.h"
#include "ModelConfig.h"

struct DPOResult {
    float loss;
    float chosenReward;
    float rejectedReward;
};

class DPOTrainer {
public:
    DPOTrainer(ModelConfig config, const std::string& refModelPath, float beta = 0.1f);

    DPOResult trainStep(const PreferenceExample& ex);

    void saveCheckpoint(const std::string& dir);
    void loadCheckpoint(const std::string& dir);

    Model& getModel() { return policy; }
    int    getStep()  const { return globalStep; }

private:
    float computeLogProb(Model& model,
                         const std::vector<int>& inputIds,
                         const std::vector<int>& targetIds,
                         const std::vector<float>& weights);

    std::vector<std::vector<float>> seqForward(Model& model, const std::vector<int>& ids);

    InstructExample makeSeqExample(const std::vector<int>& promptIds,
                                   const std::vector<int>& responseIds, int maxLen);

    float getLR() const;
    void  trainSeq(const InstructExample& ex, float weight);

    ModelConfig cfg;
    Model policy;
    Model reference;
    float beta;
    int   globalStep = 0;
};
