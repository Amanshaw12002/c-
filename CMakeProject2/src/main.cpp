#include <iostream>
#include <fstream>
#include <sstream>
#include <string>

#include "../include/ModelConfig.h"
#include "../include/BPETrainer.h"
#include "../include/Tokenizer.h"
#include "../include/Trainer.h"
#include "../include/DPOTrainer.h"
#include "../include/Dataset.h"

static const std::string CORPUS_PATH    = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data/training.txt";
static const std::string INSTRUCT_PATH  = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data/instruct.txt";
static const std::string PREFER_PATH    = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data/preference.txt";
static const std::string CHECKPOINT_DIR = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data";

static bool fileExists(const std::string& path)
{
    std::ifstream f(path);
    return f.good();
}

static std::vector<std::pair<std::string, std::string>> parseInstructFile(const std::string& path)
{
    std::vector<std::pair<std::string, std::string>> pairs;
    std::ifstream f(path);
    std::string line, user, assistant;
    bool hasUser = false;
    while (std::getline(f, line)) {
        if (line.substr(0, 6) == "USER: ") {
            user = line.substr(6); hasUser = true;
        } else if (line.substr(0, 11) == "ASSISTANT: " && hasUser) {
            assistant = line.substr(11);
            pairs.push_back({ user, assistant });
            hasUser = false;
        }
    }
    return pairs;
}

static std::vector<PreferenceExample> parsePreferenceFile(
    const std::string& path, Tokenizer& tok)
{
    std::vector<PreferenceExample> examples;
    std::ifstream f(path);
    std::string line, prompt, chosen, rejected;
    int state = 0;
    while (std::getline(f, line)) {
        if (line.substr(0, 8) == "PROMPT: ")   { prompt   = line.substr(8); state = 1; }
        else if (line.substr(0, 8) == "CHOSEN: "  && state == 1) { chosen   = line.substr(8); state = 2; }
        else if (line.substr(0, 10) == "REJECTED: " && state == 2) {
            rejected = line.substr(10);
            PreferenceExample ex;
            ex.promptIds   = tok.encode(prompt,   false);
            ex.chosenIds   = tok.encode(chosen,   false);
            ex.rejectedIds = tok.encode(rejected, false);
            examples.push_back(ex);
            state = 0;
        }
    }
    return examples;
}

int main()
{
    std::cout << std::unitbuf;  // flush every write — keeps logs intact if the process crashes

    ModelConfig cfg;
    // Phase 11: scaled model (GQA 16q/4kv, SwiGLU FFN, 1024 dim, 16 layers, 2048 ctx)
    cfg.dimension      = 1024;
    cfg.numHeads       = 16;
    cfg.numKVHeads     = 4;       // GQA: 4 query heads share each KV head
    cfg.numLayers      = 16;
    cfg.contextLength  = 2048;
    cfg.dropout        = 0.1f;
    cfg.peakLR         = 3e-4f;
    cfg.minLR          = 1e-5f;
    cfg.warmupSteps    = 400;
    cfg.totalSteps     = 20000;
    cfg.bpeMerges      = 1000;
    cfg.saveInterval   = 500;
    cfg.logInterval    = 50;
    cfg.repPenalty     = 1.3f;
    // Phase 9: set true to use FP16 tensor-core GEMMs (requires CUDA 10.1+, SM 7.0+)
    cfg.useFP16        = false;
    // Phase 10: set true to recompute activations in backward (saves ~numLayers× peak memory)
    cfg.gradCheckpoint = false;

    if (!fileExists(CHECKPOINT_DIR + "/vocab.json")) {
        std::cout << "[SYSTEM] No vocabulary found. Running BPE training...\n";
        BPETrainer bpe;
        bpe.train(CORPUS_PATH, cfg.bpeMerges);
        bpe.saveVocabulary(CHECKPOINT_DIR + "/vocab.json");
        bpe.saveMerges(CHECKPOINT_DIR + "/merges.json");
    } else {
        std::cout << "[SYSTEM] Vocabulary found. Skipping BPE training.\n";
    }

    Tokenizer tokenizer;
    tokenizer.loadVocabulary(CHECKPOINT_DIR + "/vocab.json");
    tokenizer.loadMerges(CHECKPOINT_DIR + "/merges.json");

    cfg.vocabSize = tokenizer.getVocabularySize();
    std::cout << "[SYSTEM] Vocab: " << cfg.vocabSize << "\n";

    // Trainer saves .safetensors since Phase 16; model.txt only exists for legacy checkpoints
    bool hasCheckpoint = fileExists(CHECKPOINT_DIR + "/model.safetensors")
                      || fileExists(CHECKPOINT_DIR + "/model.txt");

    if (fileExists(PREFER_PATH) && hasCheckpoint) {
        std::cout << "[SYSTEM] Preference data + pretrained model found. Running DPO.\n";

        auto examples = parsePreferenceFile(PREFER_PATH, tokenizer);
        std::cout << "[SYSTEM] Preference examples: " << examples.size() << "\n";

        std::string refPath = fileExists(CHECKPOINT_DIR + "/model.safetensors")
                            ? CHECKPOINT_DIR + "/model.safetensors"
                            : CHECKPOINT_DIR + "/model.txt";
        DPOTrainer dpo(cfg, refPath, 0.1f);

        if (fileExists(CHECKPOINT_DIR + "/model_dpo.txt"))
            dpo.loadCheckpoint(CHECKPOINT_DIR);

        float bestLoss = 1e9f;
        for (int epoch = 0; epoch < 50; epoch++) {
            float totalLoss = 0.0f;
            float totalChosenRew = 0.0f, totalRejectedRew = 0.0f;
            for (const auto& ex : examples) {
                auto r = dpo.trainStep(ex);
                totalLoss        += r.loss;
                totalChosenRew   += r.chosenReward;
                totalRejectedRew += r.rejectedReward;
            }
            float n = (float)examples.size();
            std::cout << "DPO Epoch " << epoch
                      << "  Step "    << dpo.getStep()
                      << "  Loss: "   << totalLoss / n
                      << "  ChosenR: "   << totalChosenRew / n
                      << "  RejectedR: " << totalRejectedRew / n << "\n";
            if (totalLoss / n < bestLoss) {
                bestLoss = totalLoss / n;
                dpo.saveCheckpoint(CHECKPOINT_DIR);
            }
        }

        auto prompt = tokenizer.encode("the", false);
        if (!prompt.empty()) {
            auto generated = dpo.getModel().generate(prompt, 20, 0.8f, 40, 0.9f, cfg.repPenalty);
            std::cout << "Generated: " << tokenizer.decode(generated) << "\n";
        }
        return 0;
    }

    // --- Phase 4: Instruction tuning ---
    Trainer trainer(cfg);

    if (hasCheckpoint) {
        std::cout << "[SYSTEM] Checkpoint found. Resuming...\n";
        trainer.loadCheckpoint(CHECKPOINT_DIR);
    } else {
        std::cout << "[SYSTEM] No checkpoint. Starting fresh.\n";
    }

    float bestValLoss = 1e9f;

    if (fileExists(INSTRUCT_PATH)) {
        std::cout << "[SYSTEM] Instruct file found. Running instruction-tuning.\n";

        auto rawPairs = parseInstructFile(INSTRUCT_PATH);
        std::cout << "[SYSTEM] Instruction pairs: " << rawPairs.size() << "\n";

        std::vector<InstructExample> allExamples;
        for (auto& [prompt, response] : rawPairs) {
            auto pIds = tokenizer.encode(prompt, false);
            auto rIds = tokenizer.encode(response, false);
            allExamples.push_back(Dataset::makeInstructExample(pIds, rIds, 2, cfg.contextLength));
        }

        auto split = Dataset::splitInstruct(allExamples, 0.1f);
        std::cout << "[SYSTEM] Train: " << split.train.size()
                  << "  Val: " << split.val.size() << "\n";

        for (int epoch = 0; epoch < 50; epoch++) {
            auto result = trainer.trainInstructEpoch(split.train, split.val);
            std::cout << "Epoch " << epoch
                      << "  Step "   << trainer.getStep()
                      << "  Train: " << result.trainLoss
                      << "  Val: "   << result.valLoss
                      << "  PPL: "   << result.perplexity << "\n";
            if (result.valLoss < bestValLoss) {
                bestValLoss = result.valLoss;
                trainer.saveCheckpoint(CHECKPOINT_DIR);
            }
        }
    } else {
        // --- Pre-training ---
        std::cout << "[SYSTEM] Pre-training on corpus.\n";

        std::ifstream corpusFile(CORPUS_PATH);
        std::stringstream buf;
        buf << corpusFile.rdbuf();
        auto ids = tokenizer.encode(buf.str(), false);
        std::cout << "[SYSTEM] Tokens: " << ids.size() << "\n";

        // Sequence pre-training: non-overlapping windows, loss on every position.
        // One forward/backward learns all targets in a window instead of one
        // full forward per target (the old per-prefix trainStep path).
        std::vector<InstructExample> allExamples;
        for (size_t start = 0; start + 1 < ids.size(); start += cfg.contextLength) {
            size_t end = std::min(ids.size(), start + (size_t)cfg.contextLength + 1);
            InstructExample ex;
            ex.inputIds.assign(ids.begin() + start, ids.begin() + end - 1);
            ex.targetIds.assign(ids.begin() + start + 1, ids.begin() + end);
            ex.weights.assign(ex.inputIds.size(), 1.0f);
            allExamples.push_back(std::move(ex));
        }

        auto split = Dataset::splitInstruct(allExamples, 0.1f);
        std::cout << "[SYSTEM] Train: " << split.train.size()
                  << "  Val: " << split.val.size() << "\n";

        for (int epoch = 0; epoch < 50; epoch++) {
            auto result = trainer.trainInstructEpoch(split.train, split.val);
            std::cout << "Epoch " << epoch
                      << "  Step "   << trainer.getStep()
                      << "  Train: " << result.trainLoss
                      << "  Val: "   << result.valLoss
                      << "  PPL: "   << result.perplexity << "\n";
            // Tiny corpora can leave the val split empty — gate checkpoints on train loss then
            float gateLoss = split.val.empty() ? result.trainLoss : result.valLoss;
            if (gateLoss < bestValLoss) {
                bestValLoss = gateLoss;
                trainer.saveCheckpoint(CHECKPOINT_DIR);
            }
        }
    }

    std::cout << "\n[SYSTEM] Training complete.\n";

    auto prompt = tokenizer.encode("the", false);
    if (!prompt.empty()) {
        auto generated = trainer.getModel().generate(
            prompt, 20, 0.8f, 40, 0.9f, cfg.repPenalty);
        std::cout << "Generated: " << tokenizer.decode(generated) << "\n";
    }

    return 0;
}
