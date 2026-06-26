#include <iostream>
#include <fstream>
#include <sstream>
#include <string>

#include "../include/ModelConfig.h"
#include "../include/BPETrainer.h"
#include "../include/Tokenizer.h"
#include "../include/Trainer.h"
#include "../include/Dataset.h"

static const std::string CORPUS_PATH    = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data/training.txt";
static const std::string CHECKPOINT_DIR = "C:/Users/amans/source/repos/CMakeProject2/CMakeProject2/data";

static bool fileExists(const std::string& path)
{
    std::ifstream f(path);
    return f.good();
}

int main()
{
    ModelConfig cfg;
    cfg.dimension     = 128;
    cfg.numHeads      = 8;
    cfg.numLayers     = 4;
    cfg.contextLength = 256;
    cfg.dropout       = 0.1f;
    cfg.peakLR        = 3e-4f;
    cfg.minLR         = 1e-5f;
    cfg.warmupSteps   = 200;
    cfg.totalSteps    = 10000;
    cfg.bpeMerges     = 1000;
    cfg.saveInterval  = 500;
    cfg.logInterval   = 50;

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

    std::ifstream corpusFile(CORPUS_PATH);
    std::stringstream buf;
    buf << corpusFile.rdbuf();
    auto ids = tokenizer.encode(buf.str(), false);
    std::cout << "[SYSTEM] Tokens: " << ids.size() << "\n";

    Dataset dataset;
    auto split = dataset.createSplit(ids, cfg.contextLength, 0.1f);
    std::cout << "[SYSTEM] Train: " << split.train.size() << "  Val: " << split.val.size() << "\n";

    Trainer trainer(cfg);

    if (fileExists(CHECKPOINT_DIR + "/model.txt")) {
        std::cout << "[SYSTEM] Checkpoint found. Resuming...\n";
        trainer.loadCheckpoint(CHECKPOINT_DIR);
    } else {
        std::cout << "[SYSTEM] No checkpoint. Starting fresh.\n";
    }

    float bestValLoss = 1e9f;

    for (int epoch = 0; epoch < 50; epoch++) {
        auto result = trainer.trainEpoch(split.train, split.val);

        std::cout << "Epoch " << epoch
                  << "  Step "   << trainer.getStep()
                  << "  Train: " << result.trainLoss
                  << "  Val: "   << result.valLoss
                  << "  PPL: "   << result.perplexity
                  << "\n";

        if (result.valLoss < bestValLoss) {
            bestValLoss = result.valLoss;
            trainer.saveCheckpoint(CHECKPOINT_DIR);
        }
    }

    std::cout << "\n[SYSTEM] Training complete.\n";

    auto prompt = tokenizer.encode("the", false);
    if (!prompt.empty()) {
        auto generated = trainer.getModel().generate(prompt, 20, 0.8f, 40, 0.9f);
        std::cout << "Generated: " << tokenizer.decode(generated) << "\n";
    }

    return 0;
}
