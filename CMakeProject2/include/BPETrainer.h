#pragma once
#include <string>
#include <vector>
#include <unordered_map>

class BPETrainer {
public:
    static constexpr int PAD_ID = 0;
    static constexpr int BOS_ID = 1;
    static constexpr int EOS_ID = 2;

    void train(const std::string& filePath, int numMerges = 1000);
    void saveVocabulary(const std::string& path);
    void saveMerges(const std::string& path);

private:
    void loadCorpus(const std::string& filePath);
    void mergePair(const std::string& left, const std::string& right);
    std::unordered_map<std::string, int> countPairFrequency();
    std::string findBestPair(const std::unordered_map<std::string, int>& freq);

    std::vector<std::vector<std::string>>           corpus;
    std::unordered_map<std::string, int>             vocab;
    std::vector<std::pair<std::string, std::string>> merges;
    int nextId = 3;
};
