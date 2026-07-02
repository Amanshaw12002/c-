#include "../include/BPETrainer.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include "../include/json.hpp"

using json = nlohmann::json;

void BPETrainer::loadCorpus(const std::string& filePath)
{
    std::ifstream file(filePath);
    if (!file) { std::cerr << "[BPE] Cannot open: " << filePath << "\n"; return; }
    std::string word;
    while (file >> word) {
        std::vector<std::string> chars;
        for (char c : word) chars.push_back(std::string(1, c));
        corpus.push_back(chars);
    }
}

void BPETrainer::mergePair(const std::string& left, const std::string& right)
{
    for (auto& word : corpus) {
        std::vector<std::string> merged;
        for (size_t i = 0; i < word.size();) {
            if (i + 1 < word.size() && word[i] == left && word[i + 1] == right) {
                merged.push_back(left + right);
                i += 2;
            } else {
                merged.push_back(word[i++]);
            }
        }
        word = merged;
    }
}

std::unordered_map<std::string, int> BPETrainer::countPairFrequency()
{
    std::unordered_map<std::string, int> freq;
    for (auto& word : corpus)
        for (size_t i = 0; i + 1 < word.size(); i++)
            freq[word[i] + " " + word[i + 1]]++;
    return freq;
}

std::string BPETrainer::findBestPair(const std::unordered_map<std::string, int>& freq)
{
    std::string best; int maxF = 0;
    for (auto& [pair, count] : freq)
        if (count > maxF) { maxF = count; best = pair; }
    return best;
}

void BPETrainer::train(const std::string& filePath, int numMerges)
{
    corpus.clear(); merges.clear();
    loadCorpus(filePath);

    for (int iter = 0; iter < numMerges; iter++) {
        auto freq = countPairFrequency();
        if (freq.empty()) break;
        std::string best = findBestPair(freq);
        std::stringstream ss(best);
        std::string left, right;
        ss >> left >> right;
        merges.push_back({ left, right });
        mergePair(left, right);
        if (iter % 100 == 0)
            std::cout << "[BPE] Merge " << iter << "/" << numMerges << ": " << left << "+" << right << "\n";
    }

    vocab.clear();
    vocab["<PAD>"] = PAD_ID;
    vocab["<BOS>"] = BOS_ID;
    vocab["<EOS>"] = EOS_ID;
    nextId = 3;

    for (auto& word : corpus)
        for (auto& token : word)
            if (vocab.find(token) == vocab.end())
                vocab[token] = nextId++;

    std::cout << "[BPE] Vocabulary size: " << vocab.size() << "\n";
}

void BPETrainer::saveVocabulary(const std::string& path)
{
    json j;
    for (auto& [word, id] : vocab) j[word] = id;
    std::ofstream file(path);
    file << j.dump(4);
}

void BPETrainer::saveMerges(const std::string& path)
{
    json j = json::array();
    for (auto& [left, right] : merges) j.push_back({ left, right });
    std::ofstream file(path);
    file << j.dump(4);
}
