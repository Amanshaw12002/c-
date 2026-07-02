#include "../include/Tokenizer.h"
#include <iostream>
#include "../include/Debug.h"
#include <fstream>
#include <sstream>
#include "../include/json.hpp"

using json = nlohmann::json;

void Tokenizer::loadVocabulary(const std::string& path)
{
    std::ifstream file(path);
    json j;
    file >> j;
    for (auto& item : j.items()) {
        std::string word = item.key();
        int id = item.value();
        vocab[word] = id;
        reverseVocab[id] = word;
    }
    if (DEBUG)
        for (auto& [word, id] : vocab)
            std::cout << word << " -> " << id << '\n';
}

int Tokenizer::getVocabularySize() const
{
    return static_cast<int>(vocab.size());
}

void Tokenizer::loadMerges(const std::string& path)
{
    std::ifstream file(path);
    json j;
    file >> j;
    merges.clear();
    for (auto& item : j)
        merges.push_back({ item[0], item[1] });
    if (DEBUG)
        for (auto& [left, right] : merges)
            std::cout << left << " + " << right << '\n';
}

std::vector<int> Tokenizer::encode(const std::string& text, bool addSpecial)
{
    std::vector<int> ids;
    if (addSpecial) ids.push_back(BOS_ID);

    std::stringstream ss(text);
    std::string word;
    while (ss >> word) {
        std::vector<std::string> wordTokens;
        for (char c : word)
            wordTokens.push_back(std::string(1, c));

        for (auto& [left, right] : merges) {
            std::vector<std::string> merged;
            for (size_t i = 0; i < wordTokens.size();) {
                if (i + 1 < wordTokens.size() && wordTokens[i] == left && wordTokens[i + 1] == right) {
                    merged.push_back(left + right);
                    i += 2;
                } else {
                    merged.push_back(wordTokens[i++]);
                }
            }
            wordTokens = merged;
        }

        for (auto& token : wordTokens) {
            auto it = vocab.find(token);
            ids.push_back(it != vocab.end() ? it->second : PAD_ID);
        }
    }

    if (addSpecial) ids.push_back(EOS_ID);

    if (DEBUG) {
        std::cout << "\nFinal Token IDs:\n";
        for (int id : ids) std::cout << id << " ";
        std::cout << '\n';
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& tokens)
{
    std::string result;
    for (int token : tokens) {
        if (token == EOS_ID) break;
        if (token == BOS_ID || token == PAD_ID) continue;
        auto it = reverseVocab.find(token);
        if (it != reverseVocab.end()) { result += it->second; result += " "; }
    }
    return result;
}
