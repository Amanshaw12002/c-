#pragma once
#include <string>
#include <vector>
#include <unordered_map>

class Tokenizer {
public:
    static constexpr int PAD_ID = 0;
    static constexpr int BOS_ID = 1;
    static constexpr int EOS_ID = 2;

    void loadVocabulary(const std::string& path);
    void loadMerges(const std::string& path);

    std::vector<int> encode(const std::string& text, bool addSpecial = true);
    std::string      decode(const std::vector<int>& tokens);

    int getVocabularySize() const;

private:
    std::vector<std::pair<std::string, std::string>> merges;
    std::unordered_map<std::string, int>  vocab;
    std::unordered_map<int, std::string>  reverseVocab;
};
