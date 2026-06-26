#include "../include/PositionalEncoding.h"
#include <cmath>
#include <random>
#include <iostream>
PositionalEncoding::PositionalEncoding(
    int maxPositions,
    int embeddingDim)
{
    positions.resize(maxPositions);

    for (int pos = 0; pos < maxPositions; pos++)
    {
        positions[pos].resize(embeddingDim);

        // THE FIX: Step by 2! 
        for (int i = 0; i < embeddingDim; i += 2)
        {
            // Now 'i' is always even (0, 2, 4...). No integer division needed!
            double denominator = std::pow(10000.0, static_cast<double>(i) / embeddingDim);

            positions[pos][i] = std::sin(pos / denominator);

            // Protect against odd embedding dimensions
            if (i + 1 < embeddingDim) {
                positions[pos][i + 1] = std::cos(pos / denominator);
            }
        }
    }
}
std::vector<float> PositionalEncoding::getPositionVector(int position)
{
    // The Position Firewall
    if (position < 0 || position >= positions.size()) {
        std::cerr << "\n[FATAL POSITION ERROR] Sequence index " << position
            << " is out of bounds! Your model can only handle a max sequence length of " << positions.size() << ".\n"
            << "CAUSE: You fed a block of text into the model that is too long." << std::endl;
        exit(-1);
    }
    return positions[position];
}