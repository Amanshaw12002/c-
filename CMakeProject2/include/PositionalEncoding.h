#pragma once

#include <vector>

class PositionalEncoding
{
public:
    PositionalEncoding(
        int maxPositions,
        int embeddingDim
    );

    std::vector<float> getPositionVector(
        int position
    );

private:
    std::vector<
        std::vector<float>
    > positions;
};