#include "../include/CrossEntropyLoss.h"
#include <cmath>
#include <iostream>
#include <algorithm> // For std::max

float CrossEntropyLoss::compute(
    const std::vector<float>& probabilities,
    int targetId)
{
    float p = probabilities[targetId];

    // --- THE STABILITY FIX ---
    // Clamping the probability ensures it never goes below 1e-7f.
    // -std::log(1e-7f) is safely bounded around 16.11 instead of exploding to infinity!
    float safe_p = std::max(p, 1e-7f);

    float loss = -std::log(safe_p);

    return loss;
}