#pragma once

struct ModelConfig {
    int   vocabSize      = 0;
    int   dimension      = 128;
    int   numHeads       = 8;
    int   numLayers      = 4;
    int   contextLength  = 256;
    int   ffnMultiplier  = 4;
    float dropout        = 0.1f;
    float peakLR         = 3e-4f;
    float minLR          = 1e-5f;
    int   warmupSteps    = 200;
    int   totalSteps     = 10000;
    int   bpeMerges      = 1000;
    int   saveInterval   = 500;
    int   logInterval    = 50;
};
