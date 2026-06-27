#pragma once

struct ModelConfig {
    int   vocabSize      = 0;
    int   dimension      = 768;
    int   numHeads       = 12;
    int   numKVHeads     = 4;
    int   numLayers      = 12;
    int   ffnMultiplier  = 4;
    float dropout        = 0.1f;
    float peakLR         = 3e-4f;
    float minLR          = 1e-5f;
    int   warmupSteps    = 400;
    int   totalSteps     = 20000;
    int   bpeMerges      = 1000;
    int   saveInterval   = 500;
    int   logInterval    = 50;
    float repPenalty     = 1.3f;
    int   contextLength  = 2048;

    // Phase 9: mixed precision (FP16 activations, FP32 master weights)
    bool  useFP16        = false;
    // Phase 10: gradient checkpointing (recompute activations in backward to save memory)
    bool  gradCheckpoint = false;
};
