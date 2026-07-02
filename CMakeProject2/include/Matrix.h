#pragma once
#include <vector>
#include <cstddef>

class Matrix
{
public:
    Matrix(int rows, int cols);
    ~Matrix();
    Matrix(const Matrix& other) = delete;
    Matrix& operator=(const Matrix& other) = delete;

    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    std::vector<float> multiply(const std::vector<float>& input);
    std::vector<float> multiplyTranspose(const std::vector<float>& input);
    std::vector<std::vector<float>> multiplyBatch(const std::vector<std::vector<float>>& inputs);
    // Phase 12: batched W^T × grad — one GEMM instead of seqLen separate multiplyTranspose calls
    std::vector<std::vector<float>> multiplyBatchTranspose(const std::vector<std::vector<float>>& inputs);

    // Phase 9: FP16 mixed precision — weights converted to FP16 on-the-fly, accumulate in FP32
    void enableFP16();
    bool isFP16Enabled() const { return fp16Enabled; }
    std::vector<std::vector<float>> multiplyBatchFP16(const std::vector<std::vector<float>>& inputs);

    void adamUpdate(const std::vector<float>& flatGrad, float lr);
    // Phase 13: weight grad GEMM — computes W_grad = dOut^T × input on GPU, then Adam; no CPU triple-loop
    void adamUpdateGEMM(const std::vector<std::vector<float>>& dOut,
                        const std::vector<std::vector<float>>& input, float lr);

    float& at(int row, int col);
    const float& at(int row, int col) const;
    std::vector<std::vector<float>> getWeights() const;

    // Phase 18: bulk row-major weight transfer — one memcpy instead of rows×cols at() calls
    void setWeightsFlat(const std::vector<float>& flat);
    const std::vector<float>& getWeightsFlat() const;

    int getRows() const { return rows; }
    int getCols() const { return cols; }

private:
    void syncToGPU();
    void syncFromGPU() const;

    int rows;
    int cols;

    std::vector<float> h_weights;
    float* d_weights  = nullptr;
    float* d_input    = nullptr;
    float* d_output   = nullptr;
    float* d_m        = nullptr;
    float* d_v        = nullptr;

    size_t d_input_capacity  = 0;
    size_t d_output_capacity = 0;

    bool  gpuWeightsDirty  = true;
    bool  cpuWeightsDirty  = false;
    int   adamStep         = 0;

    bool  fp16Enabled        = false;
    bool  fp16WeightsDirty   = true;   // Phase 12: only re-convert weights after Adam update
    void* d_weights_fp16     = nullptr;  // __half* internally
    void* d_input_hp         = nullptr;  // __half* — cached FP16 input buffer (Phase 12)
    size_t d_input_hp_capacity = 0;

    float* d_grad            = nullptr;  // Phase 12: persistent Adam gradient buffer
};

struct AttentionOutput {
    std::vector<std::vector<float>> context;
    std::vector<std::vector<float>> weights;
};

AttentionOutput gpuScaledCausalAttention(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V);

// Phase 15: Flash Attention 2 — O(N) HBM, no N×N score matrix stored.
struct FlashAttnResult {
    std::vector<std::vector<float>> context;   // [N, d]
    std::vector<float>              L;          // [N] log-sum-exp normaliser
};

struct FlashAttnGrad {
    std::vector<std::vector<float>> dQ, dK, dV; // each [N, d]
};

FlashAttnResult gpuFlashCausalAttention(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V);

FlashAttnGrad gpuFlashCausalAttentionBwd(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V,
    const std::vector<std::vector<float>>& O,
    const std::vector<std::vector<float>>& dO,
    const std::vector<float>&              L);

// Phase 19: fused multi-head FA2 — all heads in one launch on fused-layout
// tensors (Q/O [N, H*d], K/V [N, KV*d]); GQA head mapping happens in-kernel.
struct FlashAttnFusedResult {
    std::vector<std::vector<float>> context;   // [N, H*d]
    std::vector<float>              L;         // [H*N] log-sum-exp per head/row
};

struct FlashAttnFusedGrad {
    std::vector<std::vector<float>> dQ;        // [N, H*d]
    std::vector<std::vector<float>> dK, dV;    // [N, KV*d] (GQA-reduced)
};

FlashAttnFusedResult gpuFlashCausalAttentionFused(
    const std::vector<std::vector<float>>& Qf,
    const std::vector<std::vector<float>>& Kf,
    const std::vector<std::vector<float>>& Vf,
    int numHeads, int numKVHeads);

FlashAttnFusedGrad gpuFlashCausalAttentionFusedBwd(
    const std::vector<std::vector<float>>& Qf,
    const std::vector<std::vector<float>>& Kf,
    const std::vector<std::vector<float>>& Vf,
    const std::vector<std::vector<float>>& Of,
    const std::vector<std::vector<float>>& dOf,
    const std::vector<float>&              L,
    int numHeads, int numKVHeads);
