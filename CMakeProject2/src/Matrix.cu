#include "../include/Matrix.h"
#include <random>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CHECK_CUDA(call) \
    { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "\n[CUDA ERROR] at line " << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(-1); \
        } \
    }

#define CHECK_CUBLAS(call) \
    { \
        cublasStatus_t err = call; \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "\n[cuBLAS ERROR] at line " << __LINE__ \
                      << ". Status Code: " << err << std::endl; \
            exit(-1); \
        } \
    }

static cublasHandle_t cublasHandle = nullptr;

// --- GPU Adam kernel ---
__global__ void adamKernel(float* __restrict__ w, float* __restrict__ m, float* __restrict__ v,
                            const float* __restrict__ g,
                            float lr, float b1, float b2, float eps,
                            float b1t, float b2t, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    m[i] = b1 * m[i] + (1.0f - b1) * gi;
    v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    float mh = m[i] / (1.0f - b1t);
    float vh = v[i] / (1.0f - b2t);
    w[i] -= lr * mh / (sqrtf(vh) + eps);
}

// --- Phase 9: FP32 -> FP16 conversion kernel ---
__global__ void fp32ToHalfKernel(const float* __restrict__ src, __half* __restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// --- Phase 8: Tiled attention kernels ---
// ATTN_TILE=16 → 16×16=256 threads per block, well within the 1024 limit.
// Old kernels used <<<seqLen, seqLen>>> which crashes at seqLen > 1024.
#define ATTN_TILE 16

// Tiled Q*K^T with causal mask.
// Grid: (ceil(S/T), ceil(S/T))  Block: (T, T)
__global__ void tiledAttnScoresKernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ S,
    int seqLen, int headDim, float scale)
{
    __shared__ float sQ[ATTN_TILE][ATTN_TILE + 1];  // +1 avoids bank conflicts
    __shared__ float sK[ATTN_TILE][ATTN_TILE + 1];

    int row = blockIdx.y * ATTN_TILE + threadIdx.y;
    int col = blockIdx.x * ATTN_TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (headDim + ATTN_TILE - 1) / ATTN_TILE; t++) {
        int qd = t * ATTN_TILE + threadIdx.x;
        int kd = t * ATTN_TILE + threadIdx.y;
        sQ[threadIdx.y][threadIdx.x] = (row < seqLen && qd < headDim) ? Q[row * headDim + qd] : 0.0f;
        sK[threadIdx.x][threadIdx.y] = (col < seqLen && kd < headDim) ? K[col * headDim + kd] : 0.0f;
        __syncthreads();
        for (int d = 0; d < ATTN_TILE; d++)
            acc += sQ[threadIdx.y][d] * sK[threadIdx.x][d];
        __syncthreads();
    }

    if (row < seqLen && col < seqLen)
        S[row * seqLen + col] = (col > row) ? -1e9f : acc * scale;
}

// Parallel-reduction softmax: 256 threads cooperate per row.
// Grid: seqLen  Block: 256
__global__ void tiledAttnSoftmaxKernel(float* __restrict__ S, int seqLen)
{
    __shared__ float smem[256];
    int row = blockIdx.x;
    if (row >= seqLen) return;

    float maxV = -1e30f;
    for (int j = threadIdx.x; j <= row; j += blockDim.x)
        maxV = fmaxf(maxV, S[row * seqLen + j]);
    smem[threadIdx.x] = maxV;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    maxV = smem[0];

    float sumV = 0.0f;
    for (int j = threadIdx.x; j < seqLen; j += blockDim.x) {
        float v = (j <= row) ? expf(S[row * seqLen + j] - maxV) : 0.0f;
        S[row * seqLen + j] = v;
        sumV += v;
    }
    smem[threadIdx.x] = sumV;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float invSum = 1.0f / (smem[0] + 1e-9f);

    for (int j = threadIdx.x; j < seqLen; j += blockDim.x)
        S[row * seqLen + j] *= invSum;
}

// Tiled A*V context.
// Grid: (ceil(D/T), ceil(S/T))  Block: (T, T)
__global__ void tiledAttnContextKernel(
    const float* __restrict__ A,
    const float* __restrict__ V,
    float* __restrict__ ctx,
    int seqLen, int headDim)
{
    __shared__ float sA[ATTN_TILE][ATTN_TILE + 1];
    __shared__ float sV[ATTN_TILE][ATTN_TILE + 1];

    int row = blockIdx.y * ATTN_TILE + threadIdx.y;  // query position
    int col = blockIdx.x * ATTN_TILE + threadIdx.x;  // head dim index
    float acc = 0.0f;

    for (int t = 0; t < (seqLen + ATTN_TILE - 1) / ATTN_TILE; t++) {
        int aj = t * ATTN_TILE + threadIdx.x;
        int vj = t * ATTN_TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < seqLen && aj < seqLen) ? A[row * seqLen + aj] : 0.0f;
        sV[threadIdx.x][threadIdx.y] = (col < headDim && vj < seqLen) ? V[vj * headDim + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < ATTN_TILE; k++)
            acc += sA[threadIdx.y][k] * sV[threadIdx.x][k];
        __syncthreads();
    }

    if (row < seqLen && col < headDim)
        ctx[row * headDim + col] = acc;
}

// --- Matrix methods ---

Matrix::Matrix(int rows, int cols) : rows(rows), cols(cols), gpuWeightsDirty(true), cpuWeightsDirty(false)
{
    if (cublasHandle == nullptr)
        CHECK_CUBLAS(cublasCreate(&cublasHandle));

    std::random_device rd;
    std::mt19937 gen(rd());
    float limit = std::sqrt(6.0f / (rows + cols));
    std::uniform_real_distribution<float> dist(-limit, limit);

    h_weights.resize(rows * cols);
    for (auto& w : h_weights) w = dist(gen);

    d_input_capacity  = (size_t)std::max(rows, cols);
    d_output_capacity = (size_t)std::max(rows, cols);

    CHECK_CUDA(cudaMalloc((void**)&d_weights, (size_t)rows * cols * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_input,   d_input_capacity  * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_output,  d_output_capacity * sizeof(float)));
}

Matrix::~Matrix()
{
    if (d_weights)      cudaFree(d_weights);
    if (d_input)        cudaFree(d_input);
    if (d_output)       cudaFree(d_output);
    if (d_m)            cudaFree(d_m);
    if (d_v)            cudaFree(d_v);
    if (d_weights_fp16) cudaFree(d_weights_fp16);
    if (d_input_hp)     cudaFree(d_input_hp);
    if (d_grad)         cudaFree(d_grad);
}

Matrix::Matrix(Matrix&& other) noexcept
    : rows(other.rows), cols(other.cols),
      gpuWeightsDirty(other.gpuWeightsDirty),
      cpuWeightsDirty(other.cpuWeightsDirty),
      adamStep(other.adamStep),
      d_input_capacity(other.d_input_capacity),
      d_output_capacity(other.d_output_capacity),
      h_weights(std::move(other.h_weights)),
      d_weights(other.d_weights),
      d_input(other.d_input),
      d_output(other.d_output),
      d_m(other.d_m),
      d_v(other.d_v),
      fp16Enabled(other.fp16Enabled),
      fp16WeightsDirty(other.fp16WeightsDirty),
      d_weights_fp16(other.d_weights_fp16),
      d_input_hp(other.d_input_hp),
      d_input_hp_capacity(other.d_input_hp_capacity),
      d_grad(other.d_grad)
{
    other.d_weights      = nullptr;
    other.d_input        = nullptr;
    other.d_output       = nullptr;
    other.d_m            = nullptr;
    other.d_v            = nullptr;
    other.d_weights_fp16 = nullptr;
    other.d_input_hp     = nullptr;
    other.d_grad         = nullptr;
    other.rows = 0; other.cols = 0;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept
{
    if (this != &other) {
        if (d_weights)      cudaFree(d_weights);
        if (d_input)        cudaFree(d_input);
        if (d_output)       cudaFree(d_output);
        if (d_m)            cudaFree(d_m);
        if (d_v)            cudaFree(d_v);
        if (d_weights_fp16) cudaFree(d_weights_fp16);
        if (d_input_hp)     cudaFree(d_input_hp);
        if (d_grad)         cudaFree(d_grad);

        rows = other.rows; cols = other.cols;
        gpuWeightsDirty     = other.gpuWeightsDirty;
        cpuWeightsDirty     = other.cpuWeightsDirty;
        adamStep            = other.adamStep;
        d_input_capacity    = other.d_input_capacity;
        d_output_capacity   = other.d_output_capacity;
        h_weights           = std::move(other.h_weights);
        fp16Enabled         = other.fp16Enabled;
        fp16WeightsDirty    = other.fp16WeightsDirty;
        d_input_hp_capacity = other.d_input_hp_capacity;
        d_weights = other.d_weights;           other.d_weights      = nullptr;
        d_input   = other.d_input;             other.d_input        = nullptr;
        d_output  = other.d_output;            other.d_output       = nullptr;
        d_m       = other.d_m;                 other.d_m            = nullptr;
        d_v       = other.d_v;                 other.d_v            = nullptr;
        d_weights_fp16 = other.d_weights_fp16; other.d_weights_fp16 = nullptr;
        d_input_hp     = other.d_input_hp;     other.d_input_hp     = nullptr;
        d_grad         = other.d_grad;         other.d_grad         = nullptr;
        other.rows = 0; other.cols = 0;
    }
    return *this;
}

void Matrix::syncToGPU()
{
    if (gpuWeightsDirty && !cpuWeightsDirty) {
        if (rows <= 0 || cols <= 0 || !d_weights || !h_weights.data()) return;
        size_t bytes = (size_t)rows * cols * sizeof(float);
        if (bytes > (size_t)2 * 1024 * 1024 * 1024ULL) {
            std::cerr << "[MATRIX] Impossibly large matrix: " << rows << "x" << cols << "\n"; exit(-1);
        }
        CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), bytes, cudaMemcpyHostToDevice));
        gpuWeightsDirty = false;
    }
}

void Matrix::syncFromGPU() const
{
    if (cpuWeightsDirty) {
        CHECK_CUDA(cudaMemcpy(const_cast<float*>(h_weights.data()), d_weights,
                              (size_t)rows * cols * sizeof(float), cudaMemcpyDeviceToHost));
        const_cast<Matrix*>(this)->cpuWeightsDirty = false;
    }
}

float& Matrix::at(int row, int col)
{
    syncFromGPU();
    gpuWeightsDirty = true;
    return h_weights[row * cols + col];
}

const float& Matrix::at(int row, int col) const
{
    syncFromGPU();
    return h_weights[row * cols + col];
}

std::vector<std::vector<float>> Matrix::getWeights() const
{
    syncFromGPU();
    std::vector<std::vector<float>> w2d(rows, std::vector<float>(cols));
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            w2d[r][c] = h_weights[r * cols + c];
    return w2d;
}

void Matrix::adamUpdate(const std::vector<float>& flatGrad, float lr)
{
    int n = rows * cols;
    syncToGPU();

    if (d_m == nullptr) {
        CHECK_CUDA(cudaMalloc(&d_m,    (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_m, 0,  (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v,    (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_v, 0,  (size_t)n * sizeof(float)));
        // Phase 12: persistent gradient buffer — same size as weights, allocated once
        CHECK_CUDA(cudaMalloc(&d_grad, (size_t)n * sizeof(float)));
    }

    CHECK_CUDA(cudaMemcpy(d_grad, flatGrad.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));

    adamStep++;
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float b1t = std::pow(b1, (float)adamStep);
    float b2t = std::pow(b2, (float)adamStep);
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    adamKernel<<<blocks, threads>>>(d_weights, d_m, d_v, d_grad, lr, b1, b2, eps, b1t, b2t, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    gpuWeightsDirty  = false;
    cpuWeightsDirty  = true;
    fp16WeightsDirty = true;  // Phase 12: signal that FP16 copy needs refresh before next GEMM
}

// Phase 13: weight gradient GEMM + Adam, fully on GPU.
// Computes W_grad (rows×cols) = dOut^T (rows×seqLen) × input (seqLen×cols)
// then runs adamKernel — no CPU triple-loop, no host round-trip for the gradient.
//
// cuBLAS col-major identity: W_grad_cm (cols×rows) = input_cm (cols×seqLen) × dOut_cm^T (seqLen×rows)
//   cublasSgemm(OP_N, OP_T, cols, rows, seqLen, …, d_input, cols, d_output, rows, …, d_grad, cols)
void Matrix::adamUpdateGEMM(
    const std::vector<std::vector<float>>& dOut,
    const std::vector<std::vector<float>>& input,
    float lr)
{
    int seqLen = (int)dOut.size();
    if (seqLen == 0) return;

    int n = rows * cols;
    syncToGPU();

    if (d_m == nullptr) {
        CHECK_CUDA(cudaMalloc(&d_m,    (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_m, 0,  (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v,    (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_v, 0,  (size_t)n * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_grad, (size_t)n * sizeof(float)));
    }

    // Grow d_input for flattened input (seqLen × cols)
    size_t inCap = (size_t)seqLen * cols;
    if (inCap > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = inCap;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    // Grow d_output for flattened dOut (seqLen × rows)
    size_t doutCap = (size_t)seqLen * rows;
    if (doutCap > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = doutCap;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }

    std::vector<float> flatInput((size_t)seqLen * cols);
    for (int i = 0; i < seqLen; i++)
        std::copy(input[i].begin(), input[i].end(), flatInput.begin() + (size_t)i * cols);
    CHECK_CUDA(cudaMemcpy(d_input, flatInput.data(), flatInput.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> flatDOut((size_t)seqLen * rows);
    for (int i = 0; i < seqLen; i++)
        std::copy(dOut[i].begin(), dOut[i].end(), flatDOut.begin() + (size_t)i * rows);
    CHECK_CUDA(cudaMemcpy(d_output, flatDOut.data(), flatDOut.size() * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                cols, rows, seqLen,
                &alpha,
                d_input,  cols,
                d_output, rows,
                &beta,
                d_grad,   cols));

    adamStep++;
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float b1t = std::pow(b1, (float)adamStep);
    float b2t = std::pow(b2, (float)adamStep);
    int threads = 256, blocks = (n + threads - 1) / threads;
    adamKernel<<<blocks, threads>>>(d_weights, d_m, d_v, d_grad, lr, b1, b2, eps, b1t, b2t, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    gpuWeightsDirty  = false;
    cpuWeightsDirty  = true;
    fp16WeightsDirty = true;
}

std::vector<float> Matrix::multiply(const std::vector<float>& input)
{
    syncToGPU();
    if ((size_t)cols > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = cols;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    if ((size_t)rows > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = rows;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }
    CHECK_CUDA(cudaMemcpy(d_input, input.data(), (size_t)cols * sizeof(float), cudaMemcpyHostToDevice));
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemv(cublasHandle, CUBLAS_OP_T,
                cols, rows, &alpha, d_weights, cols, d_input, 1, &beta, d_output, 1));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> output(rows);
    CHECK_CUDA(cudaMemcpy(output.data(), d_output, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost));
    return output;
}

std::vector<float> Matrix::multiplyTranspose(const std::vector<float>& input)
{
    syncToGPU();
    if ((size_t)rows > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = rows;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    if ((size_t)cols > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = cols;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }
    CHECK_CUDA(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemv(cublasHandle, CUBLAS_OP_N,
                cols, rows, &alpha, d_weights, cols, d_input, 1, &beta, d_output, 1));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> output(cols);
    CHECK_CUDA(cudaMemcpy(output.data(), d_output, (size_t)cols * sizeof(float), cudaMemcpyDeviceToHost));
    return output;
}

std::vector<std::vector<float>> Matrix::multiplyBatch(const std::vector<std::vector<float>>& inputs)
{
    // Phase 9: auto-route to FP16 compute when enabled
    if (fp16Enabled) return multiplyBatchFP16(inputs);

    syncToGPU();
    int batchSize = (int)inputs.size();
    if (batchSize == 0) return {};

    size_t inCap  = (size_t)batchSize * cols;
    size_t outCap = (size_t)batchSize * rows;

    if (inCap > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = inCap;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    if (outCap > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = outCap;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }

    std::vector<float> flatInput((size_t)batchSize * cols);
    for (int i = 0; i < batchSize; i++)
        std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + (size_t)i * cols);

    CHECK_CUDA(cudaMemcpy(d_input, flatInput.data(), flatInput.size() * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublasHandle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                rows, batchSize, cols,
                &alpha, d_weights, cols, d_input, cols, &beta, d_output, rows));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatOutput((size_t)batchSize * rows);
    CHECK_CUDA(cudaMemcpy(flatOutput.data(), d_output, flatOutput.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> outputs(batchSize, std::vector<float>(rows));
    for (int i = 0; i < batchSize; i++)
        std::copy(flatOutput.begin() + (size_t)i * rows,
                  flatOutput.begin() + (size_t)(i + 1) * rows,
                  outputs[i].begin());
    return outputs;
}

// Phase 12: batched W^T × grad[b] for all b in one GEMM.
// inputs[b] has size rows; outputs[b] has size cols.
// GEMM (cuBLAS col-major): C[cols×batch] = W_col_major[cols×rows] × inputs_col_major[rows×batch]
// Row-major equivalent: output[b][c] = sum_r W[r][c] * inputs[b][r]
std::vector<std::vector<float>> Matrix::multiplyBatchTranspose(
    const std::vector<std::vector<float>>& inputs)
{
    syncToGPU();
    int batchSize = (int)inputs.size();
    if (batchSize == 0) return {};

    // input  is [batchSize × rows]; output is [batchSize × cols]
    size_t inCap  = (size_t)batchSize * rows;
    size_t outCap = (size_t)batchSize * cols;

    if (inCap > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = inCap;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    if (outCap > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = outCap;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }

    std::vector<float> flatInput((size_t)batchSize * rows);
    for (int i = 0; i < batchSize; i++)
        std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + (size_t)i * rows);

    CHECK_CUDA(cudaMemcpy(d_input, flatInput.data(), flatInput.size() * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                cols, batchSize, rows,
                &alpha, d_weights, cols,
                        d_input,   rows,
                &beta,  d_output,  cols));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatOutput((size_t)batchSize * cols);
    CHECK_CUDA(cudaMemcpy(flatOutput.data(), d_output, flatOutput.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> outputs(batchSize, std::vector<float>(cols));
    for (int i = 0; i < batchSize; i++)
        std::copy(flatOutput.begin() + (size_t)i * cols,
                  flatOutput.begin() + (size_t)(i + 1) * cols,
                  outputs[i].begin());
    return outputs;
}

// --- Phase 9: FP16 mixed precision matrix multiply ---
// Weights are converted FP32→FP16 each call (always in sync with Adam updates).
// Input is converted FP16, output is FP32 (no loss of precision on accumulation).
// Uses cublasGemmEx with CUBLAS_COMPUTE_32F for tensor-core acceleration.
void Matrix::enableFP16()
{
    fp16Enabled = true;
    if (d_weights_fp16 == nullptr) {
        CHECK_CUDA(cudaMalloc(&d_weights_fp16, (size_t)rows * cols * sizeof(__half)));
    }
}

// Phase 9+12: FP16 GEMM with fully cached GPU buffers.
// d_input/d_output reused for FP32 staging; d_input_hp is a persistent __half buffer.
// Weights are converted FP32→FP16 only when fp16WeightsDirty (i.e., after an Adam update).
std::vector<std::vector<float>> Matrix::multiplyBatchFP16(const std::vector<std::vector<float>>& inputs)
{
    syncToGPU();
    int batchSize = (int)inputs.size();
    if (batchSize == 0) return {};

    // Ensure FP16 weight buffer exists
    if (d_weights_fp16 == nullptr) {
        CHECK_CUDA(cudaMalloc(&d_weights_fp16, (size_t)rows * cols * sizeof(__half)));
        fp16WeightsDirty = true;
    }

    // Grow FP32 input/output buffers (same capacity management as FP32 path)
    size_t inCap  = (size_t)batchSize * cols;
    size_t outCap = (size_t)batchSize * rows;
    if (inCap > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = inCap;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
    if (outCap > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = outCap;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }

    // Grow cached __half input buffer
    size_t hpCap = (size_t)batchSize * cols;
    if (hpCap > d_input_hp_capacity) {
        if (d_input_hp) CHECK_CUDA(cudaFree(d_input_hp));
        d_input_hp_capacity = hpCap;
        CHECK_CUDA(cudaMalloc(&d_input_hp, d_input_hp_capacity * sizeof(__half)));
    }

    // Flatten and upload FP32 input
    std::vector<float> flatInput((size_t)batchSize * cols);
    for (int i = 0; i < batchSize; i++)
        std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + (size_t)i * cols);
    CHECK_CUDA(cudaMemcpy(d_input, flatInput.data(), flatInput.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Convert FP32 input → FP16
    { int n = batchSize * cols; fp32ToHalfKernel<<<(n + 255) / 256, 256>>>(d_input, (__half*)d_input_hp, n); }

    // Convert FP32 master weights → FP16 only when stale
    if (fp16WeightsDirty) {
        int n = rows * cols;
        fp32ToHalfKernel<<<(n + 255) / 256, 256>>>(d_weights, (__half*)d_weights_fp16, n);
        fp16WeightsDirty = false;
    }

    // GEMM: FP16 weights × FP16 input → FP32 output, tensor-core accumulation
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(cublasHandle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        rows, batchSize, cols,
        &alpha,
        d_weights_fp16, CUDA_R_16F, cols,
        d_input_hp,     CUDA_R_16F, cols,
        &beta,
        d_output,       CUDA_R_32F, rows,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatOut((size_t)batchSize * rows);
    CHECK_CUDA(cudaMemcpy(flatOut.data(), d_output, flatOut.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> outputs(batchSize, std::vector<float>(rows));
    for (int i = 0; i < batchSize; i++)
        std::copy(flatOut.begin() + (size_t)i * rows,
                  flatOut.begin() + (size_t)(i + 1) * rows,
                  outputs[i].begin());
    return outputs;
}

// Phase 12: static scratch buffers for attention — allocated once, grown on demand.
// Eliminates 5 cudaMalloc/cudaFree per head per forward call (192 pairs for 12h×16L).
static float* s_attn_Q   = nullptr; static size_t s_cap_Q   = 0;
static float* s_attn_K   = nullptr; static size_t s_cap_K   = 0;
static float* s_attn_V   = nullptr; static size_t s_cap_V   = 0;
static float* s_attn_S   = nullptr; static size_t s_cap_S   = 0;
static float* s_attn_ctx = nullptr; static size_t s_cap_ctx = 0;

static void growAttnBuf(float** buf, size_t* cap, size_t need)
{
    if (need > *cap) {
        if (*buf) CHECK_CUDA(cudaFree(*buf));
        CHECK_CUDA(cudaMalloc((void**)buf, need));
        *cap = need;
    }
}

// --- Phase 8: Tiled causal attention ---
// Replaces the old kernels that used <<<seqLen, seqLen>>> (crashes at seqLen > 1024).
AttentionOutput gpuScaledCausalAttention(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V)
{
    int seqLen  = (int)Q.size();
    int headDim = (int)Q[0].size();
    float scale = 1.0f / sqrtf((float)headDim);

    std::vector<float> flatQ(seqLen * headDim), flatK(seqLen * headDim), flatV(seqLen * headDim);
    for (int i = 0; i < seqLen; i++)
        for (int d = 0; d < headDim; d++) {
            flatQ[i * headDim + d] = Q[i][d];
            flatK[i * headDim + d] = K[i][d];
            flatV[i * headDim + d] = V[i][d];
        }

    size_t szQKV = (size_t)seqLen * headDim * sizeof(float);
    size_t szS   = (size_t)seqLen * seqLen  * sizeof(float);
    growAttnBuf(&s_attn_Q,   &s_cap_Q,   szQKV);
    growAttnBuf(&s_attn_K,   &s_cap_K,   szQKV);
    growAttnBuf(&s_attn_V,   &s_cap_V,   szQKV);
    growAttnBuf(&s_attn_S,   &s_cap_S,   szS);
    growAttnBuf(&s_attn_ctx, &s_cap_ctx, szQKV);

    cudaMemcpy(s_attn_Q, flatQ.data(), flatQ.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(s_attn_K, flatK.data(), flatK.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(s_attn_V, flatV.data(), flatV.size() * sizeof(float), cudaMemcpyHostToDevice);

    int T = ATTN_TILE;
    dim3 tileBk(T, T);

    // Tiled Q*K^T with causal mask
    dim3 scoreGrid((seqLen + T - 1) / T, (seqLen + T - 1) / T);
    tiledAttnScoresKernel<<<scoreGrid, tileBk>>>(s_attn_Q, s_attn_K, s_attn_S, seqLen, headDim, scale);

    // Parallel-reduction softmax (256 threads per row)
    tiledAttnSoftmaxKernel<<<seqLen, 256>>>(s_attn_S, seqLen);

    // Tiled A*V context
    dim3 ctxGrid((headDim + T - 1) / T, (seqLen + T - 1) / T);
    tiledAttnContextKernel<<<ctxGrid, tileBk>>>(s_attn_S, s_attn_V, s_attn_ctx, seqLen, headDim);

    cudaDeviceSynchronize();

    std::vector<float> flatS(seqLen * seqLen), flatCtx(seqLen * headDim);
    cudaMemcpy(flatS.data(),   s_attn_S,   flatS.size()   * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(flatCtx.data(), s_attn_ctx, flatCtx.size() * sizeof(float), cudaMemcpyDeviceToHost);

    AttentionOutput out;
    out.context.assign(seqLen, std::vector<float>(headDim));
    out.weights.assign(seqLen, std::vector<float>(seqLen));
    for (int i = 0; i < seqLen; i++) {
        for (int d = 0; d < headDim; d++) out.context[i][d] = flatCtx[i * headDim + d];
        for (int j = 0; j < seqLen;  j++) out.weights[i][j] = flatS[i * seqLen + j];
    }
    return out;
}
