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

void Matrix::setWeightsFlat(const std::vector<float>& flat)
{
    h_weights.assign(flat.begin(), flat.begin() + (size_t)rows * cols);
    cpuWeightsDirty  = false;
    gpuWeightsDirty  = true;
    fp16WeightsDirty = true;
}

const std::vector<float>& Matrix::getWeightsFlat() const
{
    syncFromGPU();
    return h_weights;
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

// Phase 15: FA2 static scratch buffers
static float* s_fa2_O  = nullptr; static size_t s_fa2_cap_O  = 0;
static float* s_fa2_L  = nullptr; static size_t s_fa2_cap_L  = 0;
static float* s_fa2_dO = nullptr; static size_t s_fa2_cap_dO = 0;
static float* s_fa2_dQ = nullptr; static size_t s_fa2_cap_dQ = 0;
static float* s_fa2_dK = nullptr; static size_t s_fa2_cap_dK = 0;
static float* s_fa2_dV = nullptr; static size_t s_fa2_cap_dV = 0;

// Phase 19: fused multi-head FA2 — all heads in one launch, one transfer set per layer
static float* s_faf_L    = nullptr; static size_t s_faf_cap_L    = 0;   // [H*N]
static float* s_faf_dKs  = nullptr; static size_t s_faf_cap_dKs  = 0;   // per-query-head dK scratch [N, H*d]
static float* s_faf_dVs  = nullptr; static size_t s_faf_cap_dVs  = 0;   // per-query-head dV scratch [N, H*d]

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

// =============================================================================
// Phase 15: Flash Attention 2 — fused forward+backward, O(N) HBM traffic.
//
// Forward: one block per query row i, blockDim = headDim threads.
//   Each block iterates j=0..i, loading K[j]/V[j] into SRAM, computing the
//   online-softmax update in registers. Never materialises the N×N score matrix.
//   Outputs O[i] and L[i] = m_i + log(l_i) (log-sum-exp normaliser).
//
// Backward dQ: one block per query row i, iterates j=0..i.
//   Recomputes P_ij = exp(S_ij − L[i]) on the fly; accumulates dQ[i].
//
// Backward dK/dV: one block per key row j, iterates i=j..N-1.
//   Recomputes P_ij; accumulates dK[j] and dV[j].
//
// All reductions use a simple parallel tree over headDim threads (requires
// headDim to be a power of 2; headDim=64 satisfies this).
// Shared memory per block:
//   Forward:      3 × headDim × 4 B  = 768 B  for d=64
//   Backward dQ:  4 × headDim × 4 B  = 1024 B
//   Backward dKV: 5 × headDim × 4 B  = 1280 B
// =============================================================================

__global__ void fa2FwdKernel(
    const float* __restrict__ Q,   // [N, d]
    const float* __restrict__ K,   // [N, d]
    const float* __restrict__ V,   // [N, d]
    float*       __restrict__ O,   // [N, d]
    float*       __restrict__ L,   // [N]  log-sum-exp per row
    int N, int d, float scale)
{
    int i   = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= N || tid >= d) return;

    extern __shared__ float smem[];
    float* sk   = smem;        // [d]
    float* sv   = smem + d;    // [d]
    float* sred = smem + 2*d;  // [d]

    float q_val = Q[i * d + tid];
    float o_acc = 0.0f;
    float m_i   = -1e30f;
    float l_i   = 0.0f;

    for (int j = 0; j <= i; j++) {
        sk[tid] = K[j * d + tid];
        sv[tid] = V[j * d + tid];
        __syncthreads();

        // S_j = dot(Q[i], K[j]) * scale  (parallel reduction)
        sred[tid] = q_val * sk[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float s_j = sred[0] * scale;

        float m_new   = fmaxf(m_i, s_j);
        float exp_old = expf(m_i - m_new);
        float exp_new = expf(s_j - m_new);
        o_acc = exp_old * o_acc + exp_new * sv[tid];
        l_i   = exp_old * l_i   + exp_new;
        m_i   = m_new;
        __syncthreads();
    }

    O[i * d + tid] = o_acc / fmaxf(l_i, 1e-9f);
    if (tid == 0) L[i] = m_i + logf(fmaxf(l_i, 1e-9f));
}

__global__ void fa2BwdDqKernel(
    const float* __restrict__ Q,   // [N, d]
    const float* __restrict__ K,   // [N, d]
    const float* __restrict__ V,   // [N, d]
    const float* __restrict__ O,   // [N, d]
    const float* __restrict__ dO,  // [N, d]
    const float* __restrict__ L,   // [N]
    float*       __restrict__ dQ,  // [N, d]
    int N, int d, float scale)
{
    int i   = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= N || tid >= d) return;

    extern __shared__ float smem[];
    float* sk   = smem;        // [d]
    float* sv   = smem + d;    // [d]
    float* sred = smem + 2*d;  // [d]  (reused for multiple reductions)
    float* sDi  = smem + 3*d;  // [d]  for D_i computation

    float q_val  = Q[i * d + tid];
    float o_val  = O[i * d + tid];
    float do_val = dO[i * d + tid];
    float l_i    = L[i];

    // D_i = dot(dO[i], O[i])
    sDi[tid] = do_val * o_val;
    __syncthreads();
    for (int s = d >> 1; s > 0; s >>= 1) {
        if (tid < s) sDi[tid] += sDi[tid + s];
        __syncthreads();
    }
    float D_i = sDi[0];

    float dq_acc = 0.0f;

    for (int j = 0; j <= i; j++) {
        sk[tid] = K[j * d + tid];
        sv[tid] = V[j * d + tid];
        __syncthreads();

        // S_ij = dot(Q[i], K[j]) * scale
        sred[tid] = q_val * sk[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float p_ij = expf(sred[0] * scale - l_i);

        // dO[i] · V[j]
        sred[tid] = do_val * sv[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float do_v = sred[0];

        dq_acc += p_ij * (do_v - D_i) * sk[tid] * scale;
        __syncthreads();
    }

    dQ[i * d + tid] = dq_acc;
}

__global__ void fa2BwdDkvKernel(
    const float* __restrict__ Q,   // [N, d]
    const float* __restrict__ K,   // [N, d]
    const float* __restrict__ V,   // [N, d]
    const float* __restrict__ O,   // [N, d]
    const float* __restrict__ dO,  // [N, d]
    const float* __restrict__ L,   // [N]
    float*       __restrict__ dK,  // [N, d]
    float*       __restrict__ dV,  // [N, d]
    int N, int d, float scale)
{
    int j   = blockIdx.x;   // key/value position
    int tid = threadIdx.x;
    if (j >= N || tid >= d) return;

    extern __shared__ float smem[];
    float* sq   = smem;        // [d]  Q[i]
    float* sdo  = smem + d;    // [d]  dO[i]
    float* sred = smem + 2*d;  // [d]  reduction (reused)
    float* sDi  = smem + 3*d;  // [d]  for D_i reduction
    float* so_  = smem + 4*d;  // [d]  O[i]  (temporary for D_i)

    float k_val  = K[j * d + tid];
    float v_val  = V[j * d + tid];
    float dk_acc = 0.0f;
    float dv_acc = 0.0f;

    for (int i = j; i < N; i++) {      // causal: i >= j
        sq[tid]  = Q[i * d + tid];
        sdo[tid] = dO[i * d + tid];
        so_[tid] = O[i * d + tid];
        __syncthreads();

        // D_i = dot(dO[i], O[i])
        sDi[tid] = sdo[tid] * so_[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sDi[tid] += sDi[tid + s];
            __syncthreads();
        }
        float D_i = sDi[0];

        // S_ij = dot(Q[i], K[j]) * scale
        sred[tid] = sq[tid] * k_val;
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float p_ij = expf(sred[0] * scale - L[i]);

        // dV[j] += P_ij * dO[i]
        dv_acc += p_ij * sdo[tid];

        // dO[i] · V[j]
        sred[tid] = sdo[tid] * v_val;
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float do_v = sred[0];

        dk_acc += p_ij * (do_v - D_i) * sq[tid] * scale;
        __syncthreads();
    }

    dK[j * d + tid] = dk_acc;
    dV[j * d + tid] = dv_acc;
}

FlashAttnResult gpuFlashCausalAttention(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V)
{
    int N = (int)Q.size();
    int d = (int)Q[0].size();
    float scale = 1.0f / sqrtf((float)d);

    size_t szNd = (size_t)N * d * sizeof(float);
    size_t szN  = (size_t)N       * sizeof(float);

    growAttnBuf(&s_attn_Q,   &s_cap_Q,   szNd);
    growAttnBuf(&s_attn_K,   &s_cap_K,   szNd);
    growAttnBuf(&s_attn_V,   &s_cap_V,   szNd);
    growAttnBuf(&s_fa2_O,    &s_fa2_cap_O,  szNd);
    growAttnBuf(&s_fa2_L,    &s_fa2_cap_L,  szN);

    std::vector<float> flatQ(N * d), flatK(N * d), flatV(N * d);
    for (int i = 0; i < N; i++)
        for (int dd = 0; dd < d; dd++) {
            flatQ[i*d+dd] = Q[i][dd];
            flatK[i*d+dd] = K[i][dd];
            flatV[i*d+dd] = V[i][dd];
        }
    CHECK_CUDA(cudaMemcpy(s_attn_Q, flatQ.data(), szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_K, flatK.data(), szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_V, flatV.data(), szNd, cudaMemcpyHostToDevice));

    size_t smemFwd = (size_t)3 * d * sizeof(float);
    fa2FwdKernel<<<N, d, smemFwd>>>(s_attn_Q, s_attn_K, s_attn_V,
                                    s_fa2_O, s_fa2_L, N, d, scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatO(N * d), flatL(N);
    CHECK_CUDA(cudaMemcpy(flatO.data(), s_fa2_O, szNd, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(flatL.data(), s_fa2_L, szN,  cudaMemcpyDeviceToHost));

    FlashAttnResult out;
    out.context.assign(N, std::vector<float>(d));
    out.L = flatL;
    for (int i = 0; i < N; i++)
        for (int dd = 0; dd < d; dd++)
            out.context[i][dd] = flatO[i*d+dd];
    return out;
}

FlashAttnGrad gpuFlashCausalAttentionBwd(
    const std::vector<std::vector<float>>& Q,
    const std::vector<std::vector<float>>& K,
    const std::vector<std::vector<float>>& V,
    const std::vector<std::vector<float>>& O,
    const std::vector<std::vector<float>>& dO,
    const std::vector<float>& L)
{
    int N = (int)Q.size();
    int d = (int)Q[0].size();
    float scale = 1.0f / sqrtf((float)d);

    size_t szNd = (size_t)N * d * sizeof(float);
    size_t szN  = (size_t)N       * sizeof(float);

    growAttnBuf(&s_attn_Q,   &s_cap_Q,   szNd);
    growAttnBuf(&s_attn_K,   &s_cap_K,   szNd);
    growAttnBuf(&s_attn_V,   &s_cap_V,   szNd);
    growAttnBuf(&s_fa2_O,    &s_fa2_cap_O,  szNd);
    growAttnBuf(&s_fa2_L,    &s_fa2_cap_L,  szN);
    growAttnBuf(&s_fa2_dO,   &s_fa2_cap_dO, szNd);
    growAttnBuf(&s_fa2_dQ,   &s_fa2_cap_dQ, szNd);
    growAttnBuf(&s_fa2_dK,   &s_fa2_cap_dK, szNd);
    growAttnBuf(&s_fa2_dV,   &s_fa2_cap_dV, szNd);

    std::vector<float> flatQ(N*d), flatK(N*d), flatV(N*d), flatO(N*d), flatdO(N*d);
    for (int i = 0; i < N; i++)
        for (int dd = 0; dd < d; dd++) {
            flatQ[i*d+dd]  = Q[i][dd];
            flatK[i*d+dd]  = K[i][dd];
            flatV[i*d+dd]  = V[i][dd];
            flatO[i*d+dd]  = O[i][dd];
            flatdO[i*d+dd] = dO[i][dd];
        }
    CHECK_CUDA(cudaMemcpy(s_attn_Q,  flatQ.data(),  szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_K,  flatK.data(),  szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_V,  flatV.data(),  szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_fa2_O,   flatO.data(),  szNd, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_fa2_L,   L.data(),      szN,  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_fa2_dO,  flatdO.data(), szNd, cudaMemcpyHostToDevice));

    size_t smemDq  = (size_t)4 * d * sizeof(float);
    size_t smemDkv = (size_t)5 * d * sizeof(float);

    fa2BwdDqKernel <<<N, d, smemDq >>>(s_attn_Q, s_attn_K, s_attn_V,
                                        s_fa2_O,  s_fa2_dO, s_fa2_L,
                                        s_fa2_dQ, N, d, scale);
    fa2BwdDkvKernel<<<N, d, smemDkv>>>(s_attn_Q, s_attn_K, s_attn_V,
                                        s_fa2_O,  s_fa2_dO, s_fa2_L,
                                        s_fa2_dK, s_fa2_dV, N, d, scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatdQ(N*d), flatdK(N*d), flatdV(N*d);
    CHECK_CUDA(cudaMemcpy(flatdQ.data(), s_fa2_dQ, szNd, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(flatdK.data(), s_fa2_dK, szNd, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(flatdV.data(), s_fa2_dV, szNd, cudaMemcpyDeviceToHost));

    FlashAttnGrad grad;
    grad.dQ.assign(N, std::vector<float>(d));
    grad.dK.assign(N, std::vector<float>(d));
    grad.dV.assign(N, std::vector<float>(d));
    for (int i = 0; i < N; i++)
        for (int dd = 0; dd < d; dd++) {
            grad.dQ[i][dd] = flatdQ[i*d+dd];
            grad.dK[i][dd] = flatdK[i*d+dd];
            grad.dV[i][dd] = flatdV[i*d+dd];
        }
    return grad;
}

// =============================================================================
// Phase 19: fused multi-head FA2 — grid.y indexes the query head, so one kernel
// launch (and one H2D/D2H transfer set) covers all heads of a layer. GQA mapping
// kv = h*KV/H happens in-kernel. Layouts are the fused projection outputs used
// throughout TransformerBlock: Q/O [N, H*d], K/V [N, KV*d], L [H*N].
// Backward dK/dV: with GQA several query heads share a KV head, so each query
// head writes its own [N, H*d] scratch slice and a reduction kernel sums each
// group of H/KV slices into the fused [N, KV*d] gradient (no write races).
// =============================================================================

__global__ void fa2FwdFusedKernel(
    const float* __restrict__ Q,   // [N, H*d]
    const float* __restrict__ K,   // [N, KV*d]
    const float* __restrict__ V,   // [N, KV*d]
    float*       __restrict__ O,   // [N, H*d]
    float*       __restrict__ L,   // [H*N]
    int N, int d, int H, int KV, float scale)
{
    int i   = blockIdx.x;
    int h   = blockIdx.y;
    int tid = threadIdx.x;
    if (i >= N || tid >= d) return;

    int ldq  = H * d, ldk = KV * d;
    int qoff = h * d;
    int koff = (h * KV / H) * d;

    extern __shared__ float smem[];
    float* sk   = smem;
    float* sv   = smem + d;
    float* sred = smem + 2*d;

    float q_val = Q[i * ldq + qoff + tid];
    float o_acc = 0.0f;
    float m_i   = -1e30f;
    float l_i   = 0.0f;

    for (int j = 0; j <= i; j++) {
        sk[tid] = K[j * ldk + koff + tid];
        sv[tid] = V[j * ldk + koff + tid];
        __syncthreads();

        sred[tid] = q_val * sk[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float s_j = sred[0] * scale;

        float m_new   = fmaxf(m_i, s_j);
        float exp_old = expf(m_i - m_new);
        float exp_new = expf(s_j - m_new);
        o_acc = exp_old * o_acc + exp_new * sv[tid];
        l_i   = exp_old * l_i   + exp_new;
        m_i   = m_new;
        __syncthreads();
    }

    O[i * ldq + qoff + tid] = o_acc / fmaxf(l_i, 1e-9f);
    if (tid == 0) L[h * N + i] = m_i + logf(fmaxf(l_i, 1e-9f));
}

__global__ void fa2BwdDqFusedKernel(
    const float* __restrict__ Q,   // [N, H*d]
    const float* __restrict__ K,   // [N, KV*d]
    const float* __restrict__ V,   // [N, KV*d]
    const float* __restrict__ O,   // [N, H*d]
    const float* __restrict__ dO,  // [N, H*d]
    const float* __restrict__ L,   // [H*N]
    float*       __restrict__ dQ,  // [N, H*d]
    int N, int d, int H, int KV, float scale)
{
    int i   = blockIdx.x;
    int h   = blockIdx.y;
    int tid = threadIdx.x;
    if (i >= N || tid >= d) return;

    int ldq  = H * d, ldk = KV * d;
    int qoff = h * d;
    int koff = (h * KV / H) * d;

    extern __shared__ float smem[];
    float* sk   = smem;
    float* sv   = smem + d;
    float* sred = smem + 2*d;
    float* sDi  = smem + 3*d;

    float q_val  = Q[i * ldq + qoff + tid];
    float o_val  = O[i * ldq + qoff + tid];
    float do_val = dO[i * ldq + qoff + tid];
    float l_i    = L[h * N + i];

    sDi[tid] = do_val * o_val;
    __syncthreads();
    for (int s = d >> 1; s > 0; s >>= 1) {
        if (tid < s) sDi[tid] += sDi[tid + s];
        __syncthreads();
    }
    float D_i = sDi[0];

    float dq_acc = 0.0f;

    for (int j = 0; j <= i; j++) {
        sk[tid] = K[j * ldk + koff + tid];
        sv[tid] = V[j * ldk + koff + tid];
        __syncthreads();

        sred[tid] = q_val * sk[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float p_ij = expf(sred[0] * scale - l_i);

        sred[tid] = do_val * sv[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float do_v = sred[0];

        dq_acc += p_ij * (do_v - D_i) * sk[tid] * scale;
        __syncthreads();
    }

    dQ[i * ldq + qoff + tid] = dq_acc;
}

__global__ void fa2BwdDkvFusedKernel(
    const float* __restrict__ Q,    // [N, H*d]
    const float* __restrict__ K,    // [N, KV*d]
    const float* __restrict__ V,    // [N, KV*d]
    const float* __restrict__ O,    // [N, H*d]
    const float* __restrict__ dO,   // [N, H*d]
    const float* __restrict__ L,    // [H*N]
    float*       __restrict__ dKs,  // [N, H*d] per-query-head scratch
    float*       __restrict__ dVs,  // [N, H*d] per-query-head scratch
    int N, int d, int H, int KV, float scale)
{
    int j   = blockIdx.x;   // key/value position
    int h   = blockIdx.y;   // query head
    int tid = threadIdx.x;
    if (j >= N || tid >= d) return;

    int ldq  = H * d, ldk = KV * d;
    int qoff = h * d;
    int koff = (h * KV / H) * d;

    extern __shared__ float smem[];
    float* sq   = smem;
    float* sdo  = smem + d;
    float* sred = smem + 2*d;
    float* sDi  = smem + 3*d;
    float* so_  = smem + 4*d;

    float k_val  = K[j * ldk + koff + tid];
    float v_val  = V[j * ldk + koff + tid];
    float dk_acc = 0.0f;
    float dv_acc = 0.0f;

    for (int i = j; i < N; i++) {      // causal: i >= j
        sq[tid]  = Q[i * ldq + qoff + tid];
        sdo[tid] = dO[i * ldq + qoff + tid];
        so_[tid] = O[i * ldq + qoff + tid];
        __syncthreads();

        sDi[tid] = sdo[tid] * so_[tid];
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sDi[tid] += sDi[tid + s];
            __syncthreads();
        }
        float D_i = sDi[0];

        sred[tid] = sq[tid] * k_val;
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float p_ij = expf(sred[0] * scale - L[h * N + i]);

        dv_acc += p_ij * sdo[tid];

        sred[tid] = sdo[tid] * v_val;
        __syncthreads();
        for (int s = d >> 1; s > 0; s >>= 1) {
            if (tid < s) sred[tid] += sred[tid + s];
            __syncthreads();
        }
        float do_v = sred[0];

        dk_acc += p_ij * (do_v - D_i) * sq[tid] * scale;
        __syncthreads();
    }

    dKs[j * ldq + qoff + tid] = dk_acc;
    dVs[j * ldq + qoff + tid] = dv_acc;
}

// Sum each group of H/KV query-head slices into the fused [N, KV*d] gradient
__global__ void gqaReduceKernel(
    const float* __restrict__ src,  // [N, H*d]
    float*       __restrict__ dst,  // [N, KV*d]
    int N, int d, int H, int KV)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * KV * d;
    if (idx >= total) return;

    int t   = idx % d;
    int kv  = (idx / d) % KV;
    int j   = idx / (KV * d);
    int G   = H / KV;

    float sum = 0.0f;
    for (int g = 0; g < G; g++) {
        int h = kv * G + g;
        sum += src[j * H * d + h * d + t];
    }
    dst[j * KV * d + kv * d + t] = sum;
}

FlashAttnFusedResult gpuFlashCausalAttentionFused(
    const std::vector<std::vector<float>>& Qf,
    const std::vector<std::vector<float>>& Kf,
    const std::vector<std::vector<float>>& Vf,
    int H, int KV)
{
    int N     = (int)Qf.size();
    int dim   = (int)Qf[0].size();      // H*d
    int kvDim = (int)Kf[0].size();      // KV*d
    int d     = dim / H;
    float scale = 1.0f / sqrtf((float)d);

    size_t szQ  = (size_t)N * dim   * sizeof(float);
    size_t szK  = (size_t)N * kvDim * sizeof(float);
    size_t szL  = (size_t)H * N     * sizeof(float);

    growAttnBuf(&s_attn_Q, &s_cap_Q, szQ);
    growAttnBuf(&s_attn_K, &s_cap_K, szK);
    growAttnBuf(&s_attn_V, &s_cap_V, szK);
    growAttnBuf(&s_fa2_O,  &s_fa2_cap_O, szQ);
    growAttnBuf(&s_faf_L,  &s_faf_cap_L, szL);

    std::vector<float> flatQ((size_t)N * dim), flatK((size_t)N * kvDim), flatV((size_t)N * kvDim);
    for (int i = 0; i < N; i++) {
        std::copy(Qf[i].begin(), Qf[i].end(), flatQ.begin() + (size_t)i * dim);
        std::copy(Kf[i].begin(), Kf[i].end(), flatK.begin() + (size_t)i * kvDim);
        std::copy(Vf[i].begin(), Vf[i].end(), flatV.begin() + (size_t)i * kvDim);
    }
    CHECK_CUDA(cudaMemcpy(s_attn_Q, flatQ.data(), szQ, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_K, flatK.data(), szK, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_V, flatV.data(), szK, cudaMemcpyHostToDevice));

    dim3 grid(N, H);
    size_t smemFwd = (size_t)3 * d * sizeof(float);
    fa2FwdFusedKernel<<<grid, d, smemFwd>>>(s_attn_Q, s_attn_K, s_attn_V,
                                            s_fa2_O, s_faf_L, N, d, H, KV, scale);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatO((size_t)N * dim);
    FlashAttnFusedResult out;
    out.L.resize((size_t)H * N);
    CHECK_CUDA(cudaMemcpy(flatO.data(), s_fa2_O, szQ, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.L.data(), s_faf_L, szL, cudaMemcpyDeviceToHost));

    out.context.assign(N, std::vector<float>(dim));
    for (int i = 0; i < N; i++)
        std::copy(flatO.begin() + (size_t)i * dim, flatO.begin() + (size_t)(i+1) * dim,
                  out.context[i].begin());
    return out;
}

FlashAttnFusedGrad gpuFlashCausalAttentionFusedBwd(
    const std::vector<std::vector<float>>& Qf,
    const std::vector<std::vector<float>>& Kf,
    const std::vector<std::vector<float>>& Vf,
    const std::vector<std::vector<float>>& Of,
    const std::vector<std::vector<float>>& dOf,
    const std::vector<float>& L,
    int H, int KV)
{
    int N     = (int)Qf.size();
    int dim   = (int)Qf[0].size();
    int kvDim = (int)Kf[0].size();
    int d     = dim / H;
    float scale = 1.0f / sqrtf((float)d);

    size_t szQ = (size_t)N * dim   * sizeof(float);
    size_t szK = (size_t)N * kvDim * sizeof(float);
    size_t szL = (size_t)H * N     * sizeof(float);

    growAttnBuf(&s_attn_Q,  &s_cap_Q,      szQ);
    growAttnBuf(&s_attn_K,  &s_cap_K,      szK);
    growAttnBuf(&s_attn_V,  &s_cap_V,      szK);
    growAttnBuf(&s_fa2_O,   &s_fa2_cap_O,  szQ);
    growAttnBuf(&s_faf_L,   &s_faf_cap_L,  szL);
    growAttnBuf(&s_fa2_dO,  &s_fa2_cap_dO, szQ);
    growAttnBuf(&s_fa2_dQ,  &s_fa2_cap_dQ, szQ);
    growAttnBuf(&s_fa2_dK,  &s_fa2_cap_dK, szK);
    growAttnBuf(&s_fa2_dV,  &s_fa2_cap_dV, szK);
    growAttnBuf(&s_faf_dKs, &s_faf_cap_dKs, szQ);
    growAttnBuf(&s_faf_dVs, &s_faf_cap_dVs, szQ);

    std::vector<float> flatQ((size_t)N*dim), flatK((size_t)N*kvDim), flatV((size_t)N*kvDim),
                       flatO((size_t)N*dim), flatdO((size_t)N*dim);
    for (int i = 0; i < N; i++) {
        std::copy(Qf[i].begin(),  Qf[i].end(),  flatQ.begin()  + (size_t)i * dim);
        std::copy(Kf[i].begin(),  Kf[i].end(),  flatK.begin()  + (size_t)i * kvDim);
        std::copy(Vf[i].begin(),  Vf[i].end(),  flatV.begin()  + (size_t)i * kvDim);
        std::copy(Of[i].begin(),  Of[i].end(),  flatO.begin()  + (size_t)i * dim);
        std::copy(dOf[i].begin(), dOf[i].end(), flatdO.begin() + (size_t)i * dim);
    }
    CHECK_CUDA(cudaMemcpy(s_attn_Q, flatQ.data(),  szQ, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_K, flatK.data(),  szK, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_attn_V, flatV.data(),  szK, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_fa2_O,  flatO.data(),  szQ, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_faf_L,  L.data(),      szL, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(s_fa2_dO, flatdO.data(), szQ, cudaMemcpyHostToDevice));

    dim3 grid(N, H);
    size_t smemDq  = (size_t)4 * d * sizeof(float);
    size_t smemDkv = (size_t)5 * d * sizeof(float);

    fa2BwdDqFusedKernel <<<grid, d, smemDq >>>(s_attn_Q, s_attn_K, s_attn_V,
                                               s_fa2_O, s_fa2_dO, s_faf_L,
                                               s_fa2_dQ, N, d, H, KV, scale);
    fa2BwdDkvFusedKernel<<<grid, d, smemDkv>>>(s_attn_Q, s_attn_K, s_attn_V,
                                               s_fa2_O, s_fa2_dO, s_faf_L,
                                               s_faf_dKs, s_faf_dVs, N, d, H, KV, scale);

    int total   = N * kvDim;
    int threads = 256;
    int blocks  = (total + threads - 1) / threads;
    gqaReduceKernel<<<blocks, threads>>>(s_faf_dKs, s_fa2_dK, N, d, H, KV);
    gqaReduceKernel<<<blocks, threads>>>(s_faf_dVs, s_fa2_dV, N, d, H, KV);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatdQ((size_t)N*dim), flatdK((size_t)N*kvDim), flatdV((size_t)N*kvDim);
    CHECK_CUDA(cudaMemcpy(flatdQ.data(), s_fa2_dQ, szQ, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(flatdK.data(), s_fa2_dK, szK, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(flatdV.data(), s_fa2_dV, szK, cudaMemcpyDeviceToHost));

    FlashAttnFusedGrad grad;
    grad.dQ.assign(N, std::vector<float>(dim));
    grad.dK.assign(N, std::vector<float>(kvDim));
    grad.dV.assign(N, std::vector<float>(kvDim));
    for (int i = 0; i < N; i++) {
        std::copy(flatdQ.begin() + (size_t)i*dim,   flatdQ.begin() + (size_t)(i+1)*dim,   grad.dQ[i].begin());
        std::copy(flatdK.begin() + (size_t)i*kvDim, flatdK.begin() + (size_t)(i+1)*kvDim, grad.dK[i].begin());
        std::copy(flatdV.begin() + (size_t)i*kvDim, flatdV.begin() + (size_t)(i+1)*kvDim, grad.dV[i].begin());
    }
    return grad;
}
