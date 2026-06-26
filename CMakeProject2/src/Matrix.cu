#include "../include/Matrix.h"
#include <random>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// --- SYSTEMATIC DIAGNOSIS MACROS ---

// Catches standard CUDA runtime errors
#define CHECK_CUDA(call) \
    { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "\n[CUDA ERROR] at line " << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(-1); \
        } \
    }

// Catches cuBLAS mathematical/execution errors
#define CHECK_CUBLAS(call) \
    { \
        cublasStatus_t err = call; \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "\n[cuBLAS ERROR] at line " << __LINE__ << ". " \
                      << "Status Code: " << err << std::endl; \
            exit(-1); \
        } \
    }


    // --- MOVE CONSTRUCTOR ---
Matrix::Matrix(Matrix&& other) noexcept
    : rows(other.rows), 
      cols(other.cols), 
      gpuWeightsDirty(other.gpuWeightsDirty),
      d_input_capacity(other.d_input_capacity), 
      d_output_capacity(other.d_output_capacity),
      h_weights(std::move(other.h_weights)),
      d_weights(other.d_weights), 
      d_input(other.d_input), 
      d_output(other.d_output) 
{
    // Crucial step: Nullify the temporary object's pointers so its 
    // destructor doesn't cudaFree() the memory we just stole!
    other.d_weights = nullptr;
    other.d_input = nullptr;
    other.d_output = nullptr;
    other.rows = 0;
    other.cols = 0;
}

// --- MOVE ASSIGNMENT OPERATOR ---
Matrix& Matrix::operator=(Matrix&& other) noexcept 
{
    if (this != &other) {
        // 1. Free our own existing GPU memory first to avoid leaks
        if (d_weights) cudaFree(d_weights);
        if (d_input)   cudaFree(d_input);
        if (d_output)  cudaFree(d_output);

        // 2. Steal the data and pointers from 'other'
        rows = other.rows;
        cols = other.cols;
        gpuWeightsDirty = other.gpuWeightsDirty;
        d_input_capacity = other.d_input_capacity;
        d_output_capacity = other.d_output_capacity;
        h_weights = std::move(other.h_weights);

        d_weights = other.d_weights;
        d_input = other.d_input;
        d_output = other.d_output;

        // 3. Nullify the source object's pointers
        other.d_weights = nullptr;
        other.d_input = nullptr;
        other.d_output = nullptr;
        other.rows = 0;
        other.cols = 0;
    }
    return *this;
}



// Global cuBLAS handle to avoid recreating it on every matrix
static cublasHandle_t cublasHandle = nullptr;

Matrix::Matrix(int rows, int cols) : rows(rows), cols(cols), gpuWeightsDirty(true)
{
    if (cublasHandle == nullptr) {
        CHECK_CUBLAS(cublasCreate(&cublasHandle));
    }

    std::random_device rd;
    std::mt19937 gen(rd());

    // Xavier/Glorot Uniform Initialization
    float limit = std::sqrt(6.0f / (rows + cols));
    std::uniform_real_distribution<float> dist(-limit, limit);

    h_weights.resize(rows * cols);
    for (int i = 0; i < rows * cols; i++) {
        h_weights[i] = dist(gen);
    }

    d_input_capacity = std::max(rows, cols);
    d_output_capacity = std::max(rows, cols);

    CHECK_CUDA(cudaMalloc((void**)&d_weights, rows * cols * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float))); 
    CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
}

Matrix::~Matrix()
{
    if (d_weights) cudaFree(d_weights);
    if (d_input) cudaFree(d_input);
    if (d_output) cudaFree(d_output);
}
void Matrix::syncToGPU()
{
    if (gpuWeightsDirty) {
        // 1. Check for 0 or NEGATIVE dimension matrices
        if (rows <= 0 || cols <= 0) {
            return; 
        }

        if (d_weights == nullptr || h_weights.data() == nullptr) {
            std::cerr << "\n[FATAL MEMORY ERROR] Pointers are NULL.\n";
            exit(-1);
        }

        size_t totalBytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float);

        // --- THE PARANOIA DIAGNOSTICS ---
        
        // A. Ask CUDA if this pointer is actually valid on the device right now
        cudaPointerAttributes attr;
        cudaError_t ptrErr = cudaPointerGetAttributes(&attr, d_weights);
        
        // In older CUDA versions, type might be memoryType. In CUDA 10+, it's type.
        if (ptrErr != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
            std::cerr << "\n[DANGLING POINTER ERROR] d_weights is NOT a valid GPU pointer!\n"
                      << "Address: " << d_weights << "\n"
                      << "CUDA Error: " << cudaGetErrorString(ptrErr) << "\n"
                      << "CAUSE: This 100% confirms a shallow copy destroyed your matrix. "
                      << "C++ copied the Matrix, the copy's destructor ran cudaFree(), leaving this pointer dead." << std::endl;
            exit(-1);
        }

        // B. Check for integer corruption / impossibly large matrices (e.g., > 2 GB)
        if (totalBytes > (size_t)1024 * 1024 * 1024 * 2) { 
            std::cerr << "\n[INSANE SIZE ERROR] Attempting to copy " << totalBytes << " bytes!\n"
                      << "Rows: " << rows << " | Cols: " << cols << "\n"
                      << "CAUSE: Memory corruption or uninitialized variables made your dimensions massive." << std::endl;
            exit(-1);
        }

        CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), totalBytes, cudaMemcpyHostToDevice));
        
        gpuWeightsDirty = false;
    }
}

float& Matrix::at(int row, int col)
{
    gpuWeightsDirty = true; 
    return h_weights[row * cols + col];
}

const float& Matrix::at(int row, int col) const
{
    return h_weights[row * cols + col];
}

std::vector<std::vector<float>> Matrix::getWeights() const
{
    std::vector<std::vector<float>> w2d(rows, std::vector<float>(cols));
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            w2d[r][c] = h_weights[r * cols + c];
        }
    }
    return w2d;
}

std::vector<float> Matrix::multiply(const std::vector<float>& input)
{
    syncToGPU();

    if (input.size() > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = input.size();
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }

    CHECK_CUDA(cudaMemcpy(d_input, input.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f;
    float beta = 0.0f;

    CHECK_CUBLAS(cublasSgemv(cublasHandle, CUBLAS_OP_T, 
                cols, rows, 
                &alpha, 
                d_weights, cols, 
                d_input, 1, 
                &beta, 
                d_output, 1));

    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> output(rows);
    CHECK_CUDA(cudaMemcpy(output.data(), d_output, rows * sizeof(float), cudaMemcpyDeviceToHost));

    return output;
}

std::vector<float> Matrix::multiplyTranspose(const std::vector<float>& input)
{
    syncToGPU();

    if (input.size() > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = input.size();
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }

    CHECK_CUDA(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f;
    float beta = 0.0f;

    CHECK_CUBLAS(cublasSgemv(cublasHandle, CUBLAS_OP_N, 
                cols, rows, 
                &alpha, 
                d_weights, cols, 
                d_input, 1, 
                &beta, 
                d_output, 1));

    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> output(cols);
    CHECK_CUDA(cudaMemcpy(output.data(), d_output, cols * sizeof(float), cudaMemcpyDeviceToHost));

    return output;
}

std::vector<std::vector<float>> Matrix::multiplyBatch(const std::vector<std::vector<float>>& inputs)
{
    syncToGPU();
    
    int batchSize = inputs.size();
    if (batchSize == 0) return {};

    // --- SYSTEMATIC DIAGNOSIS 1: Input Shape Validation ---
    for (int i = 0; i < batchSize; i++) {
        if (inputs[i].size() != cols) {
            std::cerr << "\n[DATA ERROR] Batch input dimension mismatch at index " << i 
                      << ". Expected " << cols << " columns, got " << inputs[i].size() << "." << std::endl;
            exit(-1);
        }
    }

    // --- SYSTEMATIC DIAGNOSIS 2: Memory Capacity Checks ---
    if (batchSize * cols > d_input_capacity) {
        CHECK_CUDA(cudaFree(d_input));
        d_input_capacity = batchSize * cols;
        CHECK_CUDA(cudaMalloc((void**)&d_input, d_input_capacity * sizeof(float)));
    }
     
    if (batchSize * rows > d_output_capacity) {
        CHECK_CUDA(cudaFree(d_output));
        d_output_capacity = batchSize * rows;
        CHECK_CUDA(cudaMalloc((void**)&d_output, d_output_capacity * sizeof(float)));
    }

    // Flatten input
    std::vector<float> flatInput(batchSize * cols);
    for (int i = 0; i < batchSize; i++) {
        std::copy(inputs[i].begin(), inputs[i].end(), flatInput.begin() + i * cols);
    }
     
    // --- SYSTEMATIC DIAGNOSIS 3: Pointer & Memory State Validation ---
    cudaPointerAttributes attr;
    CHECK_CUDA(cudaPointerGetAttributes(&attr, d_input));
    if (attr.devicePointer == nullptr) {
        std::cerr << "\n[MEMORY ERROR] d_input is not a valid device pointer!" << std::endl;
        exit(-1);
    }

    CHECK_CUDA(cudaMemcpy(d_input, flatInput.data(), batchSize * cols * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 1.0f;
    float beta = 0.0f;

    // --- SYSTEMATIC DIAGNOSIS 4: cuBLAS Status Checking ---
    // If leading dimensions (lda, ldb, ldc) or transpositions are wrong, this macro will catch it.
    CHECK_CUBLAS(cublasSgemm(cublasHandle, 
                CUBLAS_OP_T, CUBLAS_OP_N,
                rows, batchSize, cols,
                &alpha, 
                d_weights, cols, 
                d_input, cols, 
                &beta, 
                d_output, rows));

    // Ensure kernel completion and catch async device faults
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> flatOutput(batchSize * rows);
    CHECK_CUDA(cudaMemcpy(flatOutput.data(), d_output, batchSize * rows * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::vector<float>> outputs(batchSize, std::vector<float>(rows));
    for (int i = 0; i < batchSize; i++) {
        std::copy(flatOutput.begin() + i * rows, flatOutput.begin() + (i + 1) * rows, outputs[i].begin());
    }

    return outputs;
}