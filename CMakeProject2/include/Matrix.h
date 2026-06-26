#pragma once
#include <vector>
#include <cstddef>

class Matrix
{
public:
    Matrix(int rows, int cols);
    ~Matrix(); // Destructor to free GPU memory
    Matrix(const Matrix& other) = delete;
    Matrix& operator=(const Matrix& other) = delete;

    // 2. ALLOW "Moving" (Stealing pointers safely from temporary objects)
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;
    std::vector<float> multiply(const std::vector<float>& input);
    std::vector<float> multiplyTranspose(const std::vector<float>& input);

    // NEW: Batch multiplication for lightning-fast GPU processing
    std::vector<std::vector<float>> multiplyBatch(const std::vector<std::vector<float>>& inputs);

    // Provide familiar access for the rest of the CPU codebase
    float& at(int row, int col);
    const float& at(int row, int col) const;
    std::vector<std::vector<float>> getWeights() const;

    // Inside Matrix.h public section:
    int getRows() const { return rows; }
    int getCols() const { return cols; }
private:
    void syncToGPU(); // Pushes CPU weights to GPU if they changed

    int rows;
    int cols;

    std::vector<float> h_weights; // Flat 1D CPU array
    float* d_weights;             // Flat 1D GPU array
    float* d_input;               // GPU memory buffer for input
    float* d_output;              // GPU memory buffer for output

    size_t d_input_capacity;      // Track allocated memory size
    size_t d_output_capacity;     // Track allocated memory size

    bool gpuWeightsDirty;         // Tracks if CPU weights were updated
};