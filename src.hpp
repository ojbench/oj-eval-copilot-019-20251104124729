#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();
    /*
     * Implement your calculation logic here.
     * You can use the GpuSimulator instance to perform matrix operations.
     * For example:
     * gpu_sim.MoveMatrixToGpuHbm(keys[i]);
     * When your need a new matrix, to avoid memory leak, you should use
     * Matrix* new_matrix =
     * matrix_memory_allocator.Allocate(YOUR_MATRIX_NAME(string, which is
     * helpful for debugging)); It can manage the memory of matrices
     * automatically.
     */

    // For round i (0-indexed), we process keys[0..i] and values[0..i]
    // current_query has shape [i+1, d]
    
    // Move Q to SRAM
    gpu_sim.MoveMatrixToSharedMem(current_query);
    
    // Concatenate all keys[0..i] into K_all with shape [i+1, d]
    // Do concatenation in HBM first (faster than in SRAM for large matrices)
    Matrix* K_all = nullptr;
    for (size_t j = 0; j <= i; ++j) {
      if (j == 0) {
        K_all = matrix_memory_allocator.Allocate("K_all");
        gpu_sim.Copy(keys[j], K_all, kInGpuHbm);
      } else {
        Matrix* temp = matrix_memory_allocator.Allocate("temp_K");
        gpu_sim.Concat(K_all, keys[j], temp, 0, kInGpuHbm);
        gpu_sim.ReleaseMatrix(K_all);
        K_all = temp;
      }
    }
    
    // Concatenate all values[0..i] into V_all with shape [i+1, d]
    Matrix* V_all = nullptr;
    for (size_t j = 0; j <= i; ++j) {
      if (j == 0) {
        V_all = matrix_memory_allocator.Allocate("V_all");
        gpu_sim.Copy(values[j], V_all, kInGpuHbm);
      } else {
        Matrix* temp = matrix_memory_allocator.Allocate("temp_V");
        gpu_sim.Concat(V_all, values[j], temp, 0, kInGpuHbm);
        gpu_sim.ReleaseMatrix(V_all);
        V_all = temp;
      }
    }
    
    // Move concatenated K and V to SRAM
    gpu_sim.MoveMatrixToSharedMem(K_all);
    gpu_sim.MoveMatrixToSharedMem(V_all);
    
    // Transpose K_all to get K_all^T with shape [d, i+1]
    gpu_sim.Transpose(K_all, kInSharedMemory);
    
    // Compute QK^T = [i+1, d] @ [d, i+1] = [i+1, i+1]
    Matrix* qk = matrix_memory_allocator.Allocate("qk");
    gpu_sim.MatMul(current_query, K_all, qk);
    gpu_sim.ReleaseMatrix(K_all);
    
    // Move Q back to HBM to free SRAM
    gpu_sim.MoveMatrixToGpuHbm(current_query);
    
    // Apply Softmax row-wise on QK^T
    Matrix* softmax_result = nullptr;
    for (size_t row = 0; row < current_query->GetRowNum(); ++row) {
      // Get row from qk
      Matrix* qk_row = matrix_memory_allocator.Allocate("qk_row");
      gpu_sim.GetRow(qk, row, qk_row, kInSharedMemory);
      
      // Apply exp to the row
      Matrix* exp_row = matrix_memory_allocator.Allocate("exp_row");
      gpu_sim.MatExp(qk_row, exp_row);
      gpu_sim.ReleaseMatrix(qk_row);
      
      // Sum the exp values
      Matrix* sum_exp = matrix_memory_allocator.Allocate("sum_exp");
      gpu_sim.Sum(exp_row, sum_exp);
      
      // Divide by sum to get softmax
      Matrix* softmax_row = matrix_memory_allocator.Allocate("softmax_row");
      gpu_sim.MatDiv(exp_row, sum_exp, softmax_row);
      gpu_sim.ReleaseMatrix(exp_row);
      gpu_sim.ReleaseMatrix(sum_exp);
      
      // Concatenate rows to build softmax result
      if (row == 0) {
        softmax_result = softmax_row;
      } else {
        Matrix* temp = matrix_memory_allocator.Allocate("temp_concat");
        gpu_sim.Concat(softmax_result, softmax_row, temp, 0, kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_result);
        gpu_sim.ReleaseMatrix(softmax_row);
        softmax_result = temp;
      }
    }
    
    gpu_sim.ReleaseMatrix(qk);
    
    // Compute result = softmax @ V_all = [i+1, i+1] @ [i+1, d] = [i+1, d]
    Matrix* result = matrix_memory_allocator.Allocate("result");
    gpu_sim.MatMul(softmax_result, V_all, result);
    gpu_sim.ReleaseMatrix(softmax_result);
    gpu_sim.ReleaseMatrix(V_all);
    
    // Move final result to HBM
    gpu_sim.MoveMatrixToGpuHbm(result);
    
    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*result);
    /*********************  End of your code *********************/
  
    /*
     * If you want to print debug information, you can use:
     * gpu_sim.Run(true, &matrix_memory_allocator);
     * At the end of your calculation, you should commit the answer:
     * rater.CommitAnswer(YOUR_ANSWER_MATRIX) in each iteration.
     * Your answer matrix should be in GPU HBM.
     * After the answer is committed, the answer matrix will be released
     * automatically.
     */
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu