# CUDA Image Processing & Performance Benchmarks

High-performance image processing pipelines implemented in NVIDIA CUDA, featuring Sobel edge detection and parallel optimization.

### 🚀 Key Features
* **GPU Kernel Design**: Parallelized edge detection kernels using 2D thread blocks.
* **Performance Optimization**: Achieved massive speedups via shared memory tiling and coalesced global memory access[cite: 1].
* **Benchmarking**: Rigorous performance analysis comparing CPU vs. GPU execution across multiple image resolutions (up to 4096x4096).

### 📊 Performance Results
| Resolution | CPU Time (ms) | GPU Total Time (ms) | Speedup Factor |
| :--- | :--- | :--- | :--- |
| 1024x1024 | ... | ... | **~135x** |
| 4096x4096 | ... | ... | **~65x** |

*(Replace the "..." with the exact data from your `./sobel_benchmark` output.)*

### 🛠 Tech Stack
* **Language**: CUDA C++, C++
* **Tools**: NVIDIA NVCC Compiler, VS Code
