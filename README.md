# CUDA Image Processing

High-performance image processing pipeline utilizing NVIDIA CUDA for parallel computing. This project implements advanced spatial domain filtering, including Sobel edge detection and Gaussian smoothing, demonstrating massive performance gains over CPU-based processing.

## 🚀 Key Features
* **Parallel Edge Detection**: Custom CUDA kernels for efficient Sobel edge detection.
* **Gaussian Blur Filtering**: High-performance spatial domain image smoothing using a 3x3 Gaussian convolution kernel.
* **Performance Analysis**: Benchmarking suite comparing CPU and GPU computation time from 512×512 to 4096×4096.
* **Optimization**: One thread per pixel in 16×16 thread blocks, for up to a 135.6× speedup over CPU at 1024×1024 (end-to-end GPU time). Shared-memory tiling is planned.

## 📊 Performance Benchmarks
| Resolution | CPU Time (ms) | Total GPU Time (ms) | Speedup Factor |
| :--- | :--- | :--- | :--- |
| 512x512 | 26.0 | 0.3 | 100.7x |
| 1024x1024 | 112.7 | 0.8 | **135.6x** |

Speedup = CPU time / total GPU time, which includes host↔device memory transfers. `benchmarks/benchmark.cu` prints both kernel-only ("GPU compute") and total GPU time for each size.

## 🛠 Prerequisites
* NVIDIA GPU
* CUDA Toolkit (installed and configured)
* NVCC Compiler

## 💻 How to Compile & Run
To compile the kernels and run the benchmark suite, use the following commands:

```bash
# Compile and run the Sobel application
nvcc src/sobel.cu -o sobel_app
./sobel_app

# Compile and run the Gaussian Blur application
nvcc src/gaussian_blur.cu -o blur_app
./blur_app

# Run the performance benchmarking suite
nvcc benchmarks/benchmark.cu -o bench_app
./bench_app
