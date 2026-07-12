# CUDA Image Processing

High-performance image processing pipeline utilizing NVIDIA CUDA for parallel computing. This project implements Sobel edge detection and demonstrates massive performance gains over CPU-based processing.

## 🚀 Key Features
* **Parallel Edge Detection**: Custom CUDA kernels for efficient Sobel edge detection.
* **Performance Analysis**: Benchmarking suite comparing CPU vs. GPU memory latency and computation speed.
* **Optimization**: Leveraging shared memory and thread-block parallelism for up to 135x speedup.

## 📊 Performance Benchmarks
| Resolution | CPU Time (ms) | GPU Time (ms) | Speedup Factor |
| :--- | :--- | :--- | :--- |
| 512x512 | 26.0 | 0.3 | 100.7x |
| 1024x1024 | 112.7 | 0.8 | **135.6x** |

## 🛠 Prerequisites
* NVIDIA GPU
* CUDA Toolkit (installed and configured)
* NVCC Compiler

## 💻 How to Compile & Run
To compile the kernels and run the benchmark suite, use:

```bash
# Compile and run the Sobel application
nvcc src/sobel.cu -o sobel_app
./sobel_app

# Run the performance benchmarking suite
nvcc benchmarks/benchmark.cu -o bench_app
./bench_app
