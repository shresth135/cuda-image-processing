# CUDA Image Processing

High-performance image processing pipeline utilizing NVIDIA CUDA for parallel computing. This project implements advanced spatial domain filtering, including Sobel edge detection and Gaussian smoothing, demonstrating massive performance gains over CPU-based processing[cite: 1].

## 🚀 Key Features
* **Parallel Edge Detection**: Custom CUDA kernels for efficient Sobel edge detection[cite: 1].
* **Gaussian Blur Filtering**: High-performance spatial domain image smoothing using a 3x3 Gaussian convolution kernel[cite: 1].
* **Performance Analysis**: Benchmarking suite comparing CPU vs. GPU memory latency and computation speed[cite: 1].
* **Optimization**: Leveraging shared memory and thread-block parallelism for up to 135x speedup[cite: 1].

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
