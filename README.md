# CUDA Image Processing

High-performance image processing utilizing NVIDIA CUDA.

## How to Compile & Run
To compile the kernels, use the NVIDIA CUDA compiler (nvcc):

```bash
nvcc src/sobel.cu -o sobel_app
./sobel_app
