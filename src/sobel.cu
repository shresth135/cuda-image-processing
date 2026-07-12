#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// CUDA Kernel for Sobel Edge Detection
__global__ void sobelEdgeKernel(unsigned char *d_in, unsigned char *d_out, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row <= 0 || row >= height - 1 || col <= 0 || col >= width - 1) return;

    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    float sumX = 0.0f, sumY = 0.0f;
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            unsigned char pixel = d_in[(row + i) * width + (col + j)];
            sumX += pixel * Gx[i+1][j+1];
            sumY += pixel * Gy[i+1][j+1];
        }
    }
    int magnitude = (int)sqrtf((sumX * sumX) + (sumY * sumY));
    d_out[row * width + col] = (unsigned char)(magnitude > 255 ? 255 : magnitude);
}
