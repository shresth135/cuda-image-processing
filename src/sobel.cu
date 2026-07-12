#include <stdio.h>
#include <stdlib.h>
#include <math.h>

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

int main() {
    // 16x16 test implementation
    const int width = 16, height = 16;
    size_t size = width * height * sizeof(unsigned char);
    unsigned char *h_in = (unsigned char*)malloc(size);
    unsigned char *h_out = (unsigned char*)malloc(size);

    for (int i = 0; i < width * height; i++) h_in[i] = (i % 256);

    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, size); cudaMalloc(&d_out, size);
    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);

    dim3 blockSize(16, 16); dim3 gridSize(1, 1);
    sobelEdgeKernel<<<gridSize, blockSize>>>(d_in, d_out, width, height);
    
    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);
    printf("Sobel Kernel Executed Successfully.\n");

    cudaFree(d_in); cudaFree(d_out); free(h_in); free(h_out);
    return 0;
}
