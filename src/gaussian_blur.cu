#include <stdio.h>
#include <cuda_runtime.h>

__global__ void gaussianBlurKernel(unsigned char *d_in, unsigned char *d_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {

        float kernel[3][3] = {
            {1/16.0f, 2/16.0f, 1/16.0f},
            {2/16.0f, 4/16.0f, 2/16.0f},
            {1/16.0f, 2/16.0f, 1/16.0f}
        };

        float sum = 0.0f;
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                sum += d_in[(y + i) * width + (x + j)] * kernel[i + 1][j + 1];
            }
        }
        d_out[y * width + x] = (unsigned char)sum;
    }
}
