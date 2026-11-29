#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <cmath>
#include <iomanip>

void processSobelCPU(unsigned char* in, unsigned char* out, int width, int height) {
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    for (int r = 1; r < height - 1; r++) {
        for (int c = 1; c < width - 1; c++) {
            float sumX = 0.0f, sumY = 0.0f;
            for (int i = -1; i <= 1; i++) {
                for (int j = -1; j <= 1; j++) {
                    int pixel = in[(r + i) * width + (c + j)];
                    sumX += pixel * Gx[i+1][j+1];
                    sumY += pixel * Gy[i+1][j+1];
                }
            }
            int mag = (int)std::sqrt((sumX * sumX) + (sumY * sumY));
            out[r * width + c] = (mag > 255) ? 255 : mag;
        }
    }
}

__global__ void processSobelGPU(unsigned char* d_in, unsigned char* d_out, int width, int height) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    if (r > 0 && r < height - 1 && c > 0 && c < width - 1) {
        float sumX = 0.0f, sumY = 0.0f;
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                int pixel = d_in[(r + i) * width + (c + j)];
                sumX += pixel * Gx[i+1][j+1];
                sumY += pixel * Gy[i+1][j+1];
            }
        }
        int mag = (int)sqrtf((sumX * sumX) + (sumY * sumY));
        d_out[r * width + c] = (unsigned char)(mag > 255 ? 255 : mag);
    } else if (r < height && c < width) d_out[r * width + c] = 0;
}

void runBenchmark(int width, int height) {
    long long totalPixels = (long long)width * height;
    size_t size = totalPixels * sizeof(unsigned char);
    unsigned char* h_in = new unsigned char[totalPixels];
    for (int i = 0; i < totalPixels; i++) h_in[i] = i % 256;

    auto startCPU = std::chrono::high_resolution_clock::now();
    unsigned char* h_out_cpu = new unsigned char[totalPixels];
    processSobelCPU(h_in, h_out_cpu, width, height);
    auto stopCPU = std::chrono::high_resolution_clock::now();
    float cpuTime = std::chrono::duration<float, std::milli>(stopCPU - startCPU).count();

    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, size); cudaMalloc(&d_out, size);
    unsigned char* h_out_gpu = new unsigned char[totalPixels];

    cudaEvent_t startT, stopT, startK, stopK;
    cudaEventCreate(&startT); cudaEventCreate(&stopT);
    cudaEventCreate(&startK); cudaEventCreate(&stopK);
    dim3 threads(16, 16); dim3 blocks((width + 15) / 16, (height + 15) / 16);

    // Warm-up launch so one-time CUDA initialization is not timed.
    processSobelGPU<<<blocks, threads>>>(d_in, d_out, width, height);
    cudaDeviceSynchronize();

    // Total GPU time: host->device copy + kernel + device->host copy.
    cudaEventRecord(startT);
    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);
    cudaEventRecord(startK);
    processSobelGPU<<<blocks, threads>>>(d_in, d_out, width, height);
    cudaEventRecord(stopK);
    cudaMemcpy(h_out_gpu, d_out, size, cudaMemcpyDeviceToHost);
    cudaEventRecord(stopT);
    cudaEventSynchronize(stopT);

    float computeTime, totalTime;
    cudaEventElapsedTime(&computeTime, startK, stopK);  // kernel only
    cudaEventElapsedTime(&totalTime, startT, stopT);    // includes transfers
    std::cout << width << "x" << height
              << " | CPU: " << cpuTime << "ms"
              << " | GPU compute: " << computeTime << "ms"
              << " | GPU total: " << totalTime << "ms"
              << " | Speedup (CPU / total GPU): " << cpuTime / totalTime << "x" << std::endl;
    delete[] h_out_gpu;
    cudaFree(d_in); cudaFree(d_out); delete[] h_in; delete[] h_out_cpu;
}

int main() {
    int dims[] = {512, 1024, 2048, 4096};
    for(int i = 0; i < 4; i++) runBenchmark(dims[i], dims[i]);
    return 0;
}
