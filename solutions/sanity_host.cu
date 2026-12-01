// Harness self-check only, not a GPU solution: copies the input to the host and computes the
// RMS normalization there in double precision. It must pass every functional test; its timing is
// meaningless.
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

extern "C" void solve(const float* input, float gamma, float beta, float* output, int N, float eps) {
    std::vector<float> x(N);
    cudaMemcpy(x.data(), input, N * sizeof(float), cudaMemcpyDeviceToHost);
    double sq = 0.0;
    for (float v : x) sq += static_cast<double>(v) * v;
    const double rms = std::sqrt(sq / N + eps);
    std::vector<float> y(N);
    for (int i = 0; i < N; ++i) y[i] = static_cast<float>(gamma * (x[i] / rms) + beta);
    cudaMemcpy(output, y.data(), N * sizeof(float), cudaMemcpyHostToDevice);
}
