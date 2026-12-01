#include <cuda_runtime.h>
#include <cuda/atomic>

using device_atomic = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>;

const int THREADS_PER_BLOCK = 256;
const int MAX_N = 100000;

__device__ float g_rms = 0.0f;
__device__ float g_partial_sums[((MAX_N + 3) / 4 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
__device__ unsigned int g_done_blocks = 0;

__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}

__global__ void reduce_rms(const float* input, float eps, int N) {
    __shared__ float tile_sums[THREADS_PER_BLOCK / 32];
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    float4 value4 = ((float4*)input)[idx];  // may access unwanted mem area!
    auto value = (4 * idx < N ? value4.x : 0.0f);
    float my_sum = value * value;
    value = (4 * idx + 1 < N ? value4.y : 0.0f);
    my_sum += value * value;
    value = (4 * idx + 2 < N ? value4.z : 0.0f);
    my_sum += value * value;
    value = (4 * idx + 3 < N ? value4.w : 0.0f);
    my_sum += value * value;
    my_sum = warp_reduce_sum(my_sum);
    auto warp_id = (threadIdx.x / 32);
    auto lane_id = (threadIdx.x % 32);
    if (lane_id == 0) {
        tile_sums[warp_id] = my_sum;
    }
    __syncthreads();

    __shared__ bool is_last_block;
    if (warp_id == 0) {
        my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sums[lane_id] : 0.0f);
        my_sum = warp_reduce_sum(my_sum);
        if (lane_id == 0) {
            g_partial_sums[blockIdx.x] = my_sum;
            is_last_block = (device_atomic(g_done_blocks).fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1);
        }
    }
    __syncthreads();
    if (is_last_block) {
        my_sum = (threadIdx.x < gridDim.x ? g_partial_sums[threadIdx.x] : 0.0f);
        my_sum = warp_reduce_sum(my_sum);
        if (lane_id == 0) {
            tile_sums[warp_id] = my_sum;
        }
        __syncthreads();
        if (warp_id == 0) {
            my_sum = (lane_id < (gridDim.x + 31) / 32 ? tile_sums[lane_id] : 0.0f);
            my_sum = warp_reduce_sum(my_sum);
            if (lane_id == 0) {
                g_rms = sqrtf(my_sum / N + eps);
                g_done_blocks = 0;
            }
        }
    }
}

__global__ void rms_norm(const float* input, float* output, float gamma, float beta, int N) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    float rms = g_rms;
    float4 value4 = ((float4*)input)[idx];  // may access unwanted mem area!
    float4 res4;
    if (idx * 4 >= N) [[unlikely]] {
        return;
    }
    res4.x = value4.x * gamma / rms + beta;
    res4.y = value4.y * gamma / rms + beta;
    res4.z = value4.z * gamma / rms + beta;
    res4.w = value4.w * gamma / rms + beta;
    int tail = N - idx * 4;
    if (tail > 3) [[likely]] {
        ((float4*)output)[idx] = res4;
    } else if (tail == 3) {
        output[4 * idx] = res4.x;
        output[4 * idx + 1] = res4.y;
        output[4 * idx + 2] = res4.z;
    } else if (tail == 2) {
        output[4 * idx] = res4.x;
        output[4 * idx + 1] = res4.y;
    } else {
        output[4 * idx] = res4.x;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float gamma, float beta, float* output, int N,
                      float eps) {
    int n_blocks = (( N + 3) / 4 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    reduce_rms<<<n_blocks, THREADS_PER_BLOCK>>>(input, eps, N);
    rms_norm<<<n_blocks, THREADS_PER_BLOCK>>>(input, output, gamma, beta, N);
}
