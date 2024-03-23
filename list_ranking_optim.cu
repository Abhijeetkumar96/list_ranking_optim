/******************************************************************************
 * List Ranking optimised
 *
 * To compile using the command line:
 *   nvcc -std=c++17 --expt-extended-lambda -w -I /usr/local/cuda/include -I /usr/local/cuda/samples/common/inc -I ./3rdparty/moderngpu/src list_ranking.cu -o list_ranking
 *
 ******************************************************************************/

#include <cuda_runtime.h>
#include <curand_kernel.h>
// #include <moderngpu/context.hxx>
// #include <moderngpu/memory.hxx>
// #include <moderngpu/kernel_mergesort.hxx>
// #include <moderngpu/kernel_scan.hxx>
// #include <moderngpu/transform.hxx>

#include <vector>
#include <iostream>

// using namespace mgpu;

#define CUCHECK(call)                                                           \
do {                                                                            \
    const cudaError_t error = call;                                             \
    if (error != cudaSuccess) {                                                 \
        std::cerr << "Error: " << __FILE__ << ":" << __LINE__ << ", "           \
                  << cudaGetErrorString(error) << std::endl;                     \
        exit(1);                                                                \
    }                                                                           \
} while (0)

__device__ 
int cuAbs(int i) { 
  return i < 0 ? -i : i; 
}

__global__ 
void initDevNextKernel(int N, int head, const int *devNextSrc, int *devNext, int *devRank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        devNext[i] = devNextSrc[i];
        devRank[i] = 0;

        if (devNextSrc[i] == head)
            devNext[i] = -1;
    }
}

__global__ 
void initializeRankKernel(int *devRank, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        devRank[i] = 0;
    }
}

__global__ 
void assignSublistHeadsKernel(int N, int s, int head, int *devNext, int *devSublistHead) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s) {
        curandState state;
        curand_init(123, i, 0, &state);

        int p = i * (N / s);
        int q = min(p + N / s, N);

        int splitter;
        do {
            splitter = (cuAbs(curand(&state)) % (q - p)) + p;
        } while (devNext[splitter] == -1);

        devSublistHead[i + 1] = devNext[splitter];
        devNext[splitter] = -i - 2; // To avoid confusion with -1

        if (i == 0) {
            devSublistHead[0] = head;
        }
    }
}

__global__ 
void computeLocalRanksKernel(int s, const int *devSublistHead, const int *devNext, int *devRank, int *devSum, int *devLast, int *devSublistId) {
    int thid = blockIdx.x * blockDim.x + threadIdx.x;
    if (thid < s + 1) {
        int current = devSublistHead[thid];
        int counter = 0;

        while (current >= 0) {
            devRank[current] = counter++;

            int n = devNext[current];
            if (n < 0) {
                devSum[thid] = counter;
                devLast[thid] = current;
            }

            devSublistId[current] = thid;
            current = n;
        }
    }
}

__global__ 
void adjustGlobalRanksKernel(int head, int s, const int *devNext, const int *devLast, int *devSum) {
    int thid = blockIdx.x * blockDim.x + threadIdx.x;
    if (thid < 1) { // This kernel is designed to run with a single thread
        int tmpSum = 0;
        int current = head;
        int currentSublist = 0;
        for (int i = 0; i <= s; i++) {
            tmpSum += devSum[currentSublist];
            devSum[currentSublist] = tmpSum - devSum[currentSublist];

            current = devLast[currentSublist];
            currentSublist = -devNext[current] - 1;
        }
    }
}

__global__ 
void updateRankKernel(const int *devSublistId, const int *devSum, int *devRank, int N) {
    int thid = blockIdx.x * blockDim.x + threadIdx.x;
    if (thid < N) {
        int sublistId = devSublistId[thid];
        devRank[thid] += devSum[sublistId];
    }
}


void cuda_list_rank(int N, int head, const int *devNextSrc, int *devRank) {
  int s;
  if (N >= 100000) {
    s = sqrt(N) * 1.6; // Based on experimental results for GTX 980.
  } else
    s = N / 100;
  
  if (s == 0)
    s = 1;
    
    int *devSum;
    CUCHECK(cudaMalloc((void **)&devSum, sizeof(int) * (s + 1)));
    int *devSublistHead;
    CUCHECK(cudaMalloc((void **)&devSublistHead, sizeof(int) * (s + 1)));
    int *devSublistId;
    CUCHECK(cudaMalloc((void **)&devSublistId, sizeof(int) * N));
    int *devLast;
    CUCHECK(cudaMalloc((void **)&devLast, sizeof(int) * (s + 1)));

    int *devNext;
    CUCHECK(cudaMalloc((void **)&devNext, sizeof(int) * (N)));
    int numThreads = 256; 
    int numBlocks = (N + numThreads - 1) / numThreads;

    initDevNextKernel<<<numBlocks, numThreads>>>(N, head, devNextSrc, devNext, devRank);
    // initializeRankKernel<<<numBlocks, numThreads>>>(devRank, N);
    
    int threadsPerBlock = 256; // Example value, adjust based on your device's capability and problem size
    int blocksPerGrid = (s + threadsPerBlock - 1) / threadsPerBlock;
    assignSublistHeadsKernel<<<blocksPerGrid, threadsPerBlock>>>(N, s, head, devNext, devSublistHead);

    blocksPerGrid = (s + 1 + threadsPerBlock - 1) / threadsPerBlock;
    computeLocalRanksKernel<<<blocksPerGrid, threadsPerBlock>>>(s + 1, devSublistHead, devNext, devRank, devSum, devLast, devSublistId);
    adjustGlobalRanksKernel<<<1, 1>>>(head, s, devNext, devLast, devSum); // Single thread
    
    // Using the same threadsPerBlock defined earlier
    blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    updateRankKernel<<<blocksPerGrid, threadsPerBlock>>>(devSublistId, devSum, devRank, N);

    CUCHECK(cudaDeviceSynchronize());

    CUCHECK(cudaFree(devNext));
    CUCHECK(cudaFree(devSum));
    CUCHECK(cudaFree(devSublistHead));
    CUCHECK(cudaFree(devSublistId));
    CUCHECK(cudaFree(devLast));

    std::vector<int> h_rank(N);
    CUCHECK(cudaMemcpy(h_rank.data(), devRank, sizeof(int) * N, cudaMemcpyDeviceToHost));
    
    for(auto i : h_rank) 
        std::cout << i <<" ";
    std::cout << std::endl;
}

// void cuda_transform_list_rank(int N, int head, const int *devNextSrc, int *devRank) {
//     mgpu::standard_context_t context(1);
//     int s;
//     if (N >= 100000) {
//         s = sqrt(N) * 1.6; // Based on experimental results for GTX 980.
//     } else
//         s = N / 100;
//     if (s == 0)
//         s = 1;

//     int *devNext;
//     CUCHECK(cudaMalloc((void **)&devNext, sizeof(int) * (N)));
//     transform(
//       [=] MGPU_DEVICE(int i, const int *devNextSrc, int *devNext) {
//         devNext[i] = devNextSrc[i];
//         if (devNextSrc[i] == head)
//           devNext[i] = -1;
//       },
//       N, context, devNextSrc, devNext);

//     transform([=] MGPU_DEVICE(int i) { devRank[i] = 0; }, N, context);

//     int *devSum;
//     CUCHECK(cudaMalloc((void **)&devSum, sizeof(int) * (s + 1)));
//     int *devSublistHead;
//     CUCHECK(cudaMalloc((void **)&devSublistHead, sizeof(int) * (s + 1)));
//     int *devSublistId;
//     CUCHECK(cudaMalloc((void **)&devSublistId, sizeof(int) * N));
//     int *devLast;
//     CUCHECK(cudaMalloc((void **)&devLast, sizeof(int) * (s + 1)));

//     transform(
//     [] MGPU_DEVICE(int i, int N, int s, int head, int *devNext, int *devSublistHead) {
//     curandState state;
//     curand_init(123, i, 0, &state);

//     int p = i * (N / s);
//     int q = min(p + N / s, N);

//     int splitter;
//     do {
//       splitter = (cuAbs(curand(&state)) % (q - p)) + p;
//     } while (devNext[splitter] == -1);

//     devSublistHead[i + 1] = devNext[splitter];
//     devNext[splitter] = -i - 2; // To avoid confusion with -1

//     if (i == 0) {
//       devSublistHead[0] = head;
//     }
//     },
//     s, context, N, s, head, devNext, devSublistHead);

//   transform(
//       [] MGPU_DEVICE(int thid, const int *devSublistHead, const int *devNext, int *devRank, int *devSum,
//                      int *devLast, int *devSublistId) {
//         int current = devSublistHead[thid];
//         int counter = 0;

//         while (current >= 0) {
//           devRank[current] = counter++;

//           int n = devNext[current];

//           if (n < 0) {
//             devSum[thid] = counter;
//             devLast[thid] = current;
//           }

//           devSublistId[current] = thid;
//           current = n;
//         }
//       },
//       s + 1, context, devSublistHead, devNext, devRank, devSum, devLast, devSublistId);

//   transform(
//       [] MGPU_DEVICE(int thid, int head, int s, const int *devNext, const int *devLast, int *devSum) {
//         int tmpSum = 0;
//         int current = head;
//         int currentSublist = 0;
//         for (int i = 0; i <= s; i++) {
//           tmpSum += devSum[currentSublist];
//           devSum[currentSublist] = tmpSum - devSum[currentSublist];

//           current = devLast[currentSublist];
//           currentSublist = -devNext[current] - 1;
//         }
//       },
//       1, context, head, s, devNext, devLast, devSum);

//   transform(
//       [] MGPU_DEVICE(int thid, const int *devSublistId, const int *devSum, int *devRank) {
//         int sublistId = devSublistId[thid];
//         devRank[thid] += devSum[sublistId];
//       },
//       N, context, devSublistId, devSum, devRank);

//     CUCHECK(cudaFree(devNext));
//     CUCHECK(cudaFree(devSum));
//     CUCHECK(cudaFree(devSublistHead));
//     CUCHECK(cudaFree(devSublistId));
//     CUCHECK(cudaFree(devLast));

//     context.synchronize();

//     std::vector<int> h_rank(N);
//     CUCHECK(cudaMemcpy(h_rank.data(), devRank, sizeof(int) * N, cudaMemcpyDeviceToHost));
    
//     for(auto i : h_rank) 
//         std::cout << i <<" ";
//     std::cout << std::endl;
// }

int main() {
    std::vector<int> h_list = {4, 0, 1, 2, 5, 3, 8, 9, 7, 10, 6};

    int N = h_list.size();
    
    int *d_next;
    CUCHECK(cudaMalloc((void **)&d_next, sizeof(int) * N));
    int *d_rank;
    CUCHECK(cudaMalloc((void **)&d_rank, sizeof(int) * N));
    
    CUCHECK(cudaMemcpy(d_next, h_list.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    
    cuda_list_rank(h_list.size(), 4, d_next, d_rank);
    // cuda_transform_list_rank(h_list.size(), 4, d_next, d_rank);

    CUCHECK(cudaFree(d_next));
    CUCHECK(cudaFree(d_rank));
    
    return 0;
}