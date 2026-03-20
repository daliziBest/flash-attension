#ifndef block_q
#define block_q 64
#endif

#ifndef block_kv
#define block_kv 64
#endif

#ifndef num_warps
#define num_warps 4
#endif

#include <cuda_bf16.h>
#include <iostream>
#include <cstdint> 
#include <cfloat>

#include "common.h"

// 编译期间确定的用template带入
template<int BLOCK_Q, int BLOCK_KV, int DIM, int NUM_WARPS>
__launch_bounds__(NUM_WARPS * WARP_SIZE)   // 编译期间确定线程块大小可以告诉编译器优化
__global__
void attention_v3_kernel(
  const nv_bfloat16 *Q,  // [bs, len_q, DIM]
  const nv_bfloat16 *K,  // [bs, len_kv, DIM]
  const nv_bfloat16 *V,  // [bs, len_kv, DIM]
  nv_bfloat16 *O,        // [bs, len_q, DIM]
  int bs,
  int len_q,
  int len_kv) {
  // 参数准备
  constexpr int TB_SIZE = NUM_WARPS * WARP_SIZE;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;

  // 定位当前block要处理的Q(固定)、K、V、O(固定)的起始地址
  const int num_q_blocks = cdiv(len_q, BLOCK_Q);
  const int bs_id = bid / num_q_blocks;

  Q += bid * BLOCK_Q * DIM;   
  K += bs_id * len_kv * DIM;
  V += bs_id * len_kv * DIM;
  O += bid * BLOCK_Q * DIM;

  // smem分配
  extern __shared__ nv_bfloat16 smem[];
  const uint32_t Q_smem = __cvta_generic_to_shared(smem);  // smem地址转uint32_t,  Pretty much all PTX instructions expect shared memory addresses to be in shared state space.
  const uint32_t KV_smem = Q_smem;
  // const uint32_t V_smem = K_smem + BLOCK_KV * DIM * sizeof(nv_bfloat16);

  // wrap tile 相关参数
  constexpr int WARP_Q = BLOCK_Q / NUM_WARPS;

  constexpr int MMA_M = 16;
  constexpr int MMA_N = 8;
  constexpr int MMA_K = 16;

  // 寄存器分配和初始化
  uint32_t Q_rmem[WARP_Q / MMA_M][DIM / MMA_K][4] = {};
  uint32_t K_rmem[BLOCK_KV / MMA_N][DIM / MMA_K][2] = {};
  float S_rmem[WARP_Q / MMA_M][BLOCK_KV / MMA_N][4] = {};
  uint32_t P_rmem[WARP_Q / MMA_M][BLOCK_KV / MMA_K][4] = {};
  uint32_t V_rmem[BLOCK_KV / MMA_K][DIM / MMA_N][2] = {};
  float O_rmem[WARP_Q / MMA_M][DIM / MMA_N][4] = {};

  const float softmax_scale = rsqrtf(static_cast<float>(DIM));  // cuda内置
  
  float rowmax[WARP_Q / MMA_M][2] = {};
  float rowsumexp[WARP_Q / MMA_M][2] = {};
  for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
    rowmax[mma_id_q][0] = -FLT_MAX;
    rowmax[mma_id_q][1] = -FLT_MAX;
  }

  // load Q [BLOCK_Q, DIM]
  global_to_shared_swizzle<BLOCK_Q, DIM, TB_SIZE>(Q_smem, Q, DIM, tid);
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_all;");
  // 这里加同步，wait_all只保证当前线程异步拷贝完成
  __syncthreads();

  // load Q from shared -> registers
  for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
    for (int mma_id_d = 0; mma_id_d < DIM / MMA_K; mma_id_d++) {
      int row_off = warp_id * WARP_Q + mma_id_q * MMA_M + (lane_id % 16);
      int col_off = mma_id_d * MMA_K + lane_id / 16 * 8;
      uint32_t offset = row_off * DIM + col_off;
      uint32_t addr = Q_smem + swizzle<DIM * sizeof(nv_bfloat16)>(offset * sizeof(nv_bfloat16));
      auto regs = Q_rmem[mma_id_q][mma_id_d];
      // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
      // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
          : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
          : "r"(addr));
    }
  }
  __syncthreads();  // 同步完成，K可覆写Q

  const int num_kv_iter = cdiv(len_kv, BLOCK_KV);
  // prefetch 第kv_id 迭代用的K
  auto load_K = [&](int kv_id) {
    if (kv_id < num_kv_iter) {
      const uint32_t dst = KV_smem + (kv_id * 2 % 3) * (BLOCK_KV * DIM * sizeof(nv_bfloat16));
      global_to_shared_swizzle<BLOCK_KV, DIM, TB_SIZE>(dst, K, DIM, tid);
      K += BLOCK_KV * DIM;
    }
    // 放在循环外，kv_id = num_kv_iter也会commit，保持循环不变性，让外部代码更简洁
    asm volatile("cp.async.commit_group;");
  };
  // prefetch 第kv_id 迭代用的V
  auto load_V = [&](int kv_id) {
    if (kv_id < num_kv_iter) {
      const uint32_t dst = KV_smem + ((1 + kv_id * 2) % 3) * (BLOCK_KV * DIM * sizeof(nv_bfloat16));
      global_to_shared_swizzle<BLOCK_KV, DIM, TB_SIZE>(dst, V, DIM, tid);
      V += BLOCK_KV * DIM;
    }
    asm volatile("cp.async.commit_group;");
  };


  load_K(0);
  load_V(0);
  // kv循环
  for (int kv_id = 0; kv_id < num_kv_iter; kv_id++) {
    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    load_K(kv_id + 1);
    const uint32_t K_smem = KV_smem + (kv_id * 2 % 3) * (BLOCK_KV * DIM * sizeof(nv_bfloat16));
    // load K from shared -> registers  这里不用trans
    for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_N; mma_id_kv++) {
      for (int mma_id_d = 0; mma_id_d < DIM / MMA_K; mma_id_d++) {
        int row_off = mma_id_kv * MMA_N + (lane_id % 8);
        int col_off = mma_id_d * MMA_K + lane_id / 8 * 8;
        uint32_t offset = row_off * DIM + col_off;
        uint32_t addr = K_smem + swizzle<DIM * sizeof(nv_bfloat16)>(offset * sizeof(nv_bfloat16));
        auto regs = K_rmem[mma_id_kv][mma_id_d];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
            : "=r"(regs[0]), "=r"(regs[1])
            : "r"(addr));
      }
    }

    // MMA S = Q @ K.T 
    for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
      for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_N; mma_id_kv++) {
        for (int mma_id_d = 0; mma_id_d < DIM / MMA_K; mma_id_d++) {
          mma_m16n8k16(Q_rmem[mma_id_q][mma_id_d],
                       K_rmem[mma_id_kv][mma_id_d],
                       S_rmem[mma_id_q][mma_id_kv]);
        }
      }
    }
    
    for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
      // softmax scale
      for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_N; mma_id_kv++) {
        for (int reg_id = 0; reg_id < 4; reg_id++) {
          S_rmem[mma_id_q][mma_id_kv][reg_id] *= softmax_scale;
        }
      }


      // 计算rowmax
      float this_rowmax[2] = {-FLT_MAX, -FLT_MAX};
      // 先找到单个线程看到的最大值
      for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_N; mma_id_kv++) {
        float *regs = S_rmem[mma_id_q][mma_id_kv];
        this_rowmax[0] = max(this_rowmax[0], max(regs[0], regs[1]));  
        this_rowmax[1] = max(this_rowmax[1], max(regs[2], regs[3]));
      }

      // 规约得到相邻4个线程手持最大值的最大值，每个线程都能拿到最终结果
      this_rowmax[0] = max(this_rowmax[0], __shfl_xor_sync(0xFFFF'FFFF, this_rowmax[0], 1));
      this_rowmax[0] = max(this_rowmax[0], __shfl_xor_sync(0xFFFF'FFFF, this_rowmax[0], 2));
      this_rowmax[1] = max(this_rowmax[1], __shfl_xor_sync(0xFFFF'FFFF, this_rowmax[1], 1));
      this_rowmax[1] = max(this_rowmax[1], __shfl_xor_sync(0xFFFF'FFFF, this_rowmax[1], 2));

      // 和mj-1比较，得到mj
      this_rowmax[0] = max(this_rowmax[0], rowmax[mma_id_q][0]);
      this_rowmax[1] = max(this_rowmax[1], rowmax[mma_id_q][1]);



      // rescale O
      float rescale[2];
      rescale[0] = expf(rowmax[mma_id_q][0] - this_rowmax[0]);
      rescale[1] = expf(rowmax[mma_id_q][1] - this_rowmax[1]);
      for (int mma_id_d = 0; mma_id_d < DIM / MMA_N; mma_id_d++) {
        O_rmem[mma_id_q][mma_id_d][0] *= rescale[0];
        O_rmem[mma_id_q][mma_id_d][1] *= rescale[0];
        O_rmem[mma_id_q][mma_id_d][2] *= rescale[1];
        O_rmem[mma_id_q][mma_id_d][3] *= rescale[1];
      }
      rowmax[mma_id_q][0] = this_rowmax[0];
      rowmax[mma_id_q][1] = this_rowmax[1];

      

      // S->exp(S-max)
      float this_rowsumexp[2] = {};
      for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_N; mma_id_kv++) {
        float *regs = S_rmem[mma_id_q][mma_id_kv];
        regs[0] = expf(regs[0] - rowmax[mma_id_q][0]);  
        regs[1] = expf(regs[1] - rowmax[mma_id_q][0]);
        regs[2] = expf(regs[2] - rowmax[mma_id_q][1]);
        regs[3] = expf(regs[3] - rowmax[mma_id_q][1]);

        // S(fp32) -> P(bf16)
        nv_bfloat162 *this_P_rmem = reinterpret_cast<nv_bfloat162 *>(P_rmem[mma_id_q][mma_id_kv / 2]);
        this_P_rmem[(mma_id_kv % 2) * 2]     = __float22bfloat162_rn({regs[0], regs[1]});  // input param: float2
        this_P_rmem[(mma_id_kv % 2) * 2 + 1] = __float22bfloat162_rn({regs[2], regs[3]});
        
        // 计算rowsumexp
        // 先计算线程自己持有的
        this_rowsumexp[0] += regs[0] + regs[1];
        this_rowsumexp[1] += regs[2] + regs[3];
      }

      // 规约计算rowsumexp，每个线程都能拿到最终结果
      this_rowsumexp[0] += __shfl_xor_sync(0xFFFF'FFFF, this_rowsumexp[0], 1);
      this_rowsumexp[0] += __shfl_xor_sync(0xFFFF'FFFF, this_rowsumexp[0], 2);
      this_rowsumexp[1] += __shfl_xor_sync(0xFFFF'FFFF, this_rowsumexp[1], 1);
      this_rowsumexp[1] += __shfl_xor_sync(0xFFFF'FFFF, this_rowsumexp[1], 2);

      rowsumexp[mma_id_q][0] = rowsumexp[mma_id_q][0] * rescale[0] + this_rowsumexp[0];
      rowsumexp[mma_id_q][1] = rowsumexp[mma_id_q][1] * rescale[1] + this_rowsumexp[1];
    }


    asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    load_V(kv_id + 1);
    const uint32_t V_smem = KV_smem + ((1 + kv_id * 2) % 3) * (BLOCK_KV * DIM * sizeof(nv_bfloat16));

    // load V from shared -> registers
    for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_K; mma_id_kv++) {
      for (int mma_id_d = 0; mma_id_d < DIM / MMA_N; mma_id_d++) {
        int row_off = mma_id_kv * MMA_K + lane_id % 16;
        int col_off = mma_id_d * MMA_N;
        uint32_t offset = row_off * DIM + col_off;
        uint32_t addr = V_smem + swizzle<DIM * sizeof(nv_bfloat16)>(offset * sizeof(nv_bfloat16));
        auto regs = V_rmem[mma_id_kv][mma_id_d];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
              : "=r"(regs[0]), "=r"(regs[1])
              : "r"(addr));
      }
    }

    // MMA O += P @ V 
    for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
      for (int mma_id_d = 0; mma_id_d < DIM / MMA_N; mma_id_d++) {
        for (int mma_id_kv = 0; mma_id_kv < BLOCK_KV / MMA_K; mma_id_kv++) {
          mma_m16n8k16(P_rmem[mma_id_q][mma_id_kv],
                       V_rmem[mma_id_kv][mma_id_d],
                       O_rmem[mma_id_q][mma_id_d]);
        }
      }
    }
  }

  // compensate O
  // write to O  O_rmem:float  O:bf16
  for (int mma_id_q = 0; mma_id_q < WARP_Q / MMA_M; mma_id_q++) {
    for (int mma_id_d = 0; mma_id_d < DIM / MMA_N; mma_id_d++) {
      // compensate
      float *regs = O_rmem[mma_id_q][mma_id_d];
      regs[0] /= rowsumexp[mma_id_q][0];
      regs[1] /= rowsumexp[mma_id_q][0];
      regs[2] /= rowsumexp[mma_id_q][1];
      regs[3] /= rowsumexp[mma_id_q][1];

      const int row = warp_id * WARP_Q + mma_id_q * MMA_M + (lane_id / 4);
      const int col = mma_id_d * MMA_N + (lane_id % 4) * 2;
      reinterpret_cast<nv_bfloat162 *>(O + (row + 0) * DIM + col)[0] = __float22bfloat162_rn({regs[0], regs[1]});
      reinterpret_cast<nv_bfloat162 *>(O + (row + 8) * DIM + col)[0] = __float22bfloat162_rn({regs[2], regs[3]});
    }
  }
}




void attention_v3(
  const nv_bfloat16 *Q,  // [bs, len_q, DIM]
  const nv_bfloat16 *K,  // [bs, len_kv, DIM]
  const nv_bfloat16 *V,  // [bs, len_kv, DIM]
  nv_bfloat16 *O,        // [bs, len_q, DIM]
  int bs,
  int len_q,
  int len_kv,
  int dim) {
  const int DIM = 128;

  // 检查输入参数
  if (dim != DIM) {
    std::cerr << "Unsupported dim=" << dim << std::endl;
    exit(1);
  }

  
  // 计算启动参数
  // grid.dim
  const int NUM_BLOCKS = bs * cdiv(len_q, block_q);
  // block.dim
  const int TB_SIZE = num_warps * WARP_SIZE;
  // smem size
  const int SMEM_SIZE = max(block_q, block_kv * 3) * DIM * sizeof(nv_bfloat16);

  
  // 启动kernel
  auto kernel = attention_v3_kernel<block_q, block_kv, DIM, num_warps>;
  if (SMEM_SIZE > 48000)
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_SIZE));
  kernel<<<NUM_BLOCKS, TB_SIZE, SMEM_SIZE>>>(Q, K, V, O, bs, len_q, len_kv);
  CUDA_CHECK(cudaGetLastError());
}