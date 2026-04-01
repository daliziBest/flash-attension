from pathlib import Path
import time
from torch.utils.cpp_extension import load  # 动态编译加载 CUDA/C++ 扩展
from triton.testing import do_bench
import pandas as pd
import torch
import torch.nn.functional as F

dim = 128
len_q = 4096
len_kv = 8192
mma_m = 16
mma_n = 8
mma_k = 16
bf16_size = 2

block_q_set = [64, 128, 256]
block_kv_set = [32, 64, 128, 256]
num_warps_set = [2, 4, 8]


bs = 4
nh = 8
def generate_input(*shape):
    return torch.randn(shape).add(0.5).bfloat16().cuda()
Q = generate_input(bs, nh, len_q, dim)
K = generate_input(bs, nh, len_kv, dim)
V = generate_input(bs, nh, len_kv, dim)
out_ref = F.scaled_dot_product_attention(Q, K, V)

results = []
for block_q in block_q_set:
    for block_kv in block_kv_set:
        for num_warps in num_warps_set:
            print(f"begin {block_q}, {block_kv}, {num_warps}")
            # 检查参数
            if len_q % block_q != 0 or len_kv % block_kv != 0 or block_q % num_warps != 0:
                results.append([f"{block_q}, {block_kv}, {num_warps}", "invalid 1"])
                continue
            warp_q = block_q // num_warps
            thread_size = num_warps * 32
            if thread_size % (dim // 8) != 0 or block_q  % (thread_size // (dim // 8)) != 0 or block_kv  % (thread_size // (dim // 8)) != 0:
                results.append([f"{block_q}, {block_kv}, {num_warps}", "invalid 2"])
                continue
            if warp_q % mma_m != 0 or block_kv % mma_n != 0 or block_kv % mma_k != 0:
                results.append([f"{block_q}, {block_kv}, {num_warps}", "invalid 3"])
                continue
            if max(block_q, block_kv * 2) * dim * bf16_size > 99328:   # v1 v2 v3
            # if max(block_q, block_kv * 3) * dim * bf16_size > 99328:  # v3-prefetch2
                results.append([f"{block_q}, {block_kv}, {num_warps}", "invalid 4"])
                continue


            # 获取当前目录（不包含文件名），也是Path对象
            CURRENT_DIR = Path(__file__).parent
            # 编译 CUDA/C++ 源码并将其加载为 Python 可调用的模块
            module = load(
                "my_ext",   # 共享库名称
                sources=list(CURRENT_DIR.glob("attention*")),  # 匹配所有 attention* 文件，glob返回的是生成器对象
                extra_cuda_cflags=[f"-Dblock_q={block_q}", f"-Dblock_kv={block_kv}", f"-Dnum_warps={num_warps}"], 
                verbose=False,
            )
            f = getattr(module, f"sdpa_v3")
          

            def bench_and_print(f, name, *args):
                # 让 GPU 温度稳定 ，避免因热 throttling（过热降频）导致性能测试结果不准确
                time.sleep(0.5)
                # median返回中位数，避免异常值影响结果
                latency_ms = do_bench(lambda: f(*args), return_mode="median")
                results.append([name, latency_ms])

            
            out = f(Q, K, V)
            torch.testing.assert_close(out, out_ref)
            bench_and_print(f, f"{block_q}, {block_kv}, {num_warps}", Q, K, V)


df = pd.DataFrame(results, columns=["params(block_q, block_kv, num_warps)", "Latency (ms)"])
print(df.to_markdown(index=False))  
