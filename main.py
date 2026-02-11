import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F   # PyTorch 函数式 API，包含 scaled_dot_product_attention
from torch.nn.attention import SDPBackend, sdpa_kernel    # SDPA 后端选择器
from triton.testing import do_bench
from torch.utils.cpp_extension import load  # 动态编译加载 CUDA/C++ 扩展

try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None


# 获取当前目录（不包含文件名），也是Path对象
CURRENT_DIR = Path(__file__).parent
# 编译 CUDA/C++ 源码并将其加载为 Python 可调用的模块
module = load(
    "my_ext",   # 共享库名称
    sources=list(CURRENT_DIR.glob("attention*")),  # 匹配所有 attention* 文件，glob返回的是生成器对象
    extra_cuda_cflags=["-lineinfo", "--ptxas-options=-v"],   # load会自动根据当前GPU架构添加-arch
    verbose=True,  # 打印详细编译信息
)

def main():
    parser = argparse.ArgumentParser()
    # 定义一个可选参数（以 -- 开头）， 值为 fa/cudnn，配合ncu指令profile具体的kernel
    parser.add_argument("--profile") 
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--nh", type=int, default=8)
    parser.add_argument("--lq", type=int, default=4096)
    parser.add_argument("--lkv", type=int, default=8192)
    args = parser.parse_args()

    bs = args.bs
    nh = args.nh
    lq = args.lq
    lkv = args.lkv
    head_dim = 128
    
    # 加bias，防止相对误差爆炸
    def generate_input(*shape):
        return torch.randn(shape).add(0.5).bfloat16().cuda()

    Q = generate_input(bs, nh, lq, head_dim)
    K = generate_input(bs, nh, lkv, head_dim)
    V = generate_input(bs, nh, lkv, head_dim)
    
    if args.profile is not None:
        if args.profile == "fa":
            # sdpa_kernel() 要求传入列表（或其他可迭代对象） 而非单个枚举值
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                F.scaled_dot_product_attention(Q, K, V)

        elif args.profile == "cudnn":
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                F.scaled_dot_product_attention(Q, K, V)

        else:
            f = getattr(module, f"sdpa_v{args.profile}")
            f(Q, K, V)

        torch.cuda.synchronize()
        return
    
    SOL_LOOKUP = {
        "NVIDIA GeForce RTX 5090": 209.5,
        "NVIDIA A10": 125.0,
    }
    sol = SOL_LOOKUP.get(torch.cuda.get_device_name(), 0)

    results = []
    def bench_and_print(f, name, *args):
        # 让 GPU 温度稳定 ，避免因热 throttling（过热降频）导致性能测试结果不准确
        time.sleep(1)
        # median返回中位数，避免异常值影响结果
        latency_ms = do_bench(lambda: f(*args), return_mode="median")
        tflops = 4 * bs * nh * lq * lkv * head_dim / latency_ms / 1e9
        pct_sol = tflops / sol * 100
        results.append([name, round(latency_ms, 4), round(tflops, 2), round(pct_sol, 2)])

    out_ref = F.scaled_dot_product_attention(Q, K, V)

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        bench_and_print(F.scaled_dot_product_attention, "F.sdpa() - FA", Q, K, V)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        bench_and_print(F.scaled_dot_product_attention, "F.sdpa() - CuDNN", Q, K, V)

    if flash_attn_func is not None:
        out = flash_attn_func(Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)).transpose(1, 2)
        # 使用默认误差范围
        torch.testing.assert_close(out, out_ref)
        bench_and_print(
            flash_attn_func,
            "flash-attn",
            Q.transpose(1, 2),
            K.transpose(1, 2),
            V.transpose(1, 2),
        )

    for i in range(1):
        f = getattr(module, f"sdpa_v{i + 1}")
        # 校验
        out = f(Q, K, V)
        print(out_ref.flatten()[:30])
        print(out.flatten()[:30])
        torch.testing.assert_close(out, out_ref)
        bench_and_print(f, f"v{i + 1}", Q, K, V)

    # 将benchmark结果以markdown表格形式展示
    df = pd.DataFrame(results, columns=["Kernel", "Latency (ms)", "TFLOPS", "% SOL"])
    print(df.to_markdown(index=False))  # 不打印 Pandas 默认的行索引


if __name__ == "__main__":
    main()
