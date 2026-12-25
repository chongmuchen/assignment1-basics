import torch

from cs336_basics.linear import Linear
from cs336_basics.rmsnorm import RMSNorm


def main():
    x = torch.tensor([2.0, -2.0])
    dy = torch.tensor([2.0, 3.0])
    eps = 1e-5
    n = x.numel()

    # 模型 A：项目里的 RMSNorm，g 初始全为 1。
    x1 = x.clone().requires_grad_()
    norm = RMSNorm(n, eps=eps)
    y1 = norm(x1)
    y1.backward(dy)

    # 模型 B：去掉 g 的 RMS 归一化，再接无偏置 Linear。
    x2 = x.clone().requires_grad_()
    linear = Linear(n, n)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(n))  # 用单位矩阵对齐模型 A 的初始效果

    z = x2 / torch.sqrt(x2.square().mean() + eps)
    y2 = linear(z)
    y2.backward(dy)

    print("输入 x =", x, "上游梯度 dy =", dy)
    print("\nA  RMSNorm")
    print("y  =", y1.detach())
    print("dx =", x1.grad)
    print("dg =", norm.weight.grad)
    print("\nB  RMS 归一化 + 无偏置 Linear")
    print("y  =", y2.detach())
    print("dx =", x2.grad)
    print("dW =", linear.weight.grad)


if __name__ == "__main__":
    main()
