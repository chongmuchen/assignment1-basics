"""用纯 Python 手写标量 grad，再用差商验证零点的导数。"""

import math


class Scalar:
    def __init__(self, value, tape, *inputs):
        self.value = value
        self.grad = 0.0
        self.tape = tape
        if inputs:
            # 每行记录一个运算结果和它的各个 (输入, 局部导数)。
            tape.append((self, inputs))

    def wrap(self, other):
        # 普通数字变成独立常数，没有上游输入。
        return other if isinstance(other, Scalar) else Scalar(other, self.tape)

    def __eq__(self, other):
        # 比较只用于选择分支，不在运算表中记录。
        return self.value == (other.value if isinstance(other, Scalar) else other)

    def __add__(self, other):
        b = self.wrap(other)
        return Scalar(self.value + b.value, self.tape, (self, 1, "add_left"), (b, 1, "add_right"))

    __radd__ = __add__

    def __sub__(self, other):
        b = self.wrap(other)
        return Scalar(self.value - b.value, self.tape, (self, 1, "sub_left"), (b, -1, "sub_right"))

    def __mul__(self, other):
        b = self.wrap(other)
        # z = a * b，所以 dz/da = b，dz/db = a。
        return Scalar(self.value * b.value, self.tape, (self, b.value, "mul_left"), (b, self.value, "mul_right"))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = self.wrap(other)
        z = self.value / b.value
        return Scalar(z, self.tape, (self, 1 / b.value, "div_left"), (b, -z / b.value, "div_right"))


def sqrt(x: Scalar|float|int) -> Scalar:
    if not isinstance(x, Scalar):
        return math.sqrt(x)
    z = math.sqrt(x.value)
    return Scalar(math.sqrt(x.value), x.tape, (x, 0.5 / z, "sqrt"))


def grad(f):
    """返回一个计算标量函数 f 导数的函数。"""

    def df(value):
        # 前向计算。每次调用都用一张新的运算表。
        tape = []
        x = Scalar(value, tape)
        y = x.wrap(f(x))

        # 反向传播。沿每条路径乘上局部导数，再累加到输入上。
        y.grad = 1.0  # dy/dy = 1
        print("len(tape):", len(tape))
        for out, inputs in reversed(tape):
            for node, local_grad, op in inputs:
                node.grad += out.grad * local_grad
                print("back", "op", op, "node.grad:", node.grad, "out.grad:", out.grad, "local_grad", local_grad)
        return x.grad

    return df


def f(x: float|int|Scalar) -> float:
    """题目的分段写法，取 c = 1。"""
    if x == 0:
        return 1.0  # 此时 tape 为空，x.grad 保持初始值 0
    return (sqrt(1 + 2 * x + 3 * x * x) - 1) / x


def g(x):
    """将分子有理化并约去 x，得到在零点也能直接计算的等价公式。"""
    return (2 + 3 * x) / (sqrt(1 + 2 * x + 3 * x * x) + 1)


def test_f(x):
    return (x * x + x) * x

if __name__ == "__main__":
    print("手写 grad 计算 x² + x 在 x=3 处的导数 =", grad(test_f)(3))
    # print(f"有理化写法  g(0) = {g(0)}，手写 grad(g)(0) = {grad(g)(0)}")

    # 按导数定义，从零点两侧分别计算原函数的差商。
    # print(f"分段写法    f(0) = {f(0)}，手写 grad(f)(0) = {grad(f)(0)}")
    # print("\n      h       (f(h)-f(0))/h    (f(-h)-f(0))/(-h)")
    # for h in (0.1, 0.01, 0.001, 0.0001):
    #     right = (f(h) - f(0)) / h
    #     left = (f(-h) - f(0)) / (-h)
    #     print(f"{h:8.4f} {right:18.8f} {left:21.8f}")
