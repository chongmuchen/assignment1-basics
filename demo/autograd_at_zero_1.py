"""纯 Python 标量自动求导。每个运算结果通过 grad_fn 连接自己的输入。"""

from __future__ import annotations

import math


class GradFn:
    """一次运算的反向规则。每个输入位置保存 (节点, 局部导数, 操作名)。"""

    def __init__(self, inputs):
        self.inputs = inputs

    def __call__(self, upstream, *, trace=False):
        # x * x 的左右输入虽然是同一个节点，但必须分别累加两次。
        for node, local_grad, op in self.inputs:
            if not node.requires_grad:
                continue
            before = node.grad
            node.grad += upstream * local_grad
            if trace:
                print(
                    f"    {op} → {node.name}.grad = {before:g}"
                    f" + ({upstream:g}) × ({local_grad:g}) = {node.grad:g}"
                )


class Scalar:
    def __init__(self, value, *inputs, requires_grad=True, name="x"):
        self.value = value
        self.grad = 0.0
        if inputs:
            requires_grad = any(node.requires_grad for node, _, _ in inputs)
        self.requires_grad = requires_grad
        self.grad_fn = GradFn(inputs) if inputs and self.requires_grad else None
        self.name = name if self.requires_grad else str(value)

    @staticmethod
    def wrap(other):
        # 数字常数没有上游节点，也不需要累加梯度。
        return other if isinstance(other, Scalar) else Scalar(other, requires_grad=False)

    def __eq__(self, other):
        return self.value == (other.value if isinstance(other, Scalar) else other)

    def __add__(self, other):
        b = self.wrap(other)
        return Scalar(self.value + b.value, (self, 1, "add_left"), (b, 1, "add_right"))

    def __radd__(self, other):
        return self.wrap(other) + self

    def __sub__(self, other):
        b = self.wrap(other)
        return Scalar(self.value - b.value, (self, 1, "sub_left"), (b, -1, "sub_right"))

    def __mul__(self, other):
        b = self.wrap(other)
        # z = a * b，所以 dz/da = b，dz/db = a。
        return Scalar(self.value * b.value, (self, b.value, "mul_left"), (b, self.value, "mul_right"))

    def __rmul__(self, other):
        return self.wrap(other) * self

    def __truediv__(self, other):
        b = self.wrap(other)
        z = self.value / b.value
        return Scalar(z, (self, 1 / b.value, "div_left"), (b, -z / b.value, "div_right"))

    def backward(self, *, trace=False):
        """从输出出发，将梯度传回所有相连的输入。"""
        if not self.requires_grad:
            if trace:
                print("输出是独立常数，grad_fn = None，没有梯度传回输入。")
            return

        # 仅在反向传播时遍历可达节点。共享节点等所有下游贡献到齐后再传播一次。
        order = self._backward_order()
        for i, node in enumerate(reversed(order), 1):
            node.grad = 0.0  # 清除中间结果的旧梯度，叶子节点保留累加值
            if trace:
                node.name = f"v{i}"
                links = ", ".join(
                    f"{op} → {parent.name} (局部导数 {d:g})"
                    for parent, d, op in node.grad_fn.inputs
                )
                print(f"  {node.name} = {node.value:g}    grad_fn [{links}]")

        self.grad += 1.0  # dy/dy = 1
        if trace:
            print(f"反向传播，从输出 {self.name} 开始，初始梯度为 1。")
        for node in order:
            if trace:
                print(f"  {node.name}.grad_fn({node.grad:g})")
            node.grad_fn(node.grad, trace=trace)

    def _backward_order(self):
        """先收集输入再收集结果，倒序后就是反向传播的顺序。"""
        seen = set()
        order = []
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node.grad_fn is not None and id(node) not in seen:
                # 两个值相同的节点也可能来自不同的运算，按对象身份去重。
                seen.add(id(node))
                stack.append((node, True))
                for parent, _, _ in reversed(node.grad_fn.inputs):
                    stack.append((parent, False))
        order.reverse()
        return order


def sqrt(x: Scalar | float | int) -> Scalar | float:
    if not isinstance(x, Scalar):
        return math.sqrt(x)
    z = math.sqrt(x.value)
    return Scalar(z, (x, 0.5 / z, "sqrt"))


def grad(f, *, trace=False):
    """每次调用创建一个新输入，执行前向计算，再从输出反传。"""

    def df(value):
        x = Scalar(value)
        y = Scalar.wrap(f(x))
        if trace:
            print(f"前向计算  x = {x.value:g}，y = {y.value:g}")
        y.backward(trace=trace)
        if trace:
            print(f"返回 x.grad = {x.grad:g}")
        return x.grad

    return df


def f(x: float | int | Scalar) -> float | Scalar:
    """题目的分段写法，取 c = 1。"""
    if x == 0:
        return 1.0  # 这个常数与输入 x 没有连接
    return (sqrt(1 + 2 * x + 3 * x * x) - 1) / x


def g(x):
    """将分子有理化并约去 x，得到在零点也能直接计算的等价公式。"""
    return (2 + 3 * x) / (sqrt(1 + 2 * x + 3 * x * x) + 1)


def test_f(x):
    return x * x + x


if __name__ == "__main__":
    TRACE = True  # 改为 False 可关闭节点和梯度日志
    print("手写 grad 计算 x² + x 在 x=3 处的导数 =", grad(test_f, trace=TRACE)(3))
    # print(f"有理化写法  g(0) = {g(0)}，手写 grad(g)(0) = {grad(g, trace=TRACE)(0)}")

    # 按导数定义，从零点两侧分别计算原函数的差商。
    # print(f"分段写法    f(0) = {f(0)}，手写 grad(f)(0) = {grad(f, trace=TRACE)(0)}")
    # print("\n      h       (f(h)-f(0))/h    (f(-h)-f(0))/(-h)")
    # for h in (0.1, 0.01, 0.001, 0.0001):
    #     right = (f(h) - f(0)) / h
    #     left = (f(-h) - f(0)) / (-h)
    #     print(f"{h:8.4f} {right:18.8f} {left:21.8f}")
