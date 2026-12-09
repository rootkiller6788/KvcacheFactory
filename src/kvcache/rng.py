"""确定性随机：**只用 `sha256` 派生种子**，绝不用内置 `hash()`。

⚠️ 为什么不能用 `hash()`：`PYTHONHASHSEED` 让它在**跨进程**不稳定，
于是「同一份配置跑两次」会给出不同的请求流 —— 而本项目的全部读数
（命中率 / 峰值显存 / 时延）都建立在那一条请求流上。
**可复现性在这里不是洁癖，是判据的前提。**

⚠️ **种子成分表就是「什么参数影响什么产物」的声明。** 请求流的种子
（`workload_seed`）**只由 workload 参数派生**，机制开关一个都不许进去 ——
否则「开了分页」与「没开分页」看到的是**两条不同的请求流**，
它们的命中率根本不可比（`L5-modeloptimizationfactory` 坑 239 的同款：
改一个不相干的参数会连带改掉上游抽样）。
消融矩阵里的**每一格**都必须面对**同一条**请求流。

⚠️ 这是本项目最容易静默失效的地方：机制开关会改掉「分配哪些页」，
但**绝不许**改掉「来哪些请求」。后者一破，整张消融表就全是噪声，
而它看起来完全正常（每一格都有数）。
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Iterable


def derive_seed(*parts: Any) -> int:
    """把任意一组可打印的成分压成一个 64 位种子。

    分隔符 `\\x1f`（Unit Separator）而不是 `|`：`|` 会出现在字符串成分里，
    于是 `("a|b", "c")` 与 `("a", "b|c")` 派生出同一个种子 —— 一条**永远
    不会被发现**的种子碰撞。用控制字符就不可能出现在正常成分里。
    """
    payload = "\x1f".join(str(p) for p in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def canonical_json(value: Any) -> str:
    """稳定 JSON：键排序 + 不写 NaN/Infinity。

    ⚠️ `json.dumps` 默认会把 `NaN` 写成裸的 `NaN` —— 那不是合法 JSON，
    下游 `json.loads` 会炸（`allow_nan=False` 才会当场拒绝）。
    这里**主动拒绝**：宁可在产生 NaN 的地方炸，也不要让它流进产物。
    """
    import json

    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


class Rng:
    """确定性随机流。

    **只用 `random.Random.random()`** —— 不用 `random.choice` / `random.sample`
    / `random.gauss` 之类的便捷函数：它们的实现随 Python 版本变，而
    `random()` 的语义（Mersenne Twister 的下一个双精度数）是稳定的。
    指数分布、正态分布都在这里**手写**（`expovariate` / `normal`），
    保证「抽一次 = 消耗几个随机数」是一个写死的常数。
    """

    __slots__ = ("_r", "_seed")

    def __init__(self, *parts: Any) -> None:
        self._seed = derive_seed(*parts)
        self._r = random.Random(self._seed)

    @property
    def seed(self) -> int:
        return self._seed

    def random(self) -> float:
        return self._r.random()

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._r.random()

    def randint(self, lo: int, hi: int) -> int:
        """闭区间 `[lo, hi]`，`hi` 可达。"""
        if hi < lo:
            raise ValueError(f"randint: 空区间 [{lo}, {hi}]")
        return lo + int(self._r.random() * (hi - lo + 1))

    def expovariate(self, rate: float) -> float:
        """指数分布。`rate` 是**速率**（1/均值），不是均值。

        ⚠️ 手写而不是用 `random.expovariate`：后者在 `rate` 为 0 时抛异常，
        而本项目「到达率 = 0」是一个合法的边界（单请求串行场景），
        语义应当是「永不发生」⇒ 返回 `inf`。用一个显式分支表达它，
        比在调用点到处 `if rate > 0` 更不容易漏。
        """
        if rate <= 0:
            return float("inf")
        # -ln(U)/rate；U 取 (0,1]，避免 log(0)
        u = 1.0 - self._r.random()
        return -math.log(u) / rate

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        """标准正态（Box-Muller）。

        ⚠️ 手写而不是 `random.gauss`：CPython 的 `gauss` 用**一对**缓存值
        （`gauss_next`），于是「抽了几次」与「消耗了几个随机数」不是一一
        对应的 —— 一个只在**第二次调用**才显现的状态依赖。跨版本改动过
        实现，而本项目的全部读数都建立在这条流上。Box-Muller 的
        `sqrt(-2 ln u1) cos(2π u2)` 是写死的两抽一值，没有隐藏状态。

        `sigma <= 0` 时退化为常数 `mu` 且**不消耗随机数** —— 显式分支，
        免得调用方到处写 `if sigma > 0`（漏一处就换了一条流）。
        """
        if sigma <= 0:
            return float(mu)
        u1 = 1.0 - self._r.random()          # (0, 1]
        u2 = self._r.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z

    def lognormal(self, mu: float, sigma: float) -> float:
        """`exp(N(mu, sigma))`。本项目的 prompt / output 长度分布。"""
        return math.exp(self.normal(mu, sigma))

    def weighted_choice(self, items: Iterable[Any], weights: Iterable[float]) -> Any:
        """按权重抽取。

        ⚠️ **先对键排序再抽取** —— 否则调用方传进来的 `dict` 插入顺序会
        悄悄改变输出（Python 的 dict 有序，但「有序」不等于「稳定」：
        上游任何一次重构都可能改掉插入顺序，而产物会静默变化）。
        """
        pairs = sorted(zip(items, weights), key=lambda p: str(p[0]))
        if not pairs:
            raise ValueError("weighted_choice: 空集合")
        total = sum(w for _, w in pairs)
        if total <= 0:
            raise ValueError("weighted_choice: 权重和必须为正")
        x = self._r.random() * total
        acc = 0.0
        for item, w in pairs:
            acc += w
            if x < acc:
                return item
        return pairs[-1][0]


def fingerprint(value: Any) -> str:
    """内容指纹（12 位十六进制）。用于「两份东西是不是同一份」的判据。"""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:12]
