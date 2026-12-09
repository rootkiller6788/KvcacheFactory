"""目标层：**三根轴 + 支配关系**。

本项目的每一格都是一个「内存系统的部署」，而部署之间不能只按一个数排序：
一个把 KV 全换到 CPU 的部署**完成率**可能很高，但**搬运量**大得离谱；
一个死守显存的部署搬运量是 0，但一半请求被拒。这两者谁好，取决于
读者想要什么 —— 所以本项目**不给出唯一最优**，给出的是**前沿**。

⚠️ 三根轴的选择不是随手挑的，每根都对应本项目一个真实的对立项：

| 轴 | 方向 | 谁在这根轴上吃亏 |
| --- | --- | --- |
| `completed_frac` | 越大越好 | 装不下就拒 —— 内存系统最直接的产出 |
| `latency_p95_ms` | 越小越好 | 抢占 / 重算 / 换入都加时延 |
| `kv_bytes_moved` | 越小越好 | `offload` 省下重算的代价就是搬 KV |

⚠️ **`latency_p95_ms` 的噪声标为 high，且它不参与任何验收判据。**
同步步进模型下，一步的时长 = 本步所有在跑请求代价的**最大值** + 搬运代价
（见 `simulate` 的模块注释），于是「哪一步里恰好有人在 prefill」会主导
时延分布。它能用来做**同一档压力内**的横向比，不能用来跨档比，更不能
拿来判「机制有没有效应」—— 那会得到一堆噪声级的差异，而噪声级的差异
与真实效应在产物里长得一模一样。

⚠️ **判据一律用支配关系，不用标量分。** `score()` 存在只是为了给表格
排个序（人读表时有个先后），它的权重是**口味**；而「a 支配 b」与权重无关。
把权重写进判据的那一刻，验收就变成了「在某个特定权重下通过」——
换个权重结论就翻，而产物上看不出来。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True, slots=True)
class Axis:
    key: str
    label: str
    #: "max" = 越大越好；"min" = 越小越好
    better: str
    #: "low" / "high"。high 的轴只用于展示，不用于判据。
    noise: str
    why: str


#: 三根轴。顺序 = 报告里的列序 = 前沿的维度序。
AXES: tuple[Axis, ...] = (
    Axis("completed_frac", "完成率", "max", "low",
         "内存系统最直接的产出：装不下的请求会被拒绝。"),
    Axis("latency_p95_ms", "p95 时延（毫秒）", "min", "high",
         "同步步进下抖动大 —— 只能在同一档压力内横向比，不进判据。"),
    Axis("kv_bytes_moved", "跨设备搬运字节", "min", "low",
         "offload 的价签：省下重算的代价是搬 KV。"),
)

#: 排序用的默认权重。⚠️ 这是**口味**，不是判据 —— 见模块注释。
DEFAULT_WEIGHTS: dict[str, float] = {
    "completed_frac": 0.5,
    "latency_p95_ms": 0.2,
    "kv_bytes_moved": 0.3,
}


def value(row: dict[str, Any], axis: Axis) -> float:
    """取一根轴上的读数。缺键当 0（而不是抛异常）—— 缺键会在
    `has_axis` 里被单独报出来，不该让整张前沿表崩掉。"""
    v = row.get(axis.key)
    return float(v) if v is not None else 0.0


def has_axis(row: dict[str, Any]) -> bool:
    return all(ax.key in row for ax in AXES)


def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """`a` 支配 `b`：**每根轴都不差，且至少一根严格更好**。

    ⚠️ 要求「至少一根严格更好」是刻意的。不要求的话，两个**完全相同**
    的部署会互相支配，于是前沿变成空集 —— 而空集在产物里看起来
    就像「没有一格是非支配的」，一个说不通的结论。
    """
    strict = False
    for ax in AXES:
        va, vb = value(a, ax), value(b, ax)
        if ax.better == "max":
            if va < vb:
                return False
            if va > vb:
                strict = True
        else:
            if va > vb:
                return False
            if va < vb:
                strict = True
    return strict


def front(rows: Sequence[dict[str, Any]]) -> list[int]:
    """非支配集的**下标**（按输入顺序，确定性）。

    O(n²)：本项目 n = 160（或每档 32），3 根轴 —— 16k 次比较，可忽略。
    用 `numpy` 的向量化实现会引入一个依赖，而本项目**零第三方依赖**。
    """
    out: list[int] = []
    for i, a in enumerate(rows):
        if not any(dominates(b, a) for j, b in enumerate(rows) if j != i):
            out.append(i)
    return out


def _ranges(rows: Sequence[dict[str, Any]],
            weights: dict[str, float] | None
            ) -> tuple[list[tuple[Axis, float, float, float]], float]:
    """每根轴的 `(轴, lo, hi, 权重)` 与权重和 —— **对一批 rows 只算一次**。

    ⚠️ 拆出来是性能原因：`rank` 要对每行算一次标量分，而原来的
    `score` 每次都会把整批 `rows` 的 min/max 重扫一遍。n = 160 时
    这还只是 25k 次比较，但「每行重算一遍区间」这个形状会随 n 放大。
    算术顺序不变，所以分数逐位相同。
    """
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    out: list[tuple[Axis, float, float, float]] = []
    wsum = 0.0
    for ax in AXES:
        vs = [value(r, ax) for r in rows]
        lo, hi = min(vs), max(vs)
        wi = w.get(ax.key, 1.0)
        out.append((ax, lo, hi, wi))
        wsum += wi
    return out, wsum


def _score_with(ranges: list[tuple[Axis, float, float, float]],
                wsum: float, row: dict[str, Any]) -> float:
    total = 0.0
    for ax, lo, hi, wi in ranges:
        v = value(row, ax)
        n = 0.0 if hi == lo else (v - lo) / (hi - lo)
        if ax.better == "min":
            n = 1.0 - n
        total += wi * n
    return total / wsum if wsum else 0.0


def score(row: dict[str, Any], rows: Sequence[dict[str, Any]],
          weights: dict[str, float] | None = None) -> float:
    """归一化到 `[0, 1]` 后加权求和（全部转成「越大越好」）。

    ⚠️ 归一化用的是**这一批 `rows` 的极值**，所以同一个部署在不同批次里
    得分不同。这没关系 —— 它只用来给表排序，从不写进产物当判据。
    """
    ranges, wsum = _ranges(rows, weights)
    return _score_with(ranges, wsum, row)


def rank(rows: Sequence[dict[str, Any]],
         weights: dict[str, float] | None = None) -> list[int]:
    """按标量分降序的下标表。平局按原顺序（确定性）。"""
    ranges, wsum = _ranges(rows, weights)
    keys = [_score_with(ranges, wsum, r) for r in rows]
    return sorted(range(len(rows)), key=lambda i: (-keys[i], i))


def axes_dict() -> list[dict[str, str]]:
    """写进产物的轴声明 —— 报告的口径表从这里回源。"""
    return [{"key": ax.key, "label": ax.label, "better": ax.better,
             "noise": ax.noise, "why": ax.why} for ax in AXES]


def point(row: dict[str, Any]) -> tuple[float, ...]:
    return tuple(value(row, ax) for ax in AXES)


def _unused(_: Iterable[Any]) -> None:  # pragma: no cover
    pass
