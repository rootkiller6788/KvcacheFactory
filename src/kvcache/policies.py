"""页替换策略：LRU / LFU / **离线最优（Belady）**。

三个选择器都遵守同一条**前置约束**：只挑 `ref_count == 0` 的页。

⚠️ 把这条约束放在选择器里、而不是放在调用方，是刻意的：调用方
（`MemorySystem._alloc_gpu`）在分配失败时**每一轮**都要挑一个牺牲品，
漏一次过滤就是一个「正在被引用的 KV 被回收」——结果错且不报错。
选择器自己保证「绝不返回被引用的页」，于是这条性质只有一个检查点。

⚠️ `opt` 是**作弊**的：它看得见未来（每个块键下一次被请求的时刻）。
它的作用是当**下界参照** —— 「LRU 离最优差多少」是一个有信息量的读数，
而「LRU 比随机好」不是（随机没有下界）。所以：

- 报告里 `opt` 的读数一律标注为「离线最优（作弊）」；
- 它**不进**消融矩阵（矩阵固定用 `ablation.evict_policy`），
  只在策略对照表里出现 —— 否则「机制有没有用」会被「策略有多好」盖住。

⚠️ `belady_misses()` 是**教科书 Belady**：在一条给定的参考串上算最少缺页数。
它与 `select_opt` 不是一回事 —— 前者是精确最优（需要整条串），后者是
在事件模拟里用「下一次到达时刻」近似的在线版。两者都保留，因为
`belady_misses` 能用来**验证** `select_opt` 没有比 LRU 更差（一条能红的判据）。
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from collections import OrderedDict
from typing import Any, Callable

#: 策略名 → 中文标签（报告用）
POLICY_LABELS: dict[str, str] = {
    "lru": "LRU（最近最少使用）",
    "lfu": "LFU（最不经常使用）",
    "opt": "离线最优（Belady，作弊）",
}

#: 牺牲品选择器：`(memory_system, now_ms) -> pid | None`
VictimFn = Callable[[Any, float], "int | None"]


# --------------------------------------------------------------------------
# 未来使用表（Belady 的「未来」）
# --------------------------------------------------------------------------


class FutureUses:
    """块键 → **未来会引用它的时刻**（升序）。

    ⚠️ 用「下一次被请求的**到达时刻**」而不是「参考串里的下一个位置」：
    事件模拟的进度是虚拟时间，不是参考串下标；把两者对齐需要维护一个
    全局游标，而游标一旦与真实的模拟进度错开，OPT 就会给出一个**看起来
    正常但错误**的下界。用到达时刻则两边是同一个量，不存在错位。
    """

    __slots__ = ("_by_key", "n_keys", "n_refs")

    def __init__(self, by_key: dict[str, list[float]]) -> None:
        self._by_key = {k: sorted(set(v)) for k, v in by_key.items()}
        self.n_keys = len(self._by_key)
        self.n_refs = sum(len(v) for v in self._by_key.values())

    @classmethod
    def from_workload(cls, wl: Any) -> "FutureUses":
        by_key: dict[str, list[float]] = {}
        for r in wl.requests:
            seen: set[str] = set()
            for s in r.seqs:
                seen.update(s.block_keys)
            for k in seen:
                by_key.setdefault(k, []).append(r.arrival_ms)
        return cls(by_key)

    def next_after(self, key: str, now_ms: float) -> float:
        """`key` 在 `now_ms` **之后**下一次被请求的时刻；不再被请求则 `inf`。"""
        times = self._by_key.get(key)
        if not times:
            return math.inf
        i = bisect_right(times, now_ms)
        return times[i] if i < len(times) else math.inf


# --------------------------------------------------------------------------
# 三个选择器
# --------------------------------------------------------------------------


def select_lru(ms: Any, now_ms: float) -> int | None:
    """最近最少使用。走 `MemorySystem` 的惰性失效堆（O(log n)）。"""
    return ms.heap_victim()


def select_lfu(ms: Any, now_ms: float) -> int | None:
    """最不经常使用。同样走堆（`_heap_policy` 决定排序键）。"""
    return ms.heap_victim()


def select_lru_scan(ms: Any, now_ms: float) -> int | None:
    """**朴素**版 LRU：扫一遍池子取 `last_access_step` 最小的。

    ⚠️ 保留它不是怀旧：它是 `heap_victim` 的**对照实现**。
    `invariants.py` 里有一条用例在同一个状态上分别调用两者，断言选出的
    页号相同 —— 堆的惰性失效一旦写错（漏判某一条），读数会**静默**偏
    （淘汰的不是最该淘汰的那个），而所有计数看起来都正常。
    两条独立实现互相钉住，是唯一能让这类错暴露的办法。
    """
    best: int | None = None
    best_key: tuple[int, int] | None = None
    for pid in ms.gpu.iter_pids():
        p = ms.pages.get(pid)
        if p is None or p.ref_count > 0:
            continue
        k = (p.last_access_step, pid)
        if best_key is None or k < best_key:
            best_key = k
            best = pid
    return best


def select_lfu_scan(ms: Any, now_ms: float) -> int | None:
    """**朴素**版 LFU（对照实现，见 `select_lru_scan`）。

    ⚠️ 必须有第二级平局键。只比 `access_count` 时，大量刚出生（计数为 0
    或 1）的页会全部平局，于是「谁被淘汰」取决于**集合迭代顺序** ——
    同一份配置两次运行给出不同产物，而差异看起来像噪声。
    """
    best: int | None = None
    best_key: tuple[int, int, int] | None = None
    for pid in ms.gpu.iter_pids():
        p = ms.pages.get(pid)
        if p is None or p.ref_count > 0:
            continue
        k = (p.access_count, p.last_access_step, pid)
        if best_key is None or k < best_key:
            best_key = k
            best = pid
    return best


def select_opt(ms: Any, now_ms: float) -> int | None:
    """离线最优：淘汰「下一次被用」最晚的页；再也不用的先淘汰。

    平局按页号（确定性）。同样只挑未被引用的页。
    """
    future: FutureUses = ms._future  # 由 `make_selector` 注入
    best: int | None = None
    best_key: tuple[float, int] | None = None
    for pid in ms.gpu.iter_pids():
        p = ms.pages.get(pid)
        if p is None or p.ref_count > 0:
            continue
        k = (future.next_after(p.block_key, now_ms), pid)
        if best_key is None or k > best_key:
            best_key = k
            best = pid
    return best


def make_selector(policy: str, future: FutureUses | None = None) -> VictimFn:
    """策略名 → 牺牲品选择器。

    ⚠️ `opt` 没有 `future` 时**抛异常**，不静默退化成 LRU。静默退化会让
    报告里「opt」那一行其实是 LRU 的读数 —— 一个看不出来的假读数，
    比缺一行危险得多。
    """
    if policy == "lru":
        return select_lru
    if policy == "lfu":
        return select_lfu
    if policy == "opt":
        if future is None:
            raise ValueError("opt 策略需要 FutureUses（它是作弊的，必须看得见未来）")
        return select_opt
    raise ValueError(f"未知的淘汰策略：{policy!r}")


def attach_future(ms: Any, future: FutureUses) -> None:
    """把未来使用表挂到内存系统上（`select_opt` 从这里取）。"""
    ms._future = future  # noqa: SLF001 - 刻意的：只在 opt 路径上用


# --------------------------------------------------------------------------
# 教科书 Belady（精确最优，用来验证 select_opt）
# --------------------------------------------------------------------------


def belady_misses(reference: list[str], capacity: int) -> int:
    """给定整条参考串与容量，算**最少**缺页数。

    这是 Belady 1966 的算法，实现用「下一次出现位置」的堆（惰性失效），
    复杂度 O(n log n) —— 朴素版是 O(n · capacity)，在 22000 条参考串上
    要几十秒，而它会被一条对抗用例反复调用。
    """
    n = len(reference)
    if capacity <= 0:
        return n
    if n == 0:
        return 0
    # 反向扫一遍：每个位置上的键，下一次出现的位置（没有则 n+1）
    nxt = [n + 1] * n
    last: dict[str, int] = {}
    for i in range(n - 1, -1, -1):
        k = reference[i]
        nxt[i] = last.get(k, n + 1)
        last[k] = i

    resident: set[str] = set()
    pos: dict[str, int] = {}
    heap: list[tuple[int, str]] = []
    misses = 0
    for i, k in enumerate(reference):
        if k in resident:
            pos[k] = i
            heapq.heappush(heap, (-nxt[i], k))
            continue
        misses += 1
        if len(resident) < capacity:
            resident.add(k)
            pos[k] = i
            heapq.heappush(heap, (-nxt[i], k))
            continue
        # 惰性弹出：堆顶若不是「当前位置有效的条目」就丢掉
        while heap:
            neg, cand = heap[0]
            if cand not in resident or -neg != nxt[pos[cand]]:
                heapq.heappop(heap)
                continue
            break
        if not heap:  # 理论上不可达
            victim = min(resident)
        else:
            victim = heap[0][1]
            heapq.heappop(heap)
        resident.discard(victim)
        del pos[victim]
        resident.add(k)
        pos[k] = i
        heapq.heappush(heap, (-nxt[i], k))
    return misses


def lru_misses(reference: list[str], capacity: int) -> int:
    """LRU 在**同一条参考串**上的缺页数 —— `belady_misses` 的对照。

    ⚠️ 必须与 `belady_misses` 用同一条串、同一个容量，否则
    `min_opt_gap_blocks`（LRU 比最优多几次缺页）这个读数就是两个
    不同对象的差 —— 它总会是正的，而且正得没有意义。

    ⚠️ 用 `OrderedDict` 而不是手写双向链表：这里只是**参照实现**，
    要的是「没有 bug 的教科书 LRU」，而不是速度。事件模拟里的 LRU
    走的是 `MemorySystem` 的惰性失效堆（另一条独立路径），两者互为对照。
    """
    if capacity <= 0:
        return len(reference)
    resident: OrderedDict[str, None] = OrderedDict()
    misses = 0
    for k in reference:
        if k in resident:
            resident.move_to_end(k)
            continue
        misses += 1
        if len(resident) >= capacity:
            resident.popitem(last=False)
        resident[k] = None
    return misses
