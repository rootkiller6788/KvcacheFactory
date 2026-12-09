"""内存系统：页池 + 页表 + 内容表 + 跨设备的换出/换入。

本项目的核心命题是「**KV Cache 是一个动态内存管理系统**」。所以这一层
刻意照着 OS 虚拟内存来搭：

| OS | 本项目 |
| --- | --- |
| 物理页框 / 页表 | `PageArena` / `PageTable` |
| 缺页 → 分配 | `ensure_slot()` 发现块没挂页 |
| 页替换 | `policies.select_victim()`（LRU / LFU / Belady-OPT） |
| swap 分区 | CPU 侧的 `PageArena` |
| 抖动（thrashing） | 换出后又被换回（`counters["thrash_events"]`） |
| 外部碎片 | `paged=off`：「要 4 个连续页框，池里还有 6 个空的，但都不挨着」 |

⚠️ **安全底线（两条，都不是可调项）**：

1. `ref_count > 0` 的页**绝不许**被回收 / 换出 / 覆盖。正在被引用的 KV
   被回收 ⇒ 那条序列的注意力会读到别人的内容 —— 结果错，而且不报错。
2. 池占用**绝不许**超过容量。超了不会崩，只会让「压力」这个变量失效
   （容量不再是容量，整张消融矩阵的分母就没了）。

两条都由 `invariants.py` 的对抗用例盯着（一条把它们**弄红**，
一条反向对照证明它平时是绿的）。

⚠️ **`ref_count` 与 `refs` 是两套独立维护的记账**。同时存在是刻意的：
只有两者**会**分叉，`ref_count == len(refs)` 才是一条**能红**的判据。
用 `len(refs)` 去赋值 `ref_count` 会让它变成恒真 —— 而恒真的判据与
没有判据在输出里长得一模一样。

⚠️ **`paged=off` 的模型**：入场时按**最长可能长度**预留一段连续页
（`prompt_blocks + max_output_blocks`）—— 这正是 paged attention 之前
那套做法。于是它的代价是两项、且都可测：

- **内部浪费**：预留了但没用到的那截尾巴（`reserved_pages - used_pages`）；
- **外部碎片**：池里总空闲页够、但没有一段**连续**的够长 → 分配失败。

刻意**不**做「增长 + 搬迁（realloc + copy）」：那会引入一个与机制无关的
拷贝代价，而它的参数（增长因子）只能拍脑袋。预留模型只有一个参数，
且它由配置里的 `output_len.max` 唯一确定。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from . import schema as S
from .cache import PrefixCache

GPU = "gpu"
CPU = "cpu"

#: 支持「惰性失效堆」快速路径的策略
HEAP_POLICIES = ("lru", "lfu")


# --------------------------------------------------------------------------
# 页池（一块设备的页号区间 + 占用位图）
# --------------------------------------------------------------------------


class PageArena:
    """一块设备上的页号区间。

    ⚠️ 空闲位图用 `bytearray` 而不是 `set`：连续分配要找**一段**连续空页，
    `bytearray.find(b"\\x00" * n)` 是 C 速度，而在 `set` 上做同样的搜索
    要在 Python 层扫几千个元素 —— 160 格 × 600 请求会把它放大成分钟级。

    ⚠️ 页号是**全局唯一**的：GPU 用 `[0, cap_gpu)`，CPU 用
    `[cap_gpu, cap_gpu + cap_cpu)`。这样「这一页在哪块设备上」可以从
    页号直接算出来（`MemorySystem.device_of`），不需要一张额外的映射表 ——
    而那张表正是换出/换入时最容易忘记同步的东西。
    """

    __slots__ = ("device", "base", "capacity", "_occ", "_used_count", "peak",
                 "n_alloc", "n_free")

    def __init__(self, device: str, base: int, capacity: int) -> None:
        self.device = device
        self.base = int(base)
        self.capacity = max(0, int(capacity))
        self._occ = bytearray(self.capacity)
        #: ⚠️ 只记**计数**，不再维护 pid 集合。位图 `_occ` 已经是
        #: 「哪一页在用」的唯一真源；再存一份集合等于每次分配/释放
        #: 多两次哈希表操作，而 `used` / `free` 只需要一个整数。
        #: 需要逐页遍历的只有选牺牲品（`policies` 的朴素扫描与 `opt`），
        #: 它们直接扫位图 —— 容量只有几百，扫一遍是 C 速度的
        #: `enumerate(bytearray)`，比维护一份集合便宜。
        self._used_count = 0
        self.peak = 0
        self.n_alloc = 0
        self.n_free = 0

    # ---- 只读 ----

    @property
    def used(self) -> int:
        return self._used_count

    @property
    def free(self) -> int:
        return self.capacity - self._used_count

    @property
    def pids(self) -> set[int]:
        return {self.base + i for i, b in enumerate(self._occ) if b}

    def iter_pids(self):
        """迭代在用页号（**按页号升序**）。

        ⚠️ 顺序从「集合迭代顺序」改成「页号升序」是刻意的：集合顺序在
        同一个进程里稳定、**跨进程不保证**；升序是写死的。所有选择器
        本来就有「页号」作为末级平局键，所以选出的牺牲品不变 ——
        但这个生成器现在本身就是确定性的，少了一条隐含约定。
        """
        return (self.base + i for i, b in enumerate(self._occ) if b)

    def is_used(self, pid: int) -> bool:
        i = pid - self.base
        return 0 <= i < self.capacity and self._occ[i] == 1

    def _mark(self, i: int, v: int) -> None:
        self._occ[i] = v
        if v:
            self._used_count += 1
            self.n_alloc += 1
            if self._used_count > self.peak:
                self.peak = self._used_count
        else:
            self._used_count -= 1
            self.n_free += 1

    # ---- 分配 ----

    def alloc_any(self) -> int | None:
        """任意一个空页。**取编号最小的**（确定性：`find` 从左往右）。"""
        i = self._occ.find(0)
        if i < 0:
            return None
        self._mark(i, 1)
        return self.base + i

    def alloc_run(self, n: int) -> list[int] | None:
        """一段**连续**的空页。找不到返回 `None`（**外部碎片**）。"""
        n = int(n)
        if n <= 0:
            return []
        if n > self.capacity:
            return None
        i = self._occ.find(b"\x00" * n)
        if i < 0:
            return None
        for j in range(i, i + n):
            self._mark(j, 1)
        return [self.base + j for j in range(i, i + n)]

    def release(self, pid: int) -> bool:
        """释放一个页号。**已经空闲**时返回 False（不抛 —— 上层要计数）。"""
        i = pid - self.base
        if not (0 <= i < self.capacity) or self._occ[i] == 0:
            return False
        self._mark(i, 0)
        return True

    def longest_free_run(self) -> int:
        """当前最长的连续空闲段长度（外部碎片的读数）。"""
        best = cur = 0
        for b in self._occ:
            cur = 0 if b else cur + 1
            if cur > best:
                best = cur
        return best


# --------------------------------------------------------------------------
# 页表
# --------------------------------------------------------------------------


class PageTable:
    """序列 → 块下标 → 页号。**只记有序列引用的页。**

    ⚠️ 换出只发生在 `ref_count == 0` 的页上 ⇒ 被换出的页**没有任何序列
    指着它** ⇒ 换出时不需要改页表。这条性质不是巧合，是「先解引用、
    后回收」这条顺序的直接结果；它让换出/换入的实现少掉一整类同步 bug
    （改了页号却忘了更新某个序列的页表 ⇒ 那条序列会读到别人的内容）。
    """

    __slots__ = ("rows", "runs")

    def __init__(self) -> None:
        self.rows: dict[int, dict[int, int]] = {}
        #: 非分页模式：序列 → 预留的连续页号列表
        self.runs: dict[int, list[int]] = {}

    def assign(self, sid: int, index: int, pid: int) -> None:
        self.rows.setdefault(sid, {})[int(index)] = int(pid)

    def lookup(self, sid: int, index: int) -> int | None:
        return self.rows.get(sid, {}).get(int(index))

    def set_run(self, sid: int, pids: list[int]) -> None:
        self.runs[int(sid)] = list(pids)

    def run_of(self, sid: int) -> list[int]:
        return self.runs.get(int(sid), [])

    def pop_seq(self, sid: int) -> list[int]:
        """摘掉一条序列的全部登记，返回它涉及的页号（去重、升序）。"""
        out: set[int] = set()
        for pid in self.rows.pop(int(sid), {}).values():
            out.add(pid)
        for pid in self.runs.pop(int(sid), []):
            out.add(pid)
        return sorted(out)

    def n_entries(self) -> int:
        return sum(len(r) for r in self.rows.values())

    def pids(self) -> set[int]:
        out: set[int] = set()
        for row in self.rows.values():
            out.update(row.values())
        for run in self.runs.values():
            out.update(run)
        return out


# --------------------------------------------------------------------------
# 一次块级操作的代价报告
# --------------------------------------------------------------------------


@dataclass(slots=True)
class SlotOutcome:
    """一次 `ensure_slot` 的结果 —— 含**代价**（页数），不含时间。

    ⚠️ 这里只报「搬了几页、怎么搬的」，**不报毫秒**。时间由
    `simulate.CostModel` 统一换算 —— 否则「一页换出要多久」这个假设
    会散落在内存系统里，而报告的口径表再也说不清它是哪来的。
    """

    ok: bool
    #: `new`（真算）/ `held`（本来就有）/ `shared`（直接引用）
    #: / `copied`（命中但拷贝）/ `restored`（从 CPU 换回）
    source: str = "new"
    #: 动作 → 页数。键：`copy` / `offload` / `restore` / `discard`
    moves: dict[str, int] = field(default_factory=dict)
    reason: str = ""

    def add(self, kind: str, n: int = 1) -> None:
        if n:
            self.moves[kind] = self.moves.get(kind, 0) + int(n)

    @property
    def cost_pages(self) -> int:
        return sum(self.moves.values())


# --------------------------------------------------------------------------
# 内存系统
# --------------------------------------------------------------------------


class MemorySystem:
    """GPU 池 + CPU 池 + 内容表 + 页表。**一个机制组合对应一个实例。**"""

    __slots__ = ("mech", "page_tokens", "gpu", "cpu", "pages", "cache",
                 "ptable", "counters", "_rounds", "residency_ms", "_future",
                 "_heap", "_heap_policy", "_cpu_heap")

    def __init__(self, mech: S.Mechanisms, gpu_capacity: int,
                 cpu_capacity: int, page_tokens: int,
                 residency_ms: float) -> None:
        self.mech = mech
        self.page_tokens = int(page_tokens)
        self.gpu = PageArena(GPU, 0, gpu_capacity)
        self.cpu = PageArena(CPU, gpu_capacity, cpu_capacity)
        #: pid → `KVPage`。**只在用的页在这里**（空闲页没有对象）。
        self.pages: dict[int, S.KVPage] = {}
        self.cache = PrefixCache()
        self.ptable = PageTable()
        self.residency_ms = float(residency_ms)
        #: 未来使用表 —— 只有 `evict_policy="opt"` 时被挂上（见 `policies`）。
        self._future = None
        #: 惰性失效的候选堆（见 `heap_victim`）。
        self._heap: list[tuple[int, int, int]] = []
        self._heap_policy = str(mech.evict_policy)
        #: CPU 侧「最老优先」的堆（见 `_cpu_make_room`）。
        self._cpu_heap: list[tuple[float, int]] = []
        #: 换出轮次（按**块键**，不是页号 —— 页号会变）。
        self._rounds: dict[str, int] = {}
        self.counters: dict[str, int] = {
            "offloads": 0, "restores": 0, "evictions": 0, "copies": 0,
            "shared_hits": 0, "prefix_lookups": 0, "prefix_misses": 0,
            #: **块键解析到了一个已有的页**的次数 —— 不分它来自全局内容表
            #: 还是本次入场内部的 `known` 表。它是 `simulate` 侧
            #: `hit_blocks` 的**对照量**：两个计数在两个文件里独立维护，
            #: `metrics` 里 `hit_blocks <= hit_lookups` 因此能红。
            #: ⚠️ 不要拿 `prefix_lookups` 当这个对照量：那只数「查了全局
            #: 内容表几次」，而 beam 组共用一段 prompt 时命中来自 `known`、
            #: **根本不查**内容表 —— 用它当分母必然变红（真的红过）。
            "hit_lookups": 0,
            #: 同一次入场内部的 `known` 表命中（beam 组共用一段 prompt）。
            #: 单列出来是因为它**不是**跨请求的前缀缓存 —— 报告里要说清楚
            #: 「命中有多少是同一请求内的 beam 复用」。
            "hit_lookups_known": 0,
            "cpu_expired": 0, "alloc_failures": 0, "thrash_events": 0,
            "refcount_violations": 0, "release_mismatch": 0,
            "run_overflow": 0, "reserved_pages": 0, "cpu_dropped": 0,
            "roundtrip_checks": 0, "roundtrip_mismatch": 0,
        }

    # ---- 设备 / 页 ----

    def device_of(self, pid: int) -> str:
        return GPU if pid < self.gpu.capacity else CPU

    def arena_of(self, pid: int) -> PageArena:
        return self.gpu if pid < self.gpu.capacity else self.cpu

    def page(self, pid: int) -> S.KVPage | None:
        return self.pages.get(pid)

    def _new_page(self, pid: int, key: str, step: int,
                  offloaded_at_ms: float | None = None,
                  index: bool = True) -> S.KVPage:
        """建一页。

        ⚠️ `index=False` 用于**马上就要被 `acquire` 的分配路径**：那种页
        在建立的下一条语句就会变成 `ref_count > 0`，此刻压进候选堆的条目
        只会立刻作废（`heap_victim` 见到它会弹掉）。分配时少压一条，
        堆就少一次「压进去又弹出来」——在 160 格 × 几万次分配上，
        这是本模块最贵的一处常数。（该页 `release` 到 0 时会**重新**入堆，
        所以「每一页可淘汰时堆里必有它的条目」这条性质不变。）
        """
        p = S.KVPage(pid=pid, location=self.device_of(pid), block_key=key)
        p.born_step = int(step)
        p.last_access_step = int(step)
        p.offloaded_at_ms = offloaded_at_ms
        self.pages[pid] = p
        if index:
            self._push(p)
        return p

    # ---- 牺牲品：惰性失效堆 ----

    def _key_of(self, p: S.KVPage) -> tuple[int, int]:
        """候选堆的排序键（**最小**的那个先被淘汰）。"""
        if self._heap_policy == "lfu":
            return (p.access_count, p.last_access_step)
        return (p.last_access_step, 0)

    def _push(self, p: S.KVPage) -> None:
        """把一页压进候选堆。**只有真正可淘汰的页才进堆。**

        ⚠️ `ref_count > 0` 的页**不压**。这是一种「只索引候选」的写法：
        页被引用期间无论 `acquire` / `touch` 多少次，都不产生堆条目；
        `release` 到 0 时压一条**当前状态**的条目。于是堆里基本只剩
        有效候选，`heap_victim` 的惰性弹出从「常态」变成「兜底」。
        曾经的写法每次 `acquire` / `touch` 都压一条，profile 里
        `_push` 被调用 2000 万次、`heap_victim` 弹出 1500 万条作废条目 ——
        绝大多数条目在压进去的同一刻就已经不是候选了。
        """
        if (p.ref_count > 0 or p.location != GPU
                or self._heap_policy not in HEAP_POLICIES):
            return
        a, b = self._key_of(p)
        heapq.heappush(self._heap, (a, b, p.pid))

    def heap_victim(self) -> int | None:
        """从候选堆里取一个可淘汰的 GPU 页。**O(log n)**。

        ⚠️ 为什么要堆：朴素做法每次淘汰都扫一遍整个池子（容量几百），
        而前缀缓存开着时**每一次分配都要淘汰**（池子永远被缓存占满）。
        160 格 × 几万次淘汰 × 几百次扫描 = 分钟级。堆把这一次变成 log n。

        ⚠️ 惰性失效的三条判据，缺一条都会选到错的页：

        1. **页还在，且在 GPU 上**（换出 / 换入会换页号，旧条目作废）；
        2. **键与页当前状态一致**（被 touch 过 ⇒ 旧条目的次序已经不对）；
        3. **`ref_count == 0`**（安全底线 1）。

        第 3 条命中时会把条目**弹掉**而不是留着 —— 因为留着会让循环卡在
        同一个被引用的页上。该页在 `release` 到 0 时会被重新压入，
        所以「每一页可淘汰时堆里必有它的条目」这条性质仍然成立。
        """
        heap = self._heap
        while heap:
            a, b, pid = heap[0]
            p = self.pages.get(pid)
            if p is None or p.location != GPU:
                heapq.heappop(heap)
                continue
            if self._key_of(p) != (a, b):
                heapq.heappop(heap)
                continue
            if p.ref_count > 0:
                heapq.heappop(heap)
                continue
            return pid
        return None

    def _drop_page(self, pid: int) -> bool:
        """回收一页。⚠️ **被引用的页不许走到这里**（安全底线 1）。"""
        p = self.pages.get(pid)
        if p is None:
            return False
        if p.ref_count > 0:
            self.counters["refcount_violations"] += 1
            return False
        self.arena_of(pid).release(pid)
        self.cache.drop(pid)
        del self.pages[pid]
        return True

    # ---- 引用计数（`ref_count` 与 `refs` **独立**维护） ----

    def acquire(self, pid: int, sid: int, step: int) -> None:
        p = self.pages[pid]
        p.ref_count += 1
        p.refs.add(int(sid))
        p.last_access_step = int(step)
        p.access_count += 1
        #: ⚠️ 这里**不压堆**：刚 acquire 的页 `ref_count > 0`，不是候选。
        #: 它 `release` 到 0 时会被压入 —— 见 `_push`。
        #: 堆里若还有它上一次空闲时的条目，`heap_victim` 会因键/引用计数
        #: 对不上把它弹掉（那是兜底路径，不是常态）。

    def release(self, pid: int, sid: int) -> int:
        p = self.pages.get(pid)
        if p is None:
            self.counters["release_mismatch"] += 1
            return 0
        if int(sid) not in p.refs:
            # 不该发生：释放一条没引用它的序列。计数而不是抛 ——
            # 报告里要的是「发生了多少次」，不是「崩在哪」。
            self.counters["release_mismatch"] += 1
            return p.ref_count
        p.refs.discard(int(sid))
        p.ref_count -= 1
        if p.ref_count == 0:
            # 刚刚变得可淘汰 —— 压一条**当前状态**的条目。
            # 没有这一条，「候选堆里一定有每一页的条目」就不成立：
            # 之前那条同键的条目会在 `heap_victim` 里因为 ref_count>0
            # 被弹掉（那是刻意的，见那里的注释）。
            self._push(p)
        return p.ref_count

    def touch(self, pid: int, step: int) -> None:
        p = self.pages.get(pid)
        if p is not None:
            p.last_access_step = int(step)
            p.access_count += 1
            #: 只有**当前空闲**的页需要刷新堆条目；被引用的页不是候选，
            #: 它的条目（若有）会在 `heap_victim` 里被弹掉。
            if p.ref_count == 0:
                self._push(p)

    # ---- 内容表 ----

    def _find_cached(self, key: str, now_ms: float,
                     count: bool = True) -> int | None:
        """查内容表。`prefix=off` 时**永远**返回 None（连查都不查）。

        `count=False` 用于**试探性**查询（`peek`）：试探不是一次真正的
        查找，把它计进命中率会让「命中率」这个读数混进与它无关的东西 ——
        而混合后的数看起来仍然像一个命中率。
        """
        if not self.mech.prefix or not key:
            return None
        pid = self.cache.get(key)
        if pid is None:
            if count:
                self.counters["prefix_misses"] += 1
            return None
        p = self.pages.get(pid)
        if p is None:
            # 索引与页对象分叉 —— 修掉并当未命中（计数在 audit 里报）
            self.cache.drop(pid)
            if count:
                self.counters["prefix_misses"] += 1
            return None
        if p.location == CPU and self._expired(p, now_ms):
            # ⚠️ CPU 侧的驻留是有上限的。没有这一条，CPU 池会变成
            #    「无限缓存」，offload 就永远不用付「内容没了」的代价 ——
            #    于是它会显得比真实情况好。
            self.counters["cpu_expired"] += 1
            self._drop_page(pid)
            if count:
                self.counters["prefix_misses"] += 1
            return None
        if count:
            self.counters["prefix_lookups"] += 1
        return pid

    def _expired(self, p: S.KVPage, now_ms: float) -> bool:
        if p.offloaded_at_ms is None:
            return False
        return (now_ms - p.offloaded_at_ms) > self.residency_ms

    def mark_computed(self, sid: int, index: int, key: str) -> None:
        """一个块**算完了** —— 这时才允许进内容表。

        ⚠️ 索引必须发生在算完之后。提前索引会让「还没算的 token」被当成
        已算：一条不会报错、只会让**结果错**的洞（比崩溃危险得多）。
        """
        if not self.mech.prefix or not key:
            return
        pid = self.ptable.lookup(sid, index)
        if pid is None:
            return
        p = self.pages.get(pid)
        if p is None:
            return
        #: ⚠️ 已经用**同一个键**索引过的页直接返回。命中块在
        #: `try_admit` 里已经索引过一次，阶段 C 的「prompt 全部算完」
        #: 还会再走一遍 —— `cache.key_of` 是一次 dict 查，`cache.add`
        #: 则要做 setdefault + set.add + 反向表赋值。重复索引是幂等的，
        #: 但一轮运行里它是百万次级别。
        if self.cache.key_of(pid) == key:
            return
        p.block_key = key
        self.cache.add(key, pid)

    def peek(self, key: str, now_ms: float) -> bool:
        """**只看不占**：这个块的内容现在还在吗？

        用途是「被抢占的序列重新入场时，它的哪些块还能捞回来」。
        ⚠️ 不能拿 `ensure_slot` 代替它：`ensure_slot` 在未命中时会**分配**
        一页（把「捞回来」变成「先占一页再说」），于是「恢复了几块」这个
        读数会恒等于「它本来有几块」—— 一个恒真的判据。
        """
        return self._find_cached(key, now_ms, count=False) is not None

    # ---- 换出 / 换入 ----

    def _cpu_make_room(self, out: SlotOutcome) -> bool:
        """CPU 池满了 —— 丢掉**最老的**一页（swap 也要空间）。

        ⚠️ `eviction=off` 时这里**什么都不丢**：那个开关的含义是
        「任何一份内容都不许被丢弃」，而 swap 区自己也需要置换 ——
        允许它丢就等于绕过了那条开关（一个只在压力最大时才出现的旁路，
        最难被发现）。CPU 池满 ⇒ 换出失败 ⇒ 回到 GPU 侧处理。

        ⚠️ 用**堆**找最老的一页，不是扫一遍。默认配置下 CPU 池（4096 页）
        会被换出填满，于是这条分支在**每次回收**时都要走 —— 扫一遍是
        O(4096)，几万次回收就是几十秒（实测 profile：这一处占了
        34.6 / 43.6 秒）。惰性失效的三条判据与 `heap_victim` 同源：
        页还在、在 CPU 上、时间戳对得上。

        ⚠️ 这条分支每次都会触发，但「丢的是**最老**的那个」这一条
        **没法**从计数上看出来 —— 所以 `invariants.py` 里有一条对抗用例
        专门造一个小 CPU 池，断言丢掉的确实是 `offloaded_at_ms` 最小的那一页。
        一条「随便丢一个」的实现会让所有计数看起来完全正常。
        """
        if self.cpu.free > 0:
            return True
        if not self.mech.eviction:
            return False
        while self._cpu_heap:
            ts, pid = self._cpu_heap[0]
            p = self.pages.get(pid)
            if p is None or p.location != CPU or p.offloaded_at_ms != ts:
                heapq.heappop(self._cpu_heap)
                continue
            if p.ref_count > 0:
                heapq.heappop(self._cpu_heap)
                continue
            heapq.heappop(self._cpu_heap)
            self.counters["cpu_dropped"] += 1
            out.add("discard", 1)
            self._drop_page(pid)
            return self.cpu.free > 0
        return False

    def _reclaim(self, pid: int, now_ms: float, out: SlotOutcome) -> str:
        """回收一页：能换出就换出，否则丢弃。返回动作名。

        ⚠️ **`eviction` 与 `offload` 是两个独立开关，语义必须分开**：

        | 开关 | 打开时的含义 |
        | --- | --- |
        | `offload` | 牺牲品**搬到 CPU**（内容保留，代价是一次搬运） |
        | `eviction` | 牺牲品**直接丢弃**（内容没了，代价是下次重算） |

        「只要回收」= `offload or eviction`。于是 `offload=on, eviction=off`
        是一个**真设计**（只换出、从不丢弃），而 `eviction=on, offload=off`
        是另一个（只丢弃）。两个都关 = 不回收，分配失败只能靠**抢占**解决。

        ⚠️ 曾经把 `offload` 写成 `eviction` 的附属（「不淘汰就没有换出」），
        那会让「单独打开 `offload`」这一格与「全关」一模一样 —— 于是
        `offload` 在加一法里显示为**零效应**，看起来像「这个机制没用」，
        而实际原因是它被另一条开关挡住了。这是消融矩阵最容易出的假读数。
        """
        p = self.pages.get(pid)
        if p is None:
            return "none"
        if p.ref_count > 0:
            # 安全底线 1：被引用的页**不许**回收。走到这里说明调用方的
            # 选择器漏了过滤 —— 计数（而不是静默回收）让它在报告里可见。
            self.counters["refcount_violations"] += 1
            return "none"
        key = p.block_key
        if self.mech.offload and key and self._cpu_make_room(out):
            cpid = self.cpu.alloc_any()
            if cpid is not None:
                np = self._new_page(cpid, key, p.born_step,
                                    offloaded_at_ms=now_ms)
                np.last_access_step = p.last_access_step
                np.access_count = p.access_count
                self.cache.move(pid, cpid)
                self.gpu.release(pid)
                del self.pages[pid]
                heapq.heappush(self._cpu_heap, (now_ms, cpid))
                self.counters["offloads"] += 1
                n = self._rounds.get(key, 0) + 1
                self._rounds[key] = n
                if n >= 2:
                    # 同一个块被换出第二次 ⇒ 抖动（换回来又换出去）
                    self.counters["thrash_events"] += 1
                out.add("offload", 1)
                return "offload"
        if not self.mech.eviction:
            return "none"
        self.counters["evictions"] += 1
        out.add("discard", 1)
        self._drop_page(pid)
        return "discard"

    def _bring_to_gpu(self, pid: int, now_ms: float, step: int,
                      victim_fn, out: SlotOutcome) -> int | None:
        """把一个（可能）在 CPU 上的页弄回 GPU。已经在 GPU 上就原样返回。"""
        p = self.pages.get(pid)
        if p is None:
            return None
        if p.location == GPU:
            return pid
        key = p.block_key
        npid = self._alloc_gpu(key, step, now_ms, victim_fn, out)
        if npid is None:
            return None
        # 搬内容：索引跟着页号走
        self.cache.move(pid, npid)
        np = self.pages[npid]
        np.last_access_step = p.last_access_step
        np.access_count = p.access_count
        np.offloaded_at_ms = None
        # ⚠️ 往返一致性判据：换出→换入之后，这一页的**内容键**必须一模一样。
        #    本项目不存真实字节（数字孪生），所以「内容一致」能检查到的
        #    就是块键 —— 这条口径必须写在报告里，不能让读者以为我们比对过比特。
        self.counters["roundtrip_checks"] += 1
        if np.block_key != key:
            self.counters["roundtrip_mismatch"] += 1
        self.cpu.release(pid)
        del self.pages[pid]
        self.counters["restores"] += 1
        out.add("restore", 1)
        return npid

    # ---- 分配 ----

    def _alloc_gpu(self, key: str, step: int, now_ms: float,
                   victim_fn, out: SlotOutcome) -> int | None:
        """要一个 GPU 页：先直接要，要不到就淘汰，再要不到就返回 None。

        ⚠️ 返回 `None` 是**正常路径**，不是异常：它意味着「池里全是
        正在被引用的页」。上层据此触发**抢占**（收回某条序列的页）。
        把这里写成抛异常，抢占这条路就永远走不到 —— 而「抢占发生过」
        是验收标准里的一条。
        """
        pid = self.gpu.alloc_any()
        if pid is not None:
            self._new_page(pid, key, step, index=False)
            return pid
        self.counters["alloc_failures"] += 1
        if not self._reclaim_enabled():
            return None
        guard = 0
        while True:
            guard += 1
            if guard > self.gpu.capacity + 8:
                return None
            victim = victim_fn(self, now_ms)
            if victim is None:
                return None
            if self._reclaim(victim, now_ms, out) == "none":
                return None
            pid = self.gpu.alloc_any()
            if pid is not None:
                self._new_page(pid, key, step, index=False)
                return pid

    def _reclaim_enabled(self) -> bool:
        """只要**回收**这条路是通的（换出或丢弃），就允许去找牺牲品。"""
        return bool(self.mech.eviction or self.mech.offload)

    def _alloc_run(self, n: int, step: int, now_ms: float,
                   victim_fn, out: SlotOutcome) -> list[int] | None:
        """要一段连续 GPU 页（`paged=off`）。"""
        run = self.gpu.alloc_run(n)
        if run is not None:
            for pid in run:
                # 这些页马上会被 `reserve_sequence` 全部 acquire ⇒ 不是候选。
                self._new_page(pid, "", step, index=False)
            return run
        self.counters["alloc_failures"] += 1
        if not self._reclaim_enabled():
            return None
        guard = 0
        while True:
            guard += 1
            if guard > self.gpu.capacity + 8:
                return None
            victim = victim_fn(self, now_ms)
            if victim is None:
                return None
            if self._reclaim(victim, now_ms, out) == "none":
                return None
            run = self.gpu.alloc_run(n)
            if run is not None:
                for pid in run:
                    self._new_page(pid, "", step, index=False)
                return run

    # ---- 序列级 ----

    def reserve_sequence(self, seq: S.Sequence, need: int, step: int,
                         now_ms: float, victim_fn) -> SlotOutcome:
        """入场预留。

        - `paged=on`：什么都不做（块按需分配）。
        - `paged=off`：要一段 `need` 页的**连续**区间。要不到就是
          **外部碎片**（`reason="fragmented"`）—— 池里空闲页可能比
          `need` 还多，但它们不挨着。
        """
        out = SlotOutcome(True)
        if self.mech.paged:
            return out
        run = self._alloc_run(need, step, now_ms, victim_fn, out)
        if run is None:
            out.ok = False
            out.reason = "fragmented"
            return out
        self.ptable.set_run(seq.sid, run)
        for pid in run:
            self.acquire(pid, seq.sid, step)
        self.counters["reserved_pages"] += len(run)
        return out

    def ensure_slot(self, seq: S.Sequence, index: int, key: str, step: int,
                    now_ms: float, victim_fn,
                    known: dict[str, int] | None = None) -> SlotOutcome:
        """确保序列的第 `index` 块有一个（可写的）页。

        ⚠️ `known` 是**本次入场内部**的已知内容表：块键 → 页号。
        它存在的唯一理由是 **beam 组**。

        beam 组的一个请求有 k 条序列，它们的 prompt 块键**完全相同**
        （`beam#{rid}#i`），而真实引擎里这段 prompt 只 prefill 一次。
        但本项目的 `mark_computed`（把块放进内容表）只发生在
        **算完之后** —— 而「算完」是在 `advance_step` 的阶段 C。
        于是第 1 条 beam 入场时，第 0 条 beam 的块还**不在**内容表里，
        第 1 条只能当成全新块再分配一份。

        后果是：注入的 `beam_group_frac = 0.25` 这个已知量**完全测不回来**。
        实测把容量开到 20000 页（零压力、600/600 完成、零淘汰）时
        `shared_hit_rate` 仍然只有 0.305，而按注入量算应当在 0.75 上下 ——
        一个「机制没有收益」的假象，而且它**只在超配下才看得出来**
        （有压力时会被别的效应盖住）。

        刻意**不**用「提前调用 `mark_computed`」来修：那会把**还没算**的块
        放进全局内容表，于是别的请求（或同一步里被抢占后重新入场的请求）
        可以命中一份从未算过的内容。`known` 的作用域是**一次入场调用**，
        出不了 `try_admit`，所以没有这个洞。
        """
        sid = seq.sid
        held = self.ptable.lookup(sid, index)
        if held is not None:
            self.touch(held, step)
            return SlotOutcome(True, source="held")
        if self.mech.paged:
            return self._ensure_paged(seq, index, key, step, now_ms,
                                      victim_fn, known)
        return self._ensure_contiguous(seq, index, key, step, now_ms,
                                       victim_fn, known)

    def _known_pid(self, key: str,
                   known: dict[str, int] | None) -> int | None:
        """本次入场里已经拿到的页（`known`）优先于全局内容表。

        ⚠️ **`known` 只在 `prefix=on` 时生效** —— 这条门控是实测加上的。

        `known` 本质上是**作用域收缩到一次入场**的前缀缓存（同一段 prompt
        的 KV 只算一次）。而「要不要复用已算过的内容」是 `prefix` 这个开关
        的语义；`sharing` 只管「复用的时候是**共享同一份页**，还是
        **拷一份私有的**」。不这样门控的话，`prefix=off` 的格子里仍然会有
        一万多次命中（beam 组的 prompt 共享走 `known` 这条路，**绕过了**
        这个开关），于是 `no_hits_without_prefix` 变红 ——
        而「关掉前缀缓存」这句话在读数上就不再成立。

        口径写清楚：`prefix` = **内容复用**（跨请求的共享前缀组 +
        同一请求内 beam 组的 prompt）；`sharing` = 复用时不拷字节。
        把 beam 组的复用划给 `sharing` 也是说得通的（设计稿里那句
        「`sharing` 应当把 beam 组的 KV 字节降到 ~1/k」），但那样
        `prefix=off` 就不再意味着「没有任何复用」，两个开关的语义会重叠。
        消融矩阵要的是**互斥且各自可判**的开关，所以划给 `prefix`。
        """
        if not self.mech.prefix:
            return None
        if known:
            pid = known.get(key)
            if pid is not None and pid in self.pages:
                return pid
        return None

    def _ensure_paged(self, seq: S.Sequence, index: int, key: str, step: int,
                      now_ms: float, victim_fn,
                      known: dict[str, int] | None = None) -> SlotOutcome:
        out = SlotOutcome(True)
        src = self._known_pid(key, known)
        from_known = src is not None
        if src is None:
            src = self._find_cached(key, now_ms)
        if src is not None:
            # 解析到了一个已有的页 —— 无论它来自 `known` 还是内容表。
            # 这一步与 `simulate` 侧按 `source` 分类的 `hit_blocks` 是
            # **两个独立的计数**，对账见 `metrics._checks["hits_within_lookups"]`。
            self.counters["hit_lookups"] += 1
            if from_known:
                self.counters["hit_lookups_known"] += 1
        if src is not None and self.mech.sharing:
            pid = self._bring_to_gpu(src, now_ms, step, victim_fn, out)
            if pid is None:
                out.ok = False
                out.reason = "no_page"
                return out
            self.acquire(pid, seq.sid, step)
            self.ptable.assign(seq.sid, index, pid)
            self.counters["shared_hits"] += 1
            out.source = "restored" if out.moves.get("restore") else "shared"
            return out
        pid = self._alloc_gpu(key, step, now_ms, victim_fn, out)
        if pid is None:
            out.ok = False
            out.reason = "no_page"
            return out
        if src is not None:
            # 命中但 `sharing=off`：**算力省了，字节没省** —— 拷一份私有的。
            # 这正是「省在哪」与「总共省多少」必须分开量的那处。
            self.counters["copies"] += 1
            out.add("copy", 1)
            out.source = "copied"
        else:
            out.source = "new"
        self.acquire(pid, seq.sid, step)
        self.ptable.assign(seq.sid, index, pid)
        return out

    def _ensure_contiguous(self, seq: S.Sequence, index: int, key: str,
                           step: int, now_ms: float,
                           victim_fn,
                           known: dict[str, int] | None = None) -> SlotOutcome:
        out = SlotOutcome(True)
        run = self.ptable.run_of(seq.sid)
        if index >= len(run):
            # 预留按「最长可能长度」算，所以这条分支只在配置被改坏时触发
            # （比如 `output_len.max` 调大了而预留用的还是旧值）。
            self.counters["run_overflow"] += 1
            return SlotOutcome(False, reason="run_overflow")
        pid = run[index]
        self.ptable.assign(seq.sid, index, pid)
        p = self.pages.get(pid)
        if p is None:
            self.counters["run_overflow"] += 1
            return SlotOutcome(False, reason="run_overflow")
        # ⚠️ 连续模式**不能**引用别人的页（那会让本段不再是连续区间），
        #    所以命中只能拷贝。这是非分页设计的一个直接后果，不是实现取舍。
        src = self._known_pid(key, known)
        from_known = src is not None
        if src is None:
            src = self._find_cached(key, now_ms)
        if src is not None:
            self.counters["hit_lookups"] += 1
            if from_known:
                self.counters["hit_lookups_known"] += 1
            self.counters["copies"] += 1
            out.add("copy", 1)
            out.source = "copied"
        else:
            out.source = "new"
        self.touch(pid, step)
        return out

    def release_sequence(self, seq: S.Sequence) -> int:
        """序列结束 / 被抢占：解引用它登记的每一页。

        返回**真正被回收**的页数。`prefix=on` 且分页模式下，**已经算完并
        进了内容表**的页会留在池里当缓存（这正是前缀缓存要付的容量代价：
        命中率与可用容量是同一枚硬币的两面）。

        ⚠️ 判据是「**在内容表里**」而不是「`block_key` 非空」。分配时就
        带上块键的页（还没算完）如果被留下来，会变成一堆**孤儿页**：
        占了容量、没有任何序列引用、也永远查不到 —— 池子缓慢漏水，
        而所有读数看起来都正常。
        """
        freed = 0
        for pid in self.ptable.pop_seq(seq.sid):
            if pid not in self.pages:
                continue
            self.release(pid, seq.sid)
            p = self.pages[pid]
            if p.ref_count > 0:
                continue
            if (self.mech.prefix and self.mech.paged and p.block_key
                    and self.cache.key_of(pid) is not None):
                continue
            if self._drop_page(pid):
                freed += 1
        return freed

    # ---- 读数 ----

    def snapshot(self) -> dict[str, int]:
        d = dict(self.counters)
        d.update({
            "gpu_used": self.gpu.used,
            "gpu_peak": self.gpu.peak,
            "gpu_capacity": self.gpu.capacity,
            "gpu_free": self.gpu.free,
            "gpu_longest_free_run": self.gpu.longest_free_run(),
            "cpu_used": self.cpu.used,
            "cpu_peak": self.cpu.peak,
            "cpu_capacity": self.cpu.capacity,
            "cached_blocks": len(self.cache),
            "page_table_entries": self.ptable.n_entries(),
            # 页记账的**总量**：`alloc - release == used` 是一条守恒律，
            # 少了这两个数就没法从产物里核它（只能靠读代码相信）。
            "gpu_alloc_total": self.gpu.n_alloc,
            "gpu_release_total": self.gpu.n_free,
            "cpu_alloc_total": self.cpu.n_alloc,
            "cpu_release_total": self.cpu.n_free,
        })
        return d

    def audit(self) -> list[str]:
        """全部守恒律。返回问题列表（空 = 一致）。

        这是「一条从不触发的保险丝与没有保险丝无法区分」的机器化：
        每一条都能被一个具体的错**弄红**，`invariants.py` 里逐条有反例。
        """
        problems: list[str] = []

        # 1. 占用不超容量
        for arena in (self.gpu, self.cpu):
            if arena.used > arena.capacity:
                problems.append(
                    f"{arena.device} 占用 {arena.used} > 容量 {arena.capacity}")

        # 2. 页对象与位图一一对应
        for pid, p in self.pages.items():
            if not self.arena_of(pid).is_used(pid):
                problems.append(f"页 {pid} 有对象但位图说它是空闲的")
            if p.location != self.device_of(pid):
                problems.append(
                    f"页 {pid} 的 location={p.location} 与页号推出的设备不符")
        for arena in (self.gpu, self.cpu):
            for pid in arena.iter_pids():
                if pid not in self.pages:
                    problems.append(f"{arena.device} 位图说 {pid} 在用，但没有页对象")

        # 3. ref_count 与 refs 独立记账必须一致
        #: ⚠️ 不排序：自检的**唯一**消费者是「问题列表是否为空」与
        #: `len()`（`metrics._checks` / 报告）。排序只会让每一格多付
        #: O(n log n)，而格数 × 页数是十几万次比较，换不来任何可读性。
        for pid, p in self.pages.items():
            if p.ref_count != len(p.refs):
                problems.append(
                    f"页 {pid}: ref_count={p.ref_count} != len(refs)={len(p.refs)}")
            if p.ref_count < 0:
                problems.append(f"页 {pid}: ref_count 为负（{p.ref_count}）")

        # 4. 内容表两张索引互为逆映射
        problems.extend(self.cache.audit())

        # 5. 内容表里的页必须存在，且内容键与页上的键一致
        for key, bucket in self.cache.key_items():
            for pid in bucket:
                p = self.pages.get(pid)
                if p is None:
                    problems.append(f"内容表键 {key!r} 指向不存在的页 {pid}")
                elif p.block_key != key:
                    problems.append(
                        f"页 {pid} 在内容表里键为 {key!r}，但页上写的是 {p.block_key!r}")

        # 6. 页表里的页必须存在
        for sid, row in self.ptable.rows.items():
            for index, pid in row.items():
                if pid not in self.pages:
                    problems.append(f"序列 {sid} 的块 {index} 指向不存在的页 {pid}")
                elif int(sid) not in self.pages[pid].refs:
                    problems.append(
                        f"序列 {sid} 的块 {index} 挂着页 {pid}，但该页没有引用它")
        for sid, run in self.ptable.runs.items():
            for pid in run:
                if pid not in self.pages:
                    problems.append(f"序列 {sid} 的连续预留里有不存在的页 {pid}")

        return problems
