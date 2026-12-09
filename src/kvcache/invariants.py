"""核对层·第一层：**对抗用例**（阈值写代码里，不可调）。

本项目的测试策略是「**只做运行时核对（两层）**」，这是其中一层：

| 层 | 在哪 | 阈值 | 性质 |
| --- | --- | --- | --- |
| 门槛 | `acceptance.py` | 写**配置**里，可调 | 「达标了没有」 |
| 对抗用例 | 本模块 | 写**代码**里，不可调 | 「这条判据还能不能红」 |

两层缺一不可。只有门槛时，一条恒真的判据会一直是绿的，而绿的判据
与没有判据在产物里长得一模一样。只有对抗用例时，没人知道「达标」是多少。

**本模块的写法**：每条用例是一个三元组 `(good, broken, probe)`。

- `good()` 造一个**正确**的被测对象；
- `broken()` 造一个**故意弄坏**的同类对象；
- `probe(x)` 是判据本身。

于是「这条判据能不能红」不是一句声明，而是一次**运行**：
`probe(good())` 必须为真，`probe(broken())` 必须为假。
两者同时成立，这条判据才是有信息量的。

⚠️ **反向对照（`self_test` 的最后一条）**：一条「改不坏」的用例
（`broken()` 与 `good()` 造出同一个东西）必须被这条元判据抓出来。
没有它，「所有用例都能红」这句话无法证伪 —— 而一个把
`broken` 写错成 `good` 的用例，看起来完全正常。

⚠️ 这些用例**不进** `acceptance`。门槛是「本项目的读数达标了没有」，
对抗用例是「本项目的判据本身还站得住吗」。把后者写进门槛，
就等于用一把可能已经坏掉的尺子量自己。
"""

from __future__ import annotations

import copy
import heapq
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable

from . import acceptance as ACC
from . import config as C
from . import emit as E
from . import memory as MEM
from . import metrics as MET
from . import model as M
from . import policies as P
from . import schema as S
from . import simulate as SIM
from . import workload as W

# --------------------------------------------------------------------------
# 用例的形状
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    name: str
    #: 这条判据断言什么（一句话）
    claim: str
    #: 它盯着什么错 —— **没有它会怎样**。这一栏是给未来的自己看的。
    why: str
    #: 正确实现的工厂
    good: Callable[[], Any]
    #: 故意弄坏的实现的工厂
    broken: Callable[[], Any]
    #: 判据本身：`x -> (通过?, 说明)`
    probe: Callable[[Any], tuple[bool, str]]


# --------------------------------------------------------------------------
# 小负载（用例要跑得快）
# --------------------------------------------------------------------------


def _tiny_cfg(n: int = 60) -> dict[str, Any]:
    return C.deep_merge(C.load_config(), {"workload": {"n_requests": int(n)}})


def _mech(**over: Any) -> S.Mechanisms:
    base = {"page_tokens": 16}
    base.update(over)
    return S.Mechanisms(**base)


# --------------------------------------------------------------------------
# 坏的实现（每条都对应一类真实的错）
# --------------------------------------------------------------------------


class _LeakyArena(MEM.PageArena):
    """`release` 忘了记 `n_free` —— 「分配 - 释放 == 在用」这条守恒律会红。"""

    __slots__ = ()

    def release(self, pid: int) -> bool:
        i = pid - self.base
        if not (0 <= i < self.capacity) or self._occ[i] == 0:
            return False
        self._occ[i] = 0
        #: 与 `PageArena._mark(0)` 的差别只有「忘了记 `n_free`」这一项。
        self._used_count -= 1
        return True


class _BlindArena(MEM.PageArena):
    """`longest_free_run` 返回容量 —— 外部碎片永远是 0。"""

    __slots__ = ()

    def longest_free_run(self) -> int:
        return self.capacity


class _ScatterArena(MEM.PageArena):
    """`alloc_run` 用 `alloc_any` 凑数 —— 返回的「一段」其实不连续。"""

    __slots__ = ()

    def alloc_run(self, n: int) -> list[int] | None:
        n = int(n)
        if n <= 0:
            return []
        got: list[int] = []
        for _ in range(n):
            p = self.alloc_any()
            if p is None:
                for q in got:
                    self.release(q)
                return None
            got.append(p)
        return got


class _ReservedArena(MEM.PageArena):
    """`alloc_any` 在还剩一页时就报满 —— 容量差一页，静默地少用一格。"""

    __slots__ = ()

    def alloc_any(self) -> int | None:
        if self.free <= 1:
            return None
        return super().alloc_any()


class _SloppyMS(MEM.MemorySystem):
    """`acquire` 忘了 `refs.add` —— `ref_count == len(refs)` 会红。"""

    __slots__ = ()

    def acquire(self, pid: int, sid: int, step: int) -> None:
        p = self.pages[pid]
        p.ref_count += 1
        p.last_access_step = int(step)
        p.access_count += 1
        self._push(p)


class _RecklessMS(MEM.MemorySystem):
    """牺牲品选择**不看 `ref_count`** —— 正在被引用的 KV 会被回收（安全底线 1）。"""

    __slots__ = ()

    def heap_victim(self) -> int | None:
        for _, _, pid in self._heap:
            if pid in self.pages:
                return pid
        return None


class _StaleMS(MEM.MemorySystem):
    """惰性失效**漏判「键与页当前状态一致」** —— 会选到一条已经作废的旧条目。

    这是惰性失效堆最容易出的错，而且它**不报错**：选出来的仍然是一个
    合法的页号，只是不是最该淘汰的那一个。所有计数看起来都正常。
    """

    __slots__ = ()

    def heap_victim(self) -> int | None:
        heap = self._heap
        while heap:
            a, b, pid = heap[0]
            p = self.pages.get(pid)
            if p is None or p.location != MEM.GPU:
                heapq.heappop(heap)
                continue
            if p.ref_count > 0:
                heapq.heappop(heap)
                continue
            return pid
        return None


class _NewestFirstMS(MEM.MemorySystem):
    """CPU 池满时丢**最新**的一页 —— swap 变成了「丢刚存进去的」。"""

    __slots__ = ()

    def _cpu_make_room(self, out: MEM.SlotOutcome) -> bool:
        if self.cpu.free > 0:
            return True
        if not self.mech.eviction:
            return False
        cands = [pid for pid in self.cpu.iter_pids()
                 if pid in self.pages and self.pages[pid].ref_count == 0]
        if not cands:
            return False
        newest = max(cands, key=lambda p: (self.pages[p].offloaded_at_ms or 0.0, p))
        self.counters["cpu_dropped"] += 1
        out.add("discard", 1)
        self._drop_page(newest)
        return self.cpu.free > 0


class _CpuLeakyMS(MEM.MemorySystem):
    """`eviction=off` 时仍然丢 CPU 页 —— 绕过「任何内容都不许丢弃」这条开关。"""

    __slots__ = ()

    def _cpu_make_room(self, out: MEM.SlotOutcome) -> bool:
        if self.cpu.free > 0:
            return True
        while self._cpu_heap:
            ts, pid = self._cpu_heap[0]
            p = self.pages.get(pid)
            if p is None or p.location != MEM.CPU or p.offloaded_at_ms != ts:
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


class _OrphanMS(MEM.MemorySystem):
    """`release_sequence` 不摘页表登记 —— 孤儿页表，池子缓慢漏水。

    ⚠️ 这正是本会话真踩过的一个坑：`running` 空了，`ptable` 还剩 4 条序列
    占着 176 页。所有计数都正常，只有「收尾时页表必须清空」这条判据会红。
    """

    __slots__ = ()

    def release_sequence(self, seq: S.Sequence) -> int:
        freed = 0
        for pid in self.ptable.pids():
            if pid not in self.pages:
                continue
            self.release(pid, seq.sid)
            p = self.pages[pid]
            if p.ref_count > 0:
                continue
            if self._drop_page(pid):
                freed += 1
        return freed


class _RenamingMS(MEM.MemorySystem):
    """换入时把内容键换成新键 —— 「往返内容一致」这条判据会红。"""

    __slots__ = ()

    def _bring_to_gpu(self, pid: int, now_ms: float, step: int,
                      victim_fn: Any, out: MEM.SlotOutcome) -> int | None:
        p = self.pages.get(pid)
        if p is None:
            return None
        if p.location == MEM.GPU:
            return pid
        key = p.block_key
        npid = self._alloc_gpu(key, step, now_ms, victim_fn, out)
        if npid is None:
            return None
        self.cache.move(pid, npid)
        np = self.pages[npid]
        np.block_key = key + "#renamed"
        np.last_access_step = p.last_access_step
        np.access_count = p.access_count
        np.offloaded_at_ms = None
        self.counters["roundtrip_checks"] += 1
        if np.block_key != key:
            self.counters["roundtrip_mismatch"] += 1
        self.cpu.release(pid)
        del self.pages[pid]
        self.counters["restores"] += 1
        out.add("restore", 1)
        return npid


class _MergedSequence(S.Sequence):
    """`total_blocks` 用 `ceil((p+o)/pt)` —— 尾部半页被 prompt 与 output 共用。

    少一块的差看起来只有 3%，但它会让「命中率 > 1」这种假象出现
    （命中按块计，分母按另一个口径算）。
    """

    __slots__ = ()

    @property
    def total_blocks(self) -> int:
        return S.blocks(self.prompt_tokens + self.output_tokens, self.page_tokens)


# --------------------------------------------------------------------------
# 判据
# --------------------------------------------------------------------------


def _fill(arena: MEM.PageArena) -> None:
    """把池子占满 —— 否则 `release` 一个从未分配过的页会静默失败，
    用例就在一个**空池**上跑，而空池上的 `longest_free_run` 与碎片检测
    都是平凡情形（永远绿）。"""
    while arena.alloc_any() is not None:
        pass


def _probe_arena_balance(arena: MEM.PageArena) -> tuple[bool, str]:
    a = arena.alloc_any()
    b = arena.alloc_any()
    run = arena.alloc_run(3)
    if a is None or b is None or run is None:
        return False, "初始分配就失败了（池子太小）"
    used_after_alloc = arena.used
    for pid in (a, b):
        arena.release(pid)
    ok = (arena.n_alloc - arena.n_free == arena.used
          and arena.used == used_after_alloc - 2
          and arena.free == arena.capacity - arena.used)
    return ok, (f"n_alloc={arena.n_alloc} n_free={arena.n_free} used={arena.used} "
                f"free={arena.free} cap={arena.capacity}")


def _probe_longest_run(arena: MEM.PageArena) -> tuple[bool, str]:
    _fill(arena)
    for pid in (0, 1, 4, 5):
        if not arena.release(pid):
            return False, f"页 {pid} 释放失败"
    # 占用 = {2,3,6,7} ⇒ 空 = {0,1,4,5} ⇒ 最长空段 = 2（下标 0,1 或 4,5）
    naive = 0
    cur = 0
    for i in range(arena.capacity):
        cur = 0 if arena.is_used(i) else cur + 1
        naive = max(naive, cur)
    got = arena.longest_free_run()
    return got == naive, f"longest_free_run={got} 朴素扫描={naive}"


def _probe_alloc_run_contiguous(arena: MEM.PageArena) -> tuple[bool, str]:
    _fill(arena)
    # 空 = {0,1,3,4,5}：存在 3 连空（3,4,5），但「取编号最小的 3 个」= {0,1,3} 不连续
    for pid in (0, 1, 3, 4, 5):
        if not arena.release(pid):
            return False, f"页 {pid} 释放失败"
    run = arena.alloc_run(3)
    if run is None:
        return False, f"池里有 {arena.free} 个空页（0,1,3,4,5），却要不到 3 连页"
    contiguous = all(run[i] + 1 == run[i + 1] for i in range(len(run) - 1))
    return contiguous, f"alloc_run(3) = {run}（连续？{contiguous}）"


def _probe_fragmentation(arena: MEM.PageArena) -> tuple[bool, str]:
    _fill(arena)
    for pid in (0, 1, 4, 5):
        if not arena.release(pid):
            return False, f"页 {pid} 释放失败"
    free = arena.free
    run = arena.alloc_run(4)
    detected = (run is None and free >= 4)
    return detected, (f"free={free} 却要不到 4 连页：run={run}"
                      f"（这条是「外部碎片」的定义；run 不为 None 就是没检测到）")


def _probe_refcount(ms: MEM.MemorySystem) -> tuple[bool, str]:
    pid = ms.gpu.alloc_any()
    if pid is None:
        return False, "分配失败"
    ms._new_page(pid, "k0", 0)
    ms.acquire(pid, 1, 1)
    ms.acquire(pid, 2, 2)
    p = ms.pages[pid]
    ok1 = (p.ref_count == len(p.refs) == 2)
    ms.release(pid, 1)
    ok2 = (p.ref_count == len(p.refs) == 1)
    ms.release(pid, 2)
    ok3 = (p.ref_count == len(p.refs) == 0)
    return (ok1 and ok2 and ok3), (f"ref_count={p.ref_count} len(refs)={len(p.refs)} "
                                   f"（2 → 1 → 0）")


def _probe_victim_never_referenced(ms: MEM.MemorySystem) -> tuple[bool, str]:
    pids = []
    for i in range(4):
        pid = ms.gpu.alloc_any()
        ms._new_page(pid, f"k{i}", i)
        ms.acquire(pid, i, i)
        pids.append(pid)
    all_ref = ms.heap_victim()
    ms.release(pids[0], 0)
    freed = ms.heap_victim()
    ok = (all_ref is None and freed == pids[0])
    return ok, (f"全被引用时 victim={all_ref}（必须 None）；"
                f"释放 {pids[0]} 后 victim={freed}")


def _probe_heap_matches_scan(ms: MEM.MemorySystem) -> tuple[bool, str]:
    """堆的惰性失效必须与朴素扫描选出**同一个**页。"""
    pids = []
    for i in range(5):
        pid = ms.gpu.alloc_any()
        ms._new_page(pid, f"k{i}", i)
        ms.acquire(pid, i, i)
        ms.release(pid, i)
        pids.append(pid)
    # 把第 0 页 touch 到很晚 —— 它的旧堆条目（step 0）仍然在堆顶，已作废
    ms.touch(pids[0], 999)
    heap_choice = ms.heap_victim()
    scan_choice = P.select_lru_scan(ms, 0.0)
    ok = (heap_choice == scan_choice and heap_choice != pids[0])
    return ok, (f"堆选 {heap_choice}，朴素扫描选 {scan_choice}，"
                f"不该选的页是 {pids[0]}（它刚被 touch 到 step 999）")


def _probe_cpu_drop_oldest(ms: MEM.MemorySystem) -> tuple[bool, str]:
    old_pid = ms.cpu.alloc_any()
    new_pid = ms.cpu.alloc_any()
    if old_pid is None or new_pid is None:
        return False, "CPU 池太小"
    for pid, ts in ((old_pid, 10.0), (new_pid, 20.0)):
        p = ms._new_page(pid, f"k{pid}", 0, offloaded_at_ms=ts)
        p.location = MEM.CPU
        heapq.heappush(ms._cpu_heap, (ts, pid))
    while ms.cpu.alloc_any() is not None:   # 把 CPU 池填满
        pass
    out = MEM.SlotOutcome(True)
    ms._cpu_make_room(out)
    ok = (old_pid not in ms.pages and new_pid in ms.pages)
    return ok, (f"CPU 池满时丢的是 {old_pid if ok else '别的'}（最老的是 {old_pid}）；"
                f"残留页 = {sorted(ms.pages)}（必须只剩 {new_pid}）")


def _probe_eviction_off_never_discards(ms: MEM.MemorySystem) -> tuple[bool, str]:
    pid = ms.cpu.alloc_any()
    if pid is None:
        return False, "CPU 池太小"
    p = ms._new_page(pid, "k", 0, offloaded_at_ms=5.0)
    p.location = MEM.CPU
    heapq.heappush(ms._cpu_heap, (5.0, pid))
    while ms.cpu.alloc_any() is not None:   # 把 CPU 池填满
        pass
    out = MEM.SlotOutcome(True)
    got = ms._cpu_make_room(out)
    ok = (got is False and pid in ms.pages
          and ms.counters["cpu_dropped"] == 0 and ms.counters["evictions"] == 0)
    return ok, (f"eviction=off 时 _cpu_make_room 返回 {got}，"
                f"cpu_dropped={ms.counters['cpu_dropped']}，"
                f"页 {pid} 还在？{pid in ms.pages}")


def _probe_prefix_off_no_hits(hit_sources: frozenset[str]) -> tuple[bool, str]:
    cfg = _tiny_cfg(200)
    wl = W.generate(cfg)
    mech = _mech(prefix=False)
    saved = SIM.HIT_SOURCES
    SIM.HIT_SOURCES = frozenset(hit_sources)
    try:
        res = SIM.simulate(cfg, wl, mech, 48)
        m = MET.build(res, wl, cfg)
    finally:
        SIM.HIT_SOURCES = saved
    hits = int(m["hit_blocks"])
    held = int(m["held_blocks"])
    if held == 0:
        # ⚠️ 空转的用例不算通过。没有这一条，这条判据会在「held 一次都没
        #    出现」的运行里恒绿 —— 而那正是它最需要能红的时候。
        return False, "这次运行没有触发 `held` 路径 —— 用例是**空转**的，不算通过"
    return hits == 0, (f"prefix=off ⇒ hit_blocks={hits}（必须 0；"
                       f"prefix_lookups={m['prefix_lookups']}，"
                       f"本可以误算成命中的 held_blocks={held}）")


def _probe_stream_invariance(parts_fn: Callable[[dict], tuple]) -> tuple[bool, str]:
    cfg = _tiny_cfg(80)
    saved = W.seed_parts
    W.seed_parts = parts_fn
    try:
        parts: list[tuple] = []
        fps: list[str] = []
        for pt in (16, 32):
            c2 = C.deep_merge(cfg, {"memory": {"page_tokens": int(pt)}})
            parts.append(tuple(parts_fn(c2)))
            fps.append(_token_fp(W.generate(c2)))
        for concurrency in (1, 8, 32):
            c3 = C.deep_merge(cfg, {"engine": {"concurrency": int(concurrency)}})
            parts.append(tuple(parts_fn(c3)))
            fps.append(_token_fp(W.generate(c3)))
    finally:
        W.seed_parts = saved
    same_parts = len({repr(p) for p in parts}) == 1
    same_fp = len(set(fps)) == 1
    ok = same_parts and same_fp
    return ok, (f"种子成分表的不同取值 = {len({repr(p) for p in parts})}，"
                f"token 级请求流指纹的不同取值 = {len(set(fps))}（两者都必须为 1）")


def _token_fp(wl: W.Workload) -> str:
    """**token 级**请求流指纹。

    ⚠️ 刻意不用 `Workload.stream_fingerprint()`：那一个含 `shared_blocks`
    （**块级**派生量），于是改 `page_tokens` 会改掉它 —— 而 token 级的
    请求流并没有变。「同一份配置跑两次产物相同」与「改机制参数不改请求流」
    是两条不同的判据，用同一个指纹量会分不清是哪一条红了。
    """
    return E.fingerprint([
        [r.rid, round(r.arrival_ms, 6), r.cls, r.prompt_tokens,
         r.output_tokens, r.group_key, r.shared_tokens, r.beam_width]
        for r in wl.requests])


def _probe_expected_pages(estimator: Callable[[dict], float]) -> tuple[bool, str]:
    cfg = _tiny_cfg(600)
    wl = W.generate(cfg)
    actual = float(wl.summarize()["mean_pages_per_request"])
    est = float(estimator(cfg))
    rel = abs(est - actual) / actual if actual else 1.0
    return rel < 0.05, (f"解析式 {est:.4f} vs 实测 {actual:.4f}，"
                        f"相对误差 {rel:.4%}（容差 5%）")


def _expected_pages_wrong(cfg: dict) -> float:
    """坏版本：对数正态用 `exp(mu)` 而不是 `exp(mu + sigma²/2)`。"""
    w = cfg["workload"]
    pt = int(cfg["memory"]["page_tokens"])
    pl = pow(2.718281828459045, float(w["prompt_len"]["mu"]))
    ol = pow(2.718281828459045, float(w["output_len"]["mu"]))
    return max(1.0, (pl + ol) / pt)


def _probe_total_blocks(seq: S.Sequence) -> tuple[bool, str]:
    expect = S.blocks(seq.prompt_tokens, seq.page_tokens) \
        + S.blocks(seq.output_tokens, seq.page_tokens)
    got = seq.total_blocks
    merged = S.blocks(seq.prompt_tokens + seq.output_tokens, seq.page_tokens)
    return got == expect, (f"p={seq.prompt_tokens} o={seq.output_tokens} pt={seq.page_tokens} "
                           f"⇒ total_blocks={got}，sum-of-ceils={expect}，"
                           f"ceil-of-sum={merged}")


def _probe_shared_prefix_replaced(wl: W.Workload) -> tuple[bool, str]:
    """共享前缀是**替换** prompt 头部，不是**加长** —— 长度分布必须不变。

    ⚠️ 容差取「共享前缀长度的一半」而不是一个百分比：两个类的样本量不同
    （prefix 60% / plain 15%），样本均值的标准误不可忽略，而注入量
    （`shared_prefix_tokens = 256`）是**算得出来的**。用固定百分比时，
    容差与注入量之间没有关系 —— 改一个 workload 参数就可能让这条判据
    偶然变红，而它红得没有意义。用「半个注入量」则是一个可解释的门槛：
    **均值差不能达到半个前缀**。900 个请求下，两样本均值差的标准误
    约 25 token，离 128 有 5 个标准差。
    """
    pref = [r.prompt_tokens for r in wl.requests if r.cls == W.CLS_PREFIX]
    plain = [r.prompt_tokens for r in wl.requests if r.cls == W.CLS_PLAIN]
    if not pref or not plain:
        return False, "请求流里没有足够的 prefix / plain 请求"
    mp = sum(pref) / len(pref)
    mn = sum(plain) / len(plain)
    injected = float(wl.requests[0].shared_tokens) if wl.requests else 0.0
    limit = 0.5 * max(1.0, injected)
    return (mp - mn) < limit, (f"prefix 类 prompt 均值 {mp:.1f} vs plain 类 {mn:.1f}，"
                               f"差 {mp - mn:+.1f}（门槛 {limit:.1f} = "
                               f"共享前缀 {injected:.0f} 的一半；"
                               f"若是「加长」会高出约 {injected:.0f}）")


def _probe_belady(impl: Callable[[list[str], int], int]) -> tuple[bool, str]:
    """`belady_misses` 必须**真的是最优**，不只是「比 LRU 好」。"""
    cases = [
        (["a", "b", "c", "d", "a", "b", "e", "a", "b", "c", "d", "e"], 3),
        (["a", "b", "c", "a", "b", "d", "a", "b", "c", "d"], 2),
        (["a", "a", "b", "b", "c", "c", "a", "b", "c"], 2),
        (["x", "y", "x", "y", "x", "z", "y", "z"], 2),
    ]
    bad: list[str] = []
    for ref, cap in cases:
        got = impl(list(ref), cap)
        opt = _brute_optimal(list(ref), cap)
        lru = P.lru_misses(list(ref), cap)
        if got != opt or got > lru:
            bad.append(f"ref={ref} cap={cap}: impl={got} 暴力最优={opt} LRU={lru}")
    return not bad, ("全部一致" if not bad else "; ".join(bad))


def _fifo_misses(reference: list[str], capacity: int) -> int:
    """坏版本：用 FIFO 冒充「离线最优」。"""
    if capacity <= 0:
        return len(reference)
    resident: list[str] = []
    misses = 0
    for k in reference:
        if k in resident:
            continue
        misses += 1
        if len(resident) >= capacity:
            resident.pop(0)
        resident.append(k)
    return misses


def _brute_optimal(reference: list[str], capacity: int) -> int:
    """暴力最优缺页数（状态 = 常驻集合的 DP）。只在短参考串上用。"""
    states: dict[frozenset[str], int] = {frozenset(): 0}
    for k in reference:
        nxt: dict[frozenset[str], int] = {}
        for st, cost in states.items():
            if k in st:
                cand = [(st, cost)]
            elif len(st) < capacity:
                cand = [(st | {k}, cost + 1)]
            else:
                cand = [(frozenset((st - {v}) | {k}), cost + 1) for v in st]
            for s2, c2 in cand:
                if nxt.get(s2, 10 ** 9) > c2:
                    nxt[s2] = c2
        states = nxt
    return min(states.values())


def _probe_roundtrip(ms: MEM.MemorySystem) -> tuple[bool, str]:
    """换出 → 换入之后，内容键必须一模一样。"""
    pid = ms.gpu.alloc_any()
    ms._new_page(pid, "block#7", 0)
    ms.acquire(pid, 1, 0)
    ms.release(pid, 1)
    out = MEM.SlotOutcome(True)
    ms._reclaim(pid, 1.0, out)
    cpid = [p for p in ms.cpu.iter_pids()]
    if not cpid:
        return False, "换出没有发生（CPU 页为空）"
    back = ms._bring_to_gpu(cpid[0], 2.0, 2, P.select_lru, MEM.SlotOutcome(True))
    if back is None:
        return False, "换入失败"
    got = ms.pages[back].block_key
    return (got == "block#7" and ms.counters["roundtrip_mismatch"] == 0,
            f"换入后内容键 = {got!r}（必须 'block#7'），"
            f"mismatch={ms.counters['roundtrip_mismatch']}")


def _probe_page_table_drained(ms: MEM.MemorySystem) -> tuple[bool, str]:
    """跑完一条序列之后，页表里不许有残留登记。"""
    cfg = _tiny_cfg(40)
    wl = W.generate(cfg)
    seq = wl.requests[0].seqs[0]
    for i in range(seq.prompt_blocks):
        o = ms.ensure_slot(seq, i, seq.block_keys[i], i, 0.0, P.select_lru)
        if not o.ok:
            return False, f"第 {i} 块要不到页（池子太小）"
        ms.mark_computed(seq.sid, i, seq.block_keys[i])
    ms.release_sequence(seq)
    left = ms.ptable.n_entries()
    return left == 0, f"释放后页表残留 {left} 条登记（必须 0）"


def _probe_simulate_idempotent(sim_fn: Callable[..., Any]) -> tuple[bool, str]:
    """同一条请求流上连跑三次，指标向量必须**完全相同**。

    ⚠️ 这条判据对应「同一份配置跑两次产物逐位相同」这条验收标准，
    而且它真的红过：`simulate()` 会写 `Sequence.n_preempted` /
    `decoded_tokens` / `n_hit_blocks`，而消融矩阵的 160 格**共用同一条
    `Workload`**。实测同一份配置连跑三次给出
    `n_completed = 582 / 584 / 584`、`gpu_alloc_total = 49761 / 35379 / 33595`。
    每一格看起来都正常，但整张矩阵不可比。

    尤其阴的是 `decoded_tokens`：`try_admit` 读它来决定「捞回多少已经
    解出来的 output 块」，残留值让下一格的请求一入场就凭空捞回
    上一格的解码进度。
    """
    cfg = _tiny_cfg(120)
    wl = W.generate(cfg)
    mech = _mech()
    vs = []
    for _ in range(3):
        m = MET.build(sim_fn(cfg, wl, mech, 120), wl, cfg)
        vs.append(MET.vector(m))
    same = len(set(vs)) == 1
    done = [v[0] for v in vs]
    return same, (f"三次运行的 `n_completed` = {done}，"
                  f"不同的指标向量个数 = {len(set(vs))}（必须为 1）")


def _simulate_without_reset(cfg: dict[str, Any], wl: W.Workload,
                            mech: S.Mechanisms, cap: int,
                            future: Any = None) -> Any:
    """坏版本：跳过 `wl.reset_runtime()`（等价于没有那一行）。"""
    saved = W.Workload.reset_runtime
    W.Workload.reset_runtime = lambda self: None  # type: ignore[method-assign]
    try:
        return SIM.simulate(cfg, wl, mech, cap, future)
    finally:
        W.Workload.reset_runtime = saved  # type: ignore[method-assign]


def _simulate_with_double_counted_hit(cfg: dict[str, Any], wl: W.Workload,
                                      mech: S.Mechanisms, cap: int,
                                      future: Any = None) -> Any:
    """坏版本：命中总数被多记了一次，而分类之和没跟上。

    这正是「分类必须完备」这条判据盯着的错：一条新的命中来源被加进
    `hit_blocks`，却忘了归类（或者某条路径被记了两次）。它不会让任何
    别的读数看起来不对 —— 只是命中率悄悄偏大。
    """
    res = SIM.simulate(cfg, wl, mech, cap, future)
    res.totals["hit_blocks"] = float(res.totals["hit_blocks"]) + 1.0
    return res


def _simulate_with_uncounted_lookups(cfg: dict[str, Any], wl: W.Workload,
                                     mech: S.Mechanisms, cap: int,
                                     future: Any = None) -> Any:
    """坏版本：命中被记了，内存侧的「解析成功」计数没跟上。

    「有命中、没查找」是一个真实的洞 —— `held`（同一次入场里的重试）
    曾经就是这样一个洞，它让 `prefix=off` 的格子里出现假命中。
    """
    res = SIM.simulate(cfg, wl, mech, cap, future)
    res.mem["hit_lookups"] = 0
    return res


def _probe_hits_classified(sim_fn: Callable[..., Any]) -> tuple[bool, str]:
    """命中数的三种分类之和必须等于命中总数。"""
    cfg = _tiny_cfg(240)
    wl = W.generate(cfg)
    res = sim_fn(cfg, wl, _mech(), 176)
    m = MET.build(res, wl, cfg)
    total = int(m["hit_blocks"])
    if total == 0:
        # 空转的用例不算通过（同 `_probe_prefix_off_no_hits`）。
        return False, "空转：这一格没有任何命中 —— 用例不算通过"
    parts = (int(m["hit_shared_blocks"]) + int(m["hit_private_blocks"])
             + int(m["hit_output_blocks"]))
    ok = bool(m["checks"]["hits_classified"])
    return ok, (f"hit_shared={m['hit_shared_blocks']} + hit_private="
                f"{m['hit_private_blocks']} + hit_output={m['hit_output_blocks']}"
                f" = {parts}，hit_blocks = {total}（必须相等）")


def _probe_hits_within_lookups(sim_fn: Callable[..., Any]) -> tuple[bool, str]:
    """每一次命中都要对应一次成功的块键解析（跨模块对账）。"""
    cfg = _tiny_cfg(240)
    wl = W.generate(cfg)
    res = sim_fn(cfg, wl, _mech(), 176)
    m = MET.build(res, wl, cfg)
    hits, look = int(m["hit_blocks"]), int(m["hit_lookups"])
    if hits == 0 or look == 0:
        return False, (f"空转：hit_blocks={hits}、hit_lookups={look} "
                       f"—— 用例不算通过")
    ok = bool(m["checks"]["hits_within_lookups"])
    return ok, f"hit_blocks={hits} ≤ hit_lookups={look}？{'是' if ok else '否'}"


def _probe_capacity_exact(arena: MEM.PageArena) -> tuple[bool, str]:
    """池子必须能**恰好**装下容量个页 —— 一个都不能少。"""
    n = 0
    while arena.alloc_any() is not None:
        n += 1
        if n > arena.capacity + 2:
            return False, "分配数超过容量还没停（无限循环？）"
    ok = (n == arena.capacity and arena.free == 0 and arena.used == arena.capacity)
    return ok, (f"装了 {n} 页，容量 {arena.capacity}，free={arena.free} "
                f"（free 必须为 0；少装一页会让「压力」这个变量整体偏移一格）")


# --------------------------------------------------------------------------
# 用例表
# --------------------------------------------------------------------------


def _ms(mech: S.Mechanisms, gpu: int = 64, cpu: int = 64) -> MEM.MemorySystem:
    return MEM.MemorySystem(mech, gpu, cpu, mech.page_tokens, 60000.0)


def _seq_factory(cls: type, p: int, o: int, pt: int) -> S.Sequence:
    return cls(sid=0, request_id=0, prompt_key="req#0#s0",
               prompt_tokens=p, output_tokens=o, page_tokens=pt)


#: 真的 `seed_parts`。坏版本要调用它（不能调 `W.seed_parts` —— 探针里
#: 那个名字已经被换成了坏版本，会变成无限递归）。
_REAL_SEED_PARTS = W.seed_parts


def _seed_parts_with_page_tokens(cfg: dict[str, Any]) -> tuple:
    """坏版本：把 `page_tokens`（一个**机制参数**）混进种子成分表。"""
    return tuple(_REAL_SEED_PARTS(cfg)) + (int(cfg["memory"]["page_tokens"]),)


CASES: tuple[Case, ...] = (
    Case(
        name="arena_balance",
        claim="分配数 − 释放数 == 在用页数",
        why=("池子的记账守恒。错了不会崩，只会让 `gpu_used` 与"
             "`gpu_alloc_total` 分叉 —— 而报告里两个数都在，读者没法判断哪个是假的。"),
        good=lambda: MEM.PageArena("gpu", 0, 32),
        broken=lambda: _LeakyArena("gpu", 0, 32),
        probe=_probe_arena_balance,
    ),
    Case(
        name="arena_longest_free_run",
        claim="最长连续空段与朴素扫描一致",
        why=("外部碎片（`paged=off` 的核心代价）唯一的读数就是它。"
             "返回容量会让碎片永远显示为 0。"),
        good=lambda: MEM.PageArena("gpu", 0, 8),
        broken=lambda: _BlindArena("gpu", 0, 8),
        probe=_probe_longest_run,
    ),
    Case(
        name="arena_alloc_run_contiguous",
        claim="`alloc_run(n)` 返回的 n 个页号真的连续",
        why=("非分页模式的前提就是「一段连续页」。返回不连续的页会让"
             "外部碎片永远不会发生 —— 而「碎片」正是这个模式要量的东西。"),
        good=lambda: MEM.PageArena("gpu", 0, 8),
        broken=lambda: _ScatterArena("gpu", 0, 8),
        probe=_probe_alloc_run_contiguous,
    ),
    Case(
        name="arena_fragmentation_detected",
        claim="有空页但没有连续段时，`alloc_run` 必须返回 None",
        why="这是「外部碎片」的定义。检测不到它，`paged=off` 就只有内部浪费一个代价。",
        good=lambda: MEM.PageArena("gpu", 0, 8),
        broken=lambda: _ScatterArena("gpu", 0, 8),
        probe=_probe_fragmentation,
    ),
    Case(
        name="arena_capacity_exact",
        claim="池子能恰好装下 `capacity` 个页",
        why=("容量差一页会让压力轴整体偏移一格 —— 而每一档的读数看起来"
             "都正常，只是「同一档压力」不再可比。"),
        good=lambda: MEM.PageArena("gpu", 0, 8),
        broken=lambda: _ReservedArena("gpu", 0, 8),
        probe=_probe_capacity_exact,
    ),
    Case(
        name="refcount_matches_refs",
        claim="`ref_count == len(refs)`（两套独立记账）",
        why=("安全底线 1 的地基：`ref_count` 是机制用的，`refs` 是核对用的。"
             "两者同源赋值会让这条判据恒真。"),
        good=lambda: _ms(_mech()),
        broken=lambda: _SloppyMS(_mech(), 64, 64, 16, 60000.0),
        probe=_probe_refcount,
    ),
    Case(
        name="victim_never_referenced",
        claim="牺牲品选择绝不返回 `ref_count > 0` 的页",
        why=("正在被引用的 KV 被回收 ⇒ 那条序列的注意力读到别人的内容。"
             "结果错且不报错，是本项目最严重的一类错。"),
        good=lambda: _ms(_mech()),
        broken=lambda: _RecklessMS(_mech(), 64, 64, 16, 60000.0),
        probe=_probe_victim_never_referenced,
    ),
    Case(
        name="heap_victim_matches_scan",
        claim="惰性失效堆与朴素扫描选出同一个牺牲品",
        why=("堆漏判一条失效判据时，选出的仍是合法页号，只是不是最该淘汰的。"
             "所有计数正常，淘汰质量静默变差。"),
        good=lambda: _ms(_mech()),
        broken=lambda: _StaleMS(_mech(), 64, 64, 16, 60000.0),
        probe=_probe_heap_matches_scan,
    ),
    Case(
        name="cpu_drop_oldest_first",
        claim="CPU 池满时丢的是**最老**的那一页",
        why=("swap 的空间管理。丢最新的等于「刚存进去就丢」，"
             "offload 的收益会被静默吃掉，而换出/换入计数完全正常。"),
        good=lambda: _ms(_mech()),
        broken=lambda: _NewestFirstMS(_mech(), 64, 64, 16, 60000.0),
        probe=_probe_cpu_drop_oldest,
    ),
    Case(
        name="eviction_off_never_discards",
        claim="`eviction=off` ⇒ 任何内容都不许被丢弃（含 CPU 池）",
        why=("CPU 池自己的置换是一条**旁路**：它绕过「不许丢弃」这条开关，"
             "而且只在压力最大时才出现 —— 最难被发现。"),
        good=lambda: _ms(_mech(eviction=False)),
        broken=lambda: _CpuLeakyMS(_mech(eviction=False), 64, 64, 16, 60000.0),
        probe=_probe_eviction_off_never_discards,
    ),
    Case(
        name="prefix_off_means_no_hits",
        claim="`prefix=off` ⇒ 命中数**恰好**为 0",
        why=("命中率是本项目量前缀收益的尺子。关掉前缀缓存却还有命中，"
             "这把尺子就再也解释不清了（实测曾被 `held` 污染成 0.01%）。"),
        good=lambda: SIM.HIT_SOURCES,
        broken=lambda: frozenset(set(SIM.HIT_SOURCES) | {SIM.HELD_SOURCE}),
        probe=_probe_prefix_off_no_hits,
    ),
    Case(
        name="mechanisms_do_not_change_the_request_stream",
        claim="机制开关与并发槽位都不改变请求流（token 级）",
        why=("消融矩阵的前提：160 格面对**同一条**流。种子成分表里混进一个"
             "机制字段，整张表就是噪声，而每一格看起来都正常。"),
        good=lambda: W.seed_parts,
        broken=lambda: _seed_parts_with_page_tokens,
        probe=_probe_stream_invariance,
    ),
    Case(
        name="expected_pages_matches_generated",
        claim="解析式每请求页数与实测值相对误差 < 5%",
        why=("两条独立路径算同一个量。解析式错了（比如漏掉 beam 放大项、"
             "或用 `exp(mu)`），压力轴的原点就偏了，而偏多少取决于注入量 ——"
             "于是它看起来像噪声。"),
        good=lambda: S.expected_pages_per_request,
        broken=_expected_pages_wrong,
        probe=_probe_expected_pages,
    ),
    Case(
        name="total_blocks_is_sum_of_ceils",
        claim="`total_blocks == ceil(p/pt) + ceil(o/pt)`",
        why=("prompt 尾部半页不与 output 共用。用 `ceil((p+o)/pt)` 会少算一块，"
             "于是命中率分母与分子口径不一致 —— 实测出现过「命中率 > 1」的假象。"),
        good=lambda: _seq_factory(S.Sequence, 20, 20, 16),
        broken=lambda: _seq_factory(_MergedSequence, 20, 20, 16),
        probe=_probe_total_blocks,
    ),
    Case(
        name="shared_prefix_is_replaced_not_appended",
        claim="共享前缀是替换 prompt 头部，不是加长",
        why=("加长会改掉 prompt 长度分布 ⇒ `W_ref` 跟着变 ⇒ 压力轴的原点变了，"
             "「同一档压力」不再可比。"),
        good=lambda: W.generate(_tiny_cfg(900)),
        broken=lambda: _appended_workload(W.generate(_tiny_cfg(900))),
        probe=_probe_shared_prefix_replaced,
    ),
    Case(
        name="belady_is_truly_optimal",
        claim="`belady_misses` 与暴力最优一致，且不超过 LRU",
        why=("它是「LRU 离最优差多少」这个读数的下界。一个比最优差的"
             "「最优」会让那个差偏小 —— 结论变得保守，而保守的错误"
             "永远不会被下游发现。"),
        good=lambda: P.belady_misses,
        broken=lambda: _fifo_misses,
        probe=_probe_belady,
    ),
    Case(
        name="roundtrip_preserves_block_key",
        claim="换出 → 换入后内容键不变",
        why=("本项目不存真实字节（数字孪生），所以「内容一致」能检查到的就是块键。"
             "键变了 ⇒ 换入回来的不是同一份内容，而所有计数都正常。"),
        good=lambda: _ms(_mech()),
        broken=lambda: _RenamingMS(_mech(), 64, 64, 16, 60000.0),
        probe=_probe_roundtrip,
    ),
    Case(
        name="simulate_is_idempotent",
        claim="同一条请求流连跑三次，指标向量完全相同",
        why=("消融矩阵的 160 格共用同一条流。`simulate()` 会写 "
             "`n_preempted` / `decoded_tokens` / `n_hit_blocks`，"
             "不清零就会让第 2 格看到第 1 格的残留 —— 实测过 "
             "`n_completed = 582/584/584`，而每一格看起来都正常。"),
        good=lambda: SIM.simulate,
        broken=lambda: _simulate_without_reset,
        probe=_probe_simulate_idempotent,
    ),
    Case(
        name="page_table_drained_after_release",
        claim="序列释放后页表不留登记",
        why=("孤儿页表 = 池子缓慢漏水。本会话真踩过：`running` 空了，"
             "页表还剩 4 条序列占着 176 页，所有读数都正常。"),
        good=lambda: _ms(_mech(), 128, 64),
        broken=lambda: _OrphanMS(_mech(), 128, 64, 16, 60000.0),
        probe=_probe_page_table_drained,
    ),
    Case(
        name="hits_are_classified",
        claim="命中数的三种分类之和 == 命中总数",
        why=("`hit_blocks` 里混着共享块 / 私有块 / output 块三种命中，"
             "而 `shared_hit_rate` 的分母只数共享块。分类不完备时"
             "命中率会到 **1.095**（命中数 > 机会数）—— 一个不可能的数，"
             "而它看起来只是「命中率很高」。"),
        good=lambda: SIM.simulate,
        broken=lambda: _simulate_with_double_counted_hit,
        probe=_probe_hits_classified,
    ),
    Case(
        name="hits_within_lookups",
        claim="每一次命中都对应一次成功的块键解析（跨模块对账）",
        why=("分子在 `simulate`、分母在 `memory`，两个文件独立维护。"
             "`held` 曾经是「有命中、没查找」的洞：它让 `prefix=off` 的"
             "格子里出现假命中，而所有别的读数都正常。"),
        good=lambda: SIM.simulate,
        broken=lambda: _simulate_with_uncounted_lookups,
        probe=_probe_hits_within_lookups,
    ),
)


def _appended_workload(wl: W.Workload) -> W.Workload:
    """坏版本：把共享前缀**加长**到 prompt 上（而不是替换头部）。"""
    out = copy.deepcopy(wl)
    for r in out.requests:
        if r.cls == W.CLS_PREFIX:
            for s in r.seqs:
                s.prompt_tokens += r.shared_tokens
            r.prompt_tokens += r.shared_tokens
    return out


# --------------------------------------------------------------------------
# 元用例自检
# --------------------------------------------------------------------------


def run_cases() -> list[dict[str, Any]]:
    """逐条跑用例：正确实现上必须绿，坏实现上必须红。"""
    results: list[dict[str, Any]] = []
    for c in CASES:
        try:
            ok_real, d_real = c.probe(c.good())
        except Exception as exc:  # noqa: BLE001 - 用例自身出错也要报出来
            ok_real, d_real = False, f"正确实现上抛异常：{type(exc).__name__}: {exc}"
        try:
            ok_mut, d_mut = c.probe(c.broken())
        except Exception as exc:  # noqa: BLE001
            ok_mut, d_mut = False, f"坏实现上抛异常：{type(exc).__name__}: {exc}"
        results.append({
            "name": c.name,
            "claim": c.claim,
            "why": c.why,
            "green_on_correct": bool(ok_real),
            "detail_correct": d_real,
            "red_on_broken": bool(not ok_mut),
            "detail_broken": d_mut,
            #: 一条用例有信息量 ⇔ 正确时绿 **且** 坏掉时红
            "falsifiable": bool(ok_real and not ok_mut),
        })
    return results


def self_test() -> dict[str, Any]:
    """元判据：**每一条判据都必须能被弄红**，且要有一个反向对照。

    反向对照做两件事：

    1. 一条 `broken == good` 的用例（改不坏）**必须**被判成没有信息量 ——
       证明「能红」这条判据自己会红；
    2. 一条恒真的用例（`probe` 永远返回 True）**必须**同样被抓出来 ——
       证明「恒真的判据与没有判据无法区分」这句话在本模块里是真的。
    """
    results = run_cases()
    bad = [r for r in results if not r["falsifiable"]]
    green = [r for r in results if not r["green_on_correct"]]
    red = [r for r in results if not r["red_on_broken"]]

    # ---- 反向对照 ①：改不坏的用例必须被抓出来 ----
    ctrl_a = Case(
        name="__control_never_breaks__",
        claim="（对照）这条用例的 broken 与 good 是同一个东西",
        why="它必须被判成「没有信息量」，否则「能红」这条元判据是恒真的。",
        good=lambda: MEM.PageArena("gpu", 0, 8),
        broken=lambda: MEM.PageArena("gpu", 0, 8),
        probe=_probe_capacity_exact,
    )
    a_ok, a_detail = ctrl_a.probe(ctrl_a.good())
    a_broken_ok, _ = ctrl_a.probe(ctrl_a.broken())
    ctrl_a_caught = bool(a_ok and a_broken_ok)   # 坏的那次也是绿的 ⇒ 抓到了

    # ---- 反向对照 ②：恒真的用例必须被抓出来 ----
    ctrl_b = Case(
        name="__control_always_true__",
        claim="（对照）这条用例的判据永远返回 True",
        why="它必须被判成「没有信息量」。",
        good=lambda: None,
        broken=lambda: None,
        probe=lambda _x: (True, "恒真"),
    )
    b_ok, _ = ctrl_b.probe(ctrl_b.good())
    b_broken_ok, _ = ctrl_b.probe(ctrl_b.broken())
    ctrl_b_caught = bool(b_ok and b_broken_ok)

    return {
        "n_cases": len(results),
        "n_falsifiable": sum(1 for r in results if r["falsifiable"]),
        "not_falsifiable": [r["name"] for r in bad],
        "not_green_on_correct": [r["name"] for r in green],
        "not_red_on_broken": [r["name"] for r in red],
        "results": results,
        "reverse_control": {
            "never_breaks_caught": ctrl_a_caught,
            "always_true_caught": ctrl_b_caught,
            "detail": (f"改不坏的用例被判成「无信息量」：{ctrl_a_caught}；"
                       f"恒真的用例被判成「无信息量」：{ctrl_b_caught}"),
        },
        "ok": bool(not bad and not green and not red
                   and ctrl_a_caught and ctrl_b_caught),
    }


# --------------------------------------------------------------------------
# 核对层·进程级用例
# --------------------------------------------------------------------------
#
# ⚠️ 这一组与上面的 21 条**性质不同**：上面那些跑的是内存里的对象，
# 这一组跑的是**进程**（子命令、文件系统、`out/` 里的产物）。
# 它们必须在流水线**写完产物之后**才能跑，所以不放在 `CASES` 里。
#
# 为什么值得单列一组：上面 21 条能保证「算法对」，但保证不了
# 「产物是严格 JSON」「只读命令真的不写盘」「报告里的数字能回源」——
# 而这三条恰恰是**别人拿到这个项目时最先依赖的东西**。


def _strict_parse(tok: str) -> Any:
    """`json.loads` 的 `parse_constant`：遇到裸 `NaN` / `Infinity` 直接抛。

    ⚠️ Python 的 `json.loads` **默认接受**裸 `NaN` / `Infinity`
    （这不是合法 JSON，是它的历史包袱）。于是「产物是严格 JSON」
    这条判据如果只用默认解析器，会恒真 —— 它测不出任何东西。
    """
    raise ValueError(f"产物里出现了非法的 JSON 常量：{tok}")


def _case_strict_json(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`out/` 里每个 JSON 都是**严格** JSON（不许裸 NaN / Infinity）。"""
    root = C.resolve(ctx["out"])
    bad: list[str] = []
    n = 0
    for p in sorted(root.rglob("*.json")):
        if p.name.startswith("_"):
            continue          # 下划线前缀 = 临时文件，不是产物
        n += 1
        raw = p.read_text(encoding="utf-8")
        #: ⚠️ 这里**刻意不扫原始文本里的 `NaN` 这三个字符**。
        #: 第一版就是这么写的，于是 `invariants.json` 自己把它变红了 ——
        #: 那条用例的 `claim` / `why` 里就写着「不许裸 NaN」。
        #: 一条被自己的说明文字触发的判据，会逼着人去删掉那句说明，
        #: 而不是去修数据。所以只在**解析之后**的值层判断。
        try:
            obj = json.loads(raw, parse_constant=_strict_parse)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{p.name} 解析失败：{type(exc).__name__}: {exc}")
            continue
        nf = _count_nonfinite(obj)
        if nf:
            bad.append(f"{p.name} 有 {nf} 个非有限浮点数")
    ok = not bad and n > 0
    return ok, (f"检查了 {n} 个 JSON 产物，问题 {len(bad)} 个"
                + (f"：{'；'.join(bad[:3])}" if bad else "")
                + ("" if n else "（一个产物都没有 —— 用例是空转的）"))


def _count_nonfinite(obj: Any) -> int:
    """解析后的值里有多少个 `nan` / `inf`。

    ⚠️ 除了 `parse_constant`（拦裸 `NaN`），还要走一遍值 —— `1e400`
    会被 `json` 老老实实解析成 `inf`，而它**不会**触发 `parse_constant`。
    """
    n = 0
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float):
            if not math.isfinite(cur):
                n += 1
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return n


def _dig_key(obj: Any, key: str) -> Any:
    """按 `a.b.0` 这样的路径取一个键。

    ⚠️ 这里**刻意不 import `report._dig`**。那份实现属于 `report`，
    而这条用例的职责是**独立地**把同一个键再取一遍 —— 共用一份实现，
    就变成「用被测对象的算法去验证被测对象」。
    """
    cur = obj
    for part in key.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


def _case_claims_match(ctx: dict[str, Any]) -> tuple[bool, str]:
    """报告里每个数字都能回到 `out/` 里的源文件。

    ⚠️ 这是本项目里**唯一**一条能发现「报告撒谎」的判据。报告是唯一
    无法从内部发现自己错了的产物：代码错了会崩，指标错了会被对抗用例
    抓到，但报告里一个硬编码的数字错了，读者看不出任何异常。
    """
    claims = ctx.get("claims") or []
    if not claims:
        return False, "没有 claim —— 用例是空转的"
    src = ctx.get("sources") or {}
    bad: list[str] = []
    for cl in claims:
        if cl["source"] not in src:
            bad.append(f"{cl['name']}：源 {cl['source']} 不在快照里")
            continue
        got = _dig_key(src[cl["source"]], cl["key"])
        if got != cl["value"]:
            bad.append(f"{cl['name']}：报告说 {cl['value']!r}，"
                       f"{cl['source']}#{cl['key']} 是 {got!r}")
    ok = not bad
    return ok, (f"{len(claims)} 条 claim 逐条回源，不一致 {len(bad)} 条"
                + (f"：{'；'.join(bad[:3])}" if bad else ""))


def _case_claims_used(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每条 claim 都**真的**出现在报告正文里（没有僵尸 claim）。

    ⚠️ 反向的那一条（报告里的数字都有 claim）做不到：正文里还有大量
    从产物直接渲染的表格。但这一条做得到，而且它抓的是一类真实的坏味道：
    claim 登记了、正文里却写死了一个别的数 —— 于是「回源核对」全绿，
    而报告里的那个数根本没人核。
    """
    text = ctx.get("report") or ""
    claims = ctx.get("claims") or []
    if not text or not claims:
        return False, "报告或 claim 为空 —— 用例是空转的"
    missing = []
    for cl in claims:
        s = _fmt_claim(cl)
        if s not in text:
            missing.append(f"{cl['name']}（期望在正文里看到 {s!r}）")
    ok = not missing
    return ok, (f"{len(claims)} 条 claim 里，正文里找不到的有 "
                f"{len(missing)} 条"
                + (f"：{'；'.join(missing[:3])}" if missing else ""))


def _fmt_claim(cl: dict[str, Any]) -> str:
    v = cl["value"]
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "—"
    return format(v, cl.get("fmt") or "g")


def _case_thresholds_can_fail(ctx: dict[str, Any]) -> tuple[bool, str]:
    """**元用例**：每条门槛在「不可能满足」的阈值下都必须变红。

    没有它，「17/17 通过」这句话无法证伪 —— 一条恒真的门槛会一直绿，
    而它与没有门槛在产物里长得一模一样。
    """
    cfg = ctx.get("cfg")
    abl = ctx.get("abl")
    if not cfg or not abl:
        return False, "缺少 cfg / abl —— 用例是空转的"
    alive: list[str] = []
    for g in ACC.GATES:
        c2 = copy.deepcopy(cfg)
        if g.compare == ">=":
            c2["acceptance"][g.key] = float("inf")
        else:
            c2["acceptance"][g.key] = float("-inf")
        rows = ACC.evaluate({"cfg": c2, "wlsum": ctx.get("wlsum", {}),
                             "abl": abl})
        row = next((r for r in rows if r["key"] == g.key), None)
        if row is None or row["ok"]:
            alive.append(g.key)
    ok = not alive
    return ok, (f"{len(ACC.GATES)} 条门槛，在不可能的阈值下仍然绿的 = "
                f"{len(alive)}" + (f"：{', '.join(alive)}" if alive else ""))


def _case_scratch_pruned(_ctx: dict[str, Any]) -> tuple[bool, str]:
    """`out/` 里 `_` 前缀的临时文件会被清掉，且**不误删产物**。

    ⚠️ 这条是被一次真翻车逼出来的：自检要往 `out/` 写一个「必须让它红」
    的坏 JSON 探针，它由 `finally` 清理 —— 但进程若在写完探针之后被打断，
    它就会留到下一次运行，于是**一次运行会因为上一次的测试残留而红**。
    一个真读数被一个假原因触发，比不报还糟：它会逼着人去忽略那条判据。
    """
    root = C.resolve("out")
    if not root.exists():
        return False, "out/ 不存在 —— 用例是空转的"
    probe = root / "_invariants_probe.json"
    keeper = root / "config.json"
    if not keeper.exists():
        return False, "out/config.json 不存在 —— 用例是空转的"
    before = keeper.read_bytes()
    try:
        probe.write_text('{"ok": 1}', encoding="utf-8")
        removed = E.prune_out_dir("out", E.OUT_SUFFIXES)
    finally:
        if probe.exists():
            probe.unlink()
    gone = not probe.exists()
    kept = keeper.exists() and keeper.read_bytes() == before
    ok = gone and kept and "_invariants_probe.json" in removed
    return ok, (f"临时探针被清掉：{gone}（在删除清单里："
                f"{'_invariants_probe.json' in removed}）；"
                f"真产物原样保留：{kept}")


#: **判官**子命令：它们返回 1 是「如实报了坏消息」，不是「自己坏了」。
#: （与之相对，其余只读命令是**打印机**，返回非 0 就是坏了。）
VERDICT_SUBCOMMANDS: tuple[str, ...] = ("check", "invariants", "explain")


def _case_readonly_untouched(ctx: dict[str, Any]) -> tuple[bool, str]:
    """跑完**全部只读子命令**之后，`out/` 逐位不变。

    这是「只读子命令不得写任何文件」这句话的机器化。没有它，
    那句话只在文档里成立 —— 而某次改动加了一行 `write_*` 之后，
    它静默变成假的。

    ⚠️ 已知的**一处历史依赖**（不修，只写明）：`invariants` 展示的是
    **上一轮** `out/invariants.json` 里的结果 —— 它就是那份产物的读者，
    而它自己的结果要到第 12 步才落盘。所以报告里那一栏永远是
    「上一次跑的用例结果」。这不是 bug（产物没有自我引用），
    但值得知道：想看**这一轮**的，看 `run` 末尾那行汇总。
    """
    root = C.resolve("out")
    main = C.project_root() / "main.py"
    if not main.exists():
        return False, f"main.py 不存在：{main}"
    before = _tree_hash(root)
    failed: list[str] = []
    for name in PIPELINE_READONLY():
        r = subprocess.run(
            [sys.executable, str(main), name],
            cwd=str(C.project_root()), capture_output=True, text=True,
            timeout=600)
        #: ⚠️ 分两档，这不是纵容，是**分类**。
        #: `check` / `invariants` / `explain` 是**判官**：它们返回 1
        #: 的意思是「读数不达标」，那正是它们该做的事 —— 把「命令坏了」
        #: 与「它如实报了坏消息」混为一谈，会让这条用例在读数变差的
        #: 那一轮变红，于是读者学会忽略它。
        #: 其余是**打印机**：它们没有「坏消息」可报，返回非 0 就是坏了。
        limit = 1 if name in VERDICT_SUBCOMMANDS else 0
        if r.returncode > limit or r.returncode < 0:
            failed.append(f"{name}(rc={r.returncode}；上限 {limit})")
    after = _tree_hash(root)
    same = before == after
    ok = same and not failed
    return ok, (f"{len(PIPELINE_READONLY())} 个只读子命令"
                f"（其中 {len(VERDICT_SUBCOMMANDS)} 个是判官，允许返回 1）；"
                f"坏掉的 {len(failed)} 个"
                f"{('：' + ', '.join(failed)) if failed else ''}；"
                f"out/ 哈希不变：{same}"
                + ("" if same else f"（{before} → {after}）"))


def PIPELINE_READONLY() -> tuple[str, ...]:
    """只读子命令清单 —— **只有一处定义**（`pipeline` 里那份）。"""
    from . import pipeline as _P

    return _P.readonly_subcommands()


def _case_help_declares(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每个子命令的 `--help` **恰好**声明一个读写标记，且与清单对账。"""
    from . import cli as _CLI

    bad: list[str] = []
    ro: list[str] = []
    for name, mark, _desc, _fn in _CLI.COMMANDS:
        marks = [m for m in (_CLI.READONLY, _CLI.WRITABLE) if m in mark]
        if len(marks) != 1:
            bad.append(f"{name}：标记个数 {len(marks)}")
            continue
        if marks[0] == _CLI.READONLY:
            ro.append(name)
    declared = tuple(sorted(ro))
    listed = tuple(sorted(PIPELINE_READONLY()))
    if declared != listed:
        bad.append(f"只读集合不一致：cli={declared} pipeline={listed}")
    if "run" in ro:
        bad.append("`run` 被标成了只读")
    ok = not bad
    return ok, (f"{len(_CLI.COMMANDS)} 个子命令；只读 {len(ro)} 个；"
                f"问题 {len(bad)}" + (f"：{'；'.join(bad)}" if bad else ""))


def _case_help_output_marks(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`--help` 的**实际输出**里也必须出现那个标记（不是只在代码里）。"""
    from . import cli as _CLI

    main = C.project_root() / "main.py"
    bad: list[str] = []
    for name, mark, _desc, _fn in _CLI.COMMANDS:
        r = subprocess.run([sys.executable, str(main), name, "--help"],
                           cwd=str(C.project_root()), capture_output=True,
                           text=True, timeout=120)
        if mark not in (r.stdout or ""):
            bad.append(f"{name}（help 里没有 {mark}）")
    ok = not bad
    return ok, (f"{len(_CLI.COMMANDS)} 个子命令的 --help；缺标记的 "
                f"{len(bad)} 个" + (f"：{'；'.join(bad[:4])}" if bad else ""))


def _case_figures_wellformed(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每张图都是一个**能打开的** SVG，且没有 `nan` / `None` 漏进文本。"""
    figs = ctx.get("figures") or {}
    if not figs:
        return False, "没有图 —— 用例是空转的"
    bad: list[str] = []
    for name, rel in figs.items():
        p = C.resolve(rel)
        if not p.exists():
            bad.append(f"{name} 不存在")
            continue
        t = p.read_text(encoding="utf-8")
        if not t.startswith("<svg") or not t.rstrip().endswith("</svg>"):
            bad.append(f"{name} 不是完整的 SVG")
        for tok in ("nan", "None", "undefined"):
            if tok in t:
                bad.append(f"{name} 含 {tok!r}")
                break
    ok = not bad
    return ok, (f"{len(figs)} 张图；问题 {len(bad)}"
                + (f"：{'；'.join(bad[:3])}" if bad else ""))


def _tree_hash(root: Any) -> str:
    """目录里所有文件的 `名字 → 内容哈希` 的合成指纹。"""
    from pathlib import Path as _P

    r = _P(root)
    if not r.exists():
        return ""
    items = []
    for p in sorted(r.rglob("*")):
        if p.is_file():
            items.append((str(p.relative_to(r)).replace("\\", "/"),
                          E.sha256_bytes(p.read_bytes())[:16]))
    return E.fingerprint(items, n=16)


def _case_no_third_party_imports(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`requirements.txt` 说「零第三方依赖」—— 这句话由**扫源码**来证。

    ⚠️ 一个空的依赖清单看起来跟「忘了写」一模一样，所以那句话必须有
    一个可核对的形式。这里的形式是：扫 `src/kvcache/*.py` + `main.py`
    的顶层 import，逐个对照 `sys.stdlib_module_names`。

    ⚠️ 反向对照：**扫描器必须能看见** `import numpy`。一个永远返回空列表的
    扫描器会让这条用例恒真 —— 而一条恒真的用例与没有用例无法区分。
    """
    from . import pipeline as _P

    scan = _P.scan_imports()
    third = list(scan["third_party_deps"])
    env = ((ctx.get("sources") or {}).get("out/lineage.json") or {}).get(
        "environment") or {}
    declared = env.get("third_party_deps")
    bad: list[str] = []
    if not third and not scan["imported_modules"]:
        bad.append("一个 import 都没扫到 —— 扫描器是空转的")
    if third:
        bad.append(f"扫到第三方依赖：{third}")
    if declared is None:
        bad.append("血缘里没有 environment.third_party_deps")
    elif list(declared) != third:
        bad.append(f"血缘记的是 {list(declared)}，扫出来是 {third}")

    # ---- 反向对照：扫描器必须抓得到 ----
    probe = "import numpy\nfrom click import command\nfrom . import emit\n"
    seen = _P._imports_of_source(probe)
    if not {"numpy", "click"} <= seen:
        bad.append(f"扫描器看不见第三方 import：{sorted(seen)}")
    if "emit" in seen:
        bad.append("相对 import 被当成了包名")

    ok = not bad
    return ok, (f"扫到 {len(scan['imported_modules'])} 个顶层模块，"
                f"其中第三方 {len(third)} 个"
                f"{'：' + ', '.join(third) if third else ''}；"
                f"问题 {len(bad)}" + (f"：{'；'.join(bad)}" if bad else ""))


#: 进程级用例表：`(名字, 断言, 什么情况下会红, 函数)`
ARTIFACT_CASES: tuple[tuple[str, str, str, Any], ...] = (
    ("artifacts_are_strict_json",
     "`out/` 里的 JSON 是严格 JSON（不许裸 NaN / Infinity）",
     "产物里出现 NaN（比如某个比值 0/0 没兜住）时红。"
     "Python 的 json.loads 默认接受 NaN ⇒ 只用默认解析器这条会恒真。",
     _case_strict_json),
    ("report_claims_match_artifacts",
     "报告里每个数字都能回到 `out/` 里的源文件",
     "报告里写死一个数、或产物改了而报告没重生成时红。"
     "⚠️ 报告是唯一无法从内部发现自己错了的产物。",
     _case_claims_match),
    ("report_claims_are_used",
     "每条 claim 都真的出现在报告正文里（没有僵尸 claim）",
     "claim 登记了、正文里却写死了一个别的数时红 —— 那种情况下"
     "「回源核对」全绿，而正文里那个数根本没人核。",
     _case_claims_used),
    ("acceptance_thresholds_can_fail",
     "**元用例**：每条门槛在不可能的阈值下都会红",
     "某条门槛恒真时红。没有它，「17/17 通过」这句话无法证伪。",
     _case_thresholds_can_fail),
    ("scratch_files_are_pruned",
     "`out/` 里 `_` 前缀的临时文件被清掉，且不误删产物",
     "清理规则写宽了（误删产物）或写窄了（残留污染下次运行）时红。",
     _case_scratch_pruned),
    ("readonly_subcommands_do_not_touch_out",
     "跑完全部只读子命令后 `out/` 逐位不变",
     "某个只读命令里加了一行 write_* 时红 —— 那句话只在文档里成立。",
     _case_readonly_untouched),
    ("subcommand_readwrite_markers_match",
     "每个子命令恰好声明一个读写标记，且与 `pipeline` 的清单一致",
     "标记漏写、写两个、或清单与代码分叉时红。README 的契约表拿它核。",
     _case_help_declares),
    ("subcommand_help_shows_marker",
     "`--help` 的**实际输出**里出现那个标记",
     "标记只写在代码里、没进 help 时红。",
     _case_help_output_marks),
    ("figures_are_wellformed_svg",
     "每张图都是能打开的 SVG，且没有 `nan` / `None` 漏进文本",
     "绘图时某个数算成 NaN、或文本里混进 Python 的 None 时红。",
     _case_figures_wellformed),
    ("no_third_party_imports",
     "`requirements.txt` 说「零第三方依赖」—— 由扫源码来证",
     "有人加了一行 `import numpy` 时红。反向对照：扫描器必须能看见"
     " `import numpy`，否则这条是恒真的。",
     _case_no_third_party_imports),
)


def run_artifact_cases(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """跑进程级用例。返回 `[{name, claim, passed, detail, why}]`。"""
    out: list[dict[str, Any]] = []
    for name, claim, why, fn in ARTIFACT_CASES:
        try:
            passed, detail = fn(ctx)
        except Exception as exc:  # noqa: BLE001 - 用例自身出错也要报
            passed, detail = False, f"抛异常：{type(exc).__name__}: {exc}"
        out.append({"name": name, "claim": claim, "why": why,
                    "passed": bool(passed), "detail": detail})
    return out
