"""离散事件模拟：把请求流放进内存系统里跑一遍。

**时钟与步进模型**（必须写在报告的口径表里）：

- 虚拟时间，单位**毫秒**。
- **同步步进**：每一步，所有在跑的请求各前进一个 token；步长 =
  各请求本步代价的**最大值** + 本步发生的搬页代价之和。
  这是 continuous batching 的一个简化，且**不做 chunked prefill** ——
  那属于 `L7-servingoptimizationfactory` 的地界（本项目只研究内存系统）。
  它带来一个可观测的后果：一条在 prefill 的请求会把它这一步拖长
  （`prefill_ms_per_token × 新算 token 数`，量级 100 ms），
  而同一步里其它请求只需要 4 ms。这是**真实现象**，不是 bug。

- 一个**请求**占一个并发槽位；它的 k 条 beam 在同一个槽位里一起前进。
  这与 `W_ref = concurrency × 每请求平均页数` 是同一个口径。

**步内三阶段**（顺序重要）：

1. **到达**：把 `arrival_ms <= now` 的请求放进队列。
2. **填槽**：队列头能入场就入场；进不去就**抢占**一条在跑的请求腾地方。
3. **推进**：每条在跑的请求确保它本步要写的块有页（要不到 → 抢占），
   然后前进一个 token。

⚠️ **抢占是内存系统的必然产物，不是异常路径**。分配失败（池里全是
正在被引用的页）时唯一能腾出空间的只有「收回某条请求的页」。
它的代价是那条请求要重算 —— 而重算能不能避免，取决于 `prefix`：
开了它，被收回的块还留在内容表里，重新入场时能捞回来（`peek` 在数这个）；
关掉它，一切从头开始。

⚠️ **时间轴必须严格前进**（否则死循环，而且是在 `max_steps` 上才暴露）。
保证它的机制是：本步拿不到页的请求**自己退回队列**（`preempt(rq)`），
于是「在跑的集合」会缩小；缩到空时主循环走「空转」分支 ——
要么跳到下一次到达，要么把队里进不来的全部拒绝。每一步都有进展。

⚠️ **死循环的两道闸**：`sim.max_preemptions_per_seq`（一条序列被抢太多
次就拒绝）与 `sim.max_steps`（步数上限，超了**抛异常**而不是静默截断）。
静默截断会让「跑完了」冒充「跑对了」，而两者的产物长得一模一样。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from . import memory as MEM
from . import model as M
from . import policies as P
from . import schema as S
from . import workload as W

#: 判定「命中」的来源（省了算力）。
#:
#: ⚠️ **`held` 刻意不在这个集合里。** `held` 的含义是「这一页本来就已经
#: 登记给这条序列了」—— 它不是复用**别处**算过的内容，而是同一次入场里
#: 的重复请求。它出现的路径只有一个：`ensure_for` 的重试循环
#: （第 0 条 beam 拿到了页、第 1 条失败 ⇒ 整体重试 ⇒ 第 0 条变成 `held`）。
#: 把它算成命中会造成两个后果，而且都不报错：
#:
#: 1. **同一个块被重复计数**：重试几次就计几次命中，于是命中数 > 块数。
#: 2. **`prefix=off` 时命中率不为 0**。实测 `prefix=off` 的格子里
#:    `hit_blocks = 2`（`prefix_lookups` 却是 0）—— 一个「前缀缓存关掉了
#:    却仍然有前缀命中」的读数。它小到 0.01%，但它是**假的**：
#:    `prefix_hit_frac` 这个数就再也解释不清了。
#:    一条只能靠「它很小」来自我辩护的判据，等于没有判据。
HIT_SOURCES = frozenset({"shared", "copied", "restored"})

#: 已经登记给该序列、无需重新分配的块（**不是**命中，只记账）。
HELD_SOURCE = "held"

#: 拒绝原因（报告里按这个分组）
REJECT_WAIT = "wait_timeout"
#: 非分页模式：池里空闲页够，但没有一段**连续**的够长
REJECT_SIZE = "fragmented"
#: 池里全是正在被引用的页，且不允许回收 / 没得回收
REJECT_NOPAGE = "no_page"
REJECT_PREEMPT = "preempt_limit"
#: 没有在跑的请求，池子却装不下队首 —— 状态冻结，剩下的永远进不来
REJECT_INFEASIBLE = "infeasible"
#: 这条请求**本身**就装不下池子（它要的页数 > 容量）。
#: ⚠️ 单独一类而不是并进 `wait_timeout`：前者的修法是「加容量 / 减小
#: beam 宽度」，后者的修法是「加并发槽位 / 降到达率」—— 两件事。
REJECT_TOO_LARGE = "too_large"

#: 调试开关：`KV_DEBUG_ORPHANS=1` 时，一旦出现「没有在跑的请求、却有序列
#: 还占着页」就当场抛异常。这条不变量平时由 `metrics` 的
#: `page_table_drained` 在**收尾**时检查，但收尾检查发现不了
#: 「中途泄漏、末尾又被别的路径清掉」那种情况。
import os as _os

_DEBUG_ORPHANS = _os.environ.get("KV_DEBUG_ORPHANS") == "1"


# --------------------------------------------------------------------------
# 代价模型
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CostModel:
    """把「搬了几页」换算成毫秒。**假设的唯一居所。**"""

    prefill_ms_per_token: float
    decode_ms_per_token: float
    admission_ms: float
    transfer_setup_ms: float
    offload_page_ms: float
    restore_page_ms: float
    copy_page_ms: float

    @classmethod
    def build(cls, cfg: dict[str, Any], hw: M.HardwareSpec,
              dv: M.Derived) -> "CostModel":
        sim = cfg["sim"]
        mem = cfg["memory"]
        pt = int(mem["page_tokens"])
        setup = float(sim["transfer_setup_ms"])
        # 纯链路搬运（秒）→ 毫秒，再乘配置里的倍率，再加**每次**的固定开销
        link_ms = M.offload_page_cost_s(hw, dv, pt) * 1000.0
        # GPU 内的页拷贝是「读一遍 + 写一遍」⇒ 乘 2
        gpu_copy_ms = (M.kv_bytes_per_page(dv, pt) * 2.0
                       / hw.bandwidth_bytes_per_s * 1000.0)
        return cls(
            prefill_ms_per_token=float(sim["prefill_ms_per_token"]),
            decode_ms_per_token=float(sim["decode_ms_per_token"]),
            admission_ms=float(sim["admission_ms"]),
            transfer_setup_ms=setup,
            offload_page_ms=link_ms * float(mem["offload_cost_mult"]) + setup,
            restore_page_ms=link_ms * float(mem["restore_cost_mult"]) + setup,
            copy_page_ms=gpu_copy_ms + setup,
        )

    def of_moves(self, moves: dict[str, int]) -> float:
        """一次块级操作的搬页代价（毫秒）。`discard` 不花时间。"""
        if not moves:
            return 0.0
        return (moves.get("copy", 0) * self.copy_page_ms
                + moves.get("offload", 0) * self.offload_page_ms
                + moves.get("restore", 0) * self.restore_page_ms)

    def to_dict(self) -> dict[str, float]:
        return {
            "prefill_ms_per_token": self.prefill_ms_per_token,
            "decode_ms_per_token": self.decode_ms_per_token,
            "admission_ms": self.admission_ms,
            "transfer_setup_ms": self.transfer_setup_ms,
            "offload_page_ms": self.offload_page_ms,
            "restore_page_ms": self.restore_page_ms,
            "copy_page_ms": self.copy_page_ms,
        }


# --------------------------------------------------------------------------
# 运行中的请求
# --------------------------------------------------------------------------


@dataclass(slots=True)
class RunningReq:
    req: W.Request
    admitted_ms: float
    #: 还没算的 prompt token 数（命中省掉的不算）
    prefill_remaining: int
    #: 入场时**捞回来**的 prompt token 数（命中记账）
    reused_tokens: int
    #: 已经解出来的 output token 数
    decoded: int
    ttft_ms: float | None = None
    #: 本步没拿到页 —— 本步不前进，且会被退回队列
    stalled: bool = False
    #: 已被移回队列（被抢占）—— 本步不再处理
    requeued: bool = False

    @property
    def output_tokens(self) -> int:
        return self.req.output_tokens

    @property
    def done(self) -> bool:
        return self.prefill_remaining <= 0 and self.decoded >= self.output_tokens


# --------------------------------------------------------------------------
# 结果
# --------------------------------------------------------------------------


@dataclass(slots=True)
class SimResult:
    mech: S.Mechanisms
    capacity_pages: int
    rows: list[dict[str, Any]]
    mem: dict[str, int]
    totals: dict[str, float]
    reject_reasons: dict[str, int]
    steps: int
    wall_ms: float
    stream_fingerprint: str
    audit: list[str]
    cost: dict[str, float]

    @property
    def ok(self) -> bool:
        return not self.audit


# --------------------------------------------------------------------------
# 主循环
# --------------------------------------------------------------------------


def simulate(cfg: dict[str, Any], wl: W.Workload, mech: S.Mechanisms,
             capacity_pages: int,
             future: P.FutureUses | None = None) -> SimResult:
    """把 `wl` 放进一个 `capacity_pages` 页的内存系统里跑完。

    ⚠️ **第一件事是把请求流上的运行期状态清零。** 这不是洁癖：
    消融矩阵的 160 格**共用同一条 `Workload`**，而模拟会写
    `Sequence.n_preempted` / `decoded_tokens` / `n_hit_blocks` /
    `finished_at_ms`。没有这一行时，第 2 格会看到第 1 格留下的状态 ——
    实测同一份配置连跑三次给出 `n_completed = 582 / 584 / 584`、
    `gpu_alloc_total = 49761 / 35379 / 33595`。每一格看起来都正常，
    但**整张矩阵不可比**，而且「同一份配置跑两次产物逐位相同」
    这条验收判据必然失败。

    放在 `simulate` 里面（而不是要求调用方记得调）是刻意的：
    一个「调用方要记得做的初始化」迟早会被漏掉一次，
    而漏掉的那一次不会报错。清零之后本函数对同一条流是**幂等**的，
    这条性质由 `invariants.py` 的一条对抗用例盯着。
    """
    wl.reset_runtime()
    sim = cfg["sim"]
    pt = mech.page_tokens
    hw = M.load_hardware(cfg["deployment"]["hardware"],
                         cfg["paths"]["hardware_dir"])
    dv = M.derive(M.load_model(cfg["deployment"]["model"],
                               cfg["paths"]["models_dir"]))
    cost = CostModel.build(cfg, hw, dv)

    sel = P.make_selector(mech.evict_policy, future)
    ms = MEM.MemorySystem(mech, capacity_pages,
                          int(cfg["memory"]["cpu_pool_pages"]),
                          pt, float(cfg["memory"]["cpu_residency_ms"]))
    if future is not None:
        P.attach_future(ms, future)

    #: ⚠️ 把这些方法**绑定一次**。`ms.ensure_slot` / `cost.of_moves` 这类
    #: 属性访问每次都会新建一个 bound method —— 一轮完整运行里
    #: `ensure_slot` 被调用几百万次，仅这一项就是可观的分配。
    #: 绑定的是实例方法，坏的子类实现（`invariants` 里的 `_SloppyMS` 等）
    #: 依然会被调到。
    ensure_slot = ms.ensure_slot
    release_sequence = ms.release_sequence
    mark_computed = ms.mark_computed
    peek = ms.peek
    lookup = ms.ptable.lookup
    of_moves = cost.of_moves

    conc = int(cfg["engine"]["concurrency"])
    max_wait = float(cfg["pressure"]["max_wait_ms"])
    max_preempt = int(sim["max_preemptions_per_seq"])
    max_steps = int(sim["max_steps"])
    headroom = S.blocks(int(cfg["workload"]["output_len"]["max"]), pt)

    # ---- 状态 ----
    requests = wl.requests
    n_all = len(requests)
    next_idx = 0
    #: ⚠️ `deque` 而不是 `list`：抢占会把请求 `appendleft` 回队首，
    #: 入场/空转会 `popleft`。`list.pop(0)` / `list.insert(0, ...)` 每次
    #: 都要搬移整个列表 —— 一轮运行里这个队列被进出几十万次。
    #: 队列顺序与 list 版本完全一致。
    queue: deque[W.Request] = deque()
    running: list[RunningReq] = []
    rows: list[dict[str, Any]] = []
    reasons: dict[str, int] = {REJECT_WAIT: 0, REJECT_SIZE: 0,
                              REJECT_NOPAGE: 0, REJECT_PREEMPT: 0,
                              REJECT_INFEASIBLE: 0, REJECT_TOO_LARGE: 0}
    op = 0
    now = 0.0
    steps = 0
    totals: dict[str, float] = {
        "prefill_tokens_computed": 0.0, "prefill_tokens_reused": 0.0,
        "decode_tokens": 0.0, "compute_ms": 0.0, "move_ms": 0.0,
        "admission_ms": 0.0, "preemptions": 0.0, "self_preempts": 0.0,
        "hit_blocks": 0.0, "copied_blocks": 0.0, "held_blocks": 0.0,
        "hit_shared_blocks": 0.0, "hit_private_blocks": 0.0,
        "hit_output_blocks": 0.0,
        #: 共享块的机会 / 命中，按**首次入场**与**重新入场**分开。
        #: ⚠️ 不分的话 `shared_hit_rate` 会随压力**上升**（实测 0.757 → 0.892），
        #: 因为被抢占的请求重新入场时每一次都会再命中一次 ——
        #: 分子分母同时膨胀，而比值上升。一个「压力越大缓存越准」的假象。
        #: 真正的压力效应要看**首次入场**那一栏：那里每一次机会都是新的。
        "eligible_shared_blocks_first": 0.0,
        "eligible_shared_blocks_re": 0.0,
        "hit_shared_blocks_first": 0.0,
        "hit_shared_blocks_re": 0.0,
        "admitted_blocks": 0.0, "admitted_prompt_blocks": 0.0,
        "eligible_shared_blocks": 0.0,
    }

    def reject(req: W.Request, reason: str, waited: float) -> None:
        reasons[reason] += 1
        rows.append({
            "rid": req.rid, "cls": req.cls, "beam_width": req.beam_width,
            "status": "rejected", "reason": reason,
            "arrival_ms": req.arrival_ms, "admitted_ms": None,
            "finished_ms": None, "latency_ms": None, "ttft_ms": None,
            "wait_ms": waited, "prompt_blocks": req.prompt_blocks,
            "total_blocks": req.total_blocks, "hit_blocks": 0,
            "shared_blocks": req.shared_blocks,
            "reused_tokens": 0, "n_preempted": req.seqs[0].n_preempted,
        })

    # ---- 牺牲品 / 抢占 ----
    def pick_victim(avoid: RunningReq | None) -> RunningReq | None:
        """挑一条**别的**请求当牺牲品。`avoid` 是正在要页的那条。

        ⚠️ 刻意**不**回退到 `avoid` 自己。自己抢自己在语义上是「退回队列」，
        那是调用方（`advance_step`）的事 —— 混进选择器里会让
        「抢了谁」这个读数变得说不清（一次分配失败可能同时是抢占和退队）。
        """
        cands = [x for x in running if x is not avoid and not x.requeued]
        if not cands:
            return None
        # 最近入场的先被抢（LIFO）；平局按 rid（确定性）
        return max(cands, key=lambda x: (x.admitted_ms, x.req.rid))

    def preempt(rq: RunningReq) -> None:
        """收回一条请求的全部页，把它退回队列（或按上限拒绝）。"""
        nonlocal op
        for seq in rq.req.seqs:
            release_sequence(seq)
            seq.n_preempted += 1
        rq.requeued = True
        rq.stalled = False
        if rq in running:
            running.remove(rq)
        totals["preemptions"] += 1
        if rq.req.seqs[0].n_preempted > max_preempt:
            reject(rq.req, REJECT_PREEMPT, now - rq.req.arrival_ms)
            return
        queue.appendleft(rq.req)

    # ---- 入场 ----
    def try_admit(req: W.Request) -> tuple[bool, float, str]:
        """返回 `(是否入场, 搬页毫秒, 失败原因)`。失败时**已回滚**。"""
        nonlocal op
        move = 0.0
        need = req.prompt_blocks + headroom
        # 1) 预留（只有 paged=off 才真的做事）
        for seq in req.seqs:
            o = ms.reserve_sequence(seq, need, op, now, sel)
            op += 1
            move += of_moves(o.moves)
            if not o.ok:
                for s2 in req.seqs:
                    release_sequence(s2)
                return False, move, REJECT_SIZE
        # 2) prompt 块
        #: ⚠️ 命中计数**先攒在局部变量里，成功入场才提交**。
        #: 直接往 `totals` 里加会出一个静默的错：`try_admit` 可能在第 5 块
        #: 失败并回滚，但前 4 块的命中已经记进去了 —— 而
        #: `eligible_shared_blocks`（分母）只在成功时加。于是
        #: `shared_hit_rate` 到过 **1.1088**（命中数 > 机会数）。
        #: 与 `held` 那次是同一类错：**在一条会回滚的路径上记账**。
        hit_blocks = 0
        n_shared = 0
        n_private = 0
        n_copied = 0
        n_held = 0
        #: 按序列下标的命中 / 拷贝计数。直接按下标累加，省掉两层
        #: 「先 append (si, n)、再二次汇总」的临时表 —— 这个函数在一轮
        #: 完整运行里被调用十几万次，每次多几百个元组就是可观的分配。
        seqs = req.seqs
        n_seqs = len(seqs)
        prompt_blocks = req.prompt_blocks
        per_seq_hits = [0] * n_seqs
        per_seq_copies = [0] * n_seqs
        #: ⚠️ **本次入场内部**的已知内容表（块键 → 页号）。
        #: 它让 beam 组的 k 条序列能共享同一段 prompt —— 真实引擎里这段
        #: prompt 只 prefill 一次。没有它，第 1 条 beam 入场时第 0 条的块
        #: 还没进全局内容表（那要等阶段 C 算完），于是被当成全新块再分配，
        #: 注入的 `beam_group_frac` 就完全测不回来（实测容量 20000 页、
        #: 零压力下 `shared_hit_rate` 仍只有 0.305，按注入量应在 0.75 上下）。
        #: 作用域刻意限制在**这一次入场调用**内 —— 出了 `try_admit` 就没了，
        #: 所以不会让「还没算的块」被别的请求命中。
        known: dict[str, int] = {}
        for si, seq in enumerate(seqs):
            #: 这几个量在块循环里不变；属性访问在十几万次入场里会被放大。
            keys = seq.block_keys
            n_blocks = seq.prompt_blocks
            n_shared_blocks = seq.shared_blocks
            group_key = seq.group_key
            sid = seq.sid
            for i in range(n_blocks):
                key = keys[i]
                o = ensure_slot(seq, i, key, op, now, sel, known)
                op += 1
                move += of_moves(o.moves)
                if not o.ok:
                    for s2 in seqs:
                        release_sequence(s2)
                    return False, move, o.reason
                pid = lookup(sid, i)
                if pid is not None:
                    known.setdefault(key, pid)
                if o.source in HIT_SOURCES:
                    hit_blocks += 1
                    per_seq_hits[si] += 1
                    # ⚠️ 命中按**种类**分开记，否则 `shared_hit_rate` 的
                    #    分子与分母不是一个口径（分母只数**共享**块）。
                    if i < n_shared_blocks and group_key:
                        n_shared += 1
                    else:
                        n_private += 1
                    if o.source == "copied":
                        n_copied += 1
                        per_seq_copies[si] += 1
                    # 命中的块内容**已经存在** ⇒ 现在就可以进内容表
                    mark_computed(sid, i, key)
                elif o.source == HELD_SOURCE:
                    n_held += 1

        # ---- 提交（只有走到这里才是一次**成功**的入场）----
        #: 这次入场是「首次」还是「被抢占后重新入场」。
        #: 重新入场的每一次机会都已经被上一条序列试过了 ⇒ 命中率天然更高。
        is_re = seqs[0].n_preempted > 0
        totals["hit_blocks"] += float(hit_blocks)
        totals["hit_shared_blocks"] += float(n_shared)
        totals["hit_shared_blocks_re" if is_re
               else "hit_shared_blocks_first"] += float(n_shared)
        totals["hit_private_blocks"] += float(n_private)
        totals["copied_blocks"] += float(n_copied)
        totals["held_blocks"] += float(n_held)
        for si, seq in enumerate(seqs):
            seq.n_hit_blocks += per_seq_hits[si]
            seq.n_copied_blocks += per_seq_copies[si]
        #: ⚠️ **按序列**记 prefill 的账，不按请求。
        #:
        #: 原来写的是 `reused = min(prompt_tokens, hit_blocks * pt)`，
        #: 再 `prefill_tokens_reused += reused * beam_width`。那是一个
        #: 会把 beam 组记成 **100% 复用**的写法：beam 1..k−1 的命中把
        #: `hit_blocks` 顶到 ≥ 一条 prompt 的长度，于是 `reused` 取到上界
        #: `prompt_tokens`，`computed` 变成 0，然后两边各乘 k。
        #: 实测后果：无压力档 `prefill_reuse_frac = 0.7400`，而按
        #: 「beam 的第一条必须真算」修正后的注入上界只有 **0.5768** ——
        #: 差 0.16，读起来像「缓存省出了比注入更多的东西」，其实是记账错了。
        #: 按序列记之后两边对得上（见 `expectations.E6`）。
        #:
        #: 口径：`reused_i = min(prompt_tokens_i, hits_i × page_tokens)`，
        #: `computed_i = prompt_tokens_i − reused_i`，再对**所有 beam** 求和。
        #: 于是 `prefill_reuse_frac` 的分母是「被入场请求的全部 prompt token」。
        reused = 0
        computed = 0
        for si, seq in enumerate(seqs):
            r = min(seq.prompt_tokens, per_seq_hits[si] * pt)
            reused += r
            computed += seq.prompt_tokens - r
        # 3) 捞回已经解出来的 output 块（被抢占过的请求才有）
        prev_decoded = seqs[0].decoded_tokens
        recovered = 0
        if prev_decoded > 0:
            base = seqs[0].prompt_blocks
            prev_keys = seqs[0].block_keys
            for b in range(S.blocks(prev_decoded, pt)):
                if not peek(prev_keys[base + b], now):
                    break
                recovered += pt
        decoded = min(prev_decoded, recovered)
        for seq in seqs:
            seq.computed_tokens = 0
            seq.decoded_tokens = decoded
        running.append(RunningReq(
            req=req, admitted_ms=now,
            prefill_remaining=max(0, computed),
            reused_tokens=reused, decoded=decoded))
        totals["prefill_tokens_reused"] += reused
        totals["admission_ms"] += cost.admission_ms
        # 入场记账：分母（这条请求本来要多少块、多少块是「可复用的」）
        totals["admitted_blocks"] += float(req.total_blocks)
        totals["admitted_prompt_blocks"] += float(prompt_blocks * n_seqs)
        elig = float(req.shared_blocks * n_seqs)
        totals["eligible_shared_blocks"] += elig
        totals["eligible_shared_blocks_re" if is_re
               else "eligible_shared_blocks_first"] += elig
        return True, move, ""

    def fill_slots() -> float:
        move = 0.0
        guard = 0
        while len(running) < conc and queue:
            guard += 1
            if guard > 4 * conc + 16:
                break
            ok, mc, _why = try_admit(queue[0])
            move += mc
            if ok:
                queue.popleft()
                continue
            v = pick_victim(None)
            if v is None:
                break
            preempt(v)
        return move

    # ---- 推进 ----
    def ensure_for(rq: RunningReq, bidx: int) -> tuple[bool, float]:
        """确保这条请求的**所有 beam** 的第 `bidx` 块都有页。"""
        nonlocal op
        move = 0.0
        for _ in range(4):
            failed = False
            for seq in rq.req.seqs:
                key = seq.block_keys[bidx]
                o = ensure_slot(seq, bidx, key, op, now, sel)
                op += 1
                move += of_moves(o.moves)
                if not o.ok:
                    failed = True
                    break
                if o.source in HIT_SOURCES:
                    seq.n_hit_blocks += 1
                    totals["hit_blocks"] += 1.0
                    if bidx < seq.prompt_blocks:
                        if bidx < seq.shared_blocks and seq.group_key:
                            totals["hit_shared_blocks"] += 1.0
                        else:
                            totals["hit_private_blocks"] += 1.0
                    else:
                        totals["hit_output_blocks"] += 1.0
                    if o.source == "copied":
                        seq.n_copied_blocks += 1
                        totals["copied_blocks"] += 1.0
                elif o.source == HELD_SOURCE:
                    totals["held_blocks"] += 1.0
                mark_computed(seq.sid, bidx, key)
            if not failed:
                return True, move
            v = pick_victim(rq)
            if v is None:
                return False, move
            preempt(v)
        return False, move

    def advance_step() -> float:
        compute = 0.0
        move = 0.0
        # 阶段 A：确保本步要写的块都有页
        for rq in list(running):
            if rq.requeued:
                continue
            rq.stalled = False
            if rq.prefill_remaining <= 0 and rq.decoded < rq.output_tokens:
                if rq.decoded % pt == 0:
                    bidx = rq.req.prompt_blocks + rq.decoded // pt
                    ok, mc = ensure_for(rq, bidx)
                    move += mc
                    if not ok:
                        rq.stalled = True
                        continue
            c = (rq.prefill_remaining * cost.prefill_ms_per_token
                 if rq.prefill_remaining > 0 else cost.decode_ms_per_token)
            if c > compute:
                compute = c
        # 阶段 B：拿不到页的请求退回队列（保证时间轴前进）
        for rq in list(running):
            if rq.stalled and rq in running:
                totals["self_preempts"] += 1
                preempt(rq)
        # 阶段 C：前进一个 token
        for rq in list(running):
            if rq.requeued or rq.stalled:
                continue
            if rq.prefill_remaining > 0:
                # `prefill_remaining` 是**全部 beam 加起来的**新算 token 数
                # （见 `try_admit` 的记账口径），所以这里不再乘 `beam_width`。
                totals["prefill_tokens_computed"] += rq.prefill_remaining
                for seq in rq.req.seqs:
                    keys = seq.block_keys
                    for i in range(seq.prompt_blocks):
                        mark_computed(seq.sid, i, keys[i])
                rq.prefill_remaining = 0
                if rq.ttft_ms is None:
                    rq.ttft_ms = now
            elif rq.decoded < rq.output_tokens:
                rq.decoded += 1
                totals["decode_tokens"] += rq.req.beam_width
                for seq in rq.req.seqs:
                    seq.decoded_tokens = rq.decoded
        totals["compute_ms"] += compute
        totals["move_ms"] += move
        return compute + move

    def finish(rq: RunningReq) -> None:
        for seq in rq.req.seqs:
            release_sequence(seq)
            seq.finished_at_ms = now
        rows.append({
            "rid": rq.req.rid, "cls": rq.req.cls,
            "beam_width": rq.req.beam_width, "status": "completed",
            "reason": "", "arrival_ms": rq.req.arrival_ms,
            "admitted_ms": rq.admitted_ms, "finished_ms": now,
            "latency_ms": now - rq.req.arrival_ms,
            "ttft_ms": (rq.ttft_ms - rq.req.arrival_ms
                        if rq.ttft_ms is not None else None),
            "wait_ms": rq.admitted_ms - rq.req.arrival_ms,
            "prompt_blocks": rq.req.prompt_blocks,
            "total_blocks": rq.req.total_blocks,
            "shared_blocks": rq.req.shared_blocks,
            "hit_blocks": sum(s.n_hit_blocks for s in rq.req.seqs),
            "reused_tokens": rq.reused_tokens,
            "n_preempted": rq.req.seqs[0].n_preempted,
        })

    # ---- 主循环 ----
    while next_idx < n_all or queue or running:
        steps += 1
        if steps > max_steps:
            raise RuntimeError(
                f"超过 sim.max_steps={max_steps} 步仍未跑完"
                f"（已结案 {len(rows)} / {n_all}）—— 拒绝静默截断")

        # (1) 到达
        while next_idx < n_all and requests[next_idx].arrival_ms <= now:
            r = requests[next_idx]
            # 单条请求要的页数就超过整个池子 ⇒ 它**永远**进不来。
            # ⚠️ 在这里判掉而不是等它超时：否则它会堵在队首，
            #    把它后面所有**装得下**的请求一起拖到 `wait_timeout`，
            #    而产物上看起来只是「等待超时偏多」。
            need_pages = (max(r.prompt_blocks + headroom, r.total_blocks)
                          if not mech.paged else r.total_blocks)
            if need_pages > capacity_pages:
                reject(r, REJECT_TOO_LARGE, 0.0)
            else:
                queue.append(r)
            next_idx += 1

        # (2) 填槽（入场时的搬页代价也算进这一步）
        now += fill_slots()

        # (3) 空转：没有在跑的
        if not running:
            if _DEBUG_ORPHANS and ms.ptable.rows:
                raise RuntimeError(
                    f"孤儿页表：running 为空，但 ptable 还有 "
                    f"{len(ms.ptable.rows)} 条序列登记 {sorted(ms.ptable.rows)}，"
                    f"gpu_used={ms.gpu.used}")
            if next_idx < n_all:
                now = max(now, requests[next_idx].arrival_ms)
                continue
            # 没有在跑的、也没有未来的到达 ⇒ 状态**冻结**了：
            # 池子里没有任何东西会自己松开，所以队里进不来的会永远进不来。
            #
            # ⚠️ 必须**逐个**试，不能拿队首的失败把整队一起拒掉。
            #    队首可能只是「自己太大」（`too_large` 已在上游拦掉，
            #    但 `fragmented` 仍可能只卡住某一条），而它后面
            #    装得下的请求还很多。按队首一刀切会一次误杀几百条，
            #    而产物上只表现为「拒绝数偏高」—— 看起来像压力大。
            admitted_any = False
            while queue:
                ok, mc, why = try_admit(queue[0])
                now += mc
                if ok:
                    queue.popleft()
                    admitted_any = True
                    break
                r = queue.popleft()
                reject(r, why or REJECT_INFEASIBLE, now - r.arrival_ms)
            if not admitted_any:
                break
            continue

        # (4) 推进
        now += advance_step()

        # (5) 完成
        for rq in list(running):
            if rq.requeued:
                continue
            if rq.done:
                finish(rq)
                running.remove(rq)

        # (6) 等待超时
        keep: list[W.Request] = []
        for r in queue:
            if (now - r.arrival_ms) > max_wait:
                reject(r, REJECT_WAIT, now - r.arrival_ms)
            else:
                keep.append(r)
        queue.clear()
        queue.extend(keep)

    # ---- 结局记账 ----
    n_done = sum(1 for r in rows if r["status"] == "completed")
    n_rej = sum(1 for r in rows if r["status"] == "rejected")
    totals["n_requests"] = float(n_all)
    totals["n_completed"] = float(n_done)
    totals["n_rejected"] = float(n_rej)
    totals["unaccounted"] = float(n_all - n_done - n_rej)
    totals["steps"] = float(steps)
    totals["wall_ms"] = now

    return SimResult(
        mech=mech, capacity_pages=capacity_pages, rows=rows,
        mem=ms.snapshot(), totals=totals, reject_reasons=dict(reasons),
        steps=steps, wall_ms=now, stream_fingerprint=wl.stream_fingerprint(),
        audit=ms.audit(), cost=cost.to_dict(),
    )
