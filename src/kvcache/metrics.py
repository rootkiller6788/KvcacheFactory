"""读数层：把一次模拟变成一张**扁平的数字表**，外加一组**守恒律判据**。

两条纪律贯穿本模块：

1. **一个数字只从一处来。** 全部读数要么来自 `SimResult.rows`（逐请求），
   要么来自 `SimResult.mem`（页记账），要么来自 `SimResult.totals`
   （步进记账）。**没有**任何数字是从配置里抄的 —— 配置改一次就会
   变成谎话的那种数，一个都不许进报告。

2. **每一条守恒律都要能红。** `checks` 里的每一项都对应一个具体的错，
   而 `invariants.py` 里逐条有反例把它弄红。恒真的判据与没有判据
   在产物里长得一模一样。

⚠️ **`capacity_violations` 的定义**：它**不是**「`gpu_used > capacity`
的次数」（那件事不可能发生 —— `PageArena` 在分配前就返回 `None`）。
它是**分配失败**的次数，也就是「压力真的把池子用满过」的读数。
把它定义成前者的话，它会恒等于 0，于是一条安全底线伪装成了一条
「压力是否成立」的判据。
"""

from __future__ import annotations

import math
from typing import Any

from . import schema as S
from . import simulate as SIM


def _pct_sorted(xs: list[float], p: float) -> float:
    """分位数（线性插值，`numpy` 的默认口径）。`xs` **必须已升序**。

    ⚠️ 单独拆出来是因为 `build` 同一格要算 p50/p95/p99 三个分位数：
    每个都调一次 `_pct` 会对同一张表排序三次；而一格里的完成数有几百，
    160 格 × 3 次排序是纯浪费。分成「排一次 + 查三次」，
    插值公式与 `_pct` 逐字相同（所以读数逐位一致）。
    """
    if not xs:
        return 0.0
    if len(xs) == 1:
        return float(xs[0])
    pos = p * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def _pct(values: list[float], p: float) -> float:
    """分位数（线性插值）。空表返回 0。单次查询版本，内部排序。"""
    return _pct_sorted(sorted(values), p)


def build(res: SIM.SimResult, wl: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """把一次模拟收成一张扁平表。"""
    rows = res.rows
    done = [r for r in rows if r["status"] == "completed"]
    rej = [r for r in rows if r["status"] == "rejected"]
    lat = [float(r["latency_ms"]) for r in done]
    lat_sorted = sorted(lat)
    ttft = [float(r["ttft_ms"]) for r in done if r["ttft_ms"] is not None]
    wait = [float(r["wait_ms"]) for r in done]

    m = res.mem
    t = res.totals
    page_bytes = _page_bytes(cfg)

    wall_s = max(1e-9, res.wall_ms / 1000.0)
    #: ⚠️ 直接问 `wl` 要「到达跨度」，不调 `summarize()`。后者会重算
    #: 整条流的分类统计 / 去重上界 / 滑动窗口 —— 160 格各一份，
    #: 而这里只需要一个数。
    span_ms = float(wl.arrival_span_ms())
    span_s = max(1e-9, span_ms / 1000.0)

    n_req = len(rows)
    n_done = len(done)
    n_rej = len(rej)

    # ---- 页记账 ----
    gpu_alloc = int(m["gpu_alloc_total"])
    gpu_rel = int(m["gpu_release_total"])
    cpu_alloc = int(m["cpu_alloc_total"])
    cpu_rel = int(m["cpu_release_total"])
    offloads = int(m["offloads"])
    restores = int(m["restores"])
    copies = int(m["copies"])

    moved_pages = offloads + restores + copies
    #: 页被复用（命中）的次数。它是**去重省下的页数**的下界：
    #: 每一次命中都避免了一次新分配。
    hits = int(t["hit_blocks"])
    copied_hits = int(t["copied_blocks"])
    hit_shared = int(t["hit_shared_blocks"])
    hit_private = int(t["hit_private_blocks"])
    hit_output = int(t["hit_output_blocks"])

    admitted_blocks = float(t["admitted_blocks"])
    prompt_blocks = float(t["admitted_prompt_blocks"])
    eligible = float(t["eligible_shared_blocks"])
    computed_tokens = float(t["prefill_tokens_computed"])
    reused_tokens = float(t["prefill_tokens_reused"])

    out: dict[str, Any] = {
        # ---- 口径 ----
        "label": res.mech.sid,
        "mechanism_mask": res.mech.mask,
        "mechanisms_on": "+".join(res.mech.on) or "none",
        "evict_policy": res.mech.evict_policy,
        "page_tokens": res.mech.page_tokens,
        "capacity_pages": res.capacity_pages,
        "stream_fingerprint": res.stream_fingerprint,
        # ---- 结局 ----
        "n_requests": n_req,
        "n_completed": n_done,
        "n_rejected": n_rej,
        "completed_frac": _div(n_done, n_req),
        "rejected_wait_timeout": res.reject_reasons.get(SIM.REJECT_WAIT, 0),
        "rejected_fragmented": res.reject_reasons.get(SIM.REJECT_SIZE, 0),
        "rejected_no_page": res.reject_reasons.get(SIM.REJECT_NOPAGE, 0),
        "rejected_preempt_limit": res.reject_reasons.get(SIM.REJECT_PREEMPT, 0),
        "rejected_infeasible": res.reject_reasons.get(SIM.REJECT_INFEASIBLE, 0),
        "rejected_too_large": res.reject_reasons.get(SIM.REJECT_TOO_LARGE, 0),
        # ---- 时延 ----
        "latency_mean_ms": _mean(lat),
        "latency_p50_ms": _pct_sorted(lat_sorted, 0.50),
        "latency_p95_ms": _pct_sorted(lat_sorted, 0.95),
        "latency_p99_ms": _pct_sorted(lat_sorted, 0.99),
        "ttft_mean_ms": _mean(ttft),
        "ttft_p95_ms": _pct(ttft, 0.95),
        "wait_mean_ms": _mean(wait),
        "throughput_rps": n_done / wall_s,
        "goodput_rps": n_done / span_s,
        # ---- 页 ----
        "gpu_capacity_pages": int(m["gpu_capacity"]),
        "gpu_peak_pages": int(m["gpu_peak"]),
        "gpu_peak_frac": _div(int(m["gpu_peak"]), int(m["gpu_capacity"])),
        "gpu_used_final": int(m["gpu_used"]),
        "cpu_peak_pages": int(m["cpu_peak"]),
        "cpu_used_final": int(m["cpu_used"]),
        "cpu_capacity_pages": int(m["cpu_capacity"]),
        "cached_blocks_final": int(m["cached_blocks"]),
        "gpu_alloc_total": gpu_alloc,
        "gpu_release_total": gpu_rel,
        "cpu_alloc_total": cpu_alloc,
        "cpu_release_total": cpu_rel,
        # ---- 机制动作 ----
        "offloads": offloads,
        "restores": restores,
        "evictions": int(m["evictions"]),
        "copies": copies,
        "cpu_dropped": int(m["cpu_dropped"]),
        "cpu_expired": int(m["cpu_expired"]),
        "thrash_events": int(m["thrash_events"]),
        "alloc_failures": int(m["alloc_failures"]),
        "preemptions": int(t["preemptions"]),
        "self_preempts": int(t["self_preempts"]),
        "reserved_pages": int(m["reserved_pages"]),
        # ---- 前缀缓存 ----
        "hit_blocks": hits,
        "copied_hits": copied_hits,
        "held_blocks": int(t["held_blocks"]),
        #: 命中的**种类**拆分。⚠️ 这个拆分是本项目一次真翻车之后加的：
        #: `hit_blocks` 里混着三种东西 —— ①共享块命中（前缀缓存的**真正收益**）、
        #: ②重新入场时命中自己算过的**私有** prompt 块、③重新入场时命中
        #: 自己算过的 **output** 块。而 `eligible_shared_blocks` 只数①的机会。
        #: 不拆开时 `prefix_hit_frac = hits / eligible` 会到 **1.095**
        #: （命中数大于机会数）—— 一个不可能的数，而它看起来只是「命中率很高」。
        "hit_shared_blocks": hit_shared,
        "hit_private_blocks": hit_private,
        "hit_output_blocks": hit_output,
        #: 重新入场捞回自己的成果（②+③）—— 与「共享前缀」是两件事。
        "hit_self_blocks": hit_private + hit_output,
        #: 块键**解析到已有页**的次数（内存系统独立计数，含 `known` 表命中）。
        #: 它是 `hit_blocks` 的对照量 —— 见 `_checks["hits_within_lookups"]`。
        "hit_lookups": int(m["hit_lookups"]),
        #: 其中来自**同一请求内 beam 组** prompt 复用的次数（`known` 表）。
        #: 它**不是**跨请求的前缀缓存 —— 报告里要把这两件事分开说，
        #: 否则「前缀缓存的收益」这个数里混着一份结构性的复用。
        "beam_reuse_blocks": int(m["hit_lookups_known"]),
        "prefix_lookups": int(m["prefix_lookups"]),
        "prefix_misses": int(m["prefix_misses"]),
        "eligible_shared_blocks": int(eligible),
        #: 共享前缀的**复用率**：共享块命中 ÷ 共享块机会。口径一致 ⇒ 必然 ≤ 1。
        #: ⚠️ 这个总数**会随压力上升**（实测 0.757 → 0.892）：被抢占的请求
        #: 重新入场时每次都会再命中一次，分子分母同时膨胀。
        #: 判「压力吃掉了多少共享前缀收益」要看**首次入场**那一栏。
        "shared_hit_rate": _div(hit_shared, eligible),
        "shared_hit_rate_first": _div(
            int(t["hit_shared_blocks_first"]),
            int(t["eligible_shared_blocks_first"])),
        "shared_hit_rate_re": _div(
            int(t["hit_shared_blocks_re"]),
            int(t["eligible_shared_blocks_re"])),
        "eligible_shared_blocks_first": int(t["eligible_shared_blocks_first"]),
        "eligible_shared_blocks_re": int(t["eligible_shared_blocks_re"]),
        "hit_shared_blocks_first": int(t["hit_shared_blocks_first"]),
        "hit_shared_blocks_re": int(t["hit_shared_blocks_re"]),
        #: 被抢占的序列捞回自己成果的比例（与共享无关）。
        "self_reuse_frac": _div(hit_private + hit_output,
                                float(prompt_blocks) + float(t["decode_tokens"])
                                + float(hit_private) + float(hit_output)),
        "prefix_hit_frac": _div(hits, eligible),
        "copy_of_hit_frac": _div(copied_hits, hits),
        "block_reuse_frac": _div(hits, prompt_blocks),
        "prefill_tokens_computed": int(computed_tokens),
        "prefill_tokens_reused": int(reused_tokens),
        "prefill_reuse_frac": _div(reused_tokens,
                                   computed_tokens + reused_tokens),
        "admitted_blocks": int(admitted_blocks),
        "admitted_prompt_blocks": int(prompt_blocks),
        # ---- 搬运量 ----
        "pages_moved": moved_pages,
        "kv_bytes_moved": float(moved_pages) * page_bytes,
        "compute_ms": float(t["compute_ms"]),
        "move_ms": float(t["move_ms"]),
        "admission_ms": float(t["admission_ms"]),
        "move_ms_frac": _div(float(t["move_ms"]),
                             float(t["compute_ms"]) + float(t["move_ms"])),
        "steps": res.steps,
        "wall_ms": res.wall_ms,
        # ---- 成本模型（写进产物，报告的口径表从这里回源） ----
        **{f"cost_{k}": v for k, v in res.cost.items()},
        # ---- 安全底线 ----
        "refcount_violations": int(m["refcount_violations"]),
        "release_mismatch": int(m["release_mismatch"]),
        "run_overflow": int(m["run_overflow"]),
        "roundtrip_checks": int(m["roundtrip_checks"]),
        "roundtrip_mismatch": int(m["roundtrip_mismatch"]),
        "page_table_entries_final": int(m["page_table_entries"]),
        "audit_problems": len(res.audit),
    }
    out["checks"] = _checks(res, out)
    out["ok"] = all(out["checks"].values())
    return out


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _mean(xs: list[float]) -> float:
    return float(sum(xs)) / len(xs) if xs else 0.0


def _page_bytes(cfg: dict[str, Any]) -> float:
    """一页多少字节 —— **从模型参数重算**，不从别处抄。"""
    from . import model as M

    hw = M.load_hardware(cfg["deployment"]["hardware"],
                         cfg["paths"]["hardware_dir"])
    dv = M.derive(M.load_model(cfg["deployment"]["model"],
                               cfg["paths"]["models_dir"]))
    del hw
    return M.kv_bytes_per_page(dv, int(cfg["memory"]["page_tokens"]))


def _checks(res: SIM.SimResult, out: dict[str, Any]) -> dict[str, bool]:
    """守恒律 / 安全底线。每一条都**能被一个具体的错弄红**。

    ⚠️ 刻意不写「`x >= 0`」这类恒真的项。恒真的判据与没有判据在
    输出里长得一模一样，而它会让「全部通过」这句话失去信息量。
    """
    m = res.mem
    c: dict[str, bool] = {}

    # 1. 页记账守恒：分配 - 释放 == 在用
    c["gpu_page_balance"] = (
        int(m["gpu_alloc_total"]) - int(m["gpu_release_total"])
        == int(m["gpu_used"]))
    c["cpu_page_balance"] = (
        int(m["cpu_alloc_total"]) - int(m["cpu_release_total"])
        == int(m["cpu_used"]))

    # 2. 容量不超（安全底线 2）
    c["gpu_within_capacity"] = int(m["gpu_peak"]) <= int(m["gpu_capacity"])
    c["cpu_within_capacity"] = int(m["cpu_peak"]) <= int(m["cpu_capacity"])

    # 3. 被引用的页绝不被回收（安全底线 1）
    c["no_refcount_violation"] = int(m["refcount_violations"]) == 0
    c["no_release_mismatch"] = int(m["release_mismatch"]) == 0

    # 4. 换出 → 换入往返的内容键一致
    c["roundtrip_exact"] = (
        int(m["roundtrip_checks"]) == 0
        or int(m["roundtrip_mismatch"]) == 0)

    # 5. 请求结局记账：完成的 + 拒绝的 == 全部
    c["requests_accounted"] = (
        int(res.totals["n_completed"]) + int(res.totals["n_rejected"])
        == int(res.totals["n_requests"]))

    # 6. 收尾时页表必须清空（没有泄漏的序列登记）
    c["page_table_drained"] = int(m["page_table_entries"]) == 0

    # 7. 内存系统的自检（ref_count == len(refs)、内容表双向一致、……）
    c["memory_audit_clean"] = len(res.audit) == 0

    # 8. 非分页模式下的预留不得越界
    c["no_run_overflow"] = int(m["run_overflow"]) == 0

    # 9. 命中数的**分类必须完备**：三种命中之和 == 命中总数。
    #    一条能红的算术一致性 —— 谁在 `simulate` 里加了一条新的命中来源
    #    而忘了归类（或某条路径被记了两次），它立刻变红。
    #    ⚠️ 它取代了原来那条 `hit_blocks <= prefix_lookups`。那条在
    #    `known` 表（beam 组共用一段 prompt）加进来之后**必然变红**：
    #    命中可以来自本次入场内部的 `known`，而那条路**不查**全局内容表，
    #    于是 `prefix_lookups` 不加。拿它当分母是**口径错了** ——
    #    它数的是「查了全局内容表几次」，不是「命中了几次」。
    c["hits_classified"] = (
        int(out["hit_shared_blocks"]) + int(out["hit_private_blocks"])
        + int(out["hit_output_blocks"]) == int(out["hit_blocks"]))

    # 10. 每一次命中都对应一次**成功的块键解析**（跨模块对账）。
    #     分子在 `simulate`（按 `source` 分类），分母在 `memory`
    #     （`hit_lookups`：块键解析到了一个已有的页，含 `known` 命中）。
    #     两个计数在**两个文件里独立维护** ⇒ 这条能红，不是恒真。
    #     它抓住过：`held`（同一次入场里的重试）被算成命中 ——
    #     那种命中根本没经过任何解析（`hit_lookups` 是 0）。
    #     反过来不成立（解析成功但 `_bring_to_gpu` 拿不到页 ⇒ 不计命中，
    #     而且失败入场的命中不提交），所以是 `<=` 而不是 `==`。
    c["hits_within_lookups"] = (
        int(out["hit_blocks"]) <= int(out["hit_lookups"]))

    # 11. `prefix=off` ⇒ 命中数必须**恰好**为 0。
    #     ⚠️ 这条红过**两次**，两次都不是算术问题而是**语义问题**：
    #
    #     ① `held`（同一次入场里的重试）被算成了命中 —— 那种「命中」
    #        根本没经过任何查找。修：`HIT_SOURCES` 里去掉 `held`。
    #     ② `known`（本次入场内部的 beam 组 prompt 复用）绕过了 `prefix`
    #        开关，于是 `prefix=off` 的格子里仍有一万多次命中。修：把
    #        `known` 门控在 `prefix` 上（见 `memory._known_pid`）——
    #        口径定为「`prefix` = 内容复用（跨请求 + 同请求 beam），
    #        `sharing` = 复用时不拷字节」。
    #
    #     它值得留着，因为它是**唯一**一条能证明「这个开关真的关掉了」
    #     的判据。关掉一个机制而它仍在起作用，是最难从读数上看出来的错。
    c["no_hits_without_prefix"] = (
        bool(res.mech.prefix) or int(out["hit_blocks"]) == 0)

    # 12. 共享块命中数不得超过共享块的**机会数**。
    #     ⚠️ 这条也是红的过：`hit_blocks` 里混着 output 块命中与
    #     「重新入场命中自己私有块」，而分母只数共享块，于是
    #     `prefix_hit_frac` 到过 1.095（命中数 > 机会数）。
    #     拆开种类之后这条必须恒成立 —— 它是一条**口径一致**的算术判据。
    c["shared_hits_within_eligible"] = (
        int(out["hit_shared_blocks"]) <= int(out["eligible_shared_blocks"]))

    return c


def compare_keys() -> tuple[str, ...]:
    """消融表用来判「两格是不是同一读数」的指标向量。

    ⚠️ 这里刻意**不含**时延。时延在同步步进模型下由「哪一步里恰好有人
    prefill」主导，抖动大；用它当「机制有没有效应」的判据会得到一堆
    噪声级的差异，而噪声级的差异看起来与真实效应一模一样。
    时延**单独**报，并且只在同一档压力内横向比。
    """
    return ("n_completed", "gpu_peak_pages", "gpu_alloc_total",
            "offloads", "restores", "evictions", "copies", "hit_blocks",
            "prefill_tokens_computed", "prefill_tokens_reused",
            "preemptions", "cpu_peak_pages", "cached_blocks_final")


def vector(m: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(m.get(k) for k in compare_keys())
