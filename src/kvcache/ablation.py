"""扇出-收拢型·第四形态：**机制消融矩阵**。

**扇出**：`2^5 = 32` 个机制组合 × 5 档压力 = **160 格**，每格**真跑一遍**
完整模拟。不是解析估计，不是抽样，不是「代表性组合」—— 160 格全跑。
理由：本项目要回答的问题是「**哪个机制在哪种压力下值钱**」，
而「哪种压力」这个条件恰恰是最难猜的。抽样选代表会把答案建在
「我以为哪几档重要」上，而那个判断正是待验证的东西。

**收拢**：160 格原始读数本身没法读（一张 160 行的表看不出结构），
所以收成三张表：

1. **leave-one-out**（全开 → 去掉一个机制）：这是「**这个机制有没有用**」
   的主判据 —— 去掉它，读数变差多少。
2. **add-one-in**（全关 → 加上一个机制）：用来暴露**机制依赖**。
   比如 `sharing` 在 `paged=off` 下完全没有共享命中 —— 因为不分页时
   内容表是空的，没有东西可去重。这不是 bug，是真实的依赖关系，
   而它只在 add-one-in 表里看得出来。
3. **策略对照**（`lru` / `lfu` / `opt`）：淘汰策略是**机制内部**的调参，
   不塞进矩阵（否则 32 格变 96 格，而「开/关」的效应会被策略方差盖住）。

⚠️ **为什么主效应从 leave-one-out 读，不从单机制表读**：
机制之间有依赖（`sharing` 依赖 `paged`，`prefix` 的收益依赖
`eviction`/`offload` 是否保住内容）。单机制表的每一格都是「别的全关」，
于是它同时测了「这个机制」与「它的依赖」—— 两个数混在一个格里。
leave-one-out 的基线是「全开」，依赖都已经满足，差值是纯粹的边际效应。

⚠️ **归因表的 `has_effect` 用指标向量判，不用时延判**（见
`metrics.compare_keys` 的注释）。一个机制如果在 5 档压力下都不改变
任何非时延读数，它是**装饰**：`acceptance.min_mechanisms_with_effect`
就是钉这件事的。
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import metrics as MET
from . import policies as P
from . import schema as S
from . import simulate as SIM
from . import workload as W
from .config import MECHANISMS

#: 归因表里逐项报差值的读数。
#: ⚠️ 刻意**不含**时延 —— 同步步进下时延抖动大，用它当「有没有效应」
#: 的判据会得到一堆噪声级的差异，而噪声级的差异与真实效应长得一样。
EFFECT_METRICS: tuple[str, ...] = (
    "n_completed", "preemptions", "hit_blocks",
    "prefill_tokens_computed", "kv_bytes_moved",
    "gpu_alloc_total", "gpu_peak_pages",
)

#: 策略对照表要跑的两个机制组合。
#: - `all_on`：回收通路是 `offload`（牺牲品搬到 CPU），`eviction` 很少被触发；
#: - `no_offload`：回收通路只剩 `eviction`（牺牲品直接丢弃），策略的差别最大。
#: 两个都跑，是为了让「淘汰策略值不值钱」这个问题的答案带上**条件**，
#: 而不是一个没有前提的结论。
POLICY_COMBOS: tuple[str, ...] = ("all_on", "no_offload")


# --------------------------------------------------------------------------
# 扇出
# --------------------------------------------------------------------------


def mask_without(name: str) -> str:
    """全开去掉一个机制的掩码。用**名字**拼，不用硬编码位串 ——
    硬编码的位串在 `MECHANISMS` 顺序一变时就静默错了。"""
    if name not in MECHANISMS:
        raise KeyError(f"未知机制：{name!r}")
    return "".join("0" if m == name else "1" for m in MECHANISMS)


def mask_only(name: str) -> str:
    """只开一个机制的掩码。"""
    if name not in MECHANISMS:
        raise KeyError(f"未知机制：{name!r}")
    return "".join("1" if m == name else "0" for m in MECHANISMS)


def mask_all_on() -> str:
    return "1" * len(MECHANISMS)


def mask_all_off() -> str:
    return "0" * len(MECHANISMS)


def cell_id(mech: S.Mechanisms, label: str) -> str:
    return f"{label}|{mech.mask}"


def pressure_plan(cfg: dict[str, Any], wl: W.Workload) -> list[dict[str, Any]]:
    """每档压力：`factor` / 标签 / 容量（页） / **是否真的在挤**。

    ⚠️ `binding` 按**构造**判定：`capacity < 并发槽位 × 每请求页数 p90`。
    它**不是**「池子被用满过」（`peak_used == capacity`）—— 后者实测
    **恒真**：前缀缓存开着时内容不会立刻释放，池子在每一档都是满的。
    恒真的判据与没有判据在产物里长得一模一样，所以这条必须按构造算，
    而按构造算的判据**能红**（把 factors 改成 [1.0, 1.1, 1.2, 1.3, 1.4]
    就红了）。
    """
    conc = int(cfg["engine"]["concurrency"])
    q = float(cfg["pressure"]["w_ref_quantile"])
    w_ref = wl.w_ref(conc, q)
    per_req_p90 = int(wl.page_quantiles()["p90"])
    exact_ref = conc * per_req_p90
    plan: list[dict[str, Any]] = []
    for f in cfg["pressure"]["factors"]:
        factor = float(f)
        cap = S.capacity_pages(w_ref, factor)
        plan.append({
            "factor": factor,
            "label": f"p{factor:.2f}",
            "capacity_pages": cap,
            "binding": bool(cap < exact_ref),
        })
    return plan


def run_matrix(cfg: dict[str, Any], wl: W.Workload,
               progress: Callable[[int, int, dict[str, Any]], None] | None = None
               ) -> dict[str, Any]:
    """跑完 160 格。返回原始读数 + 结构声明（不写盘）。"""
    plan = pressure_plan(cfg, wl)
    pt = int(cfg["memory"]["page_tokens"])
    policy = str(cfg["ablation"]["evict_policy"])
    combos = S.all_combos(policy, pt)
    total = len(plan) * len(combos)

    cells: list[dict[str, Any]] = []
    i = 0
    for p in plan:
        for mech in combos:
            res = SIM.simulate(cfg, wl, mech, int(p["capacity_pages"]))
            row = MET.build(res, wl, cfg)
            row["cell_id"] = cell_id(mech, p["label"])
            row["pressure_factor"] = p["factor"]
            row["pressure_label"] = p["label"]
            row["pressure_binding"] = p["binding"]
            row["audit_clean"] = bool(res.ok)
            cells.append(row)
            i += 1
            if progress is not None:
                progress(i, total, row)

    vectors = {MET.vector(c) for c in cells}
    return {
        "concurrency": int(cfg["engine"]["concurrency"]),
        "page_tokens": pt,
        "evict_policy": policy,
        "w_ref_quantile": float(cfg["pressure"]["w_ref_quantile"]),
        "w_ref": int(wl.w_ref(int(cfg["engine"]["concurrency"]),
                              float(cfg["pressure"]["w_ref_quantile"]))),
        "mechanisms": list(MECHANISMS),
        "pressure": plan,
        "n_cells": len(cells),
        "n_distinct_metric_vectors": len(vectors),
        "cells": cells,
        "bad_cells": [c["cell_id"] for c in cells if not c["audit_clean"]],
        "stream_fingerprints": sorted({str(c["stream_fingerprint"])
                                       for c in cells}),
    }


# --------------------------------------------------------------------------
# 收拢
# --------------------------------------------------------------------------


def _num(x: Any) -> float:
    return float(x) if x is not None else 0.0


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs)) / len(xs) if xs else 0.0


def _index(cells: Sequence[dict[str, Any]]) -> dict[tuple[str, str], dict]:
    return {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
            for c in cells}


def _delta_row(p: dict[str, Any], mech_name: str, kind: str,
               base: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    """一行消融对比。`base` 是基线格，`cell` 是去掉/加上一个机制之后的格。"""
    row: dict[str, Any] = {
        "pressure_label": p["label"],
        "pressure_factor": p["factor"],
        "capacity_pages": p["capacity_pages"],
        "pressure_binding": p["binding"],
        "kind": kind,
        "mechanism": mech_name,
        "base_mask": base["mechanism_mask"],
        "cell_mask": cell["mechanism_mask"],
        "base_cell_id": base["cell_id"],
        "cell_id": cell["cell_id"],
        #: ⚠️ 用**指标向量**判有没有效应（不含时延），见模块注释。
        "has_effect": MET.vector(base) != MET.vector(cell),
        "base_n_completed": base["n_completed"],
        "n_completed": cell["n_completed"],
        "delta_n_completed": (int(cell["n_completed"])
                              - int(base["n_completed"])),
    }
    for k in EFFECT_METRICS:
        row[f"base_{k}"] = _num(base.get(k))
        row[f"cell_{k}"] = _num(cell.get(k))
        row[f"delta_{k}"] = _num(cell.get(k)) - _num(base.get(k))
    return row


def leave_one_out(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    """全开 → 去掉一个机制。**主判据**：每个机制的边际效应。"""
    idx = _index(matrix["cells"])
    all_on = mask_all_on()
    rows: list[dict[str, Any]] = []
    for p in matrix["pressure"]:
        base = idx[(p["label"], all_on)]
        for m in MECHANISMS:
            cell = idx[(p["label"], mask_without(m))]
            rows.append(_delta_row(p, m, "leave_one_out", base, cell))
    return rows


def add_one_in(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    """全关 → 加上一个机制。暴露**机制依赖**（收益为 0 不等于机制没用）。"""
    idx = _index(matrix["cells"])
    all_off = mask_all_off()
    rows: list[dict[str, Any]] = []
    for p in matrix["pressure"]:
        base = idx[(p["label"], all_off)]
        for m in MECHANISMS:
            cell = idx[(p["label"], mask_only(m))]
            rows.append(_delta_row(p, m, "add_one_in", base, cell))
    return rows


def _dominant_effect(rows: Sequence[dict[str, Any]]) -> tuple[str, float, float]:
    """这批对比行里**变化最显著**的那个读数。

    ⚠️ 必须有这一项。只看 `delta_n_completed` 会把 `offload` 判成
    「没用的机制」—— 它对完成数的效应约等于 0，但它的效应在别处：
    `evictions` 从 20950 变成 0，`kv_bytes_moved` 从 0 变成几 GB。
    「一个机制只在某些读数上有效应」与「一个机制没有效应」是两件事，
    只报一根轴会把前者误报成后者。

    相对变化用 `|Δ| / max(1, |base|)`，然后对压力档取均值。
    """
    best: tuple[str, float, float] | None = None
    for k in EFFECT_METRICS:
        ds = [_num(r.get(f"delta_{k}")) for r in rows]
        bs = [abs(_num(r.get(f"base_{k}"))) for r in rows]
        rel = _mean([abs(d) / max(1.0, b) for d, b in zip(ds, bs)])
        if best is None or rel > best[1]:
            best = (k, rel, _mean(ds))
    return best if best is not None else ("", 0.0, 0.0)


def attribute(loo: Sequence[dict[str, Any]],
              aio: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """归因表：每个机制在三张表里的效应汇总。

    ⚠️ **两张表的 Δ 符号约定是相反的，必须统一到「有益为正」再比。**

    | 表 | Δ 的定义 | 一个有益的机制 |
    | --- | --- | --- |
    | leave-one-out | `(去掉 m) − (全开)` | Δ **为负**（去掉它变差） |
    | add-one-in | `(只开 m) − (全关)` | Δ **为正**（加上它变好） |

    直接比两个原始 Δ 等于拿两把反向的尺子对齐 —— 五个机制会**全部**
    被判成「符号不一致」，而这条读数看起来还挺像回事（「机制之间都有
    交互」是一个听上去很深刻的结论）。所以这里先取 `benefit`：
    `loo_benefit = −Δ_loo`、`aio_benefit = +Δ_aio`，两者都是「越大越有益」。
    """
    out: list[dict[str, Any]] = []
    for m in MECHANISMS:
        lr = [r for r in loo if r["mechanism"] == m]
        ar = [r for r in aio if r["mechanism"] == m]
        loo_levels = [r["pressure_label"] for r in lr if r["has_effect"]]
        aio_levels = [r["pressure_label"] for r in ar if r["has_effect"]]
        d_loo = _mean([_num(r["delta_n_completed"]) for r in lr])
        d_aio = _mean([_num(r["delta_n_completed"]) for r in ar])
        b_loo = -d_loo          # 去掉它会损失多少完成数
        b_aio = d_aio           # 加上它能得到多少完成数
        metric, rel, dmetric = _dominant_effect(lr)
        out.append({
            "mechanism": m,
            "loo_effect_levels": loo_levels,
            "aio_effect_levels": aio_levels,
            "n_loo_effect_levels": len(loo_levels),
            "n_aio_effect_levels": len(aio_levels),
            "has_effect": bool(loo_levels or aio_levels),
            #: 原始 Δ（各自的约定，见 docstring）
            "loo_delta_completed_mean": d_loo,
            "aio_delta_completed_mean": d_aio,
            #: 统一到「有益为正」之后的两个读数
            "loo_benefit_completed": b_loo,
            "aio_benefit_completed": b_aio,
            "benefit_completed_sum": b_loo + b_aio,
            #: ⚠️ 两个 benefit 同号 = 这个机制稳定有益；
            #: 异号 = 它的价值**有强条件依赖**（在某个配置下值钱、
            #: 在另一个配置下不值钱）—— 那不是「没效应」，是「有条件的效应」，
            #: 报告里必须分开说。
            "sign_agrees": (b_loo > 0) == (b_aio > 0),
            "direction": ("+" if (b_loo + b_aio) > 0 else
                          ("-" if (b_loo + b_aio) < 0 else "0")),
            #: 效应最显著的读数（可能不是完成数）
            "dominant_metric": metric,
            "dominant_relative_change": rel,
            "dominant_delta_mean": dmetric,
        })
    return out


# --------------------------------------------------------------------------
# 策略对照（不塞进矩阵）
# --------------------------------------------------------------------------


def _proto_combo(name: str, pt: int) -> S.Mechanisms:
    if name == "all_on":
        return S.Mechanisms(page_tokens=pt)
    if name == "no_offload":
        return S.Mechanisms(offload=False, page_tokens=pt)
    raise KeyError(f"未知组合：{name!r}")


def run_policy_comparison(cfg: dict[str, Any], wl: W.Workload,
                          plan: Sequence[dict[str, Any]]
                          ) -> dict[str, Any]:
    """`lru` / `lfu` / `opt` × 2 个机制组合 × 3 档压力。

    ⚠️ `opt` 是**作弊**的（看得见未来），它的读数一律标注「离线最优」。
    它不进矩阵，只在这里当**下界参照**：「LRU 离最优差多少」是一个
    有信息量的读数，而「LRU 比随机好」不是（随机没有下界）。
    """
    pt = int(cfg["memory"]["page_tokens"])
    by_factor = {float(p["factor"]): p for p in plan}
    factors = [float(f) for f in cfg["ablation"]["policy_pressure_factors"]]
    future = P.FutureUses.from_workload(wl)

    rows: list[dict[str, Any]] = []
    for cname in POLICY_COMBOS:
        proto = _proto_combo(cname, pt)
        for f in factors:
            p = by_factor[f]
            for pol in ("lru", "lfu", "opt"):
                mech = S.Mechanisms(
                    paged=proto.paged, prefix=proto.prefix,
                    sharing=proto.sharing, eviction=proto.eviction,
                    offload=proto.offload, evict_policy=pol,
                    page_tokens=pt)
                res = SIM.simulate(
                    cfg, wl, mech, int(p["capacity_pages"]),
                    future=(future if pol == "opt" else None))
                row = MET.build(res, wl, cfg)
                row["combo"] = cname
                row["pressure_factor"] = f
                row["pressure_label"] = p["label"]
                row["offline_oracle"] = (pol == "opt")
                rows.append(row)

    gaps: list[dict[str, Any]] = []
    for cname in POLICY_COMBOS:
        for f in factors:
            sel = {r["evict_policy"]: r for r in rows
                   if r["combo"] == cname and r["pressure_factor"] == f}
            gaps.append({
                "combo": cname,
                "pressure_factor": f,
                "pressure_label": sel["lru"]["pressure_label"],
                "capacity_pages": sel["lru"]["capacity_pages"],
                "n_completed_lru": sel["lru"]["n_completed"],
                "n_completed_opt": sel["opt"]["n_completed"],
                "delta_completed_lru_vs_opt": (
                    int(sel["lru"]["n_completed"])
                    - int(sel["opt"]["n_completed"])),
                "prefill_computed_lru": sel["lru"]["prefill_tokens_computed"],
                "prefill_computed_opt": sel["opt"]["prefill_tokens_computed"],
                "extra_compute_lru_vs_opt": (
                    float(sel["lru"]["prefill_tokens_computed"])
                    - float(sel["opt"]["prefill_tokens_computed"])),
                "preemptions_lru": sel["lru"]["preemptions"],
                "preemptions_lfu": sel["lfu"]["preemptions"],
                "preemptions_opt": sel["opt"]["preemptions"],
                "evictions_lru": sel["lru"]["evictions"],
                "evictions_lfu": sel["lfu"]["evictions"],
                "evictions_opt": sel["opt"]["evictions"],
            })
    return {"rows": rows, "gaps": gaps,
            "policy_labels": dict(P.POLICY_LABELS)}


# --------------------------------------------------------------------------
# Belady（教科书最优，用来钉「策略真的不同」）
# --------------------------------------------------------------------------


def reference_string(wl: W.Workload) -> list[str]:
    """把请求流压成一条**块引用串**（按到达顺序，每请求的 prompt 块）。

    ⚠️ 这是一个**抽象**：它只取每条请求的第 0 条序列的 prompt 块，
    不含 output 块、不含 beam 的其余序列、不含重算。
    它存在的唯一目的是给 `belady_misses` / `lru_misses` 一个共同的输入，
    从而量出「LRU 比最优多几次缺页」—— 一个**与机制无关**的策略下界差。
    把它当成「本项目的真实访问序列」是错的，报告里必须这么写。
    """
    ref: list[str] = []
    for r in wl.requests:
        if not r.seqs:
            continue
        s = r.seqs[0]
        ref.extend(s.block_keys[: s.prompt_blocks])
    return ref


def belady_gap(cfg: dict[str, Any], wl: W.Workload,
               plan: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ref = reference_string(wl)
    levels: list[dict[str, Any]] = []
    for p in plan:
        cap = int(p["capacity_pages"])
        lru = P.lru_misses(ref, cap)
        opt = P.belady_misses(ref, cap)
        levels.append({
            "pressure_label": p["label"],
            "pressure_factor": p["factor"],
            "capacity_pages": cap,
            "lru_misses": lru,
            "belady_misses": opt,
            "gap": lru - opt,
        })
    gaps = [int(x["gap"]) for x in levels]
    return {
        "reference_n_blocks": len(ref),
        "reference_n_distinct": len(set(ref)),
        "note": ("参考串是抽象（每请求第 0 条序列的 prompt 块）；"
                 "它只用来量 LRU 与最优的差，不是本项目的真实访问序列。"),
        "levels": levels,
        "min_gap": min(gaps) if gaps else 0,
        "max_gap": max(gaps) if gaps else 0,
    }


# --------------------------------------------------------------------------
# 验收用的读数（报告与 acceptance 从这里回源）
# --------------------------------------------------------------------------


def readings(matrix: dict[str, Any],
             loo: Sequence[dict[str, Any]],
             aio: Sequence[dict[str, Any]],
             att: Sequence[dict[str, Any]],
             policy: dict[str, Any],
             belady: dict[str, Any]) -> dict[str, Any]:
    """把收拢结果压成一组**可判**的读数。"""
    idx = _index(matrix["cells"])
    all_on = mask_all_on()

    prefix_gains: list[dict[str, Any]] = []
    sharing_savings: list[dict[str, Any]] = []
    restores_by_level: list[dict[str, Any]] = []
    for p in matrix["pressure"]:
        lab = p["label"]
        full = idx[(lab, all_on)]
        nop = idx[(lab, mask_without("prefix"))]
        prefix_gains.append({
            "pressure_label": lab,
            #: ⚠️ 用 `shared_hit_rate`（共享块命中 ÷ 共享块机会）而不是
            #: `prefix_hit_frac`。后者的分子里混着 output 块命中与
            #: 「重新入场命中自己私有块」，分母只数共享块 ⇒ 比值能超过 1
            #: （实测到过 1.095）。口径一致之后它必然 ≤ 1，
            #: 「离 1 差多少」就是容量压力吃掉的共享前缀收益。
            "with_prefix_hit_frac": full["shared_hit_rate"],
            "without_prefix_hit_frac": nop["shared_hit_rate"],
            "gain": float(full["shared_hit_rate"])
            - float(nop["shared_hit_rate"]),
            "with_prefix_self_reuse": full["self_reuse_frac"],
            "with_prefix_hits_total": full["hit_blocks"],
            "with_prefix_hits_shared": full["hit_shared_blocks"],
            "with_prefix_hits_self": full["hit_self_blocks"],
        })
        nos = idx[(lab, mask_without("sharing"))]
        base_alloc = float(nos["gpu_alloc_total"])
        sharing_savings.append({
            "pressure_label": lab,
            "alloc_with_sharing": float(full["gpu_alloc_total"]),
            "alloc_without_sharing": base_alloc,
            "saving_frac": ((base_alloc - float(full["gpu_alloc_total"]))
                            / base_alloc) if base_alloc else 0.0,
        })
        restores_by_level.append({
            "pressure_label": lab,
            "all_on_restores": int(full["restores"]),
            "max_restores_any_cell": max(
                int(c["restores"]) for c in matrix["cells"]
                if c["pressure_label"] == lab),
        })

    thrash_levels = sorted({
        str(c["pressure_label"]) for c in matrix["cells"]
        if int(c["thrash_events"]) > 0
    })
    binding_levels = [p["label"] for p in matrix["pressure"] if p["binding"]]
    effect_mechs = [a["mechanism"] for a in att if a["has_effect"]]

    return {
        "n_cells": int(matrix["n_cells"]),
        "n_distinct_metric_vectors": int(matrix["n_distinct_metric_vectors"]),
        "n_pressure_levels": len(matrix["pressure"]),
        "n_pressure_levels_binding": len(binding_levels),
        "binding_levels": binding_levels,
        "n_thrash_levels": len(thrash_levels),
        "thrash_levels": thrash_levels,
        "mechanisms_with_effect": effect_mechs,
        "n_mechanisms_with_effect": len(effect_mechs),
        "mechanisms_without_effect": [m for m in MECHANISMS
                                      if m not in effect_mechs],
        "prefix_gains": prefix_gains,
        "max_prefix_hit_gain": max([x["gain"] for x in prefix_gains] or [0.0]),
        "sharing_savings": sharing_savings,
        "max_sharing_saving_frac": max(
            [x["saving_frac"] for x in sharing_savings] or [0.0]),
        "restores": restores_by_level,
        "max_restores": max([x["max_restores_any_cell"]
                             for x in restores_by_level] or [0]),
        "belady_min_gap": int(belady["min_gap"]),
        "belady_max_gap": int(belady["max_gap"]),
        "policy_gap_max_delta_completed": max(
            [abs(int(g["delta_completed_lru_vs_opt"]))
             for g in policy["gaps"]] or [0]),
        "bad_cells": list(matrix["bad_cells"]),
        "n_bad_cells": len(matrix["bad_cells"]),
        "stream_fingerprints": list(matrix["stream_fingerprints"]),
        "n_stream_fingerprints": len(matrix["stream_fingerprints"]),
    }


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def run_all(cfg: dict[str, Any], wl: W.Workload,
            progress: Callable[[int, int, dict[str, Any]], None] | None = None
            ) -> dict[str, Any]:
    """扇出 + 收拢，返回全部表。**不写盘**（落盘在 `pipeline`）。"""
    matrix = run_matrix(cfg, wl, progress=progress)
    loo = leave_one_out(matrix)
    aio = add_one_in(matrix)
    att = attribute(loo, aio)
    policy = run_policy_comparison(cfg, wl, matrix["pressure"])
    belady = belady_gap(cfg, wl, matrix["pressure"])
    return {
        "matrix": matrix,
        "leave_one_out": loo,
        "add_one_in": aio,
        "attribution": att,
        "policy": policy,
        "belady": belady,
        "readings": readings(matrix, loo, aio, att, policy, belady),
    }


#: 三张消融表的 CSV 列序（**由调用方给定**，不从数据推 —— 推出来的
#: 列序会随数据变化，于是「同一份配置跑两次」产物不同）。
DELTA_COLUMNS: tuple[str, ...] = (
    "pressure_label", "pressure_factor", "capacity_pages", "pressure_binding",
    "kind", "mechanism", "base_mask", "cell_mask", "has_effect",
    "base_n_completed", "n_completed", "delta_n_completed",
    "base_preemptions", "cell_preemptions", "delta_preemptions",
    "base_hit_blocks", "cell_hit_blocks", "delta_hit_blocks",
    "base_prefill_tokens_computed", "cell_prefill_tokens_computed",
    "delta_prefill_tokens_computed",
    "base_kv_bytes_moved", "cell_kv_bytes_moved", "delta_kv_bytes_moved",
    "base_gpu_alloc_total", "cell_gpu_alloc_total", "delta_gpu_alloc_total",
    "base_gpu_peak_pages", "cell_gpu_peak_pages", "delta_gpu_peak_pages",
    "base_cell_id", "cell_id",
)

ATTRIBUTION_COLUMNS: tuple[str, ...] = (
    "mechanism", "has_effect", "direction", "sign_agrees",
    "n_loo_effect_levels", "n_aio_effect_levels",
    "loo_effect_levels", "aio_effect_levels",
    "loo_delta_completed_mean", "aio_delta_completed_mean",
    "loo_benefit_completed", "aio_benefit_completed",
    "benefit_completed_sum",
    "dominant_metric", "dominant_relative_change", "dominant_delta_mean",
)

POLICY_COLUMNS: tuple[str, ...] = (
    "combo", "pressure_label", "pressure_factor", "capacity_pages",
    "evict_policy", "offline_oracle",
    "n_completed", "n_rejected", "completed_frac",
    "preemptions", "evictions", "offloads", "restores", "copies",
    "hit_blocks", "prefill_tokens_computed", "prefill_tokens_reused",
    "gpu_alloc_total", "gpu_peak_frac", "kv_bytes_moved",
    "latency_p50_ms", "latency_p95_ms", "audit_problems",
)

MATRIX_COLUMNS: tuple[str, ...] = (
    "cell_id", "pressure_label", "pressure_factor", "capacity_pages",
    "pressure_binding", "mechanism_mask", "mechanisms_on", "evict_policy",
    "n_completed", "n_rejected", "completed_frac",
    "preemptions", "offloads", "restores", "evictions", "copies",
    "hit_blocks", "prefix_hit_frac", "prefill_tokens_computed",
    "prefill_tokens_reused", "prefill_reuse_frac",
    "gpu_alloc_total", "gpu_peak_pages", "gpu_peak_frac", "cpu_peak_pages",
    "kv_bytes_moved", "move_ms_frac",
    "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "ttft_mean_ms",
    "thrash_events", "alloc_failures", "cached_blocks_final",
    "audit_problems",
)
