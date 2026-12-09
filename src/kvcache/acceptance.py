"""核对层·第二层：**门槛**（阈值写配置里，可调）。

与 `invariants.py` 的分工：

| | 本模块 | `invariants.py` |
| --- | --- | --- |
| 问的是 | 「本项目的读数**达标**了没有」 | 「本项目的判据**还能不能红**」 |
| 阈值在哪 | `configs/default.json` 的 `acceptance` 段 | 代码里，不可调 |
| 红了说明 | 结果不好（可能该调设计） | 判据坏了（必须修代码） |

⚠️ **门槛的每一条都从产物回源**，不从别处算。`measured` 取自
`ablation.readings` 或从 `matrix.cells` 现算，**没有一个是配置里的数**。
配置里的那个数只当**门槛**用（右边），不当读数用（左边）——
把门槛当读数写进报告，就等于在报告里印了一个改一次配置就变成谎话的数。

⚠️ 每一条门槛都带 `falsifiable_note`：**什么情况下它会红**。
一条说不出「什么时候红」的门槛与没有门槛无法区分，而它一直是绿的。
`min_pressure_levels_binding` 这一条就是被这条纪律救回来的 ——
它的前身（`peak_used == capacity`）实测**恒真**，没有任何信息量。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .config import MECHANISMS

#: 门槛用的上下文（`pipeline` 组装）
Ctx = dict[str, Any]


@dataclass(frozen=True)
class Gate:
    key: str
    label: str
    claim: str
    #: **什么情况下它会红**。写不出来的门槛不该存在。
    falsifiable_note: str
    compare: str            # ">=" 或 "<="
    measured: Callable[[Ctx], float]
    #: 可选的补充说明（写进产物，给读表的人）
    note: str = ""


# --------------------------------------------------------------------------
# 从产物取读数的助手
# --------------------------------------------------------------------------


def _cells(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx["abl"]["matrix"]["cells"]


def _rd(ctx: Ctx) -> dict[str, Any]:
    return ctx["abl"]["readings"]


def _max_cell(key: str) -> Callable[[Ctx], float]:
    def f(ctx: Ctx) -> float:
        return max((float(c.get(key, 0) or 0) for c in _cells(ctx)), default=0.0)
    return f


def _m_capacity_violations(ctx: Ctx) -> float:
    """池占用超过容量的**格子数**。

    ⚠️ 这条在实现上**不可达**（`PageArena` 在分配前就返回 `None`），
    所以它恒为 0 —— 保留它是**结构性**的：容量这个变量一旦被绕过，
    整张矩阵的分母就没了。它必须与 `alloc_failures` 一起读才有信息量，
    后者才是「压力真的把池子用满过」的读数。
    """
    return float(sum(
        1 for c in _cells(ctx)
        if not (c["checks"]["gpu_within_capacity"]
                and c["checks"]["cpu_within_capacity"])))


def _m_unaccounted(ctx: Ctx) -> float:
    return float(max(
        (int(c["n_requests"]) - int(c["n_completed"]) - int(c["n_rejected"])
         for c in _cells(ctx)), default=0))


def _m_roundtrip_frac(ctx: Ctx) -> float:
    checks = sum(int(c["roundtrip_checks"]) for c in _cells(ctx))
    bad = sum(int(c["roundtrip_mismatch"]) for c in _cells(ctx))
    if checks == 0:
        return 1.0
    return 1.0 - float(bad) / float(checks)


def _m_injected_error(ctx: Ctx) -> float:
    """注入的共享前缀比例 vs 被测量回来的比例。

    ⚠️ 这条门槛量的是**生成器**：`shared_prefix_frac` 是「以该概率把
    prompt 头部换成某组前缀」。如果 `generate()` 里分类抽样写错了
    （比如消耗随机数的次数与分类有关），实现出来的比例会偏离声明值。
    偏离会被 `prefix_hit_frac` 吸收掉，于是「前缀缓存的收益」这个读数
    会以一个说不清来源的比例偏着。
    """
    injected = float(ctx["cfg"]["workload"]["shared_prefix_frac"])
    n = int(ctx["wlsum"]["n_requests"])
    realized = float(ctx["wlsum"]["n_prefix_requests"]) / float(n) if n else 0.0
    return abs(realized - injected)


def _m_bad_cells(ctx: Ctx) -> float:
    return float(_rd(ctx)["n_bad_cells"])


def _m_stream_fingerprints(ctx: Ctx) -> float:
    return float(_rd(ctx)["n_stream_fingerprints"])


def _m_max_restores(ctx: Ctx) -> float:
    return float(_rd(ctx)["max_restores"])


def _m_opt_gap(ctx: Ctx) -> float:
    return float(_rd(ctx)["belady_min_gap"])


# --------------------------------------------------------------------------
# 门槛表
# --------------------------------------------------------------------------


GATES: tuple[Gate, ...] = (
    Gate(
        key="min_matrix_cells", label="矩阵格数",
        claim="2^5 个机制组合 × 压力档数 = 恰好这么多格",
        falsifiable_note=("少跑一格（比如某个组合抛异常被吞掉）就会红。"
                          "`config.validate` 还会拿它与 "
                          "`2^len(MECHANISMS) × len(factors)` 对账。"),
        compare=">=", measured=lambda ctx: float(_rd(ctx)["n_cells"]),
    ),
    Gate(
        key="min_distinct_metric_vectors", label="不同指标向量个数",
        claim="矩阵里至少有这么多格给出**不同**的读数",
        falsifiable_note="所有格子读数一样时红（说明矩阵没在测东西）。",
        compare=">=",
        measured=lambda ctx: float(_rd(ctx)["n_distinct_metric_vectors"]),
    ),
    Gate(
        key="min_mechanisms_with_effect", label="有可观测效应的机制数",
        claim="至少这么多个机制在某档压力下改变了指标向量",
        falsifiable_note=("一个机制在 5 档压力下都不改变任何非时延读数时红 ——"
                          "那说明它是**装饰**。"),
        compare=">=",
        measured=lambda ctx: float(_rd(ctx)["n_mechanisms_with_effect"]),
    ),
    Gate(
        key="min_pressure_levels_binding", label="真的在挤的压力档数",
        claim="至少这么多档的容量低于并发工作集的 p90",
        falsifiable_note=("按**构造**判定。把 `pressure.factors` 改成 "
                          "[1.0, 1.1, 1.2, 1.3, 1.4] 就会红。"
                          "⚠️ 它的前身是「池子被用满过（peak_used == capacity）」，"
                          "实测**恒真**（前缀缓存不立刻释放，每档都是满的）——"
                          "一条恒真的判据没有任何信息量，而它一直是绿的。"),
        compare=">=",
        measured=lambda ctx: float(_rd(ctx)["n_pressure_levels_binding"]),
        note="判定口径：capacity_pages < concurrency × 每请求页数 p90",
    ),
    Gate(
        key="min_thrash_levels", label="出现抖动的压力档数",
        claim="至少这么多档出现过「同一个块被换出两次」",
        falsifiable_note="把 CPU 驻留时间调得极大（永不抖动）或把 offload 关掉时会红。",
        compare=">=", measured=lambda ctx: float(_rd(ctx)["n_thrash_levels"]),
    ),
    Gate(
        key="min_preemptions", label="抢占次数",
        claim="抢占真的发生过（它是内存系统的必然产物，不是异常路径）",
        falsifiable_note="容量全都够大时红（那就没有内存压力，矩阵也就没意义了）。",
        compare=">=", measured=_max_cell("preemptions"),
    ),
    Gate(
        key="min_prefix_hit_gain", label="前缀命中率提升",
        claim="开 `prefix` 相对关掉它，命中率的提升至少这么多",
        falsifiable_note=("把 `shared_prefix_frac` 调成 0（没有任何共享前缀）时红。"),
        compare=">=", measured=lambda ctx: float(_rd(ctx)["max_prefix_hit_gain"]),
    ),
    Gate(
        key="min_sharing_saving_frac", label="`sharing` 省下的分配比例",
        claim="开 `sharing` 相对关掉它，GPU 页分配量至少降这么多",
        falsifiable_note=("把 `beam_group_frac` 调成 0 且没有任何可共享内容时红。"),
        compare=">=",
        measured=lambda ctx: float(_rd(ctx)["max_sharing_saving_frac"]),
        note="口径：(alloc_without_sharing − alloc_with_sharing) / alloc_without_sharing",
    ),
    Gate(
        key="min_restores", label="换入次数",
        claim="`offload` 打开后真的发生过换入",
        falsifiable_note=("`cpu_pool_pages = 0`（没有 swap 空间）或 offload 从未被选中时红。"),
        compare=">=", measured=_m_max_restores,
    ),
    Gate(
        key="min_opt_gap_blocks", label="LRU 与离线最优的差（块）",
        claim="LRU 比教科书 Belady 多出的缺页数至少这么多",
        falsifiable_note=("`belady_misses` 写成了 FIFO、或者容量大到装得下所有块时红。"
                          "取 1 的意思是「这两个策略必须真的不同」。"),
        compare=">=", measured=_m_opt_gap,
        note="口径：同一条参考串、同一个容量；参考串是抽象（见 ablation.reference_string）",
    ),
    Gate(
        key="max_refcount_violations", label="被引用的页被回收的次数",
        claim="恒为 0（安全底线 1）",
        falsifiable_note=("选择器漏了 `ref_count > 0` 过滤时红。"
                          "`invariants.victim_never_referenced` 用一个坏实现把它弄红。"),
        compare="<=", measured=_max_cell("refcount_violations"),
    ),
    Gate(
        key="max_capacity_violations", label="池占用超过容量的格子数",
        claim="恒为 0（安全底线 2）",
        falsifiable_note=("容量记账被绕过时红。⚠️ 它在当前实现下**不可达**"
                          "（分配前就返回 None），所以它是一条结构性底线，"
                          "不是一条能靠调参变红的门槛。"),
        compare="<=", measured=_m_capacity_violations,
        note="与 alloc_failures 一起读才有信息量：后者是「压力真的把池子用满过」",
    ),
    Gate(
        key="max_unaccounted_requests", label="结局不明的请求数",
        claim="恒为 0（完成的 + 拒绝的 == 全部）",
        falsifiable_note=("有请求既没完成也没被拒绝（比如被静默丢弃）时红。"),
        compare="<=", measured=_m_unaccounted,
    ),
    Gate(
        key="max_cells_with_failed_checks", label="有检查项变红的格子数",
        claim="恒为 0（`metrics._checks` 的**全部**守恒律整体）",
        falsifiable_note=("任何一条守恒律在 160 格里任何一格红掉都会红。"
                          "本会话真出现过四次：孤儿页表（页表没清空）、"
                          "命中数超过查找数、命中分类之和不等于总数、"
                          "以及 `prefix=off` 时仍有假命中。"
                          "⚠️ 这里刻意**不写**条数 —— 写死的条数会随"
                          "加一条守恒律而变成谎话，而它看起来仍然是对的。"),
        compare="<=", measured=_m_bad_cells,
    ),
    Gate(
        key="max_stream_fingerprints", label="请求流指纹的不同取值数",
        claim="恒为 1（160 格面对同一条请求流）",
        falsifiable_note=("种子成分表里混进一个机制字段时红。"
                          "160 格里只有一格不同，读表的人几乎不可能发现 ——"
                          "这条门槛是那个前提唯一的机器化检查。"),
        compare="<=", measured=_m_stream_fingerprints,
    ),
    Gate(
        key="max_injected_frac_error", label="注入比例的测量误差",
        claim="注入的共享前缀比例必须被测量回来（绝对误差不超过门槛）",
        falsifiable_note=("`generate()` 里分类抽样写错（比如三类各自消耗"
                          "不同个数的随机数）时红。"),
        compare="<=", measured=_m_injected_error,
        note="口径：|实测 prefix 类请求占比 − workload.shared_prefix_frac|",
    ),
    Gate(
        key="min_roundtrip_exact_frac", label="换出→换入内容一致的比例",
        claim="恒为 1.0（块键一致）",
        falsifiable_note=("换入时用了新键（或页表没跟着页号走）时红。"
                          "`invariants.roundtrip_preserves_block_key` 有一个坏实现。"),
        compare=">=", measured=_m_roundtrip_frac,
        note="本项目不存真实字节（数字孪生）：能检查到的「内容一致」就是块键",
    ),
)


# --------------------------------------------------------------------------
# 求值
# --------------------------------------------------------------------------


def evaluate(ctx: Ctx) -> list[dict[str, Any]]:
    acc = ctx["cfg"]["acceptance"]
    out: list[dict[str, Any]] = []
    for g in GATES:
        threshold = float(acc[g.key])
        try:
            value = float(g.measured(ctx))
        except Exception as exc:  # noqa: BLE001 - 读数取不到也要报出来
            out.append({
                "key": g.key, "label": g.label, "claim": g.claim,
                "threshold": threshold, "measured": None,
                "compare": g.compare, "ok": False,
                "falsifiable_note": g.falsifiable_note, "note": g.note,
                "detail": f"读数取不到：{type(exc).__name__}: {exc}",
            })
            continue
        ok = (value >= threshold) if g.compare == ">=" else (value <= threshold)
        out.append({
            "key": g.key, "label": g.label, "claim": g.claim,
            "threshold": threshold, "measured": value,
            "compare": g.compare, "ok": bool(ok),
            "falsifiable_note": g.falsifiable_note, "note": g.note,
            "detail": f"{g.measured.__name__ if hasattr(g.measured, '__name__') else 'measured'}"
                      f" = {value:g} {g.compare} {threshold:g}",
        })
    return out


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    failed = [r["key"] for r in rows if not r["ok"]]
    return {
        "n_gates": len(rows),
        "n_passed": sum(1 for r in rows if r["ok"]),
        "n_failed": len(failed),
        "failed": failed,
        "ok": not failed,
        "mechanisms": list(MECHANISMS),
    }
