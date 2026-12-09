"""配置：`DEFAULTS` + 深合并 + 校验 + **交叉约束** + 路径锚定。

⚠️ **路径锚定**：所有相对路径（`data/` / `configs/` / `out/`）都锚到
**项目根**，不是 `cwd`。`L6-*` 系列踩过这个坑：从工作区根跑
`python L7-kvcachefactory/main.py run` 与从项目目录里跑，`cwd` 不同，
于是 `data/` 找得到、`out/` 写到了别处。
判据是「两种调用方式产物逐位相同」，所以路径必须与 `cwd` 无关。

⚠️ **`DEFAULTS` 与 `configs/default.json` 必须一致**。两边同时存在是
刻意的（代码要能裸跑，配置要能被人改），但「改了一边忘了另一边」是
本工作区最经典的静默漂移。所以 `assert_defaults_match_file()` 把它
变成一条**启动时就会红的判据**，而不是靠记性。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

#: 项目根：`src/kvcache/config.py` 往上三级
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: 五种机制的**唯一**权威列表。`schema.Mechanisms` 与消融矩阵都从这里取 ——
#: 两处各写一份的话，加第六种机制时矩阵会静默地少一行。
MECHANISMS: tuple[str, ...] = (
    "paged", "prefix", "sharing", "eviction", "offload",
)

#: 淘汰策略的候选。`opt` 是**离线最优**（Belady），只用来当 oracle。
EVICT_POLICIES: tuple[str, ...] = ("lru", "lfu", "opt")


def project_root() -> Path:
    return PROJECT_ROOT


def resolve(rel: str | Path) -> Path:
    """把相对路径锚到项目根；绝对路径原样返回。"""
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


# --------------------------------------------------------------------------
# 默认配置
# --------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "seed": 20261003,
    "paths": {
        "out_dir": "out",
        "hardware_dir": "data/hardware",
        "models_dir": "data/models",
    },
    "deployment": {
        #: ⚠️ 默认模型是 **dense-1b** 而不是 dense-3b。理由是**压力轴的原点**
        #: 必须真的没有压力：dense-3b 在本硬件上只剩 446 页 KV，而 8 路并发
        #: 的 p90 工作集是 720 页 —— 连 `factor=1.0` 这一档都装不下，
        #: 于是「相对收益」全体少了一个零点，整张矩阵塌成一列。
        #: 这不是口味问题，是「基准必须真的无压力」这条纪律。
        "model": "dense-1b",
        "hardware": "rtx4060-8g",
        #: 允许 KV 池占用的显存上限（MB）。`None` 表示「硬件有多少算多少」。
        #: ⚠️ 本项目的压力轴**不是**从这里来的 —— 它来自 `pressure.factors`
        #: 对工作集的缩放（见下）。这个数只用于一条**交叉约束**：
        #: 压力轴最松的那一档必须装得进硬件，否则「压力」是硬件给的，
        #: 而不是我们拧的那个旋钮给的，整张矩阵就不可比了。
        "vram_limit_mb": None,
    },
    "workload": {
        "n_requests": 600,
        #: 到达率（请求/秒）。取 6.0 是为了让并发槽位（8）真的被填满 ——
        #: 到达太稀疏时池子根本不会紧张，「压力」就成了一句空话。
        "arrival_rate": 6.0,
        "prompt_len": {"mu": 5.8, "sigma": 0.6, "min": 32, "max": 2048},
        "output_len": {"mu": 3.9, "sigma": 0.5, "min": 8, "max": 192},
        #: ---- 注入的已知量 ①：共享前缀组 ----
        #: `prefix_groups` 个互不相同的前缀，每个长 `shared_prefix_tokens`；
        #: 每个请求以 `shared_prefix_frac` 的概率被分到某个组，前缀被**替换**成
        #: 该组的前缀。于是「有多少比例的 prompt token 落在可复用的前缀里」
        #: 是一个**算得出来的数**，而不是一句声明。
        #: ⚠️ 这是本项目最重要的「注入的已知量」：前缀缓存的收益必须能被
        #: **测量回来**，且必须与注入量对得上（见 `invariants.py`）。
        "prefix_groups": 6,
        "shared_prefix_tokens": 256,
        "shared_prefix_frac": 0.6,
        #: ---- 注入的已知量 ②：beam 组 ----
        #: 一部分请求是「同一次生成任务的 k 条 beam」：它们共享**整段 prompt**，
        #: 只是后续 decode 分叉。`sharing` 机制应当把这一组的 KV 字节降到 ~1/k。
        "beam_group_frac": 0.25,
        "beam_width": {"min": 2, "max": 4},
        "warmup_frac": 0.15,
    },
    "engine": {
        #: 并发槽位数 —— **固定值，不是被优化的策略**。
        #: ⚠️ 这条边界是刻意的：调度（每一步放谁进来）属于
        #: `L7-servingoptimizationfactory`；本项目只研究**内存系统**。
        #: 把调度搬进来，消融矩阵里就会混进第二个变量。
        "concurrency": 8,
    },
    "sim": {
        #: 每个**新算**的 prompt token 的代价（毫秒）。
        #: ⚠️ 这是**模型假设**，不是从 roofline 算出来的（见 `model.py` 的
        #: 模块注释：本项目不实现 roofline）。它存在的意义是让「避免重算」
        #: 这件事有一个**可比的价签** —— 没有它，前缀缓存与 offload 的
        #: 收益只能按字节报，而「省了多少字节」与「省了多少时间」是两个问题。
        "prefill_ms_per_token": 0.35,
        #: 每步 decode 一个 token 的代价（毫秒 / 序列）。
        "decode_ms_per_token": 4.0,
        #: 入场（预留 / 建页表 / 记账）的固定代价（毫秒）。
        "admission_ms": 0.2,
        #: 每**次**跨设备搬一页的固定开销（毫秒）：DMA 建立 + 同步 + 驱动。
        #: ⚠️ 这一项与 `model.offload_page_cost_s`（纯带宽项）是两回事，
        #: 两者相加才是「换一页要多久」。真实 PCIe 往返里固定项往往是主项。
        "transfer_setup_ms": 0.15,
        #: 单次模拟的步数上限。超了**报错**而不是静默截断 ——
        #: 静默截断会让「跑完了」冒充「跑对了」，而两者的产物长得一样。
        "max_steps": 300000,
        #: 一条序列被抢占多少次之后**拒绝**它（防止活锁）。
        #: ⚠️ 没有它，「抢占 → 重新入场 → 又不够 → 再抢占」可以永远循环。
        "max_preemptions_per_seq": 8,
    },
    "memory": {
        #: 一页多少 token。16 是 paged attention 的常见取值（块大小）。
        #: ⚠️ 它是**机制参数**而不是负载参数：改了它，`paged` 的收益会变，
        #: 但请求流不变（种子只由 workload 派生）。所以它可以安全地
        #: 作为敏感性分析的一根轴。
        "page_tokens": 16,
        #: CPU 侧的页数上限（换出目标）。取 4096 页 = 65536 token ≈ 8.6 GB。
        "cpu_pool_pages": 4096,
        #: 换出 / 换入的**倍率**：解析代价（bytes / bandwidth）乘上它。
        #: ⚠️ 这是模型假设，不是实测。真实 PCIe 往返的开销远大于纯带宽
        #: （DMA 建立、同步、驱动），但本项目刻意**不**把它调成主项 ——
        #: 那样 offload 会永远亏，五种机制就退化成四种。
        #: 这条假设要写进报告的口径表。
        "offload_cost_mult": 4.0,
        "restore_cost_mult": 6.0,
        #: 被换出的页在 CPU 侧的驻留上限（毫秒）。超过就丢弃（内容没了）。
        #: 没有它，CPU 池会变成「无限缓存」，offload 就永远不用付丢弃的代价。
        "cpu_residency_ms": 60000.0,
    },
    "pressure": {
        #: 压力档 = 容量相对「工作集参考值」的倒数。
        #: `capacity_pages = ceil(W_ref / factor)`，`W_ref` 见
        #: `workload.Workload.w_ref()` —— 它**只由工作负载与并发槽位决定**，
        #: 与任何机制开关无关（否则「开分页」与「没开分页」的容量不同，
        #: 矩阵就不是同一把尺子量的）。
        "factors": [1.0, 1.4, 2.0, 3.0, 4.0],
        #: `W_ref` 用的是每请求页数的**分位数**，不是均值。
        #: ⚠️ 这一条是被实测推翻后改的：`W_ref = 并发 × 均值` 看起来像
        #: 「工作集参考值」，实际上每请求页数的标准差与均值同量级
        #: （beam 组把个别请求的页数放大到 k 倍），于是 8 路并发的**和**
        #: 有大约一半的时间超过 `8 × 均值` —— `factor=1.0` 这一档
        #: 一开始就是有压力的，而它被声明为「无压力基准」。
        #: 取 p90 之后，`factor=1.0` 的容量高于并发工作集和的 p95。
        "w_ref_quantile": 0.90,
        #: 分配失败后的等待上限。超时就拒绝（`n_rejected`）。
        #: ⚠️ 没有它，一个永远等不到页的请求会**挂住整条模拟**（死循环）。
        "max_wait_ms": 3000.0,
    },
    "ablation": {
        #: 消融矩阵的淘汰策略（固定）。策略本身另有一张对照表（见 `policies`）。
        #: ⚠️ 把策略也塞进矩阵会让格子数从 32 涨到 96 —— 而 32 已经够读出
        #: 「机制有没有用」了。策略的差别是**同一个机制内部的调参**，
        #: 放在同一张表里会让「开/关」的效应被策略的方差盖住。
        "evict_policy": "lru",
        #: 策略对照表用的压力档（取矩阵里的两档就够：无压力 / 重压力）。
        "policy_pressure_factors": [1.0, 2.0, 4.0],
    },
    "acceptance": {
        #: 矩阵格数必须**恰好**等于 2^5 × len(factors)。少一格 = 有一个组合
        #: 静默地没跑（QuantFactory 的第一条验收就是这个）。
        "min_matrix_cells": 160,
        #: 至少要有这么多个机制在某档压力下**有可观测效应**（指标向量不同）。
        #: 一个在所有格子里都不改变任何读数的机制是**装饰**。
        "min_mechanisms_with_effect": 4,
        #: 至少要有这么多个压力档**真的在挤**（`capacity < 并发 × 每请求页数 p90`）。
        #: ⚠️ 这条曾经写成「至少这么多档把池子用满过（`peak_used == capacity`）」，
        #: 实测发现它**恒真**：前缀缓存开着时内容不会被立刻释放，池子
        #: 在**每一档**都是满的 —— 于是「用满」完全不区分压力档，
        #: 这条判据没有任何信息量（而它一直是绿的）。
        #: 改成按**构造**判定：容量是否低于并发工作集的 p90。
        #: 这条能红 —— 比如把 factors 改成 [1.0, 1.1, 1.2, 1.3, 1.4]。
        "min_pressure_levels_binding": 3,
        #: 抢占（收回正在跑的请求的页）必须真的发生过。
        "min_preemptions": 1,
        #: 开 `prefix` 相对关掉它，命中率的提升下限。
        "min_prefix_hit_gain": 0.15,
        #: 开 `sharing` 相对关掉它，KV 字节的节省下限（比例）。
        "min_sharing_saving_frac": 0.10,
        #: 开 `offload` 后必须真的发生过换入（否则 offload 没被用上）。
        "min_restores": 1,
        #: `ref_count > 0` 的页被释放的次数 —— **必须恒为 0**。
        #: 这是内存系统的安全底线：正在被引用的 KV 绝不能被回收。
        "max_refcount_violations": 0,
        #: 池占用超过容量的次数 —— **必须恒为 0**。
        "max_capacity_violations": 0,
        #: LRU 相对离线最优（Belady）多出的 miss 数下限。取 1 的意思是
        #: 「这两个策略必须真的不同」—— 如果恒为 0，多半是 OPT 没实现对。
        "min_opt_gap_blocks": 1,
        #: 矩阵里**不同的**指标向量个数下限。全部一样说明矩阵没在测东西。
        "min_distinct_metric_vectors": 20,
        #: 至少这么多档压力出现过抖动（换出后又换回）。
        "min_thrash_levels": 1,
        #: 结局不明的请求数 —— 必须恒为 0。
        "max_unaccounted_requests": 0,
        #: 注入的共享前缀比例必须被测量回来，误差不超过这个绝对量。
        "max_injected_frac_error": 0.10,
        #: 换出→换入往返内容一致的比例下限（应当恒为 1.0）。
        "min_roundtrip_exact_frac": 1.0,
        #: 跑完之后**有检查项变红**的格子数 —— 必须恒为 0。
        #: ⚠️ 这一条把 `metrics._checks` 的**全部**守恒律收成**一个**门槛。
        #: 没有它，一条守恒律红了只会出现在某一格的 `checks` 里 ——
        #: 而 160 格的产物里没人会去逐格看。守恒律是安全底线，
        #: 底线红了必须让整个 run 红。
        #: 这里刻意不写「N 条」：写死的条数会随加一条守恒律而变成谎话，
        #: 而它看起来仍然是对的。
        "max_cells_with_failed_checks": 0,
        #: 请求流指纹的**不同取值个数** —— 必须恒为 1。
        #: ⚠️ 消融矩阵的前提是「160 格面对同一条请求流」。这条门槛是
        #: 那个前提的机器化：种子成分表里混进一个机制字段，或者
        #: `generate` 里有一处依赖了机制开关，这里就会 > 1。
        #: 它比「肉眼看指纹」可靠得多 —— 160 格里有一格不同，
        #: 读表的人几乎不可能发现。
        "max_stream_fingerprints": 1,
    },
}

#: 必须与 `configs/default.json` 逐字段一致的顶层键
_MIRRORED_KEYS: tuple[str, ...] = (
    "seed", "paths", "deployment", "workload", "engine", "sim", "memory",
    "pressure", "ablation", "acceptance",
)


# --------------------------------------------------------------------------
# 深合并
# --------------------------------------------------------------------------


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并。

    ⚠️ **`list` 是替换，不是拼接。** 把 `factors` 从五档改成三档时，
    拼接语义会留下两个「被删掉的档」还在跑 —— 而且不报错。
    列表在配置里的语义是「就是这几个」，不是「再加上这几个」。
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None,
                overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """读配置：`DEFAULTS` ← 文件 ← 命令行覆盖。"""
    cfg = copy.deepcopy(DEFAULTS)
    target = resolve(path) if path else resolve("configs/default.json")
    if target.exists():
        cfg = deep_merge(cfg, json.loads(target.read_text(encoding="utf-8")))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def assert_defaults_match_file(path: str | Path | None = None) -> list[str]:
    """保险丝：`DEFAULTS` 与 `configs/default.json` 的镜像键必须一致。

    返回不一致的说明列表（空 = 一致）。**在 `run` 一开始就调用** ——
    这条判据的价值全在「它什么时候会红」，所以它必须每次都跑。
    """
    target = resolve(path) if path else resolve("configs/default.json")
    if not target.exists():
        return [f"配置文件不存在：{target}"]
    file_cfg = json.loads(target.read_text(encoding="utf-8"))
    problems: list[str] = []
    for key in _MIRRORED_KEYS:
        if key not in file_cfg:
            problems.append(f"configs/default.json 缺少镜像键：{key}")
            continue
        a = json.dumps(DEFAULTS[key], sort_keys=True, ensure_ascii=False)
        b = json.dumps(file_cfg[key], sort_keys=True, ensure_ascii=False)
        if a != b:
            problems.append(f"镜像键 {key} 不一致：DEFAULTS={a} 文件={b}")
    return problems


# --------------------------------------------------------------------------
# 校验
# --------------------------------------------------------------------------


class ConfigError(ValueError):
    pass


def validate(cfg: dict[str, Any]) -> list[str]:
    """结构校验（形状 / 类型 / 正负）。返回问题列表。

    ⚠️ 与 `cross_constraints` 分开：这里只问「单个字段本身合不合理」，
    「两个字段放在一起合不合理」在那边。混在一起时，
    报错信息会说不清是哪个字段的错。
    """
    problems: list[str] = []

    w = cfg["workload"]
    if int(w["n_requests"]) <= 0:
        problems.append("workload.n_requests 必须为正")
    if float(w["arrival_rate"]) <= 0:
        problems.append("workload.arrival_rate 必须为正")
    wf = float(w["warmup_frac"])
    if not (0.0 <= wf < 0.9):
        problems.append(f"workload.warmup_frac 必须在 [0, 0.9)，当前 {wf}")

    for key in ("prompt_len", "output_len"):
        d = w[key]
        if int(d["min"]) <= 0 or int(d["max"]) < int(d["min"]):
            problems.append(f"workload.{key} 的 [min, max] 非法")
        if float(d["sigma"]) < 0:
            problems.append(f"workload.{key}.sigma 不能为负")

    #: ---- 注入量必须是**合法的比例** ----
    spf = float(w["shared_prefix_frac"])
    if not (0.0 <= spf <= 1.0):
        problems.append(f"workload.shared_prefix_frac 必须在 [0,1]，当前 {spf}")
    bgf = float(w["beam_group_frac"])
    if not (0.0 <= bgf <= 1.0):
        problems.append(f"workload.beam_group_frac 必须在 [0,1]，当前 {bgf}")
    #: ⚠️ 两个注入量之和不能超过 1：一个请求不可能同时属于「前缀组」与
    #: 「beam 组」—— 前缀会被替换两次，注入的已知量就**算不出来**了。
    #: 这条不是口味，是「注入量必须是一个确定的数」的前提。
    if spf + bgf > 1.0:
        problems.append(
            f"shared_prefix_frac {spf} + beam_group_frac {bgf} > 1："
            f"两类注入会重叠，注入的已知量就算不出来")
    if int(w["prefix_groups"]) < 1:
        problems.append("workload.prefix_groups 必须 >= 1")
    if int(w["shared_prefix_tokens"]) < 1:
        problems.append("workload.shared_prefix_tokens 必须 >= 1")
    bw = w["beam_width"]
    if int(bw["min"]) < 1 or int(bw["max"]) < int(bw["min"]):
        problems.append("workload.beam_width 的 [min, max] 非法")

    if int(cfg["engine"]["concurrency"]) < 1:
        problems.append("engine.concurrency 必须 >= 1")

    s = cfg["sim"]
    for key in ("prefill_ms_per_token", "decode_ms_per_token",
                "transfer_setup_ms"):
        if float(s[key]) <= 0:
            problems.append(f"sim.{key} 必须为正（当前 {s[key]}）")
    if float(s["admission_ms"]) < 0:
        problems.append("sim.admission_ms 不能为负")
    if int(s["max_steps"]) < 1:
        problems.append("sim.max_steps 必须 >= 1")
    if int(s["max_preemptions_per_seq"]) < 0:
        problems.append("sim.max_preemptions_per_seq 不能为负")

    m = cfg["memory"]
    if int(m["page_tokens"]) < 1:
        problems.append("memory.page_tokens 必须 >= 1")
    if int(m["cpu_pool_pages"]) < 0:
        problems.append("memory.cpu_pool_pages 不能为负")
    if float(m["offload_cost_mult"]) < 0 or float(m["restore_cost_mult"]) < 0:
        problems.append("memory 的换出/换入倍率不能为负")
    if float(m["cpu_residency_ms"]) <= 0:
        problems.append("memory.cpu_residency_ms 必须为正")

    p = cfg["pressure"]
    factors = [float(f) for f in p["factors"]]
    if not factors:
        problems.append("pressure.factors 不能为空")
    if any(f < 1.0 for f in factors):
        problems.append(
            "pressure.factors 必须全部 >= 1（1 表示「容量刚好等于工作集参考值」；"
            "<1 表示容量比参考值还大，那已经不是压力档了）")
    if factors != sorted(factors):
        problems.append("pressure.factors 必须单调不减（阶梯要能读出趋势）")
    wq = float(p["w_ref_quantile"])
    if not (0.0 < wq < 1.0):
        problems.append(f"pressure.w_ref_quantile 必须在 (0,1)，当前 {wq}")
    if float(p["max_wait_ms"]) <= 0:
        problems.append("pressure.max_wait_ms 必须为正")

    a = cfg["ablation"]
    if a["evict_policy"] not in EVICT_POLICIES:
        problems.append(
            f"ablation.evict_policy={a['evict_policy']!r} 不在 {EVICT_POLICIES}")
    pf = [float(f) for f in a["policy_pressure_factors"]]
    if not pf:
        problems.append("ablation.policy_pressure_factors 不能为空")
    for f in pf:
        if f not in factors:
            problems.append(
                f"ablation.policy_pressure_factors 里的 {f} 不在 "
                f"pressure.factors 里：策略对照表与消融矩阵用的不是同一把尺子")

    acc = cfg["acceptance"]
    #: ⚠️ 矩阵格数必须与「机制数 × 压力档数」对得上。这条是**结构**判据：
    #: 加一种机制而忘了改这个数，验收会在「少跑了一格」上红，
    #: 而不是静默地少跑一格。
    expected_cells = (2 ** len(MECHANISMS)) * len(factors)
    if int(acc["min_matrix_cells"]) != expected_cells:
        problems.append(
            f"acceptance.min_matrix_cells={acc['min_matrix_cells']} 与"
            f" 2^{len(MECHANISMS)} × {len(factors)} = {expected_cells} 不符")
    if int(acc["min_mechanisms_with_effect"]) > len(MECHANISMS):
        problems.append("min_mechanisms_with_effect 超过了机制总数")
    if int(acc["min_pressure_levels_binding"]) > len(factors):
        problems.append("min_pressure_levels_binding 超过了压力档数")
    for key in ("max_refcount_violations", "max_capacity_violations",
                "max_unaccounted_requests", "max_cells_with_failed_checks"):
        if int(acc[key]) != 0:
            problems.append(f"acceptance.{key} 必须为 0（它是安全底线，不是可调项）")
    if int(acc["max_stream_fingerprints"]) != 1:
        problems.append(
            "acceptance.max_stream_fingerprints 必须为 1"
            "（160 格必须面对同一条请求流，否则整张消融表是噪声）")
    rf = float(acc["min_roundtrip_exact_frac"])
    if not (0.0 < rf <= 1.0):
        problems.append("acceptance.min_roundtrip_exact_frac 必须在 (0,1]")

    return problems


def cross_constraints(cfg: dict[str, Any]) -> list[str]:
    """跨字段约束。这些不是「配置写错了」，是「这个部署本身不成立」。"""
    # 延迟导入：`model` 依赖 `config.resolve`，模块级 import 会成环
    from . import model as M

    problems: list[str] = []
    hw_name = cfg["deployment"]["hardware"]
    md_name = cfg["deployment"]["model"]
    try:
        hw = M.load_hardware(hw_name, cfg["paths"]["hardware_dir"])
    except FileNotFoundError as exc:
        return [f"硬件定义不可用：{exc}"]
    try:
        ms = M.load_model(md_name, cfg["paths"]["models_dir"])
    except FileNotFoundError as exc:
        return [f"模型定义不可用：{exc}"]

    dv = M.derive(ms)
    page_tokens = int(cfg["memory"]["page_tokens"])
    limit = cfg["deployment"]["vram_limit_mb"]

    if dv.weight_bytes >= hw.vram_bytes:
        problems.append(
            f"权重 {dv.weight_bytes / 1e6:.0f} MB 已经装不下硬件 "
            f"{hw.vram_mb:.0f} MB —— 这个部署不成立")
        return problems

    hw_pages = M.kv_capacity_pages(hw, dv, page_tokens, limit)
    if hw_pages <= 0:
        problems.append("KV 容量为 0：权重与框架占用已吃满显存，没有 KV 空间")
        return problems

    #: ---- 压力轴必须由**我们拧的旋钮**决定，而不是硬件 ----
    #: `W_ref` 是工作集参考值（页）。压力轴最松的一档是 `W_ref / min(factors)`。
    #: 如果它已经超过硬件能给的页数，那么「压力」是硬件给的，
    #: 整张矩阵就是在测硬件而不是在测机制 —— 而且它不会报错。
    #:
    #: ⚠️ 这里**真的生成一遍工作负载**去算分位数，而不是用解析均值估。
    #: 代价是几十毫秒（`cross_constraints` 每次 run 只调一次），
    #: 换来的是「压力轴的原点」与矩阵实际用的那个数是**同一个数**。
    #: 用解析式估的话，两者会差一个与 workload 偏度有关的常数 ——
    #: 而那个差会表现为「基准档也有压力」，看起来像机制的问题。
    from . import workload as WL
    wl = WL.generate(cfg)
    conc = int(cfg["engine"]["concurrency"])
    w_ref = wl.w_ref(conc, float(cfg["pressure"]["w_ref_quantile"]))
    loosest = max(1, int(-(-w_ref // max(1.0, min(float(f) for f in cfg["pressure"]["factors"])))))
    if loosest > hw_pages:
        problems.append(
            f"压力轴最松的一档需要 {loosest} 页，而硬件最多给 {hw_pages} 页 "
            f"（KV 预算 {M.kv_budget_bytes(hw, dv, limit) / 1e6:.0f} MB）—— "
            f"这样测的是硬件不是机制，压力轴失去意义")

    #: 页大小必须能整除常见的 prompt 长度 —— 不能整除不是错，
    #: 但会在每个请求尾部留一个半满页，而「内部碎片」的读数会混进
    #: 「对齐浪费」这个与机制无关的常数。这里只**报告**它，不拦。
    if page_tokens > int(cfg["workload"]["prompt_len"]["min"]):
        problems.append(
            f"memory.page_tokens={page_tokens} 大于 prompt_len.min="
            f"{cfg['workload']['prompt_len']['min']}：短请求会被凑成整页，"
            f"内部碎片会主导所有读数")

    return problems
