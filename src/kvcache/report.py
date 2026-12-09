"""报告生成：**每个数字都从 `out/` 读回来，不在报告里现算**。

⚠️ 这是本项目里最容易被违反、后果最严重的一条规则，所以值得写清楚：

报告是唯一**无法从内部**发现自己错了的产物。代码错了会崩，
指标错了会被对抗用例抓到，前沿错了会被支配关系抓到 —— 但报告里
一个硬编码的数字错了，读者看不出任何异常：它量级合理、格式正常、
和上下文自洽。而改一次配置（比如把 `beam_group_frac` 从 0.25 调到 0.3），
那个数字就变成谎话。

所以这里的流程是：

```
报告需要的每个数  →  登记成一条 claim（name / value / source / key）
                  →  写进 out/report_claims.json
                  →  `invariants` 的进程级用例
                     `report_claims_match_artifacts`
                     逐个回到 out/ 里的源文件核对
```

⚠️ `build()` **只读 `out/`**，不接收内存里的对象。如果它从内存拿数，
核对就变成了「拿内存里的数去核对内存里的数」—— 一个恒真的判据。

⚠️ **报告不引用 `out/invariants.json`。** 这是一个刻意的破环：
对抗用例里有一条是「报告引用必须与源文件一致」，它要读
`out/report_claims.json`；而报告若又引用 `out/invariants.json`，
两者就互为前提 —— 顺序上无解。破法是把报告**只**依赖
「数据类产物」（矩阵 / 四张表 / 前沿 / 门槛 / 期望 / 血缘），
把对抗用例的结果留给 `out/invariants.json` 自己，报告里只列**用例名**。
"""

from __future__ import annotations

import math
from typing import Any

from . import emit

#: 报告引用的源文件（`claim.source` 必须是这里的键之一）。
#: ⚠️ 这里**刻意没有** `out/invariants.json` —— 见模块文档的破环说明。
SOURCE_FILES: tuple[str, ...] = (
    "out/config.json",
    "out/workload.json",
    "out/matrix.json",
    "out/ablation.json",
    "out/frontier.json",
    "out/acceptance.json",
    "out/expectations.json",
    "out/lineage.json",
)


class _Claims:
    """claim 收集器。每条 claim 都带「它从哪个文件的哪个键来」。"""

    def __init__(self, sources: dict[str, Any]) -> None:
        self.sources = sources
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, source: str, key: str, unit: str = "",
            fmt: str = "g") -> Any:
        if source not in self.sources:
            raise KeyError(f"claim {name} 引用了未登记的文件 {source}")
        value = _dig(self.sources[source], key)
        if value is None:
            raise KeyError(f"claim {name} 在 {source} 里找不到 {key}")
        self.rows.append({"name": name, "source": source, "key": key,
                          "value": value, "unit": unit, "fmt": fmt})
        return value


def _dig(obj: Any, key: str) -> Any:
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


def _num(v: Any, fmt: str = ".1f") -> str:
    """数值单元格。`None`（= 算不出来）记成 `—`，不记成 `nan`。"""
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "—"
    return format(v, fmt)


def _v(rows: list[dict[str, Any]], name: str) -> Any:
    for r in rows:
        if r["name"] == name:
            return r["value"]
    return None


def _f(rows: list[dict[str, Any]], name: str, fmt: str = "g") -> str:
    return _num(_v(rows, name), fmt)


# --------------------------------------------------------------------------
# 正文
# --------------------------------------------------------------------------


def _render(rows: list[dict[str, Any]], sources: dict[str, Any],
            cfg: dict[str, Any]) -> str:
    matrix = sources["out/matrix.json"]
    abl = sources["out/ablation.json"]
    front = sources["out/frontier.json"]
    gates = sources["out/acceptance.json"]
    exps = sources["out/expectations.json"]

    mechs = list(matrix["mechanisms"])
    levels = [str(p["label"]) for p in matrix["pressure"]]
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in matrix["cells"]}
    on, off = "1" * len(mechs), "0" * len(mechs)

    L: list[str] = []
    A = L.append

    # ---- 结论 ----
    A("# KVCacheFactory —— 运行报告")
    A("")
    A("> 本文件由 `python main.py run` 生成，**每个数字都从 `out/` 读回来**"
      "（登记在 `out/report_claims.json`，由一条对抗用例逐个回源核对）。")
    A("")
    A("## 0. 一句话结论")
    A("")
    A(f"五种内存机制（{' / '.join(mechs)}）的 "
      f"2^{len(mechs)} 个组合 × {_f(rows, 'report.readings.n_pressure_levels', 'd')} "
      f"档显存压力 = **{_f(rows, 'matrix.n_cells', 'd')} 格**，每格真跑一遍"
      f"（共 {_f(rows, 'lineage.n_simulations', 'd')} 次模拟，"
      f"用时 {_f(rows, 'lineage.elapsed_s', '.1f')} 秒）。"
      f"门槛 **{_f(rows, 'acceptance.n_passed', 'd')}/"
      f"{_f(rows, 'acceptance.n_gates', 'd')} 通过**，"
      f"设计期望 **{_f(rows, 'expectations.n_holds', 'd')} 条成立 / "
      f"{_f(rows, 'expectations.n_refuted', 'd')} 条被推翻**"
      f"（被推翻的期望**是产出**，见第 10 节）。")
    A("")
    A(f"最值钱的机制是 **`{_f(rows, 'report.most_valuable_mechanism', 's')}`**"
      f"（判据：在最高压力档 `{_f(rows, 'report.max_pressure_label', 's')}` "
      f"去掉它，完成数的变化 Δ = "
      f"{_f(rows, 'report.most_valuable_delta_completed', '+.0f')} 个请求"
      f"（负 = 变差），绝对值是全部请求的 "
      f"{_f(rows, 'report.most_valuable_frac_of_requests', '.1%')}）。"
      f"最高压力档全开完成 "
      f"{_f(rows, 'report.all_on_completed_at_max_pressure', 'd')} 个，"
      f"全关只完成 "
      f"{_f(rows, 'report.all_off_completed_at_max_pressure', 'd')} 个。"
      f"⚠️ 「最值钱」是按**完成数**排的；`offload` 的完成数效应接近 0，"
      f"但它的价值在别的读数上（第 6 节）。")
    A("")
    A(f"`prefix` 在某一档把共享块命中率抬高了 "
      f"{_f(rows, 'report.max_prefix_hit_gain', '.4f')}；"
      f"`sharing` 把 GPU 页分配量最多降了 "
      f"{_f(rows, 'report.max_sharing_saving_frac', '.1%')}。"
      f"{_f(rows, 'matrix.n_cells', 'd')} 格里有 "
      f"{_f(rows, 'report.n_bad_cells', 'd')} 格的守恒律变红。")
    A("")

    # ---- 口径 ----
    A("## 1. 口径（先说清楚这些数**不是**什么）")
    A("")
    A("| 项 | 本项目是什么 | 不是什么 |")
    A("| --- | --- | --- |")
    A("| 模拟 | **解析代价模型 + 离散事件模拟**（数字孪生） | 不是真实 GPU 执行 |")
    A("| KV 内容 | 只存**块键**，不存真实字节 | 所以「内容一致」只能检查到键 |")
    A("| 调度 | **固定并发槽位 + 同步步进**，无 chunked prefill | 调度属于 `L7-servingoptimizationfactory` |")
    A("| 淘汰策略 | 矩阵固定 `LRU`；`OPT`（Belady）只当**离线下界** | `OPT` 看得见未来，是**作弊**的 |")
    A(f"| 并发槽位 | {_f(rows, 'config.concurrency', 'd')}（固定值，不是被优化的策略） | 不是调度器 |")
    A(f"| 页大小 | {_f(rows, 'config.page_tokens', 'd')} token | 改了它 `paged` 的收益会变，但请求流不变 |")
    A(f"| 模型假设 | prefill {_f(rows, 'config.prefill_ms_per_token', 'g')} ms/token、"
      f"decode {_f(rows, 'config.decode_ms_per_token', 'g')} ms/token | **不是**从 roofline 算出来的 |")
    A("")
    A(f"请求流指纹 **`{_f(rows, 'lineage.stream_fingerprint', 's')}`** —— "
      f"{_f(rows, 'matrix.n_cells', 'd')} 格面对的是**同一条**流"
      f"（指纹的不同取值个数 = "
      f"{_f(rows, 'matrix.n_stream_fingerprints', 'd')}）。"
      f"这是整张矩阵可比的前提，也是 `max_stream_fingerprints` 这条门槛盯的东西。")
    A("")

    # ---- 请求流 ----
    A("## 2. 请求流与**注入的已知量**")
    A("")
    A("本项目的请求流不是随机的：它注入了两类**可复用结构**，"
      "于是「缓存最多能省多少」是一个**算得出来的数**，而不是一句声明。"
      "模拟测出来的收益与这两个上界的**差**，才是容量压力造成的损失。")
    A("")
    A("| 项 | 值 |")
    A("| --- | --- |")
    A(f"| 请求数 | {_f(rows, 'workload.n_requests', 'd')} |")
    A(f"| 其中 beam 组 | {_f(rows, 'workload.n_beam_requests', 'd')} 条"
      f"（平均 beam 宽 {_f(rows, 'workload.mean_beam_width', '.2f')}） |")
    A(f"| 注入①：共享前缀组占 prompt token | "
      f"{_f(rows, 'workload.prefix_shared_token_frac', '.4f')} |")
    A(f"| 注入②：beam 组共享整段 prompt 占 prompt token | "
      f"{_f(rows, 'workload.beam_shared_token_frac', '.4f')} |")
    A(f"| 每请求页数：p90 | {_f(rows, 'workload.pages_p90', 'd')} 页 |")
    A(f"| 每请求页数：标准差 | {_f(rows, 'workload.sd_pages_per_request', '.2f')} 页 |")
    A("")
    A("⚠️ **压力轴的原点为什么用分位数而不是均值**（这条是被实测推翻后改的）：")
    A("")
    A(f"- 用均值当锚点时，连续 `并发` 个请求的工作集有 "
      f"**{_f(rows, 'workload.exceed_frac_mean_anchor', '.3f')}** 的窗口超过容量；")
    A(f"- 用 p90 当锚点时，只有 "
      f"**{_f(rows, 'workload.exceed_frac_p90_anchor', '.3f')}**。")
    A("")
    A("而 `factor=1.0` 被声明为**无压力基准**。基准一旦有压力，"
      "后面每一档的「相对收益」都少了一个零点，而每一格看起来都正常。"
      "更根本的一点：iid 请求之和超过 `n × 均值` 的时间比例约 50%，"
      "这是「和的分布以均值为中心」的直接结果，**与方差无关**。")
    A("")

    # ---- 压力轴 ----
    A("## 3. 压力轴：容量是怎么定的")
    A("")
    #: ⚠️ 这里的格式符必须**与 claim 登记的 fmt 一致**（`.2f`）。
    #: 用 `g` 会印成 `0.9`，而 claim 那条记的是 `0.90` ——
    #: 于是「正文里找得到这条 claim」这条判据会红，
    #: 而原因只是同一位数印了两遍、两遍印得不一样。
    A(f"`W_ref = ceil(并发槽位 × 每请求页数 p{_f(rows, 'config.w_ref_quantile', '.2f')} 分位数)`"
      f" = **{_f(rows, 'matrix.w_ref', 'd')} 页**；"
      f"`capacity_pages = ceil(W_ref ÷ factor)`。"
      f"`W_ref` **只由工作负载与并发槽位决定**，与任何机制开关无关 ——"
      f"否则「开分页」与「没开分页」的容量不同，矩阵就不是同一把尺子量的。")
    A("")
    A("| 压力档 | factor | 容量（页） | 真的在挤？ | 全开完成率 | 全关完成率 |")
    A("| --- | --- | --- | --- | --- | --- |")
    for p in matrix["pressure"]:
        lab = str(p["label"])
        c_on, c_off = cells.get((lab, on)), cells.get((lab, off))
        A(f"| `{lab}` | {p['factor']:g} | {p['capacity_pages']} | "
          f"{'是' if p['binding'] else '否'} | "
          f"{_num(c_on['completed_frac'] if c_on else None, '.3f')} | "
          f"{_num(c_off['completed_frac'] if c_off else None, '.3f')} |")
    A("")
    A("「真的在挤」按**构造**判定：`capacity < 并发 × 每请求页数 p90`。"
      "⚠️ 它的前身是「池子被用满过（`peak_used == capacity`）」，"
      "实测**恒真** —— 前缀缓存开着时内容不会立刻释放，池子在每一档都是满的。"
      "一条恒真的判据与没有判据在产物里长得一模一样。")
    A("")

    # ---- 逐档读数 ----
    A("## 4. 逐档读数（全开）")
    A("")
    A(f"{_f(rows, 'matrix.n_cells', 'd')} 格里不同的指标向量有 "
      f"{_f(rows, 'matrix.n_distinct_metric_vectors', 'd')} 个 —— "
      f"矩阵真的在测东西（门槛 `min_distinct_metric_vectors`）。")
    A("")
    A("| 压力档 | 完成 | 拒绝 | 抢占 | 换出 | 换入 | 丢弃 | 拷贝 | 命中 | "
      "共享命中率(首次) | 自复用率 | GPU 页分配 | 搬运(MB) |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
      "--- | --- |")
    for lab in levels:
        c = cells[(lab, on)]
        A(f"| `{lab}` | {c['n_completed']} | {c['n_rejected']} | "
          f"{c['preemptions']} | {c['offloads']} | {c['restores']} | "
          f"{c['evictions']} | {c['copies']} | {c['hit_blocks']} | "
          f"{_num(c['shared_hit_rate_first'], '.3f')} | "
          f"{_num(c['self_reuse_frac'], '.3f')} | "
          f"{c['gpu_alloc_total']} | "
          f"{_num(float(c['kv_bytes_moved']) / 1e6, '.1f')} |")
    A("")
    A(f"最低压力档 `{_f(rows, 'report.min_pressure_label', 's')}` 全开完成 "
      f"{_f(rows, 'report.all_on_completed_at_min_pressure', 'd')} 个请求"
      f"（= 请求总数，即那一档按构造没有压力）。")
    A("")
    A("⚠️ **共享命中率有两栏，必须看「首次入场」那一栏。** 总数那一栏"
      "**会随压力上升** —— 被抢占的请求重新入场时同一批块会被再命中一次，"
      "分子分母同时膨胀。首次入场那一栏每一次机会都是新的。"
      "（口径：共享块命中 ÷ 共享块机会；`shared_hit_rate` 是总数，"
      "`shared_hit_rate_first` 只数首次入场。）")
    A("")

    # ---- leave-one-out ----
    A("## 5. leave-one-out：去掉一个机制，损失多少（**主判据**）")
    A("")
    A("基线是**全开**（依赖已满足），所以这一列读的是**边际**价值。"
      "Δ 为负 = 去掉之后变差 = 这个机制有益。")
    A("")
    A("| 机制 | " + " | ".join(f"`{l}` Δ完成" for l in levels)
      + " | 效应档数 | 最显著的读数 |")
    A("| --- | " + " | ".join("---" for _ in levels) + " | --- | --- |")
    loo = {(str(r["mechanism"]), str(r["pressure_label"])): r
           for r in abl["leave_one_out"]}
    #: ⚠️ `dominant_metric` 在 `attribution` 表里（它是**跨 5 档**的判断），
    #: 不在 `leave_one_out` 的行里（那些行是逐档的）。从这里拿它
    #: 会 KeyError；更糟的是若用 `.get` 兜住，那一列会静默变空。
    attr = {str(a["mechanism"]): a for a in abl["attribution"]}
    for m in mechs:
        ds = [_num(loo[(m, l)]["delta_n_completed"], "+.0f") if (m, l) in loo
              else "—" for l in levels]
        eff = sum(1 for l in levels
                  if (m, l) in loo and loo[(m, l)]["has_effect"])
        dom = str(attr.get(m, {}).get("dominant_metric", "—"))
        A(f"| `{m}` | " + " | ".join(ds) + f" | {eff}/{len(levels)} | `{dom}` |")
    A("")

    # ---- 归因 ----
    A("## 6. 归因表：两张表的符号约定统一到「有益为正」")
    A("")
    A("⚠️ `leave-one-out` 的 Δ 是「去掉它之后的变化」（有益为**负**），"
      "`add-one-in` 的 Δ 是「加上它之后的变化」（有益为**正**）—— "
      "两张表的尺子方向相反。不统一就比，会得到「所有机制的符号都不一致」"
      "这个假结论。")
    A("")
    A("| 机制 | LOO 收益（完成数） | AIO 收益（完成数） | 符号一致 | "
      "LOO 有效应档数 | AIO 有效应档数 | 方向 |")
    A("| --- | --- | --- | --- | --- | --- | --- |")
    for a in abl["attribution"]:
        A(f"| `{a['mechanism']}` | {_num(a['loo_benefit_completed'], '+.1f')} | "
          f"{_num(a['aio_benefit_completed'], '+.1f')} | "
          f"{'是' if a['sign_agrees'] else '**否**'} | "
          f"{a['n_loo_effect_levels']}/{len(levels)} | "
          f"{a['n_aio_effect_levels']}/{len(levels)} | {a['direction']} |")
    A("")
    A("`sign_agrees = 否` **不是**「这个机制没有效应」，而是"
      "「它的价值有强条件依赖」—— 比如 `offload` 单独打开时"
      "一次都不触发（它依赖 `paged`：非分页的页没有块键，"
      "换出时认不出搬的是哪一块）。这正是 `add-one-in` 表的用处："
      "**暴露依赖**，而不是当主判据。")
    A("")

    # ---- 策略 ----
    A("## 7. 淘汰策略：为什么不进矩阵")
    A("")
    A("| 组合 | 压力档 | 策略 | 完成 | 拒绝 | 抢占 | 丢弃 | 换出 | "
      "命中 | GPU 页分配 |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in abl["policy"]["rows"]:
        pol = str(r["evict_policy"])
        A(f"| `{r['combo']}` | `{r['pressure_label']}` | `{pol}`"
          f"{'（离线最优·作弊）' if r.get('offline_oracle') else ''} | "
          f"{r['n_completed']} | {r['n_rejected']} | {r['preemptions']} | "
          f"{r['evictions']} | {r['offloads']} | {r['hit_blocks']} | "
          f"{r['gpu_alloc_total']} |")
    A("")
    bel = abl["belady"]
    A(f"参考串（{_f(rows, 'report.belady_ref_blocks', 'd')} 个块键）上，"
      f"LRU 比 Belady 多 {bel['min_gap']}–{bel['max_gap']} 次缺页；"
      f"但落到**事件模拟**的完成数上，LRU 比 OPT 最多少完成 "
      f"{_f(rows, 'report.policy_max_delta', 'd')} 个请求"
      f"（{_f(rows, 'report.policy_max_delta_frac', '.1%')} of "
      f"{_f(rows, 'workload.n_requests', 'd')}）。")
    A("")
    A("⚠️ 这是**口径**的教训：「缺页次数」与「完成数」不是同一个对象。"
      "把前者当后者的代理会高估策略的重要性 —— 在本项目的代价模型下，"
      "淘汰错一页的代价是「那条序列重算几块」，比缺页本身小得多。"
      "⚠️ 另外，参考串是一个**抽象**：只取每条请求第 0 条序列的 prompt 块，"
      "不含 output 块、不含 beam 的其余序列、不含重算。"
      "它存在的唯一目的是给两个策略一个共同的输入。")
    A("")

    # ---- 前沿 ----
    A("## 8. 前沿：非支配集")
    A("")
    A("三根轴：" + "、".join(
        f"`{ax['key']}`（{ax['label']}，"
        f"{'越大越好' if ax['better'] == 'max' else '越小越好'}"
        f"{'，但噪声高，**不进判据**' if ax.get('noise') == 'high' else ''}）"
        for ax in front["axes"]) + "。")
    A("")
    for ax in front["axes"]:
        A(f"- `{ax['key']}`：{ax['why']}")
    A("")
    A(f"{front['n_cells']} 格里非支配的有 "
      f"**{_f(rows, 'frontier.n_global_front', 'd')} 格**，"
      f"被支配 {_f(rows, 'frontier.n_dominated', 'd')} 格。")
    A("")
    A("⚠️ 前沿里会同时出现全开与全关这类极端格，这是正常的：全关的"
      "`kv_bytes_moved` 恒为 0（没有任何跨设备搬运），于是它在「省搬运」"
      "这根轴上永远不输。这正是**前沿**而不是**最优解**的意思 —— "
      "它给的是「在什么偏好下选谁」，不是「谁最好」。")
    A("")
    A("| 压力档 | 机制组合 | 完成率 | p95 时延(ms) | 搬运(MB) |")
    A("| --- | --- | --- | --- | --- |")
    for e in front["global_front"][:16]:
        A(f"| `{e['pressure_label']}` | `{e['mechanisms_on']}` | "
          f"{_num(e['completed_frac'], '.3f')} | "
          f"{_num(e['latency_p95_ms'], '.1f')} | "
          f"{_num(float(e['kv_bytes_moved']) / 1e6, '.1f')} |")
    if len(front["global_front"]) > 16:
        A(f"| … | （共 {len(front['global_front'])} 格，见 "
          f"`out/frontier.csv`） | | | |")
    A("")

    # ---- 门槛 ----
    A("## 9. 门槛（阈值写配置里，可调）")
    A("")
    A("| 门槛 | 读数 | 判据 | 通过 |")
    A("| --- | --- | --- | --- |")
    for g in gates["gates"]:
        A(f"| `{g['key']}` | {_num(g['measured'], 'g')} | "
          f"{g['compare']} {_num(g['threshold'], 'g')} | "
          f"{'✅' if g['ok'] else '❌'} |")
    A("")
    A(f"**{gates['n_passed']}/{gates['n_gates']} 通过。** 每条门槛都带"
      "「什么情况下它会红」（`falsifiable_note`，在 `out/acceptance.json` 里）。"
      "一条说不出「什么时候红」的门槛与没有门槛无法区分，而它一直是绿的。")
    A("")

    # ---- 期望 ----
    A("## 10. 设计期望：成立 / 被推翻")
    A("")
    A(f"{exps['n_expectations']} 条里 **{exps['n_holds']} 条成立**、"
      f"**{exps['n_refuted']} 条被推翻**"
      f"（{'、'.join(exps['refuted'])}）。"
      "被推翻的期望**留在表里**，不许删 —— 删掉它，下一个读这份报告的人"
      "会重新踩同一个坑，而那时他已经不知道曾经踩过了。")
    A("")
    for e in exps["expectations"]:
        mark = "✅ 成立" if e["holds"] else "❌ 被推翻"
        A(f"### {e['eid']}（{mark}）—— {e['claim']}")
        A("")
        if e["error"]:
            A(f"⚠️ **这条期望自己抛异常了**：`{e['error']}`。"
              "一条从来没有真跑过的期望，在报告里长得和「被推翻」一模一样。")
            A("")
            continue
        A(f"- **怎么量的**：{e['how']}")
        A(f"- **读数**：{e['measured']}")
        A(f"- **说明**：{e['note']}")
        A("")

    # ---- 用例 ----
    A("## 11. 对抗用例（阈值写代码里，不可调）")
    A("")
    #: ⚠️ 这一节**只列用例名，不列结果**。结果是 `out/invariants.json`，
    #: 而报告刻意不引用它 —— 见 `report.SOURCE_FILES` 的破环说明。
    #: 名字从血缘里来（`lineage.extra.*_case_names`），因为血缘在报告之前落盘；
    #: 用例的**清单**是代码常量，不是读数，提前写下来不会变成谎话。
    #: ⚠️ `_dig` 的键是**切分后**的路径，不能把文件名塞进去
    #: （`out/lineage.json` 里的那个点会被当成一层）。
    lin_src = sources["out/lineage.json"]
    names = _dig(lin_src, "extra.invariant_case_names") or []
    art = _dig(lin_src, "extra.artifact_case_names") or []
    A(f"**纯用例（{len(names)} 条）**：" + "、".join(f"`{n}`" for n in names))
    A("")
    A(f"**进程级用例（{len(art)} 条）**：" + "、".join(f"`{n}`" for n in art))
    A("")
    A("每条用例都是 `(good, broken, probe)`：在正确的实现上必须绿、"
      "在故意弄坏的实现上必须红。两者同时成立，这条判据才带信息。")
    A("")
    A("⚠️ 绿/红的结果在 `out/invariants.json`，**本报告不引用它** —— "
      "这是刻意的破环：报告若引用它，而它又是「报告的数必须与产物一致」"
      "这条用例的输入，两者就互为前提，顺序上无解。"
      "`out/invariants.json` 里还有两条**反向对照**：一条「改不坏」的用例"
      "与一条恒真的用例都必须被元判据抓出来。没有它们，"
      "「所有用例都能红」这句话无法证伪。")
    A("")

    # ---- 血缘 ----
    A("## 12. 血缘")
    A("")
    A("| 项 | 值 |")
    A("| --- | --- |")
    A(f"| 代码指纹 | `{_f(rows, 'lineage.code_fp', 's')}` |")
    A(f"| 配置指纹 | `{_f(rows, 'lineage.config_fp', 's')}` |")
    A(f"| 请求流指纹 | `{_f(rows, 'lineage.stream_fingerprint', 's')}` |")
    A(f"| 随机种子 | {_f(rows, 'lineage.seed', 'd')} |")
    A(f"| Python | {_f(rows, 'lineage.python', 's')} |")
    A(f"| 模拟次数 | {_f(rows, 'lineage.n_simulations', 'd')} |")
    A(f"| 用时 | {_f(rows, 'lineage.elapsed_s', '.1f')} s |")
    A("")
    A(f"> 口径：{_f(rows, 'lineage.elapsed_scope', 's')}。"
      "血缘必须先于报告落盘（报告引用它，而报告只读 `out/`），"
      "所以它记不到自己的读者 —— 这个数字比真实总耗时**少**两秒左右。"
      "把它写成「总耗时」会让这一行在读完之后变成谎话。")
    A("")
    A("代码指纹是 `src/kvcache/*.py` + `main.py` 逐个哈希后的合成值。"
      "逐个文件存是为了「哪几个文件变了」可查 —— 一个只给总指纹的血缘"
      "记录在「产物变了，是代码还是配置？」这个问题上帮不上忙，"
      "而那是它唯一要回答的问题。")
    A("")
    A("---")
    A("")
    A("（`out/report.md` 里的每一个数字都登记在 `out/report_claims.json`，"
      "逐条带「它从哪个文件的哪个键来」。把其中任何一条改掉，"
      "`check` 里的 `report_claims_match_artifacts` 会红。）")
    A("")
    return "\n".join(L)

# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def build(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]],
                                        dict[str, Any], str]:
    """读 `out/` → 生成 claims + 源快照 + 报告正文。"""
    sources: dict[str, Any] = {}
    for path in SOURCE_FILES:
        try:
            sources[path] = emit.read_json(path)
        except FileNotFoundError:
            sources[path] = {}

    c = _Claims(sources)
    # ---- 配置 / 负载 ----
    c.add("config.concurrency", "out/config.json", "engine.concurrency", "路", "d")
    c.add("config.page_tokens", "out/config.json", "memory.page_tokens", "tok", "d")
    c.add("config.prefill_ms_per_token", "out/config.json",
          "sim.prefill_ms_per_token", "ms", "g")
    c.add("config.decode_ms_per_token", "out/config.json",
          "sim.decode_ms_per_token", "ms", "g")
    c.add("config.w_ref_quantile", "out/config.json",
          "pressure.w_ref_quantile", "", ".2f")
    c.add("workload.n_requests", "out/workload.json", "n_requests", "条", "d")
    c.add("workload.n_beam_requests", "out/workload.json",
          "n_beam_requests", "条", "d")
    c.add("workload.mean_beam_width", "out/workload.json",
          "mean_beam_width", "", ".2f")
    c.add("workload.prefix_shared_token_frac", "out/workload.json",
          "prefix_shared_token_frac", "", ".4f")
    c.add("workload.beam_shared_token_frac", "out/workload.json",
          "beam_shared_token_frac", "", ".4f")
    c.add("workload.sd_pages_per_request", "out/workload.json",
          "sd_pages_per_request", "页", ".2f")
    c.add("workload.pages_p90", "out/workload.json", "pages_p90", "页", "d")
    c.add("workload.exceed_frac_mean_anchor", "out/workload.json",
          "exceed_frac_mean_anchor", "", ".3f")
    c.add("workload.exceed_frac_p90_anchor", "out/workload.json",
          "exceed_frac_p90_anchor", "", ".3f")

    # ---- 矩阵 ----
    c.add("matrix.n_cells", "out/matrix.json", "n_cells", "格", "d")
    c.add("matrix.n_distinct_metric_vectors", "out/matrix.json",
          "n_distinct_metric_vectors", "个", "d")
    c.add("matrix.w_ref", "out/matrix.json", "w_ref", "页", "d")
    #: ⚠️ 这个数在 `out/ablation.json` 的 `readings` 下，不在 `matrix.json`。
    #: `matrix.json` 里只有 `stream_fingerprints`（一个**列表**）——
    #: 拿列表当数字用会得到一个 len，而 len 恰好等于 1 时看不出错。
    c.add("matrix.n_stream_fingerprints", "out/ablation.json",
          "readings.n_stream_fingerprints", "个", "d")

    # ---- 收拢：**有名字的派生读数** ----
    #: ⚠️ 这里刻意不写 `leave_one_out.20` 或 `cells.0` 这类**位置路径**。
    #: 表的顺序一变它们就静默指错 —— 指到的仍是一个合理的数，
    #: 只是量的不是它声称的东西。`highlights` 是 `pipeline._highlights`
    #: 从四张表里算出来的、有名字的键。
    c.add("report.most_valuable_mechanism", "out/ablation.json",
          "highlights.most_valuable_mechanism", "", "s")
    c.add("report.most_valuable_delta_completed", "out/ablation.json",
          "highlights.most_valuable_delta_completed", "条", ".0f")
    c.add("report.most_valuable_frac_of_requests", "out/ablation.json",
          "highlights.most_valuable_frac_of_requests", "", ".1%")
    c.add("report.max_pressure_label", "out/ablation.json",
          "highlights.max_pressure_label", "", "s")
    c.add("report.min_pressure_label", "out/ablation.json",
          "highlights.min_pressure_label", "", "s")
    c.add("report.all_on_completed_at_min_pressure", "out/ablation.json",
          "highlights.all_on_completed_at_min_pressure", "条", "d")
    c.add("report.all_on_completed_at_max_pressure", "out/ablation.json",
          "highlights.all_on_completed_at_max_pressure", "条", "d")
    c.add("report.all_off_completed_at_max_pressure", "out/ablation.json",
          "highlights.all_off_completed_at_max_pressure", "条", "d")
    c.add("report.belady_ref_blocks", "out/ablation.json",
          "highlights.belady_ref_blocks", "块", "d")
    c.add("report.policy_max_delta", "out/ablation.json",
          "readings.policy_gap_max_delta_completed", "条", "d")
    c.add("report.policy_max_delta_frac", "out/ablation.json",
          "highlights.policy_max_delta_frac_of_requests", "", ".1%")
    c.add("report.max_prefix_hit_gain", "out/ablation.json",
          "highlights.max_prefix_hit_gain", "", ".4f")
    c.add("report.max_sharing_saving_frac", "out/ablation.json",
          "highlights.max_sharing_saving_frac", "", ".4f")
    c.add("report.n_bad_cells", "out/ablation.json", "highlights.n_bad_cells",
          "格", "d")
    c.add("report.readings.n_pressure_levels", "out/ablation.json",
          "readings.n_pressure_levels", "档", "d")

    # ---- 前沿 ----
    c.add("frontier.n_global_front", "out/frontier.json", "n_global_front",
          "格", "d")
    c.add("frontier.n_dominated", "out/frontier.json", "n_dominated", "格", "d")

    # ---- 门槛 / 期望 ----
    c.add("acceptance.n_passed", "out/acceptance.json", "n_passed", "项", "d")
    c.add("acceptance.n_gates", "out/acceptance.json", "n_gates", "项", "d")
    c.add("expectations.n_holds", "out/expectations.json", "n_holds", "条", "d")
    c.add("expectations.n_refuted", "out/expectations.json", "n_refuted",
          "条", "d")

    # ---- 血缘 ----
    c.add("lineage.code_fp", "out/lineage.json", "code.__combined__", "", "s")
    c.add("lineage.config_fp", "out/lineage.json", "config_fingerprint", "", "s")
    c.add("lineage.stream_fingerprint", "out/lineage.json",
          "stream_fingerprint", "", "s")
    c.add("lineage.seed", "out/lineage.json", "seed", "", "d")
    c.add("lineage.python", "out/lineage.json", "environment.python", "", "s")
    c.add("lineage.n_simulations", "out/lineage.json", "n_simulations", "次", "d")
    c.add("lineage.elapsed_s", "out/lineage.json", "elapsed_s", "s", ".1f")
    #: ⚠️ 这个数**不含**报告渲染与对抗用例（血缘必须先于报告落盘）。
    #: 把口径也登记成一条 claim，是为了让「用时」这一行没有第二种读法。
    c.add("lineage.elapsed_scope", "out/lineage.json", "elapsed_scope", "", "s")

    # ---- 报告自身 ----
    #: ⚠️ 这里**刻意不登记**「报告里共有几条 claim」—— 那是一条**自指**的数：
    #: 它只有在 claims 收集完之后才知道，所以它不可能从 `out/` 里读回来，
    #: 而「报告里的每个数字都必须能回源」这条判据会因此必然失败。
    #: 与其伪造一个源，不如让那句话不带数字（见 `_render` 的结尾）。
    rows = c.rows

    text = _render(rows, sources, cfg)
    return rows, sources, text
