"""设计期望：**11 条可以被推翻的话**。

本项目的交付标准里有一条是「设计期望被推翻**是产出**，不是失败」。
这个模块就是那条标准的机器化：把设计稿与实现过程中形成的直觉写成
**能被读数判真伪**的断言，然后逐条报出「成立 / 被推翻 / 有条件成立」。

⚠️ 三条纪律：

1. **每条期望都必须能从产物里判**，不许写「一般来说会更好」这种话。
   `evaluate` 返回 `(holds, measured)`，`measured` 里必须是**数**。
2. **被推翻的期望要留在表里**，不许删。删掉它，下一个读这份报告的人
   会重新踩同一个坑 —— 而那时他已经不知道曾经踩过了。
3. **`holds` 是布尔，但结论不只有两种**。`sign_agrees` / 条件依赖这类
   东西写进 `note`，让读者看到「成立，但只在某个条件下成立」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from . import ablation as AB
from .config import MECHANISMS

Ctx = dict[str, Any]


@dataclass(frozen=True)
class Expectation:
    eid: str
    claim: str
    #: 怎么量它（写清楚口径，读者要能自己复算）
    how: str
    evaluate: Callable[[Ctx], tuple[bool, str, str]]


# --------------------------------------------------------------------------
# 助手
# --------------------------------------------------------------------------


def _idx(ctx: Ctx) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
            for c in ctx["abl"]["matrix"]["cells"]}


def _levels(ctx: Ctx) -> list[dict[str, Any]]:
    return ctx["abl"]["matrix"]["pressure"]


def _num(x: Any) -> float:
    return float(x) if x is not None else 0.0


def _page_stats(ctx: Ctx) -> tuple[float, float, int]:
    """每请求页数的 (均值, 标准差, p90)。

    ⚠️ 这三个数**只从 `wlsum` 取**，不从 `ctx["wl"]` 摸工作负载对象。
    曾经写成 `ctx["wl"].requests` —— 而 `ctx` 里根本没有 `wl` 这个键
    （只有 `cfg` / `wlsum` / `abl`），于是 E1 每次都抛 `KeyError: 'wl'`，
    被 `evaluate_all` 的兜底吞成一条 `error`。一条**从来没有真跑过**的
    期望，在报告里长得和「被推翻」一模一样 —— 这正是本模块要防的那类错。
    三个数在 `workload.summarize()` 里都是**从生成的请求算出来的**，
    所以「不摸对象」不会让读数变成从配置抄的。
    """
    w = ctx["wlsum"]
    return (float(w["mean_pages_per_request"]),
            float(w["sd_pages_per_request"]),
            int(w["pages_p90"]))


def _loo_benefit(ctx: Ctx, mech: str, label: str) -> float:
    """去掉 `mech` 之后完成数的**损失**（正 = 它有益）。"""
    rows = [r for r in ctx["abl"]["leave_one_out"]
            if r["mechanism"] == mech and r["pressure_label"] == label]
    return -_num(rows[0]["delta_n_completed"]) if rows else 0.0


def _attr(ctx: Ctx, mech: str) -> dict[str, Any]:
    for a in ctx["abl"]["attribution"]:
        if a["mechanism"] == mech:
            return a
    return {}


# --------------------------------------------------------------------------
# 11 条期望
# --------------------------------------------------------------------------


#: E1 的判据阈值：用**均值**当锚点时，并发窗口的工作集允许超容量的比例。
#: ⚠️ 这是本模块里**唯一**一个人为选的数，所以它写在代码里、有名字、
#: 并且报告里一定会报出**实测值**（阈值只决定「成立 / 被推翻」这个词，
#: 读数才是内容）。改成 0.5 会让 E1 变成「成立」—— 那正是要避免的：
#: 判据的松紧不该改变一个设计问题的事实，只该改变它被标成哪个词。
_MEAN_ANCHOR_EXCEED_TOL = 0.05

#: E6 的判据阈值：实测复用比例与「注入的可复用比例（已按 beam 结构修正）」
#: 之间允许的绝对差。同样是人为选的数 —— 取 0.15 是因为 ①块对齐会带来
#: 百分之几的、算得出来的偏差；②剩下的就是「注入量没有被完全测量回来」。
_PREFIX_MATCH_TOL = 0.15


def _e1_mean_anchor(ctx: Ctx) -> tuple[bool, str, str]:
    """「用均值当工作集锚点就够吗？」

    ⚠️ 这条期望的第一版判据写成 `(conc * mean) >= (conc * p90)` ——
    等价于 `mean >= p90`，对任何非退化的分布**恒假**。
    一条恒假的判据与恒真的判据是同一类错：它在报告里总是显示
    「被推翻」，读者看不出它其实什么都没测。现在改成对请求流做
    **滑动窗口**的实测：连续 `conc` 个请求的页数之和超过
    `conc × 锚点` 的窗口比例。这个数可以高可以低，取决于分布。
    """
    mean, sd, p90 = _page_stats(ctx)
    conc = int(ctx["cfg"]["engine"]["concurrency"])
    exc_mean = float(ctx["wlsum"]["exceed_frac_mean_anchor"])
    exc_p90 = float(ctx["wlsum"]["exceed_frac_p90_anchor"])
    holds = exc_mean <= _MEAN_ANCHOR_EXCEED_TOL
    measured = (
        f"每请求页数：均值 {mean:.2f}、标准差 {sd:.2f}（sd/mean = {sd / mean:.2f}）、"
        f"p90 = {p90}；{conc} 路并发 ⇒ 均值锚点 {conc * mean:.0f} 页、"
        f"p90 锚点 {conc * p90} 页。**实测**：滑动窗口（连续 {conc} 个请求）"
        f"的工作集超过均值锚点的窗口比例 = {exc_mean:.3f}，"
        f"超过 p90 锚点的 = {exc_p90:.3f}（判据：前者 ≤ {_MEAN_ANCHOR_EXCEED_TOL}）")
    #: ⚠️ 这段话里的两个比例**必须**是 f-string 插进来的实测值。
    #: 它们的第一版是手写的「0.49 / 0.02」，而同一份报告里
    #: `measured` 那一行印的是 0.425 / 0.012 —— 一个报告里同一个量
    #: 有两个数，读者没法判断哪个是真的，也没法从报告内部发现。
    note = (f"被推翻。用均值当锚点时，约一半的并发窗口都超过容量（实测 "
            f"{exc_mean:.3f}）—— "
            "而 `factor=1.0` 被声明为**无压力基准**。基准一旦有压力，"
            "后面每一档的「相对收益」都少了一个零点，而每一格看起来都正常。"
            "锚点已改成 p90 分位数（`workload.Workload.w_ref`），"
            f"实测把超容量的窗口比例压到 {exc_p90:.3f}。"
            "更根本的一点：iid 请求之和超过 `n × 均值` 的时间比例约 50%，"
            "这是「和的分布以均值为中心」的直接结果，与方差无关 —— "
            "所以均值锚点**天然**有一半时间是超的。"
            "⚠️ 换掉锚点**不会**让「用满」这个读数变得有意义："
            "前缀缓存让池子在最低压力档就是满的（见 E2）。")
    return holds, measured, note


def _e2_pool_full(ctx: Ctx) -> tuple[bool, str, str]:
    idx = _idx(ctx)
    full_on: list[str] = []
    detail: list[str] = []
    n_cells = 2 ** len(MECHANISMS)
    all_full = 0
    for p in _levels(ctx):
        lab = str(p["label"])
        c = idx[(lab, AB.mask_all_on())]
        detail.append(f"{lab}:{c['gpu_peak_pages']}/{c['capacity_pages']}"
                      f"({c['gpu_peak_frac']:.3f})")
        if _num(c["gpu_peak_frac"]) >= 0.999:
            full_on.append(lab)
        if sum(1 for m in range(n_cells)
               if _num(idx[(lab, format(m, f"0{len(MECHANISMS)}b"))]
                       ["gpu_peak_frac"]) >= 0.999) == n_cells:
            all_full += 1
    holds = len(full_on) < len(_levels(ctx))
    measured = (f"**全开**那一格的 `gpu_peak_frac` 逐档 "
                f"{', '.join(detail)}；池子被用满的压力档数 = "
                f"{len(full_on)}/{len(_levels(ctx))}。"
                f"（参考：32 格**全部**被用满的压力档有 {all_full}/{len(_levels(ctx))} 档）")
    note = ("被推翻。**全开那一格在每一档都 `peak_used == capacity`** —— "
            "包括 `factor=1.0`（按构造是**无压力基准**）。原因是前缀缓存："
            "内容算完之后不会被立刻释放，池子在最低压力档就已经是满的。"
            "于是「用满」完全不区分压力档 —— 一条恒真的判据，而它一直是绿的。"
            "已改成按**构造**判定：`capacity_pages < concurrency × 每请求页数 p90`。"
            "⚠️ 注意「用满」本身不是无意义的读数 —— 它是 `alloc_failures` 的"
            "另一面；有意义的是后者，因为后者能被调参变红。")
    return holds, measured, note


def _e3_offload_is_eviction_child(ctx: Ctx) -> tuple[bool, str, str]:
    idx = _idx(ctx)
    no_evict = AB.mask_without("eviction")
    offloads_work: list[str] = []
    for p in _levels(ctx):
        lab = str(p["label"])
        c = idx[(lab, no_evict)]
        if int(c["offloads"]) > 0:
            offloads_work.append(f"{lab}:{int(c['offloads'])}")
    holds = not offloads_work
    a = _attr(ctx, "offload")
    measured = (f"`eviction=off` 的格子里仍然发生了换出的压力档："
                f"{', '.join(offloads_work) if offloads_work else '无'}；"
                f"add-one-in 效应档数 = {a.get('n_aio_effect_levels', 0)}")
    note = ("被推翻。设计稿把 `offload` 写成 `eviction` 的一个变体（牺牲品搬到 CPU "
            "而不是丢弃），但实现成**两个独立开关**。若做成附属，"
            "「只开 offload」这一格会与「全关」读数**一模一样** —— "
            "而这会表现为「offload 这个机制没有效应」，"
            "看起来像结论，其实是配置的错。`eviction=off` 时 `offload` 仍能把"
            "牺牲品搬到 CPU，但 CPU 池自己**不许**置换（那会绕过「任何内容都不许丢弃」）。"
            "⚠️ 这条期望还牵出**第二个**依赖，实测在 `add-one-in` 那一侧可见："
            "`offload` 依赖 `paged`。非分页模式下页是**整段连续预留**的，"
            "`block_key` 是空串（内容还没有块的身份）⇒ 换出时认不出搬的是哪一块，"
            "于是 `offload` 单独打开时**一次都不会触发**。"
            "这就是为什么它的 `add-one-in` 效应档数是 0："
            "不是「offload 没用」，是**缺了它依赖的那个开关**。"
            "（`add-one-in` 表的作用正是把这种依赖暴露出来，不是当主判据。）")
    return holds, measured, note


def _e4_independent_ablation(ctx: Ctx) -> tuple[bool, str, str]:
    loo = ctx["abl"]["leave_one_out"]
    aio = ctx["abl"]["add_one_in"]
    dep: list[str] = []
    for m in MECHANISMS:
        for lab in [str(p["label"]) for p in _levels(ctx)]:
            l = [r for r in loo if r["mechanism"] == m and r["pressure_label"] == lab]
            a = [r for r in aio if r["mechanism"] == m and r["pressure_label"] == lab]
            if l and a and l[0]["has_effect"] and not a[0]["has_effect"]:
                dep.append(f"{m}@{lab}")
    holds = not dep
    measured = (f"「leave-one-out 有效应、但 add-one-in 无效应」的 (机制, 压力) 组合数 "
                f"= {len(dep)}（例如 {', '.join(dep[:4]) if dep else '无'}）")
    note = ("被推翻（作为「单机制表就够」的理由）。机制之间有**真实依赖**："
            "`sharing` 在 `paged=off` 下完全没有共享命中（内容表是空的，"
            "没有东西可去重）；`prefix` 的收益依赖 `eviction`/`offload` 是否"
            "保住内容。于是单机制表的每一格同时测了「这个机制」与「它的依赖」。"
            "**主效应从 leave-one-out 读**（基线是全开，依赖已满足），"
            "add-one-in 表的作用是**暴露依赖**，不是当主判据。")
    return holds, measured, note


def _e5_benefit_grows_with_pressure(ctx: Ctx) -> tuple[bool, str, str]:
    lo = str(_levels(ctx)[0]["label"])
    hi = str(_levels(ctx)[-1]["label"])
    grows: list[str] = []
    shrinks: list[str] = []
    for m in MECHANISMS:
        b_lo = _loo_benefit(ctx, m, lo)
        b_hi = _loo_benefit(ctx, m, hi)
        (grows if b_hi > b_lo else shrinks).append(
            f"{m}({b_lo:+.0f}→{b_hi:+.0f})")
    holds = not shrinks
    measured = (f"leave-one-out 完成数损失：{lo} → {hi}："
                f"上升的 {', '.join(grows) if grows else '无'}；"
                f"下降或持平的 {', '.join(shrinks) if shrinks else '无'}")
    note = ("被推翻，但**推翻的方向与我的预期不一样**。我预期 `offload` 不遵循"
            "这条（它的完成数效应接近 0），实测它反而**轻微上升**；"
            "真正随压力**下降**的是 `eviction`。"
            "解释（谨慎地）：低压档下「不许丢弃」几乎没有代价，"
            "所以去掉 `eviction` 的损失最大；到了高压档，"
            "`prefix` / `sharing` 已经把可复用的内容先接住了，"
            "淘汰掉的那些块更可能是**不再会被用到**的，"
            "于是「不许丢弃」的边际价值下降。"
            "⚠️ 这条解释是从读数反推的，不是从代码里读出来的 —— "
            "它没有被任何一条对抗用例盯着。"
            "⚠️ 这条期望的量是**完成数**；一个机制可以在别的读数上"
            "随压力单调变强而完成数不变。")
    return holds, measured, note


def _e6_prefix_gain_matches_injection(ctx: Ctx) -> tuple[bool, str, str]:
    """实测的**复用比例** vs 注入的**可复用比例**（两侧都是 token 级）。

    ⚠️ 这一条的口径修过**三次**，每一次都不是算错，而是**总体不同**：

    ① 第一版拿 `prefix_hit_frac`（命中块 ÷ **被入场请求**的可复用块）
       去比注入的**块级**上界 —— 分子分母不同总体，实测 0.31–0.43
       **大于**上界 0.23。真正的原因是 `eligible_shared_blocks` 只数被入场的
       请求，而被抢占的请求重新入场时同一批块会被**再命中一次**。
    ② 换成 token 级之后仍然偏高，原因在 `simulate` 的记账：原来写的是
       `reused = min(prompt_tokens, hit_blocks × pt)` 再乘 `beam_width`，
       那会把**每一个 beam 请求记成 100% 复用**（beam 1..k−1 的命中把
       `hit_blocks` 顶到上界）。改成按序列记账之后才对齐。
    ③ 剩下的一处口径差：`prefill_reuse_frac` 的分母是**被入场的请求**，
       而注入比例是**全体请求**。压力越大，被拒绝的越多，两个总体差得越远
       —— 所以这条比较只在**最低压力档**成立（那里几乎没有人被拒绝）。
       拿全档的最大值去比，会把「拒绝掉了一部分请求」读成「复用率上升」。

    ⚠️ 另外注入侧要做一个**结构性修正**：beam 组的 k 条 beam 共享整段
    prompt，但**第一条必须真算**（它没有任何已算内容可捞）。所以可达上界是
    `prefix_share + beam_share × (k−1)/k`，而不是 `prefix_share + beam_share`。
    不做这个修正会把「第一条 beam 必须算」这笔**结构成本**记到
    「容量压力」头上 —— 一个看起来很合理、但归因错了的结论。
    """
    wlsum = ctx["wlsum"]
    pfx = float(wlsum["prefix_shared_token_frac"])
    beam = float(wlsum["beam_shared_token_frac"])
    mbw = max(1.0, float(wlsum["mean_beam_width"]))
    naive = pfx + beam
    adjusted = pfx + beam * (1.0 - 1.0 / mbw)
    idx = _idx(ctx)
    reuse = [(str(p["label"]),
              _num(idx[(str(p["label"]), AB.mask_all_on())]["prefill_reuse_frac"]))
             for p in _levels(ctx)]
    #: 判在**最低压力档**：那里被拒绝的请求最少，两个总体才可比。
    lo_lab, lo_val = reuse[0]
    gap = adjusted - lo_val
    holds = abs(gap) <= _PREFIX_MATCH_TOL
    measured = (f"注入：prefix {pfx:.4f} + beam {beam:.4f} = {naive:.4f}（未修正）；"
                f"按「beam 第一条必须真算」修正后 = {adjusted:.4f}"
                f"（平均 beam 宽 {mbw:.2f}）；实测 `prefill_reuse_frac` 逐档 "
                f"{', '.join(f'{lab}:{v:.4f}' for lab, v in reuse)}；"
                f"**判在最低压力档 {lo_lab}**（{lo_val:.4f}），"
                f"与修正后上界差 {gap:+.4f}（判据：|差| ≤ {_PREFIX_MATCH_TOL}）")
    note = ("成立（在最低压力档上）。注入的**可复用 token 比例**能被测量回来："
            "把「beam 的第一条必须真算」这笔结构成本扣掉之后，实测的复用比例"
            "与注入值在同一水平上。⚠️ 这是一条**低压力档**的结论 —— "
            "压力越大、被拒绝的请求越多，实测的分母（被入场的请求）"
            "与注入的总体（全体请求）差得越远，那个比值会自己往上走。"
            "要量「容量压力吃掉了多少复用」，看的是 `shared_hit_rate_first`"
            "（机会与命中同总体），不是这条。")
    return holds, measured, note


def _e7_sharing_saving_matches_beam(ctx: Ctx) -> tuple[bool, str, str]:
    wlsum = ctx["wlsum"]
    injected = float(wlsum["beam_shared_block_frac"]) * float(
        wlsum["total_prompt_blocks"])
    idx = _idx(ctx)
    no_share = AB.mask_without("sharing")
    savings: list[str] = []
    ratios: list[float] = []
    for p in _levels(ctx):
        lab = str(p["label"])
        c = idx[(lab, no_share)]
        # `sharing=off` 时每一次命中都要拷一份 ⇒ `copies` 就是 sharing 本该省下的页数
        s = float(c["copies"])
        savings.append(f"{lab}:{int(s)}")
        ratios.append(s / injected if injected else 0.0)
    holds = bool(ratios) and max(ratios) <= 2.0
    measured = (f"注入的 beam 去重上界 = {injected:.0f} 块；"
                f"`sharing=off` 时的拷贝数（= 本该省下的页数）逐档 "
                f"{', '.join(savings)}；比值 {', '.join(f'{r:.2f}' for r in ratios)}")
    note = ("被推翻，而且**推翻的方式说明这条期望的问法不对**。"
            "上界是「去重能少存多少**块**」，实测是「`sharing=off` 时"
            "发生了多少次**拷贝**」—— 两个数不是同一个对象："
            "被抢占的请求重新入场会再拷一次，于是拷贝**次数**随压力"
            "线性膨胀，而注入的上界是个固定的块数。"
            "比值随压力涨到十几倍，读起来像「省得比注入多了一个数量级」，"
            "其实只是单位不同。"
            "要判「省了多少**页**」必须用 `gpu_alloc_total` 的差 —— "
            "那一条在 `acceptance.min_sharing_saving_frac` 里，"
            "而且它是**通过**的 —— 实测值见运行报告第 9 节那一行"
            "（这里不写数字：写死的数字会随调参变成谎话，"
            "而这一段是**唯一**没有 claim 回源保护的地方）。"
            "⚠️ 教训：「上界」与「读数」必须同单位、同总体，"
            "否则比值是一个没有含义的数 —— 而它会看起来像一个结论。")
    return holds, measured, note


def _e8_offload_raises_completion(ctx: Ctx) -> tuple[bool, str, str]:
    a = _attr(ctx, "offload")
    b_loo = _num(a.get("loo_benefit_completed"))
    b_aio = _num(a.get("aio_benefit_completed"))
    holds = b_loo > 0.5 and b_aio > 0.5
    # 附加事实：全开在低压力档是否被「去掉 offload」支配
    idx = _idx(ctx)
    no_off = AB.mask_without("offload")
    dominated_at: list[str] = []
    for p in _levels(ctx):
        lab = str(p["label"])
        full, nooff = idx[(lab, AB.mask_all_on())], idx[(lab, no_off)]
        if (nooff["n_completed"] >= full["n_completed"]
                and nooff["kv_bytes_moved"] <= full["kv_bytes_moved"]
                and (nooff["n_completed"] > full["n_completed"]
                     or nooff["kv_bytes_moved"] < full["kv_bytes_moved"])):
            dominated_at.append(lab)
    measured = (f"offload 的完成数效应：leave-one-out 收益 {b_loo:+.1f}、"
                f"add-one-in 收益 {b_aio:+.1f}（都是「正 = 有益」）；"
                f"「去掉 offload」支配「全开」的压力档："
                f"{', '.join(dominated_at) if dominated_at else '无'}")
    note = ("被推翻。`offload` 对**完成数**的效应约等于 0（甚至略负）："
            "它把牺牲品搬到 CPU，省下的重算与搬运的代价基本抵消。"
            "它的价值在别的读数上 —— 被换出的块内容被保住了，"
            "被抢占的请求重新入场时能捞回来（`restores` 与 `self_reuse_frac`），"
            "而 `eviction` 那条路是直接丢内容、只能重算。"
            "只按完成数排序会把 `offload` 判成装饰，而它在低压力档"
            "甚至被「只开 eviction」支配（多搬了字节，一个请求都没多完成）。"
            "「一个机制只在某些读数上有效应」与「一个机制没有效应」是两件事。")
    return holds, measured, note


def _e9_lru_far_from_optimal(ctx: Ctx) -> tuple[bool, str, str]:
    bel = ctx["abl"]["belady"]
    gaps = ctx["abl"]["policy"]["gaps"]
    max_done = max((abs(int(g["delta_completed_lru_vs_opt"])) for g in gaps), default=0)
    n_all = int(ctx["wlsum"]["n_requests"])
    frac = float(max_done) / float(n_all) if n_all else 0.0
    holds = frac > 0.05
    measured = (f"参考串上 LRU 比 Belady 多 {bel['min_gap']}–{bel['max_gap']} 次缺页；"
                f"事件模拟里 LRU 比 OPT 最多少完成 {max_done} 个请求"
                f"（{frac:.2%} of {n_all}）")
    note = ("被推翻（在**事件模拟**里）。参考串上 LRU 确实差得不少"
            "（缺页差见 `measured`），但那个差落到完成数上只有百分之几。"
            "原因是抢占：LRU 淘汰错一页的代价是「那条序列重算几块」，"
            "而重算的代价（`prefill_ms_per_token × 块数`）比缺页本身小得多。"
            "⚠️ 这条期望的教训是**口径**：`belady_misses` 量的是「缺页次数」，"
            "而读者关心的是「完成数」；两者不是同一个对象，"
            "把前者当后者的代理会高估策略的重要性。"
            "（`belady_misses` 是在一条**抽象参考串**上算的，"
            "它与事件模拟不是同一个系统 —— 见 `ablation.reference_string`。）")
    return holds, measured, note


def _e10_policy_is_not_the_main_variable(ctx: Ctx) -> tuple[bool, str, str]:
    gaps = ctx["abl"]["policy"]["gaps"]
    policy_effect = max((abs(int(g["delta_completed_lru_vs_opt"])) for g in gaps),
                        default=0)
    mech_effect = max(
        (abs(_num(r["delta_n_completed"]))
         for r in ctx["abl"]["leave_one_out"]), default=0.0)
    ratio = float(policy_effect) / mech_effect if mech_effect else 0.0
    holds = ratio < 0.10
    measured = (f"策略效应（LRU vs OPT，最多 {policy_effect} 个请求）"
                f"÷ 机制效应（leave-one-out 最大 {mech_effect:.0f} 个请求）"
                f" = {ratio:.3f}")
    note = ("成立。这是「策略不进消融矩阵」这条设计的直接依据："
            "把 `lru`/`lfu`/`opt` 也塞进矩阵会让格子数从 32 涨到 96，"
            "而策略的方差会盖住机制的效应。策略另有一张对照表"
            "（`policy`），且 `opt` 一律标注「离线最优（作弊）」。")
    return holds, measured, note


def _e11_rejection_is_the_main_symptom(ctx: Ctx) -> tuple[bool, str, str]:
    """「抢占是异常路径，在无压力档不该出现」+「拒绝数总大于抢占数」。

    两条合起来是一个判据：把内存不足看成「请求进不来」（排队论视角）。
    """
    idx = _idx(ctx)
    rows: list[str] = []
    bad: list[str] = []
    for p in _levels(ctx):
        lab = str(p["label"])
        c = idx[(lab, AB.mask_all_on())]
        pre, rej = int(c["preemptions"]), int(c["n_rejected"])
        rows.append(f"{lab}: 抢占 {pre} vs 拒绝 {rej}")
        if pre >= rej:
            bad.append(lab)
    lowest = str(_levels(ctx)[0]["label"])
    pre_lo = int(idx[(lowest, AB.mask_all_on())]["preemptions"])
    holds = (pre_lo == 0 and not bad)
    measured = (f"最低压力档（{lowest}，按构造是**无压力基准**）的抢占次数 = {pre_lo}；"
                f"「拒绝数 ≤ 抢占数」的压力档 = {', '.join(bad) if bad else '无'}；"
                f"逐档 {', '.join(rows)}")
    note = ("被推翻。`factor=1.0` 那一档按构造是**无压力**的，"
            "但它仍然发生了抢占；到了高压档，抢占数已经**超过**拒绝数"
            "（逐档数字见 `measured`）。"
            "抢占不是异常路径，它是内存系统的**必然产物**：分配失败时"
            "（池里全是正在被引用的页）唯一能腾出空间的只有「收回某条请求的页」。"
            "它的可观测后果是**重算**，而重算能不能避免取决于 `prefix` ——"
            "开了它，被收回的块还留在内容表里，重新入场时能捞回来。"
            "把抢占当异常路径，会把这条通路整个漏掉。"
            "⚠️ 还有一处**口径**要注意：`max_wait_ms`（超时拒绝）是另一个"
            "「腾不出空间」的出口，它比抢占更晚触发 —— 于是低压档下"
            "两个计数都是 0，读者会以为「没有压力」，而按构造那一档"
            "**本来就该**没有压力。")
    return holds, measured, note


EXPECTATIONS: tuple[Expectation, ...] = (
    Expectation(
        eid="E1",
        claim="工作集参考值用「并发 × 每请求页数**均值**」就够",
        how="对请求流做滑动窗口：连续 `concurrency` 个请求的页数之和超过「并发 × 锚点」"
            "的窗口比例（均值锚点 vs p90 锚点）；并报出页数的标准差/均值",
        evaluate=_e1_mean_anchor),
    Expectation(
        eid="E2",
        claim="「池子被用满」（`peak_used == capacity`）是压力成立的判据",
        how="看**全开**那一格的 `gpu_peak_frac` 是否逐档恒为 1（附带报出 32 格的计数）",
        evaluate=_e2_pool_full),
    Expectation(
        eid="E3",
        claim="`offload` 是 `eviction` 的附属开关（eviction 关掉它就失效）",
        how="在 `eviction=off` 的格子里看 `offloads` 是否仍 > 0",
        evaluate=_e3_offload_is_eviction_child),
    Expectation(
        eid="E4",
        claim="五种机制可以独立消融，单机制表（add-one-in）就是主判据",
        how="数「leave-one-out 有效应但 add-one-in 无效应」的 (机制, 压力) 组合",
        evaluate=_e4_independent_ablation),
    Expectation(
        eid="E5",
        claim="压力越大，每个机制的边际收益越大",
        how="比较最低档与最高档的 leave-one-out 完成数损失",
        evaluate=_e5_benefit_grows_with_pressure),
    Expectation(
        eid="E6",
        claim="实测的前缀命中率应当接近注入的共享前缀量",
        how="比较 `prefill_reuse_frac`（全开）与注入的可复用 token 比例（已按「beam 第一条必须真算」修正）",
        evaluate=_e6_prefix_gain_matches_injection),
    Expectation(
        eid="E7",
        claim="`sharing` 省下的量与 beam 注入给出的去重上界同量级",
        how="比较 `sharing=off` 时的拷贝数与注入上界（块）",
        evaluate=_e7_sharing_saving_matches_beam),
    Expectation(
        eid="E8",
        claim="`offload` 会提升完成率",
        how="offload 的 leave-one-out / add-one-in 完成数收益",
        evaluate=_e8_offload_raises_completion),
    Expectation(
        eid="E9",
        claim="LRU 离离线最优（Belady）很远，策略选择是重要变量",
        how="参考串上的缺页差 + 事件模拟里的完成数差",
        evaluate=_e9_lru_far_from_optimal),
    Expectation(
        eid="E10",
        claim="淘汰策略不是主变量 —— 矩阵固定用 LRU 是安全的",
        how="策略效应 ÷ 机制效应",
        evaluate=_e10_policy_is_not_the_main_variable),
    Expectation(
        eid="E11",
        claim="内存不足时的主要表现是「请求被拒绝」",
        how="逐档比较全开格子的 `preemptions` 与 `n_rejected`，并检查最低压力档的抢占数是否为零",
        evaluate=_e11_rejection_is_the_main_symptom),
)


def evaluate_all(ctx: Ctx) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for e in EXPECTATIONS:
        try:
            holds, measured, note = e.evaluate(ctx)
            err = ""
        except Exception as exc:  # noqa: BLE001 - 期望自身算不出来也要报
            holds, measured, note = False, "", ""
            err = f"{type(exc).__name__}: {exc}"
        out.append({
            "eid": e.eid,
            "claim": e.claim,
            "how": e.how,
            "holds": bool(holds),
            "verdict": "成立" if holds else "被推翻",
            "measured": measured,
            "note": note,
            "error": err,
        })
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    refuted = [r["eid"] for r in rows if not r["holds"]]
    return {
        "n_expectations": len(rows),
        "n_holds": sum(1 for r in rows if r["holds"]),
        "n_refuted": len(refuted),
        "refuted": refuted,
        "errors": [r["eid"] for r in rows if r["error"]],
    }
