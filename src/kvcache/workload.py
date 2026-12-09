"""请求流生成：**注入两个已知量**，让收益可被测量回来。

本项目是「扇出-收拢型·第四形态（机制消融矩阵）」：32 个机制组合 × 5 档压力
= 160 格，每格真跑一遍。这种形状最容易出的错不是「跑不出来」，而是
**跑出来的差里混着别的变量**。所以请求流必须满足两条：

1. **所有格子面对同一条请求流。** 种子只由 `cfg["seed"]` 与 `workload.*`
   派生，机制开关（`schema.Mechanisms`）一个都不许进去 —— 连
   `memory.page_tokens` 也不行：它是**机制参数**，只改变「块怎么切」，
   不改变「来什么请求」。这条由一个对抗用例盯着
   （`mechanisms_do_not_change_the_request_stream`）。

2. **收益有一个算得出来的上界。** 两个注入量：

   | 注入 | 参数 | 语义 |
   | --- | --- | --- |
   | 共享前缀组 | `prefix_groups` / `shared_prefix_tokens` / `shared_prefix_frac` | 以该概率把一个请求的 prompt **头部**换成某组前缀 |
   | beam 组 | `beam_group_frac` / `beam_width` | 以该概率把一个请求变成 k 条 beam（k 均匀取自 `[min,max]`），它们共享**整段 prompt** |

   于是「前缀缓存最多能省多少」「去重最多能省多少」都是**算得出来的数**
   （`summarize()` 里的 `*_dedup_frac` / `shareable_token_frac`），
   而不是一句声明。模拟测出来的收益与这两个上界的**差**，才是
   **容量压力造成的损失** —— 那正是本项目想量的东西。

⚠️ 注入方式的一个刻意选择：共享前缀是**替换 prompt 的头部**，而不是
「把 prompt 加长」。加长会改掉 prompt 长度的分布，于是 `W_ref`
（工作集参考值）也跟着变 —— 而 `W_ref` 是压力轴的**原点**，它一变，
「同一档压力」就不再是同一档。替换头部让长度分布原样不动。

⚠️ 另一个刻意选择：beam 组共享**整段 prompt**，但**输出块各自唯一**。
把输出块也按组键去重，会让 k 条 beam 的 decode 结果被算成同一份 ——
一条既省了显存又改掉了结果的错。这里靠 `Sequence.prompt_key`
（每条序列唯一）把输出块分开。

⚠️ 本模块**只生成**，不模拟。内存系统在 `memory.py` / `simulate.py`。
分开的理由：请求流是本项目的**不变量**（每一格都面对它），
一旦它和模拟器耦合，消融矩阵就不再可比。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from . import schema as S
from .rng import Rng, fingerprint

#: 请求分类。三类**互斥**（`shared_prefix_frac + beam_group_frac <= 1`
#: 由 `config.validate` 保证）—— 重叠时「注入的已知量」就算不出来了：
#: 一个 prompt 不能被替换两次。
CLS_PREFIX = "prefix"
CLS_BEAM = "beam"
CLS_PLAIN = "plain"


# --------------------------------------------------------------------------
# 请求
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Request:
    """一个请求 = 1..k 条序列。

    ⚠️ 「请求」与「序列」必须分开：共享的粒度是**序列**（beam 组里
    每条 beam 是一条序列），而统计的粒度是**请求**（命中率、拒绝率
    都按请求报）。合成一个对象时，beam 组的命中率会被重复计数 k 次。
    """

    rid: int
    arrival_ms: float
    cls: str
    prompt_tokens: int
    output_tokens: int
    #: 组键（`pfx#3` / `beam#17` / 空串）。**只有**组内的头部块用它。
    group_key: str
    #: 按页对齐后**真正可复用**的 prompt 块数（floor，见 `_shared_blocks`）。
    shared_blocks: int
    #: 注入量：这个请求的 prompt 里有多少 token 落在可复用前缀内。
    #: ⚠️ 存的是 **token 级**的量（`min(shared_prefix_tokens, prompt_tokens)`），
    #: 而 `shared_blocks` 是**块级**的量。两者不等 —— 差额就是「块对齐
    #: 浪费」，它是算得出来的，不是噪声。
    shared_tokens: int
    is_warmup: bool
    seqs: list[S.Sequence] = field(default_factory=list)

    @property
    def beam_width(self) -> int:
        return len(self.seqs)

    @property
    def prompt_blocks(self) -> int:
        """prompt 的块数（每条 beam 相同）。"""
        return self.seqs[0].prompt_blocks if self.seqs else 0

    @property
    def total_blocks(self) -> int:
        """这个请求一共要多少块（**含所有 beam**）—— `W_ref` 用的就是它。"""
        return sum(s.total_blocks for s in self.seqs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rid": self.rid, "arrival_ms": self.arrival_ms, "cls": self.cls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "group_key": self.group_key,
            "shared_tokens": self.shared_tokens,
            "shared_blocks": self.shared_blocks,
            "beam_width": self.beam_width,
            "total_blocks": self.total_blocks,
            "is_warmup": self.is_warmup,
        }


# --------------------------------------------------------------------------
# 工作负载
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Workload:
    requests: list[Request]
    page_tokens: int
    #: 种子成分（写进 lineage，让「这条请求流是怎么来的」可回源）
    seed_parts: tuple[Any, ...]
    rng_seed: int

    # ---- 视图 ----

    @property
    def sequences(self) -> list[S.Sequence]:
        return [s for r in self.requests for s in r.seqs]

    def by_class(self, cls: str) -> list[Request]:
        return [r for r in self.requests if r.cls == cls]

    def seqs_of(self, cls: str) -> list[S.Sequence]:
        return [s for r in self.requests if r.cls == cls for s in r.seqs]

    # ---- 指纹 ----

    def stream_fingerprint(self) -> str:
        """请求流的指纹 —— 消融矩阵里**每一格都必须看到同一个值**。

        取 6 位小数而不是原值：`expovariate` 的浮点尾数在跨平台
        （不同的 `libm`）上可能差最后几位，而那不是「请求流变了」。
        """
        compact = [
            [r.rid, round(r.arrival_ms, 6), r.cls, r.prompt_tokens,
             r.output_tokens, r.group_key, r.shared_blocks, r.beam_width]
            for r in self.requests
        ]
        return fingerprint(compact)

    # ---- 汇总（**上界表**） ----

    def summarize(self, concurrency: int | None = None) -> dict[str, Any]:
        """请求流的全部可核读数。

        ⚠️ 这里的每一个数都是**从生成的请求算出来的**，不是从配置抄的。
        `invariants.py` 拿它与 `schema.expected_pages_per_request`（解析式）
        对表 —— 两条独立的路径算同一个量，差得离谱就是生成器写错了。
        """
        reqs = self.requests
        seqs = self.sequences
        n_req = len(reqs)
        n_seq = len(seqs)
        pt = self.page_tokens

        prompt_tokens = sum(s.prompt_tokens for s in seqs)
        output_tokens = sum(s.output_tokens for s in seqs)
        prompt_blocks = sum(s.prompt_blocks for s in seqs)
        total_blocks = sum(s.total_blocks for s in seqs)

        n_prefix = sum(1 for r in reqs if r.cls == CLS_PREFIX)
        n_beam = sum(1 for r in reqs if r.cls == CLS_BEAM)
        n_plain = n_req - n_prefix - n_beam
        beam_widths = [r.beam_width for r in reqs if r.cls == CLS_BEAM]

        # ---- 注入量①：token 级（**算得出来的数**） ----
        # 前缀组：每条序列只有 `min(shared_prefix_tokens, prompt_tokens)`
        # 个 token 是可复用的；beam 组：整段 prompt 都是。
        prefix_shared_tokens = sum(r.shared_tokens * r.beam_width
                                   for r in reqs if r.cls == CLS_PREFIX)
        beam_shared_tokens = sum(r.shared_tokens * r.beam_width
                                 for r in reqs if r.cls == CLS_BEAM)

        # ---- 注入量②：块级 + 去重上界 ----
        # ⚠️ 去重上界用**不同块键的个数**算，而不是用「有几条序列」——
        # 后者在同一个组里不同请求 prompt 长度不同时是错的（组内
        # 共享的块数取各请求的最大值，不是相加）。
        pfx_total, pfx_distinct = _dedup(self.seqs_of(CLS_PREFIX))
        beam_total, beam_distinct = _dedup(self.seqs_of(CLS_BEAM))
        plain_total, plain_distinct = _dedup(self.seqs_of(CLS_PLAIN))

        def _frac(num: int, den: int) -> float:
            return float(num) / float(den) if den else 0.0

        def _sd(vals: list[int], mean: float) -> float:
            if len(vals) < 2:
                return 0.0
            return math.sqrt(
                sum((v - mean) ** 2 for v in vals) / len(vals))

        mean_pages = _frac(total_blocks, n_req)
        span = self.arrival_span_ms()
        page_vals = [r.total_blocks for r in reqs]

        # ---- 压力锚点的**实测**后果（只有给了并发数才算） ----
        #: 「用均值当工作集锚点够不够」这件事**不能靠声明**回答。
        #: 这里直接对请求流做滑动窗口：连续 `concurrency` 个请求的页数之和
        #: 超过 `concurrency × 锚点` 的比例是多少。窗口和超过均值的比例
        #: 天然接近 50%（和以均值为中心），而超过 p90 的比例应当小得多。
        #: 于是「均值锚点会让 `factor=1.0` 变成有压力的档」从一个论断
        #: 变成一个**读数**。
        wref: dict[str, Any] = {}
        if concurrency and concurrency > 0:
            p90 = self.page_quantiles()["p90"]
            wref = {
                "anchor_concurrency": int(concurrency),
                "anchor_mean_pages": mean_pages,
                "anchor_p90_pages": int(p90),
                "exceed_frac_mean_anchor": _exceed_frac(
                    page_vals, int(concurrency), mean_pages),
                "exceed_frac_p90_anchor": _exceed_frac(
                    page_vals, int(concurrency), float(p90)),
            }

        return {
            "n_requests": n_req,
            "n_sequences": n_seq,
            "n_warmup_requests": sum(1 for r in reqs if r.is_warmup),
            "n_prefix_requests": n_prefix,
            "n_beam_requests": n_beam,
            "n_plain_requests": n_plain,
            "n_beam_sequences": sum(beam_widths),
            "mean_beam_width": _frac(sum(beam_widths), len(beam_widths)),
            "page_tokens": pt,
            # 长度
            "mean_prompt_tokens": _frac(prompt_tokens, n_seq),
            "mean_output_tokens": _frac(output_tokens, n_seq),
            "mean_total_tokens": _frac(prompt_tokens + output_tokens, n_seq),
            # 页
            "total_prompt_blocks": prompt_blocks,
            "total_output_blocks": total_blocks - prompt_blocks,
            "mean_pages_per_request": mean_pages,
            #: 每请求页数的**标准差**。它存在的理由是 E1 那条期望：
            #: 「用均值当工作集锚点就够吗？」—— 答案取决于 sd/mean。
            #: ⚠️ 与 `pages_p90` 一样，这个数从**生成的请求**算出来，
            #: 不是从配置抄的。
            "sd_pages_per_request": _sd(
                [r.total_blocks for r in reqs], mean_pages),
            **{f"pages_{k}": v for k, v in self.page_quantiles().items()},
            # 注入量①（token 级）
            "prefix_shared_token_frac": _frac(prefix_shared_tokens, prompt_tokens),
            "beam_shared_token_frac": _frac(beam_shared_tokens, prompt_tokens),
            "shareable_token_frac": _frac(
                prefix_shared_tokens + beam_shared_tokens, prompt_tokens),
            # 注入量②（块级 / 去重上界）
            "prefix_shared_block_frac": _frac(pfx_total - pfx_distinct, prompt_blocks),
            "beam_shared_block_frac": _frac(beam_total - beam_distinct, prompt_blocks),
            "plain_dedup_frac": _frac(plain_total - plain_distinct, prompt_blocks),
            "dedup_potential_frac": _frac(
                (pfx_total - pfx_distinct) + (beam_total - beam_distinct)
                + (plain_total - plain_distinct), prompt_blocks),
            # 到达过程
            "arrival_span_ms": span,
            "mean_arrival_gap_ms": _frac(span, n_req - 1) if n_req > 1 else 0.0,
            # 分组规模（给「组内复用」的可读性）
            "n_prefix_groups_used": len({r.group_key for r in reqs
                                         if r.cls == CLS_PREFIX}),
            "stream_fingerprint": self.stream_fingerprint(),
            **wref,
        }

    def arrival_span_ms(self) -> float:
        """首个到达 → 最后一个到达的跨度（毫秒）。空/单请求流返回 0。

        ⚠️ 单独开这个方法是为了 `metrics.build`：它每一格都要这个数，
        而此前它调的是 `summarize()` —— 那会把整条流的分类统计、
        去重上界、滑动窗口全部重算一遍（160 格 × 一次）。
        「一格只需要一个数」不该用「算全部读数」来取。
        """
        reqs = self.requests
        if len(reqs) < 2:
            return 0.0
        return reqs[-1].arrival_ms - reqs[0].arrival_ms

    def page_quantiles(self) -> dict[str, int]:
        """每请求页数的分位数 —— **压力轴的原点就是从这来的**。"""
        vals = sorted(r.total_blocks for r in self.requests)
        n = len(vals)
        if n == 0:
            return {"p50": 0, "p75": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
        def q(p: float) -> int:
            idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
            return vals[idx]
        return {"p50": q(0.50), "p75": q(0.75), "p90": q(0.90),
                "p95": q(0.95), "p99": q(0.99), "max": vals[-1]}

    def w_ref(self, concurrency: int, quantile: float = 0.90) -> int:
        """工作集参考值（页）—— **压力轴的原点，矩阵实际用的那个**。

        `W_ref = ceil(并发槽位 × 每请求页数的 `quantile` 分位数)`。

        ⚠️ 用**分位数**而不是均值，是被实测推翻后改的。理由：
        每请求页数的标准差与均值同量级（beam 组把个别请求放大到 k 倍），
        于是 8 路并发的**和**约有一半时间超过 `8 × 均值`。用均值当锚点时，
        `factor=1.0` 这一档一开始就是有压力的 —— 而它被声明为
        「无压力基准」。基准一旦有压力，后面每一档的「相对收益」
        都少了一个零点，而每一格看起来都正常。

        取 p90 之后，`factor=1.0` 的容量高于并发工作集和的 p95：
        8 个 iid 请求的和，均值 `8×42.85`、标准差 `√8×38.86`，
        和的 p95 ≈ 524 页，而 `8 × p90(90)` = 720 页。
        """
        vals = sorted(r.total_blocks for r in self.requests)
        n = len(vals)
        if n == 0:
            return 1
        idx = min(n - 1, max(0, int(math.ceil(float(quantile) * n)) - 1))
        return max(1, int(math.ceil(int(concurrency) * vals[idx])))

    # ---- 运行期状态 ----

    def reset_runtime(self) -> None:
        """把整条流上**模拟期间被写入**的字段清回初始值。

        ⚠️ `simulate()` 会自己调用它（在第一行），所以正常情况下调用方
        不需要手动调。放在这里是为了让「消融矩阵的每一格面对**同一条**
        请求流」这句话在实现上成立 —— 之前它只在文档里成立。

        调用它的代价可以忽略（600 个序列 × 8 个字段赋值），
        换来的是一条能被机器检查的性质：`simulate` 对同一条流**幂等**。
        `invariants.py` 里有一条对抗用例专门钉它。
        """
        for r in self.requests:
            for s in r.seqs:
                s.reset_runtime()


def _exceed_frac(vals: list[int], window: int, anchor: float) -> float:
    """连续 `window` 个请求的页数之和超过 `window × anchor` 的窗口比例。

    ⚠️ 窗口按**请求序号**滑动，不按时间 —— 这是「并发槽位同时在工作」
    的一个上界式近似。写清楚口径是因为这个数会被当成「均值锚点会让
    基准档有多少时间处于超配」来读，读者要能自己复算。
    """
    n = len(vals)
    if window <= 0 or n < window:
        return 0.0
    limit = float(window) * float(anchor)
    over = 0
    s = float(sum(vals[:window]))
    if s > limit:
        over += 1
    for i in range(window, n):
        s += vals[i] - vals[i - window]
        if s > limit:
            over += 1
    return float(over) / float(n - window + 1)


def _dedup(sel: list[S.Sequence]) -> tuple[int, int]:
    """一组序列的（prompt 块总数，**不同**块键个数）。

    差额就是去重能省下的块数 —— 一个**与容量无关**的上界。
    模拟测出来的节省必然 ≤ 它，差额是容量压力吃掉的。
    """
    total = 0
    keys: set[str] = set()
    for s in sel:
        total += s.prompt_blocks
        keys.update(s.block_keys[: s.prompt_blocks])
    return total, len(keys)


# --------------------------------------------------------------------------
# 生成
# --------------------------------------------------------------------------


def _canon(d: Any) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def seed_parts(cfg: dict[str, Any]) -> tuple[Any, ...]:
    """请求流的种子成分表 —— **就是「什么参数影响什么产物」的声明**。

    ⚠️ 刻意**不在**表里的东西：
    - 任何 `Mechanisms` 字段（五种开关 / `evict_policy` / `page_tokens`）。
      它们在表里 = 消融矩阵的每一格面对不同的请求流 = 整张表是噪声。
    - `pressure.factors`。压力是**容量**，不是请求 —— 它改了，
      请求流必须一模一样，否则「同一档压力」不可比。
    - `engine.concurrency`。同上（它是并发槽位，不是到达过程）。

    版本串 `kvcache-workload-v1` 在表里：改了生成算法就必须换一条流，
    否则「同一份配置」会在两次运行间悄悄改变含义。
    """
    w = cfg["workload"]
    return (
        int(cfg["seed"]),
        "kvcache-workload-v1",
        int(w["n_requests"]),
        float(w["arrival_rate"]),
        _canon(w["prompt_len"]),
        _canon(w["output_len"]),
        int(w["prefix_groups"]),
        int(w["shared_prefix_tokens"]),
        float(w["shared_prefix_frac"]),
        float(w["beam_group_frac"]),
        _canon(w["beam_width"]),
        float(w["warmup_frac"]),
    )


def _draw_len(rng: Rng, spec: dict[str, Any]) -> int:
    """对数正态 + 截断。

    ⚠️ `round` 而不是 `int`：`int` 会**系统性**向下偏半个 token，
    600 个请求乘起来就是一个看得见的偏差，而它会混进
    「解析值 vs 实测值」的对表里，看起来像生成器写错了。
    """
    x = rng.lognormal(float(spec["mu"]), float(spec["sigma"]))
    lo, hi = int(spec["min"]), int(spec["max"])
    return int(min(max(int(round(x)), lo), hi))


def _shared_blocks(shared_tokens: int, page_tokens: int) -> int:
    """token 级的可复用量 → **块级**的可复用量。取 floor。

    ⚠️ 取 floor 是保守的：共享前缀 256 token、页 16 token 时是整整 16 块，
    边界干净；但短 prompt（比如 20 token）时最后一块里混着共享与私有
    token，而块是**不可分割**的 —— 那一块只能算私有。
    取 ceil 会把「半块共享」算成整块，于是测量出来的收益**大于**注入量，
    读者会以为缓存有魔法。
    """
    return max(0, int(shared_tokens) // int(page_tokens))


def generate(cfg: dict[str, Any]) -> Workload:
    """生成请求流。**纯函数**：同一份 `cfg` 必然给出同一条流。"""
    w = cfg["workload"]
    pt = int(cfg["memory"]["page_tokens"])
    parts = seed_parts(cfg)
    rng = Rng(*parts)

    n = int(w["n_requests"])
    rate = float(w["arrival_rate"])
    spf = float(w["shared_prefix_frac"])
    bgf = float(w["beam_group_frac"])
    n_groups = int(w["prefix_groups"])
    sp_tokens = int(w["shared_prefix_tokens"])
    bw_lo, bw_hi = int(w["beam_width"]["min"]), int(w["beam_width"]["max"])
    n_warm = int(n * float(w["warmup_frac"]))

    requests: list[Request] = []
    t = 0.0
    sid = 0
    for rid in range(n):
        # ⚠️ `arrival_rate` 的单位是**请求/秒**，而本项目内部的时间轴一律
        #    用**毫秒**（`pressure.max_wait_ms` / `memory.cpu_residency_ms`
        #    都是毫秒）。`expovariate` 返回的是秒 —— 少乘这个 1000 不会
        #    报任何错，只会让 600 个请求全挤在 0.1 秒里，于是每一档压力
        #    都是「无限压力」，整张矩阵塌成一列。
        gap = rng.expovariate(rate) * 1000.0
        if not math.isfinite(gap):
            # `config.validate` 已经禁止 `arrival_rate <= 0`，所以这条
            # 分支只在有人绕过校验时才会走到。语义：全部同时到达 ——
            # `n_requests` 是给定的，若它们永不到达，模拟就没有对象了。
            gap = 0.0
        t += gap

        prompt_tokens = _draw_len(rng, w["prompt_len"])
        output_tokens = _draw_len(rng, w["output_len"])

        # ⚠️ 无论落到哪一类，**都消耗同一个随机数**（这一次 `random()`）。
        #    分成三个互斥分支各自抽样的话，改注入比例会改掉后续所有
        #    请求的长度 —— 那正是「改一个不相干的参数会连带改掉上游抽样」
        #    这个坑（L5-modeloptimizationfactory 坑 239）。
        u = rng.random()
        if u < spf:
            cls = CLS_PREFIX
        elif u < spf + bgf:
            cls = CLS_BEAM
        else:
            cls = CLS_PLAIN

        if cls == CLS_PREFIX:
            g = rng.randint(0, n_groups - 1)
            group_key = f"pfx#{g}"
            shared_tokens = min(sp_tokens, prompt_tokens)
            shared_blocks = _shared_blocks(shared_tokens, pt)
            k = 1
        elif cls == CLS_BEAM:
            k = rng.randint(bw_lo, bw_hi)
            group_key = f"beam#{rid}"
            shared_tokens = prompt_tokens
            shared_blocks = S.blocks(prompt_tokens, pt)
        else:
            k = 1
            group_key = ""
            shared_tokens = 0
            shared_blocks = 0

        req = Request(
            rid=rid, arrival_ms=t, cls=cls,
            prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            group_key=group_key, shared_blocks=shared_blocks,
            shared_tokens=shared_tokens, is_warmup=(rid < n_warm),
        )
        for bi in range(k):
            # ⚠️ `prompt_key` 是**每条序列唯一**的：它同时承担两件事 ——
            #    「私有块的键」与「beam 组内区分输出块的键」。
            #    用请求级的键会让 k 条 beam 的输出块撞在一起。
            req.seqs.append(S.Sequence(
                sid=sid, request_id=rid,
                prompt_key=f"req#{rid}#s{bi}",
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                page_tokens=pt,
                group_key=group_key,
                shared_blocks=shared_blocks,
            ))
            sid += 1
        requests.append(req)

    return Workload(requests=requests, page_tokens=pt,
                    seed_parts=parts, rng_seed=rng.seed)
