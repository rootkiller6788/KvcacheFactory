"""对象层：页、页表、机制开关、以及从配置派生出来的**标量**。

⚠️ 这个模块是**纯数据**：没有池、没有分配器、没有淘汰。那些在
`memory.py` / `policies.py` 里。分开的理由是「口径」：
「一页有多大」是**声明**，「这一页现在在 GPU 还是 CPU」是**状态**。
混在一个类里时，`Mechanisms` 会顺手读状态，于是「机制开关」与
「运行结果」就再也分不开了 —— 而消融矩阵的全部意义就是让两者可分。

⚠️ 另一条硬规矩：**`Mechanisms` 只影响「页怎么放」，绝不影响「来什么请求」。**
请求流由 `workload.py` 生成，种子只由 `cfg["seed"]` 与 workload 参数派生。
这条由一个对抗用例盯着（`mechanisms_do_not_change_the_request_stream`）——
它一破，整张消融表就全是噪声，而每一格看起来都正常。
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import MECHANISMS

# --------------------------------------------------------------------------
# 机制开关
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mechanisms:
    """五种机制的开关 + 两个机制参数。

    ⚠️ **`prefix` 与 `sharing` 的边界是本项目最容易被做糊的一处**，
    所以这里把语义钉死：

    | 机制 | 隔离的是 | 关掉之后 |
    | --- | --- | --- |
    | `prefix` | **避免重算** | 不查内容表，每个块都重新计算 |
    | `sharing` | **去重** | 命中了也**拷贝**一份到私有页，字节不省 |

    两者是**正交**的：`prefix=on, sharing=off` 表示「知道这段算过、
    不再算了，但还是要为它占一份自己的显存」。这不是人为的怪组合 ——
    它正是「省算力」与「省显存」必须分开量的那条纪律
    （QuantFactory 的「『省在哪』和『总共省多少』是两个问题」同源）。
    """

    paged: bool = True
    prefix: bool = True
    sharing: bool = True
    eviction: bool = True
    offload: bool = True
    #: 淘汰策略：`lru` / `lfu` / `opt`（离线最优，Belady）。
    evict_policy: str = "lru"
    #: 一页多少 token。
    page_tokens: int = 16

    # ---- 序列化 ----

    def to_dict(self) -> dict[str, Any]:
        return {
            "paged": self.paged, "prefix": self.prefix,
            "sharing": self.sharing, "eviction": self.eviction,
            "offload": self.offload, "evict_policy": self.evict_policy,
            "page_tokens": self.page_tokens,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Mechanisms":
        return cls(
            paged=bool(d["paged"]), prefix=bool(d["prefix"]),
            sharing=bool(d["sharing"]), eviction=bool(d["eviction"]),
            offload=bool(d["offload"]), evict_policy=str(d["evict_policy"]),
            page_tokens=int(d["page_tokens"]),
        )

    # ---- 标识 ----

    @property
    def on(self) -> tuple[str, ...]:
        """打开了的机制名（按 `config.MECHANISMS` 的固定顺序）。"""
        return tuple(m for m in MECHANISMS if getattr(self, m))

    @property
    def mask(self) -> str:
        """5 位掩码，`1` = 开。给表格用（列宽固定）。"""
        return "".join("1" if getattr(self, m) else "0" for m in MECHANISMS)

    @property
    def sid(self) -> str:
        """可读的稳定 id。

        ⚠️ 用 `+` 连接机制名而不是掩码：**掩码的位序是一个隐含约定**，
        读表的人要回去数第几位是什么。名字自解释，且与 `MECHANISMS`
        的顺序无关（改顺序不会改 sid）。
        """
        names = "+".join(m for m in MECHANISMS if getattr(self, m)) or "none"
        return f"m:{names}|{self.evict_policy}|{self.page_tokens}"

    def __str__(self) -> str:  # pragma: no cover - 只为调试
        return self.sid


def all_combos(evict_policy: str = "lru",
               page_tokens: int = 16) -> list[Mechanisms]:
    """2^5 = 32 个机制组合，**顺序确定**。

    ⚠️ 顺序按 `MECHANISMS` 的下标做二进制计数（`paged` 是最低位）。
    不要用 `itertools.product` 配 `set` —— 后者的迭代顺序会随
    `PYTHONHASHSEED` 变，于是「同一份配置跑两次」产物不同。
    """
    out: list[Mechanisms] = []
    for mask in range(2 ** len(MECHANISMS)):
        kwargs = {m: bool((mask >> i) & 1)
                  for i, m in enumerate(MECHANISMS)}
        out.append(Mechanisms(evict_policy=evict_policy,
                              page_tokens=page_tokens, **kwargs))
    return out


# --------------------------------------------------------------------------
# 页与页表
# --------------------------------------------------------------------------


@dataclass(slots=True)
class KVPage:
    """一个物理页。

    ⚠️ `ref_count` 与 `refs` **同时**存在是刻意的：前者是机制用的，
    后者是**核对**用的。没有 `refs` 就无法验证「`ref_count` 是不是真的
    等于引用它的序列数」—— 而那是内存系统最基本的一条不变量。
    两个字段由同一个入口维护（`memory.BlockPool.acquire/release`）。
    """

    pid: int
    location: str                      # "gpu" | "cpu"
    #: 内容指纹。共享的前提是**内容相同**，不是「哈希相同」——
    #: 这里存的是块键（内容寻址），所以同一个键必然同一份内容。
    block_key: str
    ref_count: int = 0
    refs: set[int] = field(default_factory=set)   # 引用它的序列 id
    #: 最近一次被访问的**步号**（LRU 用）。
    last_access_step: int = 0
    #: 被访问过多少次（LFU 用）。
    access_count: int = 0
    #: 出生步号（用于报告「页的年龄分布」）。
    born_step: int = 0
    #: 换出到 CPU 的时刻（毫秒，虚拟时间）；在 GPU 上是 None。
    offloaded_at_ms: float | None = None

    @property
    def referenced(self) -> bool:
        return self.ref_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid, "location": self.location,
            "block_key": self.block_key, "ref_count": self.ref_count,
            "last_access_step": self.last_access_step,
            "access_count": self.access_count,
            "born_step": self.born_step,
            "offloaded_at_ms": self.offloaded_at_ms,
        }


@dataclass(slots=True)
class Sequence:
    """一条序列 = 一次生成的一条流。

    一个请求可能产生 `beam_width` 条序列（beam 组），它们共享 prompt。
    ⚠️ 把「请求」与「序列」分开是必须的：共享的粒度是**序列**，
    而统计的粒度是**请求**（命中率、拒绝率都按请求报）。
    合成一个对象时，beam 组的命中率会被重复计数。
    """

    sid: int
    request_id: int
    prompt_key: str
    prompt_tokens: int
    output_tokens: int
    page_tokens: int = 16
    #: 共享前缀的组键（不属于任何组时是空串）。
    group_key: str = ""
    #: prompt 里落在共享前缀内的块数。
    shared_blocks: int = 0
    #: 每块的物理页号（`-1` 表示「还没分配」）。
    pages: list[int] = field(default_factory=list)
    #: 已经算出 KV 的 token 数（≤ prompt + 已解码）。
    computed_tokens: int = 0
    decoded_tokens: int = 0
    #: 被抢占过多少次（抢占 = KV 被收回，要重算）。
    n_preempted: int = 0
    #: 因为算过而**没有**重算的块数（命中记账）。
    n_hit_blocks: int = 0
    #: 命中但**拷贝**了内容的块数（`sharing=off` 时）。
    n_copied_blocks: int = 0
    #: 完成时刻（毫秒，虚拟时间）；未完成是 None。
    finished_at_ms: float | None = None
    #: `block_keys` 的缓存。⚠️ 一条序列的键在构造后就固定了（它只由
    #: `prompt_key` / `group_key` / `shared_blocks` / `total_blocks` 决定，
    #: 而这些都是不可变的），所以缓存是安全的。模拟里这个属性被调用
    #: **十几万次**（每次 ensure_slot 都要取一个键），不缓存时它自己就
    #: 占了 profile 里 3.8 秒 —— 而它每次都在重新拼同一串字符串。
    _keys_cache: list[str] | None = field(default=None, repr=False)

    # ---- 块数 ----

    @property
    def prompt_blocks(self) -> int:
        return blocks(self.prompt_tokens, self.page_tokens)

    @property
    def output_blocks(self) -> int:
        return blocks(self.output_tokens, self.page_tokens)

    @property
    def total_blocks(self) -> int:
        """prompt 块 + output 块。

        ⚠️ 是 `ceil(p/pt) + ceil(o/pt)`，**不是** `ceil((p+o)/pt)`。
        两者在 prompt 长度不是页的整数倍时差一块：前者的模型是
        「prompt 尾部那半页不跟 output 共用」。选前者是因为
        **模拟必须能按块下标寻址**（第 i 块、第 i 块的内容键），
        而「prompt 与 output 共用一个半满页」会让块下标与 token 下标的
        对应关系随 prompt 长度变化 —— 一个每处代码都要重新推一遍的关系。
        代价是最多浪费一页（≈3.5%），它是一个**常数**，不是噪声。
        """
        return self.prompt_blocks + self.output_blocks

    @property
    def block_keys(self) -> list[str]:
        """这条序列每个块的**内容键**。

        前 `shared_blocks` 个块用组键（于是同一组内**所有**请求的这几块
        内容相同 ⇒ 可以被前缀缓存命中 / 被共享）；其余块用 `prompt_key`
        （于是只在**同一个请求的多条 beam** 之间相同）。

        ⚠️ 结果被缓存（`_keys_cache`）。返回值是**同一个 list 对象** ——
        调用方**不许**改它。改它会让别的持有者看到变化，而这类错
        会表现为「某些块的内容键莫名其妙变了」。
        """
        if self._keys_cache is None:
            out: list[str] = []
            for i in range(self.total_blocks):
                if i < self.shared_blocks and self.group_key:
                    out.append(f"{self.group_key}#{i}")
                else:
                    out.append(f"{self.prompt_key}#{i}")
            self._keys_cache = out
        return self._keys_cache

    def to_dict(self) -> dict[str, Any]:
        return {
            "sid": self.sid, "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "total_blocks": self.total_blocks,
            "shared_blocks": self.shared_blocks,
            "n_hit_blocks": self.n_hit_blocks,
            "n_copied_blocks": self.n_copied_blocks,
            "n_preempted": self.n_preempted,
            "decoded_tokens": self.decoded_tokens,
        }

    # ---- 运行期状态 ----

    def reset_runtime(self) -> None:
        """把**模拟期间被写入**的字段清回初始值。

        ⚠️ 这个方法是本项目的**可复现性地基**，加它是因为一个真翻车：
        `simulate()` 会写 `n_preempted` / `decoded_tokens` / `n_hit_blocks` /
        `finished_at_ms`，而消融矩阵的 160 格**共用同一条 `Workload`**。
        于是第 2 格看到的是第 1 格留下的状态 —— 实测同一份配置连跑三次
        给出 `n_completed = 582 / 584 / 584`、`gpu_alloc_total = 49761 /
        35379 / 33595`。**每一格看起来都正常，但整张矩阵不可比**，
        而且「同一份配置跑两次产物逐位相同」这条验收判据必然失败。

        尤其是 `decoded_tokens`：`try_admit` 会读它来决定「捞回多少
        已经解出来的 output 块」。残留值让第 2 格的请求一入场就
        「捞回」上一格的解码进度 —— 一个凭空多出来的收益。

        ⚠️ `_keys_cache` 也清掉。它由**不可变**字段派生，清掉只是多算一次，
        但它同时是「这条序列没被别的运行碰过」的一个信号。

        不在这里清 `page_tokens` / `prompt_key` / `shared_blocks` ——
        那些是**请求流**的一部分，不是运行期状态。
        """
        self.pages = []
        self.computed_tokens = 0
        self.decoded_tokens = 0
        self.n_preempted = 0
        self.n_hit_blocks = 0
        self.n_copied_blocks = 0
        self.finished_at_ms = None
        self._keys_cache = None


def blocks(n_tokens: int, page_tokens: int) -> int:
    """token 数 → 块数（**向上**取整，至少 1 块）。

    ⚠️ 与 `workload._shared_blocks`（向下取整）**不是**同一个函数：
    「一个请求要占几块」要向上（尾部半块也得占一整页），
    「前缀里有几块是完整共享的」要向下（半块共享不能算共享）。
    两处都用同一个取整方向是本项目最容易静默出错的一处 ——
    它不会报错，只会让测出来的收益偏离注入量。
    """
    if page_tokens <= 0:
        raise ValueError("page_tokens 必须为正")
    return max(1, -(-int(n_tokens) // int(page_tokens)))


def block_hash(key: str) -> str:
    """内容键 → 12 位指纹。用来在产物里比对「是不是同一块」。"""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# 从配置派生的标量
# --------------------------------------------------------------------------


def _lognormal_mean(d: dict[str, Any]) -> float:
    """对数正态的**解析**均值：`exp(mu + sigma^2 / 2)`。"""
    return math.exp(float(d["mu"]) + 0.5 * float(d["sigma"]) ** 2)


def expected_pages_per_request(cfg: dict[str, Any]) -> float:
    """一个请求平均要多少块（**解析估计**，不依赖任何机制）。

    ⚠️ 用解析均值而不是真实生成的工作负载：这个数要能在
    `config.cross_constraints`（生成工作负载**之前**）用得上。
    真实值由 `workload.summarize()["mean_pages_per_request"]` 给出，
    两者由一条对抗用例对表（`expected_pages_matches_generated`）。

    ⚠️ 三处细节必须与 `workload.generate()` 对齐，否则「解析值 vs 实测值」
    这条对表会以一个**说不清来源的常数**偏着：

    1. 对数正态的解析均值是 `exp(mu + sigma^2/2)`，**不是** `exp(mu)`。
       用后者会偏低约 `sigma^2/2`（本项目 prompt 上是 20%）。
    2. **beam 组会放大页数**：`beam_group_frac` 的请求有 k 条 beam
       （k 在 `[min, max]` 上均匀 ⇒ 均值 `(min+max)/2`），
       于是每请求平均放大 `(1-f) + f*(min+max)/2` 倍。漏掉这一项，
       解析值会系统性低于实测值 —— 而低多少取决于注入量，
       于是「偏差」看起来像「噪声」，没人会去查。
    3. 共享前缀**不改变** prompt 长度（见 `workload` 的模块注释），
       所以这里**没有**修正项。有修正项才是错的。
    """
    w = cfg["workload"]
    pt = int(cfg["memory"]["page_tokens"])
    pl = _lognormal_mean(w["prompt_len"])
    ol = _lognormal_mean(w["output_len"])
    bgf = float(w["beam_group_frac"])
    bw = w["beam_width"]
    beam_mult = (1.0 - bgf) + bgf * (int(bw["min"]) + int(bw["max"])) / 2.0
    return max(1.0, (pl + ol) / pt * beam_mult)


def working_set_ref(cfg: dict[str, Any]) -> int:
    """**已废弃**：解析式的工作集参考值（并发 × 每请求平均块数）。

    ⚠️ 矩阵**不用**它。它现在的唯一用途是当一条能红的判据的反面：
    `invariants.py` 里有一条用例断言「解析式与实测值的差距在容差内」
    （验证 `workload.generate()` 没写错），但**锚点**用的是实测分位数
    （`workload.Workload.w_ref`）—— 因为均值锚点会让 `factor=1.0`
    这一档也带上压力，而它是设计上的无压力基准。
    """
    return max(1, int(math.ceil(
        int(cfg["engine"]["concurrency"]) * expected_pages_per_request(cfg))))


def working_set_ref_from(mean_pages: float, concurrency: int) -> int:
    """**已废弃**：用「并发 × 均值」当工作集参考值。

    留在这里只为了让 `invariants.py` 有一条能红的判据：
    「均值锚点**不够**用」。实测（见 `workload.Workload.w_ref`）表明
    每请求页数的标准差与均值同量级，于是 8 路并发的**和**约有一半时间
    超过 `8 × 均值` —— 均值锚点下的 `factor=1.0` 从一开始就有压力，
    而它被声明为「无压力基准」。现在锚点用 p90 分位数。
    """
    return max(1, int(math.ceil(float(mean_pages) * int(concurrency))))


def capacity_pages(w_ref: int, factor: float) -> int:
    """某一档压力的容量（页）。`factor=1.0` ⇒ 容量刚好等于工作集参考值。

    ⚠️ 用 `ceil` 而不是 `round`：容量必须**够装**参考工作集，
    否则 `factor=1.0` 这一档也会有压力 —— 而它是设计上的「无压力基准」。
    基准一旦有压力，后面每一档的「相对收益」就都少了一个零点。
    """
    f = max(1.0, float(factor))
    return max(1, int(math.ceil(w_ref / f)))


def pressure_labels(cfg: dict[str, Any]) -> list[str]:
    """压力档的标签（产物里的键）。`1.0` ⇒ `p1.00`。"""
    return [f"p{float(f):.2f}" for f in cfg["pressure"]["factors"]]


def _unused(_: Iterable[Any]) -> None:  # pragma: no cover
    pass
