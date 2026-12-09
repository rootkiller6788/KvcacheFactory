"""硬件与模型的**参数表**，以及从它们派生出来的 KV 容量。

⚠️ 这一层与 `L7-servingoptimizationfactory` 的 `model.py` **不是同一份**，
虽然共用同样的 `data/*.json`。差别在**问的问题**：

| | ServingOptimization | KVCache |
| --- | --- | --- |
| 关心 | 一步要多少**时间**（roofline：launch + max(compute, memory)） | 一个 token 要多少**字节** |
| 派生 | `decode_step_s` / `prefill_s` | `kv_bytes_per_token` / `kv_capacity_tokens` |

所以这里**刻意不实现 roofline**：把算力搬进来会让读者以为本项目的时延
是从算力算出来的，而实际上本项目的时延来自**离散事件模拟里的排队与换出代价**。
两处都有「时延」，但它们**不是同一个对象** —— 混在一起就是口径混用。

⚠️ `data/*.json` 里的数是**模型假设**，不是实测。这条口径要一直写到报告里。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import resolve


@dataclass(frozen=True, slots=True)
class HardwareSpec:
    name: str
    kind: str
    vram_mb: float
    mem_bandwidth_gbps: float
    kv_util: float
    framework_bytes: float
    activation_bytes_per_req: float
    #: 主机↔设备链路的带宽（GB/s）。
    #: ⚠️ 与 `mem_bandwidth_gbps`（显存带宽）**不是**同一个量。
    #: 用显存带宽去算换出代价会把它**低估一个数量级**（272 vs 16 GB/s），
    #: 于是 offload 看起来几乎免费 —— 一个「算错了一处单位」才会出现的结论。
    pcie_bandwidth_gbps: float = 16.0

    @property
    def vram_bytes(self) -> float:
        return self.vram_mb * 1e6

    @property
    def bandwidth_bytes_per_s(self) -> float:
        return self.mem_bandwidth_gbps * 1e9

    @property
    def link_bytes_per_s(self) -> float:
        return self.pcie_bandwidth_gbps * 1e9


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    arch: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    weight_bits: int
    params_declared: int

    @property
    def bytes_per_weight(self) -> float:
        return self.weight_bits / 8.0


@dataclass(frozen=True, slots=True)
class Derived:
    model: ModelSpec
    #: 每个 token 的 KV 字节数（K 与 V 各一份）
    kv_bytes_per_token: float
    #: fp16 权重字节数
    weight_bytes: float
    #: 每个并发请求的激活占用
    activation_bytes_per_req: float


#: ⚠️ 缓存：一次 `run` 里 `simulate()` 会被调用 178 次，每次都读一遍
#: 同一份 `data/*.json`。`HardwareSpec` / `ModelSpec` 都是 frozen
#: dataclass（不可变），返回同一个实例是安全的；调用方也从不改它们。
#: 代价是「改了 json 文件但进程没重启」会读到旧值 —— 对单次 `run` 无所谓，
#: 对交互式调试需要重启（比每次多几百次文件 IO 更可接受）。
@lru_cache(maxsize=None)
def load_hardware(name: str, hardware_dir: str = "data/hardware") -> HardwareSpec:
    path = resolve(Path(hardware_dir) / f"{name}.json")
    if not path.exists():
        raise FileNotFoundError(f"硬件定义不存在：{path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    return HardwareSpec(
        name=str(d["name"]),
        kind=str(d["kind"]),
        vram_mb=float(d["vram_mb"]),
        mem_bandwidth_gbps=float(d["mem_bandwidth_gbps"]),
        kv_util=float(d["kv_util"]),
        framework_bytes=float(d["framework_bytes"]),
        activation_bytes_per_req=float(d["activation_bytes_per_req"]),
        pcie_bandwidth_gbps=float(d.get("pcie_bandwidth_gbps", 16.0)),
    )


@lru_cache(maxsize=None)
def load_model(name: str, models_dir: str = "data/models") -> ModelSpec:
    path = resolve(Path(models_dir) / f"{name}.json")
    if not path.exists():
        raise FileNotFoundError(f"模型定义不存在：{path}")
    d = json.loads(path.read_text(encoding="utf-8"))
    return ModelSpec(
        name=str(d["name"]),
        arch=str(d["arch"]),
        n_layers=int(d["n_layers"]),
        d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]),
        n_kv_heads=int(d["n_kv_heads"]),
        head_dim=int(d["head_dim"]),
        vocab=int(d["vocab"]),
        weight_bits=int(d["weight_bits"]),
        params_declared=int(d["params_declared"]),
    )


def count_params(m: ModelSpec) -> int:
    """参数量的解析式 —— 与 json 里声明的 `params_declared` 对照。

    ⚠️ 不相等**不是** bug：声明的那个数是「模型卡上写的」，解析式是
    「按这套结构算出来的」。两者差一点是正常的（embedding 是否算入、
    是否 tie、GQA 的 KV 投影大小…）。**但差多少必须能报出来** ——
    差 10 倍说明结构写错了，差 2% 说明只是口径不同。
    """
    # embedding + 每层（attn qkv/o + mlp）
    emb = m.vocab * m.d_model
    q = m.d_model * m.n_heads * m.head_dim
    kv = 2 * m.d_model * m.n_kv_heads * m.head_dim
    o = m.n_heads * m.head_dim * m.d_model
    ffn = 3 * m.d_model * int(m.d_model * 2.75)
    per_layer = q + kv + o + ffn
    return emb + m.n_layers * per_layer


def derive(m: ModelSpec) -> Derived:
    b = m.bytes_per_weight
    #: K 与 V 各一份 ⇒ 乘 2。这是 KV 显存的**全部**来源。
    kv_per_token = 2.0 * m.n_layers * m.n_kv_heads * m.head_dim * b
    return Derived(
        model=m,
        kv_bytes_per_token=kv_per_token,
        weight_bytes=count_params(m) * b,
        activation_bytes_per_req=2400000.0,
    )


def kv_bytes_of(dv: Derived, kv_tokens: int) -> float:
    return dv.kv_bytes_per_token * float(kv_tokens)


def kv_bytes_per_page(dv: Derived, page_tokens: int) -> float:
    return dv.kv_bytes_per_token * float(page_tokens)


def static_vram_bytes(hw: HardwareSpec) -> float:
    """权重 + 框架 —— 与 KV 无关的那一部分。"""
    return hw.framework_bytes


def kv_budget_bytes(hw: HardwareSpec, dv: Derived,
                    vram_limit_mb: float | None = None) -> float:
    """留给 KV 的字节数。

    ⚠️ 这是**上界**：`kv_util` 是「KV 池最多能占这块空间的多少」
    （对齐 / 碎片 / 预留的余量），不是「KV 一定用满」。
    """
    limit = hw.vram_mb if vram_limit_mb is None else float(vram_limit_mb)
    room = limit * 1e6 - static_vram_bytes(hw) - dv.weight_bytes
    return max(0.0, room * hw.kv_util)


def kv_capacity_pages(hw: HardwareSpec, dv: Derived, page_tokens: int,
                      vram_limit_mb: float | None = None) -> int:
    per_page = kv_bytes_per_page(dv, page_tokens)
    if per_page <= 0:
        return 0
    return int(kv_budget_bytes(hw, dv, vram_limit_mb) // per_page)


def offload_page_cost_s(hw: HardwareSpec, dv: Derived,
                        page_tokens: int) -> float:
    """把一页 KV 换出到 CPU 的**解析**代价（秒）。

    口径：纯**链路**带宽搬运 —— `bytes / pcie_bandwidth`。
    **不含** DMA 建立 / 同步 / 驱动的固定开销 —— 那一项在
    `sim.transfer_setup_ms` 里，按**次**计。

    ⚠️ 用 `link_bytes_per_s` 而不是 `bandwidth_bytes_per_s`：后者是**显存**
    带宽（272 GB/s），而换出走的是 PCIe（16 GB/s）。用错了会把换出代价
    低估约 17 倍，于是 offload 看起来「几乎免费」—— 而且这个结论
    只在「拿错了一个带宽」的时候才成立。
    """
    per_page = kv_bytes_per_page(dv, page_tokens)
    return per_page / hw.link_bytes_per_s
