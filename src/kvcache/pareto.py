"""前沿：160 格里哪些是**非支配**的。

⚠️ 前沿要**分档看**，不能只看全局。理由：三根轴里的 `completed_frac`
强烈依赖容量 —— 容量大的档位天然完成率高。全局前沿于是会退化成
「容量最大的那几格」，而「哪个机制组合在**同一档压力下**更值钱」
这个真正的问题被容量差异盖住。所以产物里既有全局前沿（看整体包络），
也有**每档压力各一条前沿**（看同条件比较）。

⚠️ 前沿里会同时出现 `all_on` 与 `all_off` 这类极端格，这是正常的：
`all_off` 的 `kv_bytes_moved` 恒为 0（没有任何跨设备搬运），于是它在
「省搬运」这根轴上永远不输。这正是**前沿**而不是**最优解**的意思 ——
它给的是「在什么偏好下选谁」，不是「谁最好」。
"""

from __future__ import annotations

from typing import Any, Sequence

from . import objective as OBJ


def _entry(row: dict[str, Any]) -> dict[str, Any]:
    """前沿里一格的**摘要**（不是整行读数 —— 整行在 matrix.json 里）。"""
    e: dict[str, Any] = {
        "cell_id": row.get("cell_id"),
        "pressure_label": row.get("pressure_label"),
        "pressure_factor": row.get("pressure_factor"),
        "capacity_pages": row.get("capacity_pages"),
        "mechanism_mask": row.get("mechanism_mask"),
        "mechanisms_on": row.get("mechanisms_on"),
        "evict_policy": row.get("evict_policy"),
    }
    for ax in OBJ.AXES:
        e[ax.key] = OBJ.value(row, ax)
    e["n_completed"] = row.get("n_completed")
    e["n_rejected"] = row.get("n_rejected")
    e["preemptions"] = row.get("preemptions")
    e["kv_bytes_moved"] = row.get("kv_bytes_moved")
    return e


def build(matrix: dict[str, Any]) -> dict[str, Any]:
    """全局前沿 + 每档压力的前沿。"""
    cells: list[dict[str, Any]] = list(matrix["cells"])
    missing = [c.get("cell_id") for c in cells if not OBJ.has_axis(c)]

    gidx = OBJ.front(cells)
    global_front = [_entry(cells[i]) for i in gidx]

    per_pressure: dict[str, Any] = {}
    for p in matrix["pressure"]:
        lab = str(p["label"])
        sel = [c for c in cells if str(c["pressure_label"]) == lab]
        fidx = OBJ.front(sel)
        per_pressure[lab] = {
            "factor": p["factor"],
            "capacity_pages": p["capacity_pages"],
            "binding": p["binding"],
            "n_cells": len(sel),
            "n_front": len(fidx),
            "front": [_entry(sel[i]) for i in fidx],
        }

    return {
        "axes": OBJ.axes_dict(),
        "note": ("前沿是**非支配集**：没有任何一格在三根轴上都不差于它、"
                 "且至少一根严格更好。它不给出唯一最优 —— "
                 "「哪个更好」取决于读者把权重放在哪根轴上。"),
        "missing_axis_cells": [m for m in missing if m],
        "n_cells": len(cells),
        "n_global_front": len(global_front),
        "n_dominated": len(cells) - len(global_front),
        "global_front": global_front,
        "per_pressure": per_pressure,
    }


def best_by_score(matrix: dict[str, Any],
                  weights: dict[str, float] | None = None,
                  top: int = 10) -> list[dict[str, Any]]:
    """按标量分排前 `top` 格 —— **只用于表格排序展示**，不是判据。

    ⚠️ 标量分依赖权重（口味），所以它永远不进 `acceptance`。
    """
    cells: list[dict[str, Any]] = list(matrix["cells"])
    order = OBJ.rank(cells, weights)
    out: list[dict[str, Any]] = []
    for i in order[:max(0, int(top))]:
        row = cells[i]
        e = _entry(row)
        e["score"] = OBJ.score(row, cells, weights)
        out.append(e)
    return out


def summary_rows(front: dict[str, Any]) -> list[dict[str, Any]]:
    """前沿的 CSV 行（全局前沿，按轴值排序）。"""
    rows: list[dict[str, Any]] = []
    for e in front["global_front"]:
        r = dict(e)
        r["scope"] = "global"
        rows.append(r)
    for lab, blk in sorted(front["per_pressure"].items()):
        for e in blk["front"]:
            r = dict(e)
            r["scope"] = f"pressure:{lab}"
            rows.append(r)
    return rows


FRONT_COLUMNS: tuple[str, ...] = (
    "scope", "pressure_label", "pressure_factor", "capacity_pages",
    "cell_id", "mechanism_mask", "mechanisms_on", "evict_policy",
    "completed_frac", "latency_p95_ms", "kv_bytes_moved",
    "n_completed", "n_rejected", "preemptions",
)


def _unused(_: Sequence[Any]) -> None:  # pragma: no cover
    pass
