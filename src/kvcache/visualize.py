"""图：内联 SVG，**零依赖**，**浅色主题**。

⚠️ 为什么手写 SVG 而不是引 `matplotlib`：本项目的硬约束是
**零第三方依赖**（`requirements.txt` 里除注释外没有内容）。
一张图不值得破例 —— 一旦破例，「零依赖」这句声明就要加一句
「除绘图外」，而那种限定条件在报告里会被读漏。

⚠️ **配色跟随浅色主题**：背景浅、文字深。深色背景配深色文字
在产物里是「一张看起来正常的空图」—— 它不报错，只是什么都看不见。

⚠️ 图里的数字**不是 claim**。图是给人看的，不是给核对用的；
但图的**输入**全部来自 `out/` 里的产物（由 `pipeline` 传入），
所以它与报告同源。这一点在 README 的验收清单里写明。

四张图各自回答一个问题：

| 图 | 问题 |
| --- | --- |
| `pressure` | 每一档压力下，全开与全关差多少？ |
| `loo` | 去掉哪个机制最疼？在哪一档最疼？ |
| `frontier` | 三根轴上的非支配集长什么样？ |
| `prefix` | 注入的共享前缀，有多少被压力吃掉了？ |
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from . import emit

#: 浅色主题
BG = "#ffffff"
PANEL = "#f6f7f9"
INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e3e6ea"
AXIS = "#c3c9d2"
C_ON = "#2f6fd0"       # 全开
C_OFF = "#c26a6a"      # 全关
C_GOOD = "#2f7d5d"     # 有益
C_BAD = "#b4553f"      # 有害
C_MID = "#c08a2e"
SERIES = ("#2f6fd0", "#2f7d5d", "#8a5cd0", "#c08a2e", "#c26a6a")

FIGURES: dict[str, str] = {
    "pressure": "out/figures/pressure.svg",
    "loo": "out/figures/loo.svg",
    "frontier": "out/figures/frontier.svg",
    "prefix": "out/figures/prefix.svg",
}


def _esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _svg(w: int, h: int, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" '
            f'height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>{body}</svg>\n')


def _txt(x: float, y: float, s: Any, size: int = 12, fill: str = INK,
         anchor: str = "start", weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">'
            f'{_esc(s)}</text>')


def _panel(x: float, y: float, w: float, h: float, title: str) -> str:
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="6" fill="{PANEL}" stroke="{GRID}"/>'
            + _txt(x + 10, y + 18, title, 12, MUTED, weight="600"))


def _heat(v: float, lo: float, hi: float) -> str:
    """把 `[lo, hi]` 映射到一个浅色→暖色的色带（浅色主题下可读）。"""
    if hi <= lo:
        t = 0.0
    else:
        t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    r = int(0x2F + (0xC2 - 0x2F) * t)
    g = int(0x7D + (0x6A - 0x7D) * t)
    b = int(0x5D + (0x6A - 0x5D) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _num(v: Any, fmt: str = ".3f") -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    return format(x, fmt)


# --------------------------------------------------------------------------
# 图 ①：压力阶梯（全开 vs 全关）
# --------------------------------------------------------------------------


def figure_pressure(matrix: dict[str, Any]) -> str:
    """每档压力下，`all_on` 与 `all_off` 的完成率 + 抢占数。

    ⚠️ 两根柱子**必须在同一张图上**。只画全开的完成率会让人以为
    「压力不大」（它从 1.0 慢慢降到 0.8 上下）；把全关放在旁边，
    「这五个机制一起值多少」才是一个看得见的量。
    """
    levels = [str(p["label"]) for p in matrix["pressure"]]
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in matrix["cells"]}
    n = len(matrix["mechanisms"])
    on_mask, off_mask = "1" * n, "0" * n

    W, H = 720, 300
    x0, y0, w, h = 70, 60, 610, 190
    body = [_panel(0, 0, W, H, "图① 每档压力下的完成率：全开 vs 全关"),
            _txt(x0, y0 - 26, "完成率（完成请求数 ÷ 总请求数）", 11, MUTED)]
    # 网格
    for k in range(5):
        gy = y0 + h * k / 4
        body.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + w}" '
                    f'y2="{gy:.1f}" stroke="{GRID}"/>')
        body.append(_txt(x0 - 8, gy + 4, f"{1.0 - 0.25 * k:.2f}", 10,
                         MUTED, "end"))
    bw = w / max(1, len(levels)) / 3.0
    for i, lab in enumerate(levels):
        cx = x0 + w * (i + 0.5) / len(levels)
        for j, (mask, col, name) in enumerate(
                ((on_mask, C_ON, "全开"), (off_mask, C_OFF, "全关"))):
            c = cells.get((lab, mask))
            if c is None:
                continue
            v = float(c["completed_frac"])
            bh = h * max(0.0, min(1.0, v))
            bx = cx + (j - 1) * (bw + 2)
            body.append(f'<rect x="{bx:.1f}" y="{y0 + h - bh:.1f}" '
                        f'width="{bw:.1f}" height="{bh:.1f}" fill="{col}" '
                        f'rx="2"/>')
            body.append(_txt(bx + bw / 2, y0 + h - bh - 5, _num(v, ".3f"), 9,
                             col, "middle"))
            if i == 0:
                body.append(_txt(bx + bw / 2, y0 + h + 16, name, 10, col,
                                 "middle"))
        body.append(_txt(cx, y0 + h + 34, f"{lab}", 11, INK, "middle"))
        body.append(_txt(cx, y0 + h + 48,
                         f"{cells[(lab, on_mask)]['capacity_pages']} 页"
                         if (lab, on_mask) in cells else "—",
                         10, MUTED, "middle"))
    body.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" '
                f'y2="{y0 + h}" stroke="{AXIS}"/>')
    body.append(_txt(x0 + w / 2, y0 + h + 66,
                     "压力档（容量 = W_ref ÷ factor）", 11, MUTED, "middle"))
    return _svg(W, H, "".join(body))


# --------------------------------------------------------------------------
# 图 ②：leave-one-out 热力图
# --------------------------------------------------------------------------


def figure_loo(loo: Sequence[dict[str, Any]],
               mechanisms: Sequence[str],
               levels: Sequence[str]) -> str:
    """5 个机制 × 5 档压力的「去掉它之后完成数掉多少」。

    ⚠️ 颜色只映射**有益**的那一侧（去掉之后完成数**下降**多少）。
    有益为负的格子（去掉反而更好）用另一套颜色并写负数 ——
    把它们混进同一条色带会让「反了」看起来像「效应小」。
    """
    idx = {(str(r["mechanism"]), str(r["pressure_label"])): r for r in loo}
    deltas = [float(idx[(m, l)]["delta_n_completed"])
              for m in mechanisms for l in levels if (m, l) in idx]
    hi = max([abs(d) for d in deltas] or [1.0]) or 1.0

    cw, ch = 108, 34
    W = 150 + cw * len(levels) + 20
    H = 96 + ch * len(mechanisms) + 40
    x0, y0 = 150, 76
    body = [_panel(0, 0, W, H, "图② 去掉某个机制之后完成数的变化（leave-one-out）"),
            _txt(x0, y0 - 24, "压力档 →", 11, MUTED)]
    for j, lab in enumerate(levels):
        body.append(_txt(x0 + cw * (j + 0.5), y0 - 8, lab, 11, INK, "middle"))
    for i, m in enumerate(mechanisms):
        body.append(_txt(x0 - 12, y0 + ch * (i + 0.5) + 4, m, 12, INK, "end"))
        for j, lab in enumerate(levels):
            r = idx.get((m, lab))
            if r is None:
                continue
            d = float(r["delta_n_completed"])
            # 去掉它之后完成数**下降** ⇒ 它有益 ⇒ 用绿；上升 ⇒ 红
            col = _heat(-d, 0.0, hi) if d < 0 else C_BAD
            body.append(f'<rect x="{x0 + cw * j + 1:.1f}" '
                        f'y="{y0 + ch * i + 1:.1f}" width="{cw - 2}" '
                        f'height="{ch - 2}" fill="{col}" rx="3"/>')
            body.append(_txt(x0 + cw * (j + 0.5), y0 + ch * (i + 0.5) + 4,
                             f"{d:+.0f}", 11,
                             "#ffffff" if abs(d) > hi * 0.45 else INK,
                             "middle"))
    body.append(_txt(x0, y0 + ch * len(mechanisms) + 22,
                     "绿 = 去掉之后完成数下降（这个机制有益）；"
                     "红 = 去掉之后反而更好。数字是 Δ完成数。",
                     10, MUTED))
    body.append(_txt(x0, y0 + ch * len(mechanisms) + 36,
                     "⚠️ 基线是「全开」，所以这一列读的是**边际**价值，"
                     "不是「有没有它」——依赖已经满足。", 10, MUTED))
    return _svg(W, H, "".join(body))


# --------------------------------------------------------------------------
# 图 ③：前沿散点
# --------------------------------------------------------------------------


def figure_frontier(front: dict[str, Any],
                    matrix: dict[str, Any]) -> str:
    """`completed_frac`（越大越好）× `kv_bytes_moved`（越小越好）。

    ⚠️ 只画两轴。第三根轴（`latency_p95_ms`）在同步步进模型下抖动大，
    而且它**不进判据**（`objective.AXES` 里标了 `noise="high"`）——
    把它塞进图里会让读者以为它在判据里。
    """
    W, H = 720, 380
    x0, y0, w, h = 78, 58, 560, 250
    pts = [(float(c["kv_bytes_moved"]) / 1e6, float(c["completed_frac"]),
            str(c["pressure_label"]), bool(c.get("pressure_binding")))
           for c in matrix["cells"]]
    body = [_panel(0, 0, W, H, "图③ 完成率 × KV 搬运量：非支配集（前沿）"),
            _txt(x0, y0 - 30, "完成率 ↑", 11, MUTED)]
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lx, hx = 0.0, max(xs) or 1.0
        ly, hy = min(ys), max(ys)
        if hy - ly < 1e-9:
            hy = ly + 1e-9

        def sx(v: float) -> float:
            return x0 + w * ((v - lx) / (hx - lx) if hx > lx else 0.0)

        def sy(v: float) -> float:
            return y0 + h * (1.0 - (v - ly) / (hy - ly))

        for k in range(5):
            gx = x0 + w * k / 4
            body.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" '
                        f'y2="{y0 + h}" stroke="{GRID}"/>')
            body.append(_txt(gx, y0 + h + 16, _num(lx + (hx - lx) * k / 4, ".1f"),
                             10, MUTED, "middle"))
            gy = y0 + h * k / 4
            body.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + w}" '
                        f'y2="{gy:.1f}" stroke="{GRID}"/>')
            body.append(_txt(x0 - 8, gy + 4, _num(hy - (hy - ly) * k / 4, ".2f"),
                             10, MUTED, "end"))
        for i, p in enumerate(pts):
            body.append(f'<circle cx="{sx(p[0]):.1f}" cy="{sy(p[1]):.1f}" '
                        f'r="{3.2 if p[3] else 2.2}" fill="{SERIES[i % 5]}" '
                        f'fill-opacity="{0.85 if p[3] else 0.45}"/>')
        # 前沿用空心圈标出来
        for e in front.get("global_front", []):
            ex = float(e["kv_bytes_moved"]) / 1e6
            ey = float(e["completed_frac"])
            body.append(f'<circle cx="{sx(ex):.1f}" cy="{sy(ey):.1f}" r="6" '
                        f'fill="none" stroke="{INK}" stroke-width="1.4"/>')
    body.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" '
                f'stroke="{AXIS}"/>')
    body.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + h}" '
                f'stroke="{AXIS}"/>')
    body.append(_txt(x0 + w / 2, y0 + h + 36,
                     "KV 搬运量 →（MB，越小越好）", 11, MUTED, "middle"))
    body.append(_txt(x0 + w + 24, y0 + 4,
                     f"非支配 {front.get('n_global_front', 0)} / "
                     f"{front.get('n_cells', 0)} 格", 11, INK, "start"))
    body.append(_txt(x0 + w + 24, y0 + 22, "空心圈 = 前沿", 10, MUTED))
    body.append(_txt(x0 + w + 24, y0 + 38, "实心 = 被支配", 10, MUTED))
    body.append(_txt(x0 + w + 24, y0 + 54, "颜色 = 压力档", 10, MUTED))
    body.append(_txt(x0, y0 + h + 58,
                     "⚠️ 前沿里同时出现全开与全关是正常的：全关一格搬运量为 0，"
                     "在「省搬运」这根轴上永远不输。前沿给的是「什么偏好下选谁」。",
                     10, MUTED))
    return _svg(W, H, "".join(body))


# --------------------------------------------------------------------------
# 图 ④：共享前缀的复用率（首次入场 vs 总数）
# --------------------------------------------------------------------------


def figure_prefix(matrix: dict[str, Any]) -> str:
    """每档压力下，共享块命中率的**首次入场**与**总数**两条线。

    ⚠️ 两条线必须一起画。总数那条**会随压力上升**（被抢占的请求重新
    入场时每次都再命中一次），只看它得出的是「压力越大缓存越准」——
    一个假象。首次入场那条才是「压力吃掉了多少共享前缀收益」。
    """
    levels = [str(p["label"]) for p in matrix["pressure"]]
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in matrix["cells"]}
    on = "1" * len(matrix["mechanisms"])
    W, H = 720, 300
    x0, y0, w, h = 74, 58, 520, 190
    body = [_panel(0, 0, W, H, "图④ 共享前缀复用率：首次入场 vs 含重新入场"),
            _txt(x0, y0 - 26, "共享块命中 ÷ 共享块机会", 11, MUTED)]
    for k in range(5):
        gy = y0 + h * k / 4
        body.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + w}" '
                    f'y2="{gy:.1f}" stroke="{GRID}"/>')
        body.append(_txt(x0 - 8, gy + 4, f"{1.0 - 0.25 * k:.2f}", 10,
                         MUTED, "end"))

    def series(key: str) -> list[tuple[float, float]]:
        out = []
        for i, lab in enumerate(levels):
            c = cells.get((lab, on))
            if c is None:
                continue
            out.append((x0 + w * (i + 0.5) / len(levels),
                        y0 + h * (1.0 - max(0.0, min(1.0, float(c[key]))))))
        return out

    for key, col, name in (("shared_hit_rate", C_MID, "含重新入场（总数）"),
                           ("shared_hit_rate_first", C_ON, "首次入场")):
        pts = series(key)
        if len(pts) > 1:
            body.append('<polyline fill="none" stroke="%s" stroke-width="2" '
                        'points="%s"/>' % (
                            col, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
        for x, y in pts:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" '
                        f'fill="{col}"/>')
        body.append(_txt(x0 + w + 16, y0 + (10 if key.endswith("first") else 26),
                         name, 10, col))
    for i, lab in enumerate(levels):
        cx = x0 + w * (i + 0.5) / len(levels)
        c = cells.get((lab, on))
        body.append(_txt(cx, y0 + h + 18, lab, 11, INK, "middle"))
        if c is not None:
            body.append(_txt(cx, y0 + h + 32,
                             _num(c["shared_hit_rate_first"], ".3f"), 9,
                             C_ON, "middle"))
    body.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" '
                f'stroke="{AXIS}"/>')
    body.append(_txt(x0, y0 + h + 52,
                     "⚠️ 总数那条上升**不是**「压力越大缓存越准」：被抢占的请求"
                     "重新入场时同一批块会被再命中一次，分子分母同时膨胀。",
                     10, MUTED))
    return _svg(W, H, "".join(body))


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------


def render_all(abl: dict[str, Any], front: dict[str, Any]) -> dict[str, str]:
    """生成四张图并写盘。返回 `{名字: 相对路径}`。"""
    matrix = abl["matrix"]
    mechanisms = list(matrix["mechanisms"])
    levels = [str(p["label"]) for p in matrix["pressure"]]
    texts = {
        "pressure": figure_pressure(matrix),
        "loo": figure_loo(abl["leave_one_out"], mechanisms, levels),
        "frontier": figure_frontier(front, matrix),
        "prefix": figure_prefix(matrix),
    }
    for name, text in texts.items():
        emit.write_text(FIGURES[name], text)
    return dict(FIGURES)
