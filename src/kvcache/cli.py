"""命令行。

⚠️ **只读子命令不得写任何文件。** 判据是「跑完一串只读子命令之后，
`out/` 逐位不变」—— 这条在 README 的验收清单里，而且有一条对抗用例
（`readonly_subcommands_do_not_touch_out`）逐个跑一遍并比对 `out/` 的哈希。
所以只读命令一律走 `emit.read_json` / 直接打印，**不碰** `write_*`。

⚠️ **每个子命令的 `--help` 必须恰好声明一个读写标记**（`[只读]` 或 `[写盘]`）。
这不是装饰：README 的 A.3 契约表就是拿它核的，而「哪些命令保证不写盘」
这句话如果只写在文档里，会在某次改动后静默变成假的。
只读集合只有一处定义（`pipeline.readonly_subcommands`），
用例会拿它与实际标记对账。

| 命令 | 标记 | 读什么 | 干什么 |
| --- | --- | --- | --- |
| `run` | 写盘 | 配置 | 跑完整条流水线，落盘 `out/` |
| `matrix` | 只读 | `out/matrix.json` | 打印矩阵的规模与逐档摘要 |
| `loo` | 只读 | `out/ablation.json` | 打印 leave-one-out 表 |
| `aio` | 只读 | `out/ablation.json` | 打印 add-one-in 表 |
| `attribute` | 只读 | `out/ablation.json` | 打印归因表 |
| `policy` | 只读 | `out/ablation.json` | 打印淘汰策略对照 + Belady |
| `frontier` | 只读 | `out/frontier.json` | 打印非支配集 |
| `gates` | 只读 | `out/acceptance.json` | 打印门槛 |
| `expectations` | 只读 | `out/expectations.json` | 打印设计期望 |
| `invariants` | 只读 | `out/invariants.json` | 打印对抗用例 |
| `explain` | 只读 | `out/matrix.json` + 配置 | **重跑一格**并与产物对比 |
| `list` | 只读 | `out/` | 列出产物 |
| `check` | 只读 | `out/*` | 重跑门槛与对抗用例（**不写盘**） |

`explain` 是本项目「产物不是日志、是一份可复算的记录」这句话的**证据**：
它不信任产物里的读数，而是拿产物里的配置与掩码**重跑一遍**再对比。
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

#: ⚠️ 顶层**只** import `config`（包 `__init__` 本来就会加载它）。
#: 其余模块按子命令**惰性** import：`--help` 与 `list` 这类命令不需要
#: 把 simulate / invariants / pipeline 整条依赖链拉起来。
#: 这不是理论优化 —— 对抗用例会对每个只读子命令各起一个进程，
#: 顶层 import 越重，这些进程的启动成本越高。
#: `config.MECHANISMS` 等常量仍在顶层可见（`from . import config as C`）。
from . import config as C

READONLY = "[只读]"
WRITABLE = "[写盘]"


# --------------------------------------------------------------------------
# 打印助手
# --------------------------------------------------------------------------


def _cell(v: Any) -> str:
    if isinstance(v, bool):
        return "Y" if v else "n"
    if isinstance(v, float):
        if v != v:
            return "nan"
        return f"{v:.4g}"
    return str(v)


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    widths = [len(h) for h in headers]
    cells = [[_cell(c) for c in r] for r in rows]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)))


def _load(name: str) -> Any:
    from . import emit, pipeline as PIPE

    path = PIPE.ARTIFACTS[name]
    try:
        return emit.read_json(path)
    except FileNotFoundError:
        print(f"产物不存在：{path}（先跑 `run`）", file=sys.stderr)
        raise SystemExit(2)


# --------------------------------------------------------------------------
# 子命令
# --------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    from . import pipeline as PIPE

    out = PIPE.run()
    acc, exp, inv = out["acceptance"], out["expectations"], out["invariants"]
    print(f"矩阵 {out['n_cells']} 格，模拟 {out['n_simulations']} 次，"
          f"用时 {out['elapsed_s']:.1f}s")
    print(f"W_ref = {out['w_ref']} 页，容量阶梯 {out['capacity_ladder']}")
    print(f"不同指标向量 {out['n_distinct_metric_vectors']} 个；"
          f"前沿 {out['n_front']} 格（被支配 {out['n_dominated']}）")
    print(f"门槛 {acc['n_passed']}/{acc['n_gates']}，"
          f"期望被推翻 {exp['n_refuted']}/{exp['n_expectations']}，"
          f"对抗用例 {inv['n_falsifiable']}/{inv['n_cases']} 能红 + "
          f"进程级 {inv['n_artifact_passed']}/{inv['n_artifact_cases']}")
    for g in _load("acceptance")["gates"]:
        if not g["ok"]:
            print(f"  [门槛未过] {g['key']}: {g['measured']} "
                  f"{g['compare']} {g['threshold']}")
    for e in _load("expectations")["expectations"]:
        if e["error"]:
            print(f"  [期望自身出错] {e['eid']}: {e['error']}")
    print(f"产物在 {C.resolve('out')}")
    return 0 if out["ok"] else 1


def cmd_matrix(args: argparse.Namespace) -> int:
    m = _load("matrix")
    print(f"机制 {m['mechanisms']}；{m['n_cells']} 格；"
          f"淘汰策略 {m['evict_policy']}；页 {m['page_tokens']} token")
    print(f"W_ref = {m['w_ref']} 页（分位数 {m['w_ref_quantile']}）；"
          f"请求流指纹 {m['stream_fingerprints']}")
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in m["cells"]}
    on, off = "1" * len(m["mechanisms"]), "0" * len(m["mechanisms"])
    rows = []
    for p in m["pressure"]:
        lab = str(p["label"])
        a, b = cells[(lab, on)], cells[(lab, off)]
        rows.append([lab, p["factor"], p["capacity_pages"],
                     "Y" if p["binding"] else "n",
                     a["n_completed"], a["completed_frac"],
                     b["n_completed"], b["completed_frac"],
                     a["preemptions"], a["alloc_failures"]])
    _print_table(["档", "factor", "容量", "挤", "全开完成", "完成率",
                  "全关完成", "完成率", "抢占", "分配失败"], rows)
    print(f"不同指标向量 {m['n_distinct_metric_vectors']} 个")
    return 0


def _print_delta(kind: str) -> int:
    abl = _load("ablation")
    rows_in = abl[kind]
    m = _load("matrix")
    levels = [str(p["label"]) for p in m["pressure"]]
    mechs = list(m["mechanisms"])
    idx = {(str(r["mechanism"]), str(r["pressure_label"])): r for r in rows_in}
    rows = []
    for mech in mechs:
        rows.append([mech] + [
            (f"{idx[(mech, l)]['delta_n_completed']:+.0f}"
             if (mech, l) in idx else "—") for l in levels])
    print(f"{kind}：Δ完成数（{'去掉它 − 全开' if kind == 'leave_one_out' else '只开它 − 全关'}）")
    _print_table(["机制"] + levels, rows)
    return 0


def cmd_loo(args: argparse.Namespace) -> int:
    return _print_delta("leave_one_out")


def cmd_aio(args: argparse.Namespace) -> int:
    return _print_delta("add_one_in")


def cmd_attribute(args: argparse.Namespace) -> int:
    abl = _load("ablation")
    rows = []
    for a in abl["attribution"]:
        rows.append([a["mechanism"], a["loo_benefit_completed"],
                     a["aio_benefit_completed"],
                     "Y" if a["sign_agrees"] else "n",
                     f"{a['n_loo_effect_levels']}/{a['n_aio_effect_levels']}",
                     a["direction"], a["dominant_metric"]])
    _print_table(["机制", "LOO收益", "AIO收益", "同号", "有效应档数(LOO/AIO)",
                  "方向", "最显著读数"], rows)
    print("⚠️ 两个 benefit 都统一到「有益为正」之后才可比。"
          "「同号 = n」不是「没效应」，是「有强条件依赖」。")
    return 0


def cmd_policy(args: argparse.Namespace) -> int:
    abl = _load("ablation")
    rows = [[r["combo"], r["pressure_label"], r["evict_policy"],
             "oracle" if r.get("offline_oracle") else "",
             r["n_completed"], r["n_rejected"], r["evictions"],
             r["offloads"], r["hit_blocks"], r["gpu_alloc_total"]]
            for r in abl["policy"]["rows"]]
    _print_table(["组合", "档", "策略", "", "完成", "拒绝", "丢弃", "换出",
                  "命中", "GPU页分配"], rows)
    bel = abl["belady"]
    print(f"Belady：参考串 {bel['reference_n_blocks']} 块键，"
          f"LRU 比最优多 {bel['min_gap']}–{bel['max_gap']} 次缺页")
    for g in abl["policy"]["gaps"]:
        print(f"  {g['combo']} @ {g['pressure_label']}: "
              f"完成 lru={g['n_completed_lru']} opt={g['n_completed_opt']} "
              f"Δ(lru−opt)={g['delta_completed_lru_vs_opt']:+d}；"
              f"抢占 lru={g['preemptions_lru']} lfu={g['preemptions_lfu']} "
              f"opt={g['preemptions_opt']}")
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    fr = _load("frontier")
    print(f"三根轴：{[a['key'] for a in fr['axes']]}；"
          f"{fr['n_cells']} 格中非支配 {fr['n_global_front']} 格，"
          f"被支配 {fr['n_dominated']} 格")
    rows = [[e["pressure_label"], e["mechanisms_on"], e["completed_frac"],
             e["latency_p95_ms"], f"{e['kv_bytes_moved'] / 1e6:.1f}"]
            for e in fr["global_front"]]
    _print_table(["档", "机制组合", "完成率", "p95时延", "搬运MB"], rows)
    for lab, blk in sorted(fr["per_pressure"].items()):
        print(f"  档 {lab}：{blk['n_front']}/{blk['n_cells']} 格在前沿")
    return 0


def cmd_gates(args: argparse.Namespace) -> int:
    acc = _load("acceptance")
    rows = [[g["key"], g["measured"], g["compare"], g["threshold"],
             "PASS" if g["ok"] else "FAIL"] for g in acc["gates"]]
    _print_table(["门槛", "读数", "判据", "阈值", "结果"], rows)
    print(f"{acc['n_passed']}/{acc['n_gates']} 通过")
    return 0


def cmd_expectations(args: argparse.Namespace) -> int:
    ex = _load("expectations")
    for e in ex["expectations"]:
        mark = "成立  " if e["holds"] else "被推翻"
        print(f"[{mark}] {e['eid']}  {e['claim']}")
        print(f"         {e['measured']}")
        if e["error"]:
            print(f"         ERROR: {e['error']}")
    print(f"{ex['n_holds']} 成立 / {ex['n_refuted']} 被推翻"
          f"（{'、'.join(ex['refuted'])}）")
    return 0


def cmd_invariants(args: argparse.Namespace) -> int:
    inv = _load("invariants")
    rows = [[r["name"], "Y" if r["green_on_correct"] else "n",
             "Y" if r["red_on_broken"] else "n",
             "OK" if r["falsifiable"] else "!!"] for r in inv["results"]]
    _print_table(["用例", "正确时绿", "坏时红", "有信息量"], rows)
    print(f"纯用例 {inv['n_falsifiable']}/{inv['n_cases']} 有信息量；"
          f"反向对照 {inv['reverse_control']}")
    for c in inv.get("artifact_cases", []):
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: "
              f"{c['detail']}")
    print(f"进程级用例 {inv.get('n_artifact_passed', 0)}/"
          f"{inv.get('n_artifact_cases', 0)} 通过")
    return 0 if inv["ok"] else 1


def cmd_explain(args: argparse.Namespace) -> int:
    """**重跑一格**并与产物对比 —— 「产物可复算」的证据。

    ⚠️ 它只读产物（配置 + 掩码 + 容量），不读 `configs/default.json`
    之外的任何东西，也不读内存里的对象。如果它偷偷读了当前配置，
    「产物可以独立复算」就只是句口号。
    """
    from . import metrics as MET
    from . import schema as S
    from . import simulate as SIM
    from . import workload as WL

    m = _load("matrix")
    cfg = _load("config")
    wl = WL.generate(cfg)
    pt = int(m["page_tokens"])
    want = [str(x) for x in m["mechanisms"]]
    combos = {x.mask: x for x in S.all_combos(str(m["evict_policy"]), pt)}
    on = "1" * len(want)
    levels = [str(p["label"]) for p in m["pressure"]]
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in m["cells"]}
    bad = 0
    rows = []
    for p in m["pressure"]:
        lab = str(p["label"])
        art = cells[(lab, on)]
        res = SIM.simulate(cfg, wl, combos[on], int(p["capacity_pages"]))
        got = MET.build(res, wl, cfg)
        diff = [k for k in MET.compare_keys()
                if got[k] != art[k]]
        bad += len(diff)
        rows.append([lab, art["n_completed"], got["n_completed"],
                     art["gpu_alloc_total"], got["gpu_alloc_total"],
                     art["prefill_tokens_reused"], got["prefill_tokens_reused"],
                     "OK" if not diff else "DIFF:" + ",".join(diff[:2])])
    _print_table(["档", "完成(产物)", "完成(重跑)", "页分配(产物)",
                  "页分配(重跑)", "复用tok(产物)", "复用tok(重跑)", "对比"],
                 rows)
    print(f"重跑 {len(levels)} 格（全开）；不一致的读数个数 = {bad}")
    print("口径：对比的是 `metrics.compare_keys()` 那一组读数"
          "（不含时延 —— 它在同步步进模型下抖动大）。")
    return 0 if bad == 0 else 1


def cmd_list(args: argparse.Namespace) -> int:
    root = C.resolve("out")
    if not root.exists():
        print("out/ 不存在（先跑 `run`）")
        return 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(root)!s:28s} {p.stat().st_size:>9d} B")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """重跑门槛 + 期望 + 对抗用例。**不写盘**（只读 `out/`）。"""
    from . import acceptance as ACC
    from . import expectations as EXP
    from . import invariants as INV
    from . import workload as WL

    cfg = _load("config")
    wl = WL.generate(cfg)
    wlsum = wl.summarize(int(cfg["engine"]["concurrency"]))
    m = _load("matrix")
    abl = _load("ablation")
    ctx = {"cfg": cfg, "wlsum": wlsum,
           "abl": {"matrix": m, **abl}}
    gates = ACC.evaluate(ctx)
    gs = ACC.summarize(gates)
    exps = EXP.evaluate_all(ctx)
    es = EXP.summarize(exps)
    inv = INV.self_test()
    print(f"门槛 {gs['n_passed']}/{gs['n_gates']}"
          f"{'' if gs['ok'] else '  未过：' + ','.join(gs['failed'])}")
    print(f"期望 成立 {es['n_holds']} / 被推翻 {es['n_refuted']}"
          f"（{'、'.join(es['refuted'])}）"
          f"{'' if not es['errors'] else '  自身出错：' + ','.join(es['errors'])}")
    print(f"对抗用例 {inv['n_falsifiable']}/{inv['n_cases']} 有信息量；"
          f"反向对照 {inv['reverse_control']['detail']}")
    for e in exps:
        if e["error"]:
            print(f"  [期望自身出错] {e['eid']}: {e['error']}")
    ok = gs["ok"] and inv["ok"] and not es["errors"]
    print("check 通过" if ok else "check 未通过")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------

#: `(名字, 标记, 一句话, 处理函数)`。标记只有 `READONLY` / `WRITABLE` 两种，
#: 且**只在这里出现一次** —— README 的契约表与对抗用例都从 `pipeline`
#: 的清单核它。
COMMANDS: tuple[tuple[str, str, str, Any], ...] = (
    ("run", WRITABLE, "跑完整条流水线并落盘 out/", cmd_run),
    ("matrix", READONLY, "打印矩阵规模与逐档摘要", cmd_matrix),
    ("loo", READONLY, "打印 leave-one-out 表（去掉一个机制）", cmd_loo),
    ("aio", READONLY, "打印 add-one-in 表（只开一个机制）", cmd_aio),
    ("attribute", READONLY, "打印归因表（两张表的符号已统一）", cmd_attribute),
    ("policy", READONLY, "打印淘汰策略对照与 Belady 下界", cmd_policy),
    ("frontier", READONLY, "打印非支配集", cmd_frontier),
    ("gates", READONLY, "打印门槛（阈值写配置里）", cmd_gates),
    ("expectations", READONLY, "打印设计期望（成立 / 被推翻）", cmd_expectations),
    ("invariants", READONLY, "打印对抗用例与进程级用例", cmd_invariants),
    ("explain", READONLY, "重跑一格并与产物对比（可复算的证据）", cmd_explain),
    ("list", READONLY, "列出 out/ 里的产物", cmd_list),
    ("check", READONLY, "重跑门槛与对抗用例，不写盘", cmd_check),
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kvcache",
        description="KVCacheFactory —— KV Cache 作为动态内存管理系统的数字孪生")
    sub = p.add_subparsers(dest="cmd", metavar="<命令>")
    for name, mark, desc, _fn in COMMANDS:
        sp = sub.add_parser(name, help=f"{mark} {desc}",
                            description=f"{mark} {desc}")
        sp.add_argument("--json", action="store_true",
                        help="（预留）以 JSON 输出；当前实现只影响 run 的摘要")
    return p


def _tolerate_console_encoding() -> None:
    """控制台编码装不下的字符降级成 `?`，而不是让整个命令崩掉。

    ⚠️ 为什么需要这一行：Windows 的控制台 / 管道默认是 GBK。CLI 的
    表头里有 `−`（U+2212 负号）、`⚠`、`⇒` 这类 GBK 没有的字符，
    `print` 会抛 `UnicodeEncodeError` 并返回 1 —— 而 `loo` / `aio` /
    `attribute` / `policy` / `expectations` 只是**打印机**，返回非 0
    是「命令坏了」。对抗用例 `readonly_subcommands_do_not_touch_out`
    因此一直是红的（在 UTF-8 平台上不会暴露）。

    ⚠️ 刻意**保留原编码**、只改错误处理：中文本身在 GBK 下是正常的，
    把编码强制成 UTF-8 会让父进程（用 locale 解码 `--help` 的对抗用例）
    读到的标记变成乱码。要的是「不崩」，不是「换一套编码」。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            #: 被替换成 StringIO 等不支持 reconfigure 的流时跳过。
            pass


def main(argv: list[str] | None = None) -> int:
    _tolerate_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 2
    for name, _mark, _desc, fn in COMMANDS:
        if name == args.cmd:
            return int(fn(args))
    parser.error(f"未知命令：{args.cmd}")   # pragma: no cover
    return 2


if __name__ == "__main__":   # pragma: no cover
    raise SystemExit(main())
