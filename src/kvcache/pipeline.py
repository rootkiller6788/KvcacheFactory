"""流水线：**唯一**把「跑一次」串起来的地方。

顺序是刻意的，改它之前先读下面这张表：

| 步 | 做什么 | 为什么在这个位置 |
| --- | --- | --- |
| 1 | 清 `out/` 里上次的残留 | 必须在**任何**写入之前 —— 否则上次的临时文件会混进这次的自检 |
| 2 | 配置保险丝（`DEFAULTS` vs `configs/default.json`） | 必须在跑之前。改了一边忘了另一边是静默漂移 |
| 3 | 生成请求流 | 请求流是**不变量**，后面所有东西都面对它 |
| 4 | 160 格扇出 + 收拢 | 最贵的一步（~3 分钟） |
| 5 | 前沿 | 只依赖矩阵 |
| 6 | 门槛 / 期望 | 只依赖产物里的读数 |
| 7 | **写数据类产物** | 报告与图都从这些文件读 |
| 8 | 图（输入是内存里的表，与产物同源） | 图不是 claim，见 `visualize` 的模块注释 |
| 9 | 血缘 | ⚠️ 必须在**报告之前**落盘：报告引用它，而报告只读 `out/` |
| 10 | 报告（`report.build` 只读 `out/`） | 必须在第 7 步与第 9 步之后 |
| 11 | 对抗用例（含**进程级**那几条） | 最后跑：`report_claims_match_artifacts` 要读 `out/` |
| 12 | 写 `out/invariants.json` | 第 11 步的结果 |

⚠️ **第 11 步必须在第 10 步之后**，而报告**刻意不引用**
`out/invariants.json`（见 `report.SOURCE_FILES`）—— 否则
「报告的数必须与产物一致」这条用例与报告互为前提，顺序上无解。

⚠️ 血缘里的 `elapsed_s` 是**到它自己落盘为止**的墙钟耗时，
**不含**报告渲染与对抗用例（`elapsed_scope` 里写明了这一点）。
顺序上无法两全：要么报告读不到血缘，要么血缘记不到自己的读者。
选后者的代价是一个数字少了两秒 —— 选前者的代价是报告改从内存拿数，
那才是真的问题。

⚠️ `ARTIFACTS` 里写的是**相对项目根**的路径，由 `emit` 锚定。
这样「从工作区根跑」与「从项目目录跑」写的是同一个地方
（`L6-*` 系列踩过这个坑）。
"""

from __future__ import annotations

import ast
import hashlib
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

from . import ablation as AB
from . import acceptance as ACC
from . import config as C
from . import emit
from . import expectations as EXP
from . import invariants as INV
from . import pareto as PAR
from . import report as REP
from . import visualize as VIS
from . import workload as WL

#: 产物表。键是逻辑名，值是**相对项目根**的路径。
ARTIFACTS: dict[str, str] = {
    "config": "out/config.json",
    "workload": "out/workload.json",
    "matrix": "out/matrix.json",
    "matrix_csv": "out/matrix.csv",
    "leave_one_out": "out/leave_one_out.csv",
    "add_one_in": "out/add_one_in.csv",
    "attribution": "out/attribution.csv",
    "policy": "out/policy.csv",
    "ablation": "out/ablation.json",
    "frontier": "out/frontier.json",
    "frontier_csv": "out/frontier.csv",
    "acceptance": "out/acceptance.json",
    "expectations": "out/expectations.json",
    "invariants": "out/invariants.json",
    "lineage": "out/lineage.json",
    "report": "out/report.md",
    "report_claims": "out/report_claims.json",
    "report_sources": "out/report_sources.json",
}


# --------------------------------------------------------------------------
# 血缘
# --------------------------------------------------------------------------


def _code_fingerprint() -> dict[str, str]:
    """源码指纹：`src/kvcache/*.py` + `main.py` 逐个哈希，再合成一个。

    ⚠️ 逐个文件存（不只是一个合成值）是为了「哪几个文件变了」可查 ——
    一个只给总指纹的血缘记录在「产物变了，是代码还是配置？」这个问题上
    帮不上忙，而那是它唯一要回答的问题。
    """
    root = C.project_root()
    files: list[Path] = sorted((root / "src" / "kvcache").glob("*.py"))
    main = root / "main.py"
    if main.exists():
        files.append(main)
    per: dict[str, str] = {}
    for p in files:
        rel = str(p.relative_to(root)).replace("\\", "/")
        per[rel] = emit.sha256_bytes(p.read_bytes())[:12]
    combined = emit.fingerprint(sorted(per.items()), n=16)
    per["__combined__"] = combined
    return per


def _imports_of_source(src: str) -> set[str]:
    """一段源码里**顶层** import 的包名（`import a.b` → `a`）。

    ⚠️ 只取顶层（`.` 之前那一段）：第三方包的子模块名千奇百怪，
    而判断「是不是标准库」只看顶层就够了。
    ⚠️ 相对 import（`from . import x`）**不算** —— 它们是本项目内部的。
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def scan_imports() -> dict[str, Any]:
    """扫 `src/kvcache/*.py` + `main.py`，分出「标准库」与「第三方」。

    ⚠️ 为什么要有一条机器化的判据盯着它：`requirements.txt` 是**空的**，
    而一个空的依赖清单看起来跟「忘了写」一模一样。
    「零第三方依赖」只有被一条用例盯着时才是一句**陈述**，
    否则它只是一句**愿望** —— 加一行 `import numpy` 就会让它变成谎话，
    而没人会发现。
    """
    root = C.project_root()
    files: list[Path] = sorted((root / "src" / "kvcache").glob("*.py"))
    main = root / "main.py"
    if main.exists():
        files.append(main)
    names: set[str] = set()
    for p in files:
        names |= _imports_of_source(p.read_text(encoding="utf-8"))
    names.discard("kvcache")
    names.discard("src")
    std = set(getattr(sys, "stdlib_module_names", ()))
    third = sorted(n for n in names if n not in std)
    return {"imported_modules": sorted(names), "third_party_deps": third}


def _lineage(cfg: dict[str, Any], wl: WL.Workload,
             elapsed_s: float, n_simulations: int,
             extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """来源记录：这次产物是**怎么来的**。"""
    code = _code_fingerprint()
    #: ⚠️ `scan_imports()` 会读并 `ast.parse` 全部源码文件 —— 调两次
    #: 等于把这件事做两遍。两个读数来自同一次扫描。
    imports = scan_imports()
    return {
        "code": code,
        "config_fingerprint": emit.fingerprint(cfg, n=16),
        "config_path": "configs/default.json",
        "seed": int(cfg["seed"]),
        "stream_fingerprint": wl.stream_fingerprint(),
        "seed_parts": [repr(p) for p in wl.seed_parts],
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "executable": Path(sys.executable).name,
            #: ⚠️ 这一对键是 `requirements.txt` 里那句话的**可核对形式**。
            #: 没有它，「零第三方依赖」只是一句愿望。
            "third_party_deps": imports["third_party_deps"],
            "n_imported_modules": len(imports["imported_modules"]),
        },
        "elapsed_s": round(float(elapsed_s), 2),
        #: ⚠️ `elapsed_s` 只到**这里**为止。血缘必须在报告之前落盘
        #: （报告引用它，而报告只读 `out/`），所以它记不到自己的读者。
        #: 与其让数字含糊，不如把口径写在数字旁边。
        "elapsed_scope": ("到 out/lineage.json 落盘为止的墙钟耗时；"
                          "不含报告渲染与对抗用例"),
        "n_simulations": int(n_simulations),
        "extra": dict(extra or {}),
    }


def _highlights(abl: dict[str, Any], wlsum: dict[str, Any]) -> dict[str, Any]:
    """报告要引用的几个**派生读数**，从四张表里算出来。

    ⚠️ 为什么要有这一层：`report` 的 claim 必须指到「文件里的一个**键**」。
    直接用 `leave_one_out.20`（下标）或 `cells.0` 这种路径，表的顺序一变
    就**静默指错** —— 那个数仍然是一个合理的数，只是量的不是它声称的东西。
    这一层把「哪个机制最值钱」这类判断固化成一个**有名字的键**，
    算它的地方只有这一处。
    """
    levels = [str(p["label"]) for p in abl["matrix"]["pressure"]]
    lo = levels[0]
    hi = levels[-1]
    by = {(str(r["mechanism"]), str(r["pressure_label"])): r
          for r in abl["leave_one_out"]}
    cells = {(str(c["pressure_label"]), str(c["mechanism_mask"])): c
             for c in abl["matrix"]["cells"]}
    on = "1" * len(abl["matrix"]["mechanisms"])
    rd = abl["readings"]
    n_req = int(wlsum["n_requests"]) or 1

    loo_hi = {m: float(by[(m, hi)]["delta_n_completed"])
              for m in abl["matrix"]["mechanisms"] if (m, hi) in by}
    #: 「最值钱」= 在**最高压力档**去掉它之后完成数掉得最多。
    #: 用最高档是因为那里边际价值最大；用 `min` 是因为 Δ 为负表示有益。
    best = min(loo_hi, key=lambda m: loo_hi[m]) if loo_hi else ""
    pol_delta = int(rd["policy_gap_max_delta_completed"])
    return {
        "max_pressure_label": hi,
        "min_pressure_label": lo,
        "most_valuable_mechanism": best,
        "most_valuable_delta_completed": loo_hi.get(best, 0.0),
        "most_valuable_frac_of_requests": abs(loo_hi.get(best, 0.0)) / n_req,
        "policy_max_delta_frac_of_requests": float(pol_delta) / n_req,
        "all_on_completed_at_min_pressure": int(
            cells[(lo, on)]["n_completed"]) if (lo, on) in cells else 0,
        "all_on_completed_at_max_pressure": int(
            cells[(hi, on)]["n_completed"]) if (hi, on) in cells else 0,
        "all_off_completed_at_max_pressure": int(
            cells[(hi, "0" * len(on))]["n_completed"])
        if (hi, "0" * len(on)) in cells else 0,
        "max_prefix_hit_gain": float(rd["max_prefix_hit_gain"]),
        "max_sharing_saving_frac": float(rd["max_sharing_saving_frac"]),
        "n_bad_cells": int(rd["n_bad_cells"]),
        "belady_ref_blocks": int(abl["belady"]["reference_n_blocks"]),
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def run(cfg: dict[str, Any] | None = None,
        progress: Callable[[int, int, dict[str, Any]], None] | None = None
        ) -> dict[str, Any]:
    """跑完整条流水线，落盘 `out/`，返回一份**摘要**（不是全部读数）。"""
    t0 = time.time()

    # 1) 清残留
    removed = emit.prune_out_dir("out", emit.OUT_SUFFIXES)

    # 2) 配置保险丝
    mirror = C.assert_defaults_match_file()
    if mirror:
        raise C.ConfigError("DEFAULTS 与 configs/default.json 不一致：\n  "
                            + "\n  ".join(mirror))
    if cfg is None:
        cfg = C.load_config()
    problems = C.validate(cfg) + C.cross_constraints(cfg)
    if problems:
        raise C.ConfigError("配置不合法：\n  " + "\n  ".join(problems))

    # 3) 请求流
    wl = WL.generate(cfg)
    wlsum = wl.summarize(int(cfg["engine"]["concurrency"]))

    # 4) 扇出 + 收拢
    abl = AB.run_all(cfg, wl, progress=progress)
    #: 「跑了多少次模拟」= 矩阵格数 + 策略对照格数。
    #: ⚠️ Belady 那一组**不算**：它在一条**抽象参考串**上算缺页，
    #: 没有跑事件模拟。把它算进去会让这个读数虚高，
    #: 而虚高的那个数看起来同样合理。
    n_sim = int(abl["matrix"]["n_cells"]) + len(abl["policy"]["rows"])

    # 5) 前沿
    front = PAR.build(abl["matrix"])
    abl["pareto"] = front
    abl["top_by_score"] = PAR.best_by_score(abl["matrix"], top=12)

    # 6) 门槛 / 期望
    ctx = {"cfg": cfg, "wlsum": wlsum, "abl": abl}
    gates = ACC.evaluate(ctx)
    gate_sum = ACC.summarize(gates)
    exps = EXP.evaluate_all(ctx)
    exp_sum = EXP.summarize(exps)

    # 7) 数据类产物
    emit.write_json(ARTIFACTS["config"], cfg)
    emit.write_json(ARTIFACTS["workload"], wlsum)
    emit.write_json(ARTIFACTS["matrix"], abl["matrix"])
    emit.write_csv(ARTIFACTS["matrix_csv"], abl["matrix"]["cells"],
                   AB.MATRIX_COLUMNS)
    emit.write_csv(ARTIFACTS["leave_one_out"], abl["leave_one_out"],
                   AB.DELTA_COLUMNS)
    emit.write_csv(ARTIFACTS["add_one_in"], abl["add_one_in"],
                   AB.DELTA_COLUMNS)
    emit.write_csv(ARTIFACTS["attribution"], abl["attribution"],
                   AB.ATTRIBUTION_COLUMNS)
    emit.write_csv(ARTIFACTS["policy"], abl["policy"]["rows"],
                   AB.POLICY_COLUMNS)
    #: 四张表的 **JSON 镜像**。CSV 是给人/Excel 看的，JSON 是给
    #: `report.build` 回源用的 —— 报告里的每一个数字都必须能指到
    #: 一个**文件里的一个键**，而 CSV 没有键。
    emit.write_json(ARTIFACTS["ablation"], {
        "leave_one_out": abl["leave_one_out"],
        "add_one_in": abl["add_one_in"],
        "attribution": abl["attribution"],
        "policy": abl["policy"],
        "belady": abl["belady"],
        "readings": abl["readings"],
        "highlights": _highlights(abl, wlsum),
    })
    emit.write_json(ARTIFACTS["frontier"], front)
    emit.write_csv(ARTIFACTS["frontier_csv"], PAR.summary_rows(front),
                   PAR.FRONT_COLUMNS)
    emit.write_json(ARTIFACTS["acceptance"],
                    {"gates": gates, **gate_sum})
    emit.write_json(ARTIFACTS["expectations"],
                    {"expectations": exps, **exp_sum})

    # 8) 图
    figures = VIS.render_all(abl, front)

    # 9) 血缘（⚠️ 必须在报告之前落盘 —— 报告要引用它，而报告只读 out/）
    lin = _lineage(cfg, wl, time.time() - t0, n_sim,
                   extra={"n_gates": len(gates),
                          "n_expectations": len(exps),
                          "pruned": removed,
                          #: ⚠️ 用例**名**进血缘，用例**结果**不进 —— 结果在
                          #: `out/invariants.json`，而报告刻意不引用它（破环）。
                          #: 名字是代码常量，不是读数，写在这里不会变成谎话。
                          "invariant_case_names": [c.name for c in INV.CASES],
                          "artifact_case_names": [n for n, *_ in
                                                  INV.ARTIFACT_CASES]})
    emit.write_json(ARTIFACTS["lineage"], lin)

    # 10) 报告（只读 out/）
    claims, sources, report_text = REP.build(cfg)
    emit.write_json(ARTIFACTS["report_claims"], {"claims": claims})
    emit.write_json(ARTIFACTS["report_sources"], sources)
    emit.write_text(ARTIFACTS["report"], report_text)

    # 11) 对抗用例（纯的 + 进程级的）
    inv = INV.self_test()
    art_cases = INV.run_artifact_cases(
        {"cfg": cfg, "wlsum": wlsum, "abl": abl, "out": "out",
         "artifacts": dict(ARTIFACTS),
         "claims": claims, "sources": sources,
         "figures": figures, "report": report_text})
    inv["artifact_cases"] = art_cases
    inv["n_artifact_cases"] = len(art_cases)
    inv["n_artifact_passed"] = sum(1 for c in art_cases if c["passed"])
    inv["ok"] = bool(inv["ok"] and inv["n_artifact_passed"]
                     == len(art_cases))

    # 12) 写用例结果
    emit.write_json(ARTIFACTS["invariants"], inv)

    ok = bool(gate_sum["ok"] and inv["ok"] and not exp_sum["errors"])
    return {
        "ok": ok,
        "elapsed_s": round(time.time() - t0, 1),
        "n_simulations": n_sim,
        "n_cells": int(abl["matrix"]["n_cells"]),
        "n_distinct_metric_vectors": int(
            abl["matrix"]["n_distinct_metric_vectors"]),
        "w_ref": int(abl["matrix"]["w_ref"]),
        "capacity_ladder": [int(p["capacity_pages"])
                            for p in abl["matrix"]["pressure"]],
        "n_front": int(front["n_global_front"]),
        "n_dominated": int(front["n_dominated"]),
        "acceptance": gate_sum,
        "expectations": exp_sum,
        "invariants": {"n_cases": inv["n_cases"],
                       "n_falsifiable": inv["n_falsifiable"],
                       "n_artifact_cases": inv["n_artifact_cases"],
                       "n_artifact_passed": inv["n_artifact_passed"],
                       "ok": inv["ok"]},
        "n_claims": len(claims),
        "artifacts": dict(ARTIFACTS),
        "figures": dict(figures),
        "removed": removed,
    }


def readonly_subcommands() -> tuple[str, ...]:
    """只读子命令（`cli` 与对抗用例共用这一份清单）。

    ⚠️ 只有一处定义。两处各写一份的话，「哪些命令保证不写盘」这句话
    会在某次改动后静默变成假的 —— 而它正是 README 里那张契约表的内容。
    """
    return ("matrix", "loo", "aio", "attribute", "policy", "frontier",
            "gates", "expectations", "invariants", "explain", "list",
            "check")


def all_subcommands() -> tuple[str, ...]:
    return ("run",) + readonly_subcommands()
