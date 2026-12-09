"""Run the paired v0.2 observation overhead experiment on delegated Linux."""

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from miprism.common import atomic_write, json_text
from miprism.config import InstanceConfig
from miprism.hardware import get_hardware
from miprism.protocol.canonical import wire_data
from miprism.storage import open_state
from miprism.suites import manifest_for, resolve

MODES = ("highs:1", "highs:4", "highs:8", "scip:1", "scip:4", "scip:8")
EXTRA_MODELS = ("30n20b8", "binkar10_1", "neos-911970", "rococoC10-001000", "supportcase19")
TARGETS = {"optimal", "gap_limit", "infeasible", "unbounded", "infeasible_or_unbounded"}
LOGGING = {"output_flag", "log_to_console", "display/verblevel"}
LONG_MEDIAN_LIMIT = 1.005
LONG_P90_LIMIT = 1.01
MEASURE_COMMIT = """
import json
import sys
import time
from pathlib import Path

from miprism.__main__ import app
from miprism.storage import State

output = Path(sys.argv.pop(1))
claim, finish = State.claim, State.finish
started, elapsed = {}, {}

def track_claim(self, *args, **kwargs):
    now = time.monotonic_ns()
    entry = claim(self, *args, **kwargs)
    started[entry.run_id] = now
    return entry

def track_finish(self, run, *args, **kwargs):
    finish(self, run, *args, **kwargs)
    now = time.monotonic_ns()
    elapsed[run.run_id] = (now - started.pop(run.run_id)) / 1e9

State.claim = track_claim
State.finish = track_finish
try:
    app()
finally:
    output.write_text(json.dumps(elapsed))
"""


def invoke(cpus, args, log, *, commit_times=None):
    entry = ["-c", MEASURE_COMMIT, str(commit_times)] if commit_times else ["-m", "miprism"]
    command = ["taskset", "-c", ",".join(map(str, cpus)), sys.executable, *entry, *args]
    with log.open("a") as diagnostics:
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=diagnostics, text=True, check=False
        )
    return result.returncode, result.stdout.strip()


def sample_set(source, root):
    case_set = resolve(InstanceConfig(suite="miplib2017-v2", path=str(source)))
    smoke = resolve(InstanceConfig(suite="smoke"))
    selected = set(EXTRA_MODELS) | {case.name for case in manifest_for("quick-v1").instances}
    instances = [*smoke.instances, *(item for item in case_set.instances if item.name in selected)]
    if len(instances) != 20 or any(item.member for item in instances):
        raise ValueError("The paired benchmark requires the extracted local MIPLIB directory")
    data = root / "models"
    data.mkdir(exist_ok=True)
    for item in instances:
        suffix = ".mps.gz" if item.path.name.endswith(".mps.gz") else ".mps"
        link = data / f"{item.name}{suffix}"
        if not link.is_symlink():
            link.symlink_to(item.path)
        elif link.resolve() != item.path:
            raise ValueError(f"Existing paired dataset link differs for {item.name}")
    return data, {item.name: item.sha256 for item in instances}


def observations(folder, cpus, commit_times):
    with open_state(folder, writable=False) as state:
        plan = state.plan()
        snapshot = state.snapshot()
        counters = {
            run_id: json.loads(data)
            for run_id, data in state.connection.execute("SELECT run_id, payload FROM final_work")
        }
        names = {f"sha256:{item.sha256}": item.name for item in plan.instances}
        tasks = {task.task_id: task for task in snapshot.tasks}
        values = {}
        for row in snapshot.runs:
            run = wire_data(row)
            actual = run["actual"]
            if actual["cpu_ids"] and sorted(actual["cpu_ids"]) != sorted(cpus):
                raise ValueError(f"BenchExec reported a different CPU set for {row.run_id}")
            obs = state.observation(row.run_id, verify=False)
            values[names[tasks[row.task_id].instance_id]] = {
                "id": row.run_id,
                "execution": run["execution"],
                "result": run["result"],
                "measurement": run["measurement"],
                "model": run["model_observation"],
                "cpus": actual["cpu_ids"],
                "numa": actual["numa_ids"],
                "active_jobs": actual["active_jobs_at_start"],
                "build_id": snapshot.configurations[0].solver.build_id,
                "parameters": {
                    key: value
                    for key, value in (actual["applied_parameters"] or {}).items()
                    if key not in LOGGING
                },
                "controller_finalized_s": (
                    datetime.fromisoformat(row.finalized_at)
                    - datetime.fromisoformat(row.started_at)
                ).total_seconds(),
                "controller_elapsed_s": commit_times[run["run_id"]],
                "work": counters.get(row.run_id),
                "coverage": obs.coverage,
                "coverage_reason": obs.coverage_reason,
                "stream_records": sum(stream.records for stream in obs.streams),
                "observed_count": sum(stream.observed_count for stream in obs.streams),
                "dropped": sum(stream.dropped_count for stream in obs.streams),
            }
    return values


def quantiles(data):
    if not data:
        return {"n": 0, "median": None, "p90": None}
    data = sorted(data)
    rank = (len(data) - 1) * 0.9
    lo, hi = math.floor(rank), math.ceil(rank)
    return {
        "n": len(data),
        "median": statistics.median(data),
        "p90": data[lo] + (data[hi] - data[lo]) * (rank - lo),
    }


def summarize(pairs, *, comparison="standard"):
    changed, mismatched, path_differences = [], [], []
    long_ratios, cpu_ratios, fast_ms, e2e_ms, peak_mib, solve_ratios = [], [], [], [], [], []
    middle_ratios = []
    total_observed = total_dropped = 0
    timings = {"off": Counter(), "standard": Counter()}
    coverage = Counter()
    for row in pairs:
        off, standard = row["off"], row[comparison]
        for name, attempt in (("off", off), ("standard", standard)):
            timings[name][
                (attempt["result"] or {}).get("status", attempt["execution"]["outcome"])
            ] += 1
        total_observed += standard["observed_count"]
        total_dropped += standard["dropped"]
        coverage[standard["coverage"]] += 1
        fixed = ("parameters", "build_id", "cpus", "numa", "active_jobs")
        if any(off[key] != standard[key] for key in fixed):
            mismatched.append(row)
            continue
        l0 = off["result"] or {}
        l1 = standard["result"] or {}
        on_work, off_work = standard["work"], off["work"]
        different = {}
        if on_work and off_work and on_work["scope"] == off_work["scope"]:
            different = {
                key: {"off": off_work[key], "standard": on_work[key]}
                for key in ("nodes", "lp_iterations")
                if off_work[key] is not None
                and on_work[key] is not None
                and off_work[key] != on_work[key]
            }
            if different:
                path_differences.append(
                    {"instance": row["instance"], "seed": row["seed"], "work": different,
                     "scope": on_work["scope"]}
                )
        if (
            l0.get("native_status") != l1.get("native_status")
            or off["execution"]["outcome"] != standard["execution"]["outcome"]
        ):
            changed.append(
                {
                    "instance": row["instance"],
                    "seed": row["seed"],
                    "off": l0.get("native_status", off["execution"]["outcome"]),
                    "standard": l1.get("native_status", standard["execution"]["outcome"]),
                }
            )
            continue
        if (
            any(v["execution"]["outcome"] != "returned" for v in (off, standard))
            or l0.get("status") not in TARGETS
        ):
            continue
        if l0.get("status") == "optimal":
            a, b = l0["primal_bound"], l1["primal_bound"]
            if a["kind"] == b["kind"] == "finite" and not math.isclose(
                a["value"],
                b["value"],
                rel_tol=1e-8,
                abs_tol=1e-7,
            ):
                changed.append(
                    {"instance": row["instance"], "seed": row["seed"], "objective_mismatch": True}
                )
                continue
        if different:
            continue
        wall0 = off["measurement"]["wall_time_s"]
        wall1 = standard["measurement"]["wall_time_s"]
        if not wall0 or wall1 is None:
            continue
        peak0 = off["measurement"]["peak_memory_bytes"]
        peak1 = standard["measurement"]["peak_memory_bytes"]
        if peak0 is not None and peak1 is not None:
            peak_mib.append((peak1 - peak0) / 1024**2)
        if wall0 < 1:
            fast_ms.append((wall1 - wall0) * 1000)
            e2e_ms.append((standard["controller_elapsed_s"] - off["controller_elapsed_s"]) * 1000)
        elif wall0 < 10:
            middle_ratios.append(wall1 / wall0)
        if wall0 >= 10:
            long_ratios.append(wall1 / wall0)
            cpu0, cpu1 = (entry["measurement"]["cpu_time_s"] for entry in (off, standard))
            if cpu0 and cpu1 is not None:
                cpu_ratios.append(cpu1 / cpu0)
            solve0, solve1 = l0.get("solver_runtime_s"), l1.get("solver_runtime_s")
            if solve0 and solve1 is not None:
                solve_ratios.append(solve1 / solve0)

    long_wall, fast, end_to_end = quantiles(long_ratios), quantiles(fast_ms), quantiles(e2e_ms)
    return {
        "pairs": len(pairs),
        "statuses": timings,
        "changed": changed,
        "path_differences": path_differences,
        "noncomparable_constraints": len(mismatched),
        "coverage": coverage,
        "observations": total_observed,
        "dropped": total_dropped,
        "eligible_wall_ratio_off_1s_to_10s": quantiles(middle_ratios),
        "eligible_wall_ratio_off_10s_or_more": long_wall,
        "eligible_absolute_wall_change_off_10s_or_more": quantiles(
            [abs(ratio - 1) for ratio in long_ratios]
        ),
        "eligible_cpu_ratio": quantiles(cpu_ratios),
        "eligible_native_solve_ratio": quantiles(solve_ratios),
        "eligible_fast_worker_overhead_ms_off_under_1s": fast,
        "eligible_fast_controller_overhead_ms_off_under_1s": end_to_end,
        "eligible_peak_memory_extra_mib": quantiles(peak_mib),
        "long_gate": bool(
            long_wall["n"]
            and long_wall["median"] <= LONG_MEDIAN_LIMIT
            and long_wall["p90"] <= LONG_P90_LIMIT
        ),
        "fast_gate": bool(end_to_end["n"] and end_to_end["median"] <= 50),
    }


def run_mode(root, data, solver, threads, cpus, seeds, seconds, *, repeat_off=False):
    folder = root / f"{solver}-{threads}"
    folder.mkdir(exist_ok=True)
    rng = random.Random(f"miprism-observation-v1/{solver}/{threads}")
    seed_order = list(seeds)
    rng.shuffle(seed_order)
    first_standard = rng.choice((True, False))
    pairs, experiments, durations = [], {}, {}
    for index, seed in enumerate(seed_order):
        order = ("standard", "off") if first_standard == (index % 2 == 0) else ("off", "standard")
        if repeat_off:
            order = ("off_control", *order) if index % 2 else (*order, "off_control")
        results = {}
        for profile in order:
            started = time.monotonic()
            timing = folder / f"seed-{seed}-{profile}-commit-times.json"
            status, text = invoke(
                cpus,
                [
                    "run",
                    "--instances",
                    str(data),
                    "--suite-name",
                    "Observation overhead pair",
                    "--solver",
                    solver,
                    "--threads",
                    str(threads),
                    "--seed",
                    str(seed),
                    "--time-limit",
                    str(seconds),
                    "--memory-limit",
                    "4GiB",
                    "--jobs",
                    "1",
                    "--observe",
                    "standard-v1" if profile == "standard" else "off",
                    "--no-tui",
                    "--runs-dir",
                    str(folder / "runs"),
                ],
                folder / "progress.log",
                commit_times=timing,
            )
            if status not in (0, 1) or not text or not Path(text).is_dir():
                raise RuntimeError(
                    f"{solver}:{threads} seed {seed} {profile} failed to commit an experiment"
                )
            durations[f"{seed}/{profile}"] = time.monotonic() - started
            experiments[f"{seed}/{profile}"] = text
            results[profile] = observations(Path(text), cpus, json.loads(timing.read_bytes()))
        if any(values.keys() != results["off"].keys() for values in results.values()):
            raise ValueError("The sets of committed paired attempts differ")
        pairs.extend(
            {
                "seed": seed,
                "order": list(order),
                "instance": key,
                **{profile: values[key] for profile, values in results.items()},
            }
            for key in sorted(results["off"])
        )
        report = {
            "solver": solver,
            "threads": threads,
            "cpus": list(cpus),
            "time_limit_s": seconds,
            "controller_clock": "monotonic_before_claim_through_sqlite_commit",
            "experiments": experiments,
            "session_elapsed_s": durations,
            "statistics": summarize(pairs),
            "pairs": pairs,
        }
        if repeat_off:
            report["off_control_statistics"] = summarize(pairs, comparison="off_control")
        atomic_write(folder / "report.json", json_text(report))
        print(f"{solver}:{threads} completed seed {seed} ({len(pairs)} pairs)", flush=True)
    pack_exit, package = invoke(
        cpus,
        ["pack", experiments[f"{seed_order[-1]}/standard"], "--profile", "private", "--no-tui"],
        folder / "progress.log",
    )
    if pack_exit == 0:
        package_path = Path(package.splitlines()[0])
        report["last_standard_package_bytes"] = sum(
            file.stat().st_size for file in package_path.rglob("*") if file.is_file()
        )
        report["last_standard_package"] = package
        atomic_write(folder / "report.json", json_text(report))
    return report["statistics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--suite-path", type=Path)
    source.add_argument("--instances", type=Path, help="Override the standard 20-model workload")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--exclude-cpus", default="")
    parser.add_argument("--repeat-off", action="store_true", help="Measure repeatability with a second off attempt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--seconds", type=int, default=15)
    options = parser.parse_args()
    if (
        len(set(options.seeds)) < 3
        or len(options.seeds) != len(set(options.seeds))
        or options.seconds < 10
    ):
        parser.error(
            "Use at least three unique seeds and a wall comparison horizon of at least ten seconds."
        )
    root = options.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    hardware = get_hardware()
    available = {cpu.id for cpu in hardware.physical} - {
        int(cpu) for cpu in options.exclude_cpus.split(",") if cpu
    }
    modes = []
    selected = [mode for mode in MODES if mode in options.modes]
    for mode in sorted(selected, key=lambda mode: -int(mode.split(":")[1])):
        solver, threads = mode.split(":")
        threads = int(threads)
        cpus, numa = hardware.select(available, threads)
        if not cpus:
            raise ValueError(f"Not enough disjoint physical cores for {mode}")
        available.difference_update(cpus)
        modes.append((solver, threads, cpus, numa))
    if options.instances:
        data = options.instances.resolve()
        case_set = resolve(InstanceConfig(path=str(data)))
        manifest = {item.name: item.sha256 for item in case_set.instances}
    else:
        data, manifest = sample_set(options.suite_path, root)
    code, feature_report = invoke(
        modes[0][2],
        ["features", "--instances", str(data), "--json", "--no-tui"],
        root / "features.log",
    )
    if code not in (0, 1) or not feature_report:
        raise RuntimeError("Could not prepare the independent L1 cache for the paired experiment")
    atomic_write(root / "features.json", feature_report)
    atomic_write(
        root / "design.json",
        json_text(
            {
                "cpu": hardware.model,
                "time_limit_s": options.seconds,
                "memory_limit_bytes": 4 * 1024**3,
                "seeds": options.seeds,
                "repeat_off": options.repeat_off,
                "instances": manifest,
                "modes": [
                    {"solver": solver, "threads": threads, "cpus": cpus, "numa": numa}
                    for solver, threads, cpus, numa in modes
                ],
            }
        ),
    )
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        results = {
            f"{solver}:{threads}": pool.submit(
                run_mode, root, data, solver, threads, cpus, options.seeds, options.seconds,
                repeat_off=options.repeat_off,
            )
            for solver, threads, cpus, _ in modes
        }
        summary = {mode: result.result() for mode, result in results.items()}
    atomic_write(root / "summary.json", json_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
