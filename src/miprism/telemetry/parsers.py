"""Parsers for the tested HiGHS 1.16 and SCIP 10 display formats."""

import math
import re
from dataclasses import dataclass, field

from miprism.protocol.models import SAFE_INT, Number, SpecialNumber
from miprism.protocol.observability import PhaseSummary, Statistics

REAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
HIGHS_DIMENSIONS = re.compile(r"^\s*(\d+) rows, (\d+) cols, (\d+) nonzeros")
HIGHS_ORIGINAL = re.compile(r"^MIP(?: [^;]*)? has (\d+) rows?; (\d+) cols?; (\d+) nonzeros?")
HIGHS_REDUCTIONS = re.compile(
    r"^Presolve reductions: rows (\d+)\([+-]\d+\); columns (\d+)\([+-]\d+\); nonzeros (\d+)\([+-]\d+\)(?:\s+-\s+(.*))?"
)
HIGHS_HEADER = (
    "Src",
    "Proc.",
    "InQueue",
    "Leaves",
    "Expl.",
    "BestBound",
    "BestSol",
    "Gap",
    "Cuts",
    "InLp",
    "Confl.",
    "LpIters",
    "Time",
)
SCIP_PRESOLVE = re.compile(r"^presolving \((\d+) rounds?:")
SCIP_SIZE = re.compile(r"^presolved problem has (\d+) variables .* and (\d+) constraints")
SCIP_TIME = re.compile(r"^Presolving Time:\s*(" + REAL + ")", re.I)
SUFFIX_COUNT = re.compile(r"^(" + REAL + r")([kKmMgG])?$", re.I)


def bound(value: str):
    token = value.strip().lower()
    if token in {"inf", "+inf", "infinity", "+infinity"}:
        return SpecialNumber(kind="pos_inf")
    if token in {"-inf", "-infinity"}:
        return SpecialNumber(kind="neg_inf")
    if not re.fullmatch(REAL, token):
        return None
    number = float(token)
    return Number(kind="finite", value=number) if math.isfinite(number) else None


def gap(value: str):
    if value.endswith("%"):
        applied = bound(value[:-1])
        if isinstance(applied, Number) and applied.value >= 0:
            return Number(kind="finite", value=applied.value / 100)
    if value.lower() == "inf":
        return SpecialNumber(kind="pos_inf")
    return None


def count(value: str) -> int | None:
    match = SUFFIX_COUNT.fullmatch(value.strip())
    if match is None:
        return None
    number, suffix = match.groups()
    number = float(number) * {"k": 1e3, "m": 1e6, "g": 1e9, "": 1}[(suffix or "").lower()]
    return int(number) if number.is_integer() and 0 <= number <= SAFE_INT else None


def seconds(value: str) -> float | None:
    match = re.search(r"(" + REAL + r")s$", value.strip(), re.I)
    if match:
        number = float(match[1])
        if math.isfinite(number) and number >= 0:
            return number
    return None


@dataclass
class Display:
    solver: str
    concurrent: bool = False
    table: tuple[str, ...] = ()
    original: tuple[int, ...] = ()
    read_before: tuple[int | None, ...] = ()
    after: tuple[int | None, ...] = ()
    epoch: int = 0
    start: int | None = None
    end: int | None = None
    duration: float | None = None
    status: str | None = None
    rounds: int | None = None
    final: dict = field(default_factory=dict)
    phases: list[PhaseSummary] = field(default_factory=list)
    terminal_report: bool = False
    display_finished: bool = False
    root_start: int | None = None
    root_end: int | None = None
    search_start: int | None = None
    display_end: int | None = None
    recognized: int = 0
    unrecognized_rows: int = 0

    @property
    def source(self):
        return "scip.concurrent_log" if self.concurrent else f"{self.solver}.log"

    def keep_presolve(self):
        if not (self.start is not None or self.duration is not None or self.after or self.status):
            return
        metrics = {}
        for designation, sizes in (
            ("before", self.original or self.read_before),
            ("after", self.after),
        ):
            for key, value in zip(("rows", "cols", "nnz"), sizes):
                if value is not None:
                    metrics[f"presolve.{key}_{designation}"] = value
        if self.rounds is not None:
            metrics["presolve.rounds"] = self.rounds
        if self.status is not None:
            metrics["presolve.status"] = self.status
        if self.solver == "highs":
            for key in ("rows", "cols", "nnz"):
                before, after = (
                    metrics.get(f"presolve.{key}_before"),
                    metrics.get(f"presolve.{key}_after"),
                )
                if before and after is not None:
                    metrics[f"presolve.{key}_eliminated_fraction"] = (before - after) / before
        self.phases.append(
            PhaseSummary(
                phase="presolve",
                epoch=self.epoch,
                scope="global",
                source=f"{self.solver}.log",
                start_elapsed_ns=self.start,
                end_elapsed_ns=self.end,
                duration_s=self.duration,
                boundary_quality="log_parsed",
                metrics=metrics,
            )
        )
        self.start = self.end = self.duration = self.status = self.rounds = None
        self.after = ()

    def keep_highs_solve(self):
        for phase, start, end in (
            ("root", self.root_start, self.root_end or self.display_end),
            ("search", self.search_start, self.display_end),
        ):
            if start is not None:
                self.phases.append(
                    PhaseSummary(
                        phase=phase,
                        epoch=self.epoch,
                        scope="global",
                        source="highs.log",
                        start_elapsed_ns=start,
                        end_elapsed_ns=end,
                        boundary_quality="inferred",
                    )
                )
        self.root_start = self.root_end = self.search_start = self.display_end = None

    def ingest_highs(self, line: str, timestamp: int):
        stripped = line.strip()
        if match := HIGHS_ORIGINAL.match(line):
            self.original = tuple(map(int, match.groups()))
        elif stripped.startswith("Presolving model"):
            if self.start is not None:
                self.keep_presolve()
            self.start = timestamp
        elif stripped.startswith("Presolve: "):
            status = stripped.removeprefix("Presolve: ").lower()
            for text, code in (
                ("primal infeasible or unbounded", "infeasible_or_unbounded"),
                ("infeasible", "infeasible"),
                ("unbounded", "unbounded"),
                ("optimal", "solved"),
            ):
                if status == text:
                    self.status = code
                    self.end = timestamp
                    break
        elif match := HIGHS_REDUCTIONS.match(line):
            self.after = tuple(map(int, match.groups()[:3]))
            self.end = timestamp
            name = (match[4] or "").lower()
            self.status = next(
                (
                    status
                    for key, status in (
                        ("optimal", "solved"),
                        ("infeasible", "infeasible"),
                        ("unbounded", "unbounded"),
                        ("not reduced", "unchanged"),
                        ("reduced", "reduced"),
                        ("empty", "solved"),
                    )
                    if key in name
                ),
                "unknown",
            )
        elif self.start is not None and not self.after and (match := HIGHS_DIMENSIONS.match(line)):
            self.after = tuple(map(int, match.groups()))
        elif "restarting" in line.lower() and re.search(
            r"inactive integer columns, restarting|suboptimal.*restarting", line, re.I
        ):
            self.keep_presolve()
            self.display_end = timestamp
            self.keep_highs_solve()
            self.epoch += 1
            self.root_start = timestamp
            return "restart", None, {}
        elif stripped.startswith("Solving MIP model with:"):
            self.root_start = timestamp
        elif stripped == "Solving report":
            self.display_end = timestamp
            self.terminal_report = True
            self.display_finished = True
            self.table = ()
        elif self.terminal_report:
            if match := re.match(r"^(" + REAL + r")\s+\(Presolve\)", stripped, re.I):
                self.duration = float(match[1])
            if match := re.match(r"^(Nodes|LP iterations)\s+(\d+)$", stripped):
                key = "work.nodes_processed" if match[1] == "Nodes" else "work.lp_iterations"
                if (value := count(match[2])) is not None:
                    self.final[key] = value
        elif tuple(stripped.replace("|", " ").split()) == HIGHS_HEADER:
            self.table = HIGHS_HEADER[1:]
        elif stripped.startswith("Src") and "BestBound" in stripped:
            self.table = ()
            self.unrecognized_rows += 1
        elif self.table and stripped:
            fields = stripped.split()
            if len(fields) == len(self.table) + 1 and re.fullmatch("[a-zA-Z]", fields[0]):
                fields = fields[1:]
            if len(fields) != len(self.table) or seconds(fields[-1]) is None:
                return
            values = dict(zip(self.table, fields))
            metrics = {}
            for col, key in (
                ("Proc.", "work.nodes_processed"),
                ("InQueue", "work.nodes_open"),
                ("Cuts", "highs.work.cuts_in_pool"),
                ("InLp", "highs.work.active_cuts"),
                ("Confl.", "highs.work.conflicts"),
                ("LpIters", "work.lp_iterations"),
            ):
                if (value := count(values[col])) is not None:
                    metrics[key] = value
            for col, key, parse in (
                ("BestBound", "bound.dual", bound),
                ("BestSol", "bound.primal", bound),
                ("Gap", "gap.native", gap),
            ):
                if (value := parse(values[col])) is not None:
                    metrics[key] = value
            processed = metrics.get("work.nodes_processed")
            if self.root_start is not None and processed is not None:
                if self.root_end is None and processed >= 1:
                    self.root_end = timestamp
                if self.search_start is None and processed > 1:
                    self.search_start = timestamp
            if metrics:
                return "progress", seconds(values["Time"]), metrics

    def ingest_scip(self, line: str, timestamp: int):
        stripped = line.strip()
        if stripped == "presolving:":
            if self.start is not None:
                self.keep_presolve()
                self.epoch += 1
            self.start = timestamp
            return
        if match := SCIP_PRESOLVE.match(stripped):
            self.rounds = int(match[1])
            return
        if match := SCIP_SIZE.match(stripped):
            self.after = (int(match[2]), int(match[1]))
            return
        if match := SCIP_TIME.match(stripped):
            self.duration = float(match[1])
            self.end = timestamp
            return
        if stripped.startswith("presolving solved problem"):
            self.status = "solved"
        elif stripped == "presolving detected infeasibility":
            self.status = "infeasible"
        elif stripped == "presolving detected unboundedness":
            self.status = "unbounded"
        if stripped.startswith("SCIP Status"):
            self.table = ()
            self.terminal_report = True
            self.display_finished = True
            return
        if stripped.startswith("restart") or "restarting after" in stripped:
            self.epoch += 1
            return "restart", None, {}
        if "|" not in line:
            return
        fields = tuple(column.strip() for column in line.split("|"))
        if fields[0] == "time" and {"dualbound", "primalbound", "gap"} <= set(fields):
            is_concurrent = not any(name in fields for name in ("node", "left", "LP iter"))
            if self.concurrent == is_concurrent:
                self.table = fields
            else:
                self.table = ()
            return
        if (
            not self.table
            or len(fields) != len(self.table)
            or (clock := seconds(fields[0])) is None
        ):
            return
        values = dict(zip(self.table, fields))
        metrics = {}
        names = (
            ("dualbound", "bound.dual"),
            ("primalbound", "bound.primal"),
            ("gap", "gap.native"),
        )
        for col, key in names:
            parse = gap if col == "gap" else bound
            if (value := parse(values[col])) is not None:
                metrics[key] = value
        if not self.concurrent:
            for col, key in (
                ("node", "work.nodes_processed"),
                ("left", "work.nodes_open"),
                ("LP iter", "work.lp_iterations"),
                ("cuts", "work.cuts_applied"),
                ("depth", "tree.depth"),
            ):
                if col in values and (value := count(values[col])) is not None:
                    metrics[key] = value
        if metrics:
            marker = fields[0].lstrip()[:1]
            return (
                ("incumbent" if marker in {"*", "$"} and "bound.primal" in metrics else "progress"),
                clock,
                metrics,
            )

    def feed(self, line: str, timestamp: int):
        method = self.ingest_highs if self.solver == "highs" else self.ingest_scip
        if event := method(line, timestamp):
            self.recognized += 1
            return event
        return None

    def finish(self):
        self.keep_presolve()
        if self.solver == "highs":
            self.keep_highs_solve()
        return self.phases, [
            Statistics(source=self.source, scope="global", metrics=self.final)
        ] if self.final else []
