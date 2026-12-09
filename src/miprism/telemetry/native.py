"""Stage-safe native observations and isolated mode probes."""

import ctypes
import math
import os
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from random import Random

from miprism.common import atomic_write, distribution_build, json_text
from miprism.protocol.models import SAFE_INT
from miprism.protocol.observability import INTERVAL_NS, Capability, PhaseSummary, Statistics
from miprism.solvers import Highs, Scip, extended, finite
from miprism.telemetry.parsers import Display


def safe_count(value):
    value = int(value)
    return value if 0 <= value <= SAFE_INT else None


def maybe_counts(values):
    return {key: count for key, value in values.items() if (count := safe_count(value)) is not None}


def native_build(adapter):
    if isinstance(adapter, Highs):
        return distribution_build("highspy", adapter.model.githash())
    return distribution_build("pyscipopt", adapter.version)


class Observer:
    def __init__(self, adapter, sink, threads):
        self.adapter = adapter
        self.sink = sink
        self.threads = threads
        self.result = []
        self.phases = []
        self.failed = False
        self.previous_dual = None
        self.epoch = 0
        self.phase = "unknown"
        self.phase_start = None
        self.span_id = 1024
        self.lp_started = False
        self.infinity = None
        self.presolve = None
        self.last_work_sample_ns = -INTERVAL_NS

    def warn(self):
        self.failed = True
        self.sink.emit(
            "phases", "observation_warning", "worker", "global", warning="callback_failed"
        )

    def safe(self, action):
        def handler(event):
            if not self.failed:
                try:
                    action(event)
                except Exception:
                    self.warn()

        return handler

    def attach(self):
        try:
            model = self.adapter.model
            if isinstance(self.adapter, Highs):
                self.infinity = model.getInfinity()
                model.cbMipLogging.subscribe(self.safe(self.highs_progress))
                model.cbMipImprovingSolution.subscribe(self.safe(self.highs_incumbent))
            elif self.threads == 1:
                self.infinity = model.infinity()
                self.attach_scip()
        except Exception:
            self.warn()

    def highs_sample(self, event, event_kind):
        data = event.data_out
        metrics = {
            "bound.primal": extended(data.mip_primal_bound, self.infinity).model_dump(),
            "bound.dual": extended(data.mip_dual_bound, self.infinity).model_dump(),
            "gap.native": extended(data.mip_gap, self.infinity, gap=True).model_dump(),
            **maybe_counts({"work.nodes_processed": data.mip_node_count}),
        }
        if (
            event_kind == "progress"
            and self.previous_dual is not None
            and self.previous_dual != data.mip_dual_bound
        ):
            event_kind = "dual_bound"
        self.previous_dual = data.mip_dual_bound
        self.sink.emit(
            "progress",
            event_kind,
            "highs.mip_callback",
            "global",
            metrics=metrics,
            solver_elapsed_s=finite(data.running_time),
        )

    def highs_progress(self, event):
        if self.sink.wants_progress():
            self.highs_sample(event, "progress")

    def highs_incumbent(self, event):
        self.highs_sample(event, "incumbent")

    def attach_scip(self):
        from pyscipopt import SCIP_EVENTTYPE as EventType
        from pyscipopt import SCIP_STAGE, Eventhdlr

        observer = self
        self.scip_kinds, self.scip_stages = EventType, SCIP_STAGE

        class Handler(Eventhdlr):
            kinds = (
                EventType.BESTSOLFOUND,
                EventType.DUALBOUNDIMPROVED,
                EventType.PRESOLVEROUND,
                EventType.FIRSTLPSOLVED,
                EventType.LPSOLVED,
                EventType.NODEFOCUSED,
                EventType.NODESOLVED,
            )

            def eventinit(self):
                for kind in self.kinds:
                    self.model.catchEvent(kind, self)

            def eventexit(self):
                for kind in self.kinds:
                    self.model.dropEvent(kind, self)

            def eventexec(self, event):
                if not observer.failed:
                    try:
                        observer.scip_event(event.getType())
                    except Exception:
                        observer.warn()

        self.adapter.model.includeEventhdlr(
            Handler(), "miprism_observe", "read-only MILP observations"
        )

    def enter(self, phase, now):
        if self.phase == phase:
            return
        if self.phase != "unknown":
            self.sink.emit(
                "phases",
                "phase_end",
                "scip.event",
                "global",
                phase=self.phase,
                epoch=self.epoch,
                span_id=self.span_id,
                elapsed_ns=now,
            )
            self.phases.append(
                PhaseSummary(
                    phase=self.phase,
                    epoch=self.epoch,
                    span_id=self.span_id,
                    scope="global",
                    source="scip.event",
                    start_elapsed_ns=self.phase_start,
                    end_elapsed_ns=now,
                    boundary_quality="observed_event",
                )
            )
        self.phase, self.phase_start = phase, now
        if phase != "unknown":
            self.span_id += 1
            self.sink.emit(
                "phases",
                "phase_begin",
                "scip.event",
                "global",
                phase=phase,
                epoch=self.epoch,
                span_id=self.span_id,
                elapsed_ns=now,
            )

    def scip_event(self, kind):
        E, Stage = self.scip_kinds, self.scip_stages
        important = kind & (E.BESTSOLFOUND | E.DUALBOUNDIMPROVED | E.PRESOLVEROUND)
        if self.phase == "search" and not important and not self.sink.wants_progress():
            return
        model = self.adapter.model
        stage = model.getStage()
        if stage == Stage.PRESOLVING and kind & E.PRESOLVEROUND:
            now = self.sink.elapsed()
            self.enter("presolve", now)
            self.presolve = maybe_counts(
                {
                    "presolve.rows_after": model.getNConss(transformed=True),
                    "presolve.cols_after": model.getNVars(transformed=True),
                }
            )
            return
        if stage != Stage.SOLVING:
            return
        # Do not call solving-stage getters from PRESOLVING or an uninitialized LP.
        if kind & E.NODEFOCUSED:
            epoch = max(0, model.getNRuns() - 1)
            depth = model.getDepth()
            now = self.sink.elapsed()
            if epoch > self.epoch:
                self.enter("unknown", now)
                self.epoch, self.lp_started = epoch, False
                self.sink.emit("phases", "restart", "scip.event", "global", epoch=epoch)
            if depth == 0:
                self.enter("root", now)
            elif depth > 0:
                self.enter("search", now)
        if kind & E.FIRSTLPSOLVED and not self.lp_started and model.getDepth() == 0:
            self.lp_started = True
            now = self.sink.elapsed()
            self.enter("root", now)
            # This is the transformed LP objective, not an original-space bound.
            metrics = {
                "scip.root.initial_lp_objective": extended(
                    model.getLPObjVal(), self.infinity
                ).model_dump(),
                **maybe_counts(
                    {
                        "root.initial_lp_iterations": model.getNLPIterations(),
                        "root.fractional_candidates": model.getNLPBranchCands(),
                    }
                ),
            }
            if self.phase_start is not None:
                metrics["root.initial_lp_time_s"] = (now - self.phase_start) / 1e9
            self.phases.append(
                PhaseSummary.model_validate(
                    {
                        "phase": "root",
                        "epoch": self.epoch,
                        "source": "scip.event",
                        "scope": "global",
                        "start_elapsed_ns": now,
                        "end_elapsed_ns": now,
                        "boundary_quality": "observed_event",
                        "metrics": metrics,
                    }
                )
            )
        if kind & E.NODESOLVED and self.phase == "root" and model.getDepth() == 0:
            self.phases.append(
                PhaseSummary(
                    phase="root",
                    epoch=self.epoch,
                    scope="global",
                    source="scip.event",
                    boundary_quality="native_summary",
                    metrics=maybe_counts(
                        {
                            "root.lp_count": model.getNLPs(),
                            "root.cuts_applied": model.getNCutsApplied(),
                        }
                    ),
                )
            )
        if kind & E.BESTSOLFOUND:
            classification = "incumbent"
        elif kind & E.DUALBOUNDIMPROVED:
            classification = "dual_bound"
        elif self.sink.wants_progress():
            classification = "progress"
        else:
            return
        bounds = (model.getPrimalbound(), model.getDualbound(), model.getGap())
        if classification in {"incumbent", "dual_bound"}:
            field = f"last_{classification}"
            value = bounds[0 if classification == "incumbent" else 1]
            if getattr(self, field, None) == value:
                return
            setattr(self, field, value)
        now = self.sink.elapsed()
        metrics = {
            "bound.primal": extended(bounds[0], self.infinity).model_dump(),
            "bound.dual": extended(bounds[1], self.infinity).model_dump(),
            "gap.native": extended(bounds[2], self.infinity, gap=True).model_dump(),
        }
        if classification == "progress" or now - self.last_work_sample_ns >= INTERVAL_NS:
            metrics.update(
                maybe_counts(
                    {
                        "work.nodes_processed": model.getNTotalNodes(),
                        "work.nodes_open": model.getNNodesLeft(),
                        "work.lp_iterations": model.getNLPIterations(),
                        "work.solutions_found": model.getNSolsFound(),
                        "work.cuts_applied": model.getNCutsApplied(),
                        "tree.depth": model.getDepth(),
                    }
                )
            )
            self.last_work_sample_ns = now
        self.sink.emit(
            "progress",
            classification,
            "scip.event",
            "global",
            metrics=metrics,
            phase=self.phase,
            epoch=self.epoch,
            solver_elapsed_s=finite(model.getSolvingTime()),
            elapsed_ns=now,
        )

    def finish(self, path: Path):
        try:
            self.enter("unknown", self.sink.elapsed())
            model = self.adapter.model
            if isinstance(self.adapter, Highs):
                info = model.getInfo()
                if info.valid:
                    self.result.append(
                        Statistics(
                            source="highs.final",
                            scope="global",
                            metrics=maybe_counts({"work.nodes_processed": info.mip_node_count}),
                        )
                    )
            else:
                from pyscipopt import SCIP_STAGE as Stage

                if model.getStage() == Stage.SOLVED:
                    if self.presolve is not None:
                        self.phases.append(
                            PhaseSummary(
                                phase="presolve",
                                epoch=0,
                                scope="global",
                                source="scip.event",
                                boundary_quality="native_summary",
                                metrics=self.presolve,
                                duration_s=finite(model.getPresolvingTime()),
                            )
                        )
                    scope = "global" if self.threads == 1 else "solver_local"
                    self.result.append(
                        Statistics(
                            source="scip.final",
                            scope=scope,
                            metrics=maybe_counts(
                                {
                                    "scip.work.total_nodes": model.getNTotalNodes(),
                                    "scip.work.current_nodes": model.getNNodes(),
                                    "scip.work.lps": model.getNLPs(),
                                    "work.lp_iterations": model.getNLPIterations(),
                                    "work.solutions_found": model.getNSolsFound(),
                                    "scip.work.best_solutions_found": model.getNBestSolsFound(),
                                    "work.cuts_applied": model.getNCutsApplied(),
                                }
                            ),
                        )
                    )
                    if self.threads == 1 and self.lp_started:
                        self.phases.append(
                            PhaseSummary.model_validate(
                                {
                                    "phase": "root",
                                    "epoch": self.epoch,
                                    "source": "scip.event",
                                    "scope": "global",
                                    "boundary_quality": "native_summary",
                                    "metrics": {
                                        "root.final_dual_bound": extended(
                                            model.getDualboundRoot(), self.infinity
                                        ).model_dump()
                                    },
                                }
                            )
                        )
                    write_scip_statistics(model, path)
        except Exception:
            self.warn()
        try:
            atomic_write(
                path / "native-statistics.json",
                json_text(
                    {
                        "phases": [row.model_dump(mode="json") for row in self.phases[:1024]],
                        "statistics": [row.model_dump(mode="json") for row in self.result],
                        "observer_failed": self.failed,
                    },
                    compact=True,
                ),
                durable=False,
            )
        except OSError:
            self.warn()


def write_scip_statistics(model, path):
    import stat

    destination = path / "statistics.pipe"
    try:
        mode = destination.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISFIFO(mode):
        model.writeStatisticsJson(str(destination))


class ProbeSink:
    def __init__(self):
        self.rows = []

    def wants_progress(self):
        return True

    def elapsed(self):
        return 0

    def emit(self, stream, event, source, scope, *, metrics=None, **_):
        if stream == "progress" and metrics and len(self.rows) < 8192:
            self.rows.append(metrics)


@contextmanager
def native_output(file):
    descriptor = os.dup(1)
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    try:
        os.dup2(file.fileno(), 1)
        yield
    finally:
        libc.fflush(None)
        os.dup2(descriptor, 1)
        os.close(descriptor)


def try_mode(adapter, name, threads):
    rng = Random(44)
    size = 80
    weights = [1 + rng.randrange(9) for _ in range(size)]
    edges = [(a, b) for a in range(size) for b in range(a + 1, size) if rng.random() < 0.16]
    sink = ProbeSink()
    observer = Observer(adapter, sink, threads)
    model = adapter.model
    with tempfile.TemporaryFile() as log, native_output(log):
        if name == "highs":
            adapter.configure(
                {
                    "threads": threads,
                    "parallel": "on" if threads > 1 else "off",
                    "time_limit": 1.0,
                    "output_flag": True,
                    "log_to_console": True,
                }
            )
            columns = [model.addBinary(obj=weight) for weight in weights]
            for a, b in edges:
                model.addConstr(columns[a] + columns[b] <= 1)
            model.changeObjectiveOffset(19)
            model.setMaximize()
            observer.attach()
        else:
            from pyscipopt import SCIP_PARAMSETTING as Settings
            from pyscipopt import quicksum

            adapter.configure(
                {
                    "parallel/minnthreads": threads,
                    "parallel/maxnthreads": threads,
                    "limits/time": 1.25,
                    "display/verblevel": 4,
                }
            )
            model.setPresolve(Settings.OFF)
            model.setSeparating(Settings.OFF)
            model.setHeuristics(Settings.OFF)
            columns = [model.addVar(vtype="B") for _ in weights]
            for a, b in edges:
                model.addCons(columns[a] + columns[b] <= 1)
            model.setObjective(quicksum(w * x for w, x in zip(weights, columns)), "maximize")
            model.addObjoffset(19)
            observer.attach()
        result = adapter.solve(threads)
        libc = ctypes.CDLL(None)
        libc.fflush(None)
        log.seek(0)
        native_display = log.read(512 * 1024).decode(errors="replace")
    if observer.failed or result.status not in {"optimal", "time_limit", "gap_limit"}:
        return False, False, False
    parsed = Display(name, concurrent=name == "scip" and threads > 1)
    logged = [
        row[2]
        for i, line in enumerate(native_display.splitlines())
        if (row := parsed.feed(line, i)) and row[2]
    ]
    observations = logged if name == "scip" and threads > 1 else sink.rows

    def finite_pair(row):
        values = []
        for key in ("bound.primal", "bound.dual"):
            value = row.get(key)
            if value is None:
                return None
            value = value if isinstance(value, dict) else value.model_dump()
            if value["kind"] != "finite":
                return None
            values.append(value["value"])
        return tuple(values)

    pairs = [pair for row in observations if (pair := finite_pair(row)) is not None]
    reference = result.primal_bound.value if result.primal_bound.kind == "finite" else None
    # The fixture is a maximizing weighted independent-set MILP with an offset of
    # 19. The observer's best finite incumbent and reported bounds must be in that space.
    covered = bool(pairs) and all(p <= d + 0.01 for p, d in pairs)
    if reference is not None:
        covered &= all(p <= reference + 0.01 and d >= reference - 0.01 for p, d in pairs)
        if result.status == "optimal":
            covered &= math.isclose(reference, 135, abs_tol=0.01)
    return (
        covered,
        any("work.lp_iterations" in row for row in logged),
        any("work.nodes_open" in row for row in logged),
    )


def check_capability(name, threads, observe):
    adapter = Highs() if name == "highs" else Scip()
    binding = "highspy" if name == "highs" else "pyscipopt"
    mode = "serial" if threads == 1 else ("parallel" if name == "highs" else "concurrent")
    covered, log_lp, log_open = False, False, False
    if observe:
        try:
            covered, log_lp, log_open = try_mode(adapter, name, threads)
        except Exception:
            covered = False
        finally:
            if name == "highs":
                adapter.api.Highs.resetGlobalScheduler(True)
    native = observe and not (name == "scip" and threads > 1)
    scip_native = native and name == "scip"
    return Capability(
        solver=name,
        solver_version=adapter.version,
        binding=binding,
        binding_version=version(binding),
        build_id=native_build(adapter),
        threads=threads,
        mode=mode,
        adapter=f"{name}-observe-v1",
        progress_global_bounds=("native_event" if native else "native_log")
        if covered
        else "not_supported",
        nodes_processed="native_api" if native else "not_supported",
        nodes_open="native_api" if scip_native else "native_log" if log_open else "not_supported",
        lp_iterations="native_api" if scip_native else "native_log" if log_lp else "not_supported",
        presolve_summary=("native_api_and_log" if scip_native else "native_log")
        if observe
        else "not_supported",
        root_summary="native_event_and_log"
        if scip_native
        else "native_log"
        if observe and name == "highs"
        else "not_supported",
        probe_status=("passed" if covered else "failed") if observe else "not_collected",
    )
