import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    ProgressBar,
    Select,
    SelectionList,
    Static,
)

from miprism.common import Cancelled, MiprismError
from miprism.config import (
    DEFAULT_GAP,
    DEFAULT_MEMORY,
    DEFAULT_TIME,
    BenchmarkConfig,
    ExecutionConfig,
    ExperimentConfig,
    InstanceConfig,
    ObservabilityConfig,
    SolverConfig,
    experiment_command,
    format_bytes,
    values_from_csv,
)
from miprism.experiments import ExperimentEntry
from miprism.hardware import Hardware
from miprism.planner import Plan, available_solvers, check_budget, create_plan
from miprism.scheduler import Progress, RunOutcome, run_new
from miprism.solvers import LABELS, SolverInfo
from miprism.suites import (
    DownloadOffer,
    Manifest,
    ResolvedSuite,
    download,
    download_offer,
    manifest_for,
    register,
    registered_path,
    verify_source,
)

Action = Callable[[threading.Event, Callable[[Progress], None]], RunOutcome]
USER_ERRORS = (MiprismError, OSError, ValueError, sqlite3.Error)

CSS = """
Screen { background: $background; align-horizontal: center; }
.page { padding: 1 2; max-width: 110; width: 100%; }
.title { text-style: bold; color: $accent; margin-bottom: 1; width: 100%; }
.lead { width: 100%; margin-bottom: 1; color: $text-muted; }
.section { width: 100%; text-style: bold; margin-top: 1; }
.message { width: 100%; margin-top: 1; color: $warning; height: auto; }
.actions { width: 100%; height: auto; margin-top: 1; }
.actions Button { margin-right: 1; min-width: 8; }
Input, Select { width: 100%; }
#solvers { width: 100%; height: auto; max-height: 6; }
#settings { width: 100%; height: auto; grid-size: 2; grid-columns: 1fr 1fr; grid-gutter: 0 2; }
#settings Vertical { height: auto; }
#downloads, #local, #custom-path { width: 100%; height: auto; }
.command { width: 100%; margin-top: 1; padding: 0 1; border: round $primary; height: auto; }
#progress { width: 100%; margin: 1 0; }
#active, #recent { width: 100%; height: 8; margin: 0 0 1 0; }
#recent { height: 9; }
ModalScreen { align: center middle; background: $background 70%; }
#confirmation { max-width: 88; width: 94%; max-height: 90%; height: auto;
    padding: 1 2; border: round $accent; background: $surface; }
"""

CANCEL_KEYS = [
    Binding("escape", "cancel", "返回"),
    Binding("ctrl+c", "cancel", "取消", priority=True),
    Binding("ctrl+q", "cancel", "退出", priority=True, show=False),
]


class Confirmation(ModalScreen[bool]):
    BINDINGS = CANCEL_KEYS

    def __init__(self, offer: DownloadOffer) -> None:
        super().__init__()
        self.offer = offer

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="confirmation"):
            yield Label("确认下载", classes="title")
            yield Static(self.offer.description(), markup=False)
            with Horizontal(classes="actions"):
                yield Button("取消", id="decline")
                yield Button("确认下载", id="approve", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#decline", Button).focus()

    @on(Button.Pressed, "#decline")
    def action_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#approve")
    def approve(self) -> None:
        self.dismiss(True)


class DatasetScreen(Screen[ResolvedSuite | None]):
    BINDINGS = CANCEL_KEYS

    def __init__(self, manifest: Manifest, *, recheck: bool = False) -> None:
        super().__init__()
        self.manifest = manifest
        self.recheck = recheck
        self.stop = threading.Event()
        self.busy = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="page"):
            yield Label(
                f"{self.manifest.name} · {len(self.manifest.instances)} 算例", classes="title"
            )
            with Vertical(id="local"):
                yield Label("已有本地算例路径？")
                yield Input(placeholder="输入算例目录或官方 ZIP 路径", id="existing")
                yield Button("核验并使用", id="verify", variant="primary")
                yield Button("没有可用的本地数据", id="need-download")
            with Vertical(id="downloads"):
                yield Label("选择下载目录")
                yield Input(placeholder="例如 /data/miprism", id="download-root")
                with Horizontal(classes="actions"):
                    yield Button("返回", id="back-local")
                    yield Button("查看大小和路径", id="preview-download", variant="primary")
            yield Static("", markup=False, classes="message", id="dataset-message")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#downloads").display = False
        local = self.query_one("#existing", Input)
        local.focus()
        if source := registered_path(self.manifest):
            local.value = str(source)
            self.verify_local()

    def message(self, text: str) -> None:
        self.query_one("#dataset-message", Static).update(text)

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        for field in self.query("Button, Input"):
            field.disabled = busy

    @on(Input.Submitted, "#existing")
    @on(Button.Pressed, "#verify")
    def verify_local(self) -> None:
        if self.busy:
            return
        path = self.query_one("#existing", Input).value.strip()
        if not path:
            self.message("请输入已有的本地算例路径。")
            return
        self.begin(
            "正在核验本地算例…",
            lambda: verify_source(
                self.manifest, Path(path), cancelled=self.stop.is_set, recheck=self.recheck
            ),
        )

    @on(Button.Pressed, "#need-download")
    def choose_download(self) -> None:
        self.query_one("#local").display = False
        self.query_one("#downloads").display = True
        self.message("")
        self.query_one("#download-root", Input).focus()

    @on(Button.Pressed, "#back-local")
    def back_local(self) -> None:
        self.query_one("#downloads").display = False
        self.query_one("#local").display = True
        self.message("")
        self.query_one("#existing", Input).focus()

    @on(Input.Submitted, "#download-root")
    @on(Button.Pressed, "#preview-download")
    def show_offer(self) -> None:
        if self.busy:
            return
        path = self.query_one("#download-root", Input).value.strip()
        if not path:
            self.message("请输入下载目录。")
            return
        try:
            offer = download_offer(self.manifest, Path(path))
        except USER_ERRORS as exc:
            self.message(str(exc))
            return

        def checked(approved: bool | None) -> None:
            if approved:
                self.begin(
                    "正在下载并核验算例…",
                    lambda: download(offer, offer.code, cancelled=self.stop.is_set),
                )

        self.app.push_screen(Confirmation(offer), checked)

    def begin(self, message: str, action: Callable[[], ResolvedSuite]) -> None:
        self.stop.clear()
        self.set_busy(True)
        self.message(message)
        self.acquire(action)

    @work(thread=True)
    def acquire(self, action: Callable[[], ResolvedSuite]) -> None:
        try:
            resolved = action()
        except USER_ERRORS as exc:
            self.app.call_from_thread(self.failed, str(exc))
        else:
            self.app.call_from_thread(self.acquired, resolved)

    def acquired(self, resolved: ResolvedSuite) -> None:
        if self.stop.is_set():
            self.failed("已取消。")
        else:
            self.dismiss(resolved)

    def failed(self, error: str) -> None:
        self.set_busy(False)
        self.message(error)
        field = "#existing" if self.query_one("#local").display else "#download-root"
        self.query_one(field, Input).focus()

    def action_cancel(self) -> None:
        if self.busy:
            self.stop.set()
            self.message("正在取消…")
        elif self.query_one("#downloads").display:
            self.back_local()
        else:
            self.dismiss(None)


class FetchApp(App[ResolvedSuite]):
    CSS = CSS
    TITLE = "miprism · 算例"

    def __init__(self, manifest: Manifest, *, recheck: bool = False) -> None:
        super().__init__()
        self.manifest = manifest
        self.recheck = recheck

    def on_mount(self) -> None:
        self.push_screen(DatasetScreen(self.manifest, recheck=self.recheck), self.exit)


class PlanScreen(Screen[bool]):
    BINDINGS = CANCEL_KEYS

    def __init__(self, plan: Plan, hardware: Hardware, runs_dir: Path) -> None:
        super().__init__()
        self.plan = plan
        self.hardware = hardware
        self.runs_dir = runs_dir
        self.command = experiment_command(plan.config, runs_dir)

    def compose(self) -> ComposeResult:
        plan = self.plan
        benchmark = plan.config.benchmark
        with VerticalScroll(classes="page"):
            yield Label("运行预览", classes="title")
            yield Static(
                f"{len(plan.tasks)} 个任务 · {len(plan.instances)} 个算例\n"
                f"每任务 {', '.join(map(str, benchmark.threads))} 核 · "
                f"{format_bytes(benchmark.memory_bytes)} 内存\n"
                f"求解时限 {benchmark.time_limit}s · 外部墙钟时限 {benchmark.wall_seconds}s\n"
                f"并发上限 {plan.config.execution.jobs} · 最大线程配置可同时运行 "
                f"{plan.concurrency(self.hardware)} 个任务\n"
                f"观测 {plan.observation.profile} · 结构化轨迹约 {format_bytes(plan.estimated_telemetry_bytes)}\n"
                f"结果保存目录  {self.runs_dir}",
                markup=False,
            )
            yield Label("等价命令", classes="section")
            yield Static(self.command, classes="command", markup=False)
            with Horizontal(classes="actions"):
                yield Button("返回", id="edit")
                yield Button("复制命令", id="copy")
                yield Button("开始运行", id="start", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#edit", Button).focus()

    @on(Button.Pressed, "#copy")
    def copy(self) -> None:
        self.app.copy_to_clipboard(self.command)

    @on(Button.Pressed, "#start")
    def start(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#edit")
    def action_cancel(self) -> None:
        self.dismiss(False)


class ConfigureScreen(Screen):
    BINDINGS = CANCEL_KEYS
    FIELDS = (
        ("threads", "每任务线程数", "1"),
        ("seed", "随机种子", "0"),
        ("repetitions", "独立重复次数", "1"),
        ("time-limit", "求解时限（秒）", str(DEFAULT_TIME)),
        ("wall-limit", "外部墙钟时限（可选）", ""),
        ("memory", "每任务内存", DEFAULT_MEMORY),
        ("jobs", "并发任务上限", "1"),
        ("gap", "相对 MIP Gap（比例）", str(DEFAULT_GAP)),
    )

    def __init__(self, hardware: Hardware, runs_dir: Path) -> None:
        super().__init__()
        self.hardware = hardware
        self.runs_dir = runs_dir
        self.stop = threading.Event()
        self.preparing = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="page"):
            yield Label("miprism · 配置测评", classes="title")
            yield Label("求解器", classes="section")
            yield SelectionList(id="solvers")
            yield Label("算例来源", classes="section")
            yield Select(
                [
                    ("Smoke · 5 算例", "smoke"),
                    ("Quick · 10 算例", "quick-v1"),
                    ("MIPLIB 2017 · 240 算例", "miplib2017-v2"),
                    ("自定义 MPS 算例", "custom"),
                ],
                value="smoke",
                allow_blank=False,
                id="suite",
            )
            with Vertical(id="custom-path"):
                yield Input(placeholder="输入 .mps/.mps.gz 文件或目录", id="instances")
                yield Input(placeholder="输入算例组名称（必填）", id="custom-suite-name")
            with Grid(id="settings"):
                for name, label, value in self.FIELDS:
                    with Vertical():
                        yield Label(label)
                        yield Input(value, id=name)
            yield Label("观测", classes="section")
            yield Select([("标准采集", "standard-v1"), ("仅 L0 结果", "off")],
                         value="standard-v1", allow_blank=False, id="observability")
            yield Static("正在检测求解器…", markup=False, classes="message", id="config-message")
            with Horizontal(classes="actions"):
                yield Button("预览运行", id="continue", variant="primary", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#custom-path").display = False
        self.detect()

    @work(thread=True)
    def detect(self) -> None:
        self.app.call_from_thread(self.detected, available_solvers())

    def detected(self, infos: tuple[SolverInfo, ...]) -> None:
        selector = self.query_one("#solvers", SelectionList)
        available = [info for info in infos if info.available]
        for index, info in enumerate(available):
            selector.add_option((f"{LABELS[info.name]} {info.version}", info.name, index == 0))
        if available:
            self.message("")
            self.query_one("#continue", Button).disabled = False
            selector.focus()
        else:
            self.message("没有可用的求解器。运行 miprism solvers 查看安装和执行模式。")

    def message(self, text: str) -> None:
        self.query_one("#config-message", Static).update(text)

    @on(Select.Changed, "#suite")
    def suite_changed(self, event: Select.Changed) -> None:
        self.query_one("#custom-path").display = event.value == "custom"

    def value(self, id: str) -> str:
        return self.query_one(f"#{id}", Input).value.strip()

    @on(Button.Pressed, "#continue")
    def next(self) -> None:
        if self.preparing:
            return
        suite = self.query_one("#suite", Select).value
        suite_name = self.value("custom-suite-name") if suite == "custom" else None
        names = self.query_one("#solvers", SelectionList).selected
        try:
            config = ExperimentConfig(
                name=suite_name or str(suite),
                solvers=tuple(SolverConfig(name=name) for name in names),
                instances=InstanceConfig(
                    suite=None if suite == "custom" else suite,
                    path=self.value("instances") if suite == "custom" else None,
                    suite_name=suite_name,
                ),
                benchmark=BenchmarkConfig(
                    threads=values_from_csv(self.value("threads")),
                    seeds=values_from_csv(self.value("seed")),
                    repetitions=self.value("repetitions"),
                    time_limit=self.value("time-limit"),
                    wall_limit=self.value("wall-limit") or None,
                    memory_limit=self.value("memory"),
                    relative_gap=self.value("gap"),
                ),
                execution=ExecutionConfig(jobs=self.value("jobs")),
                observability=ObservabilityConfig(profile=self.query_one("#observability", Select).value),
            ).with_absolute_paths(Path.cwd())
            check_budget(config, self.hardware)
            self.preparing = True
            self.query_one("#continue", Button).disabled = True
            if config.instances.suite and config.instances.suite != "smoke":
                self.app.push_screen(
                    DatasetScreen(manifest_for(config.instances.suite)),
                    lambda resolved: self.dataset_ready(config, resolved),
                )
            else:
                self.prepare(config, None)
        except USER_ERRORS as exc:
            self.ready()
            self.message(str(exc))

    def ready(self) -> None:
        self.preparing = False
        self.query_one("#continue", Button).disabled = False

    def dataset_ready(self, config: ExperimentConfig, resolved: ResolvedSuite | None) -> None:
        if resolved is None:
            self.ready()
        else:
            self.prepare(config, resolved)

    def prepare(self, config: ExperimentConfig, resolved: ResolvedSuite | None) -> None:
        self.stop.clear()
        self.message("正在核验实验配置…")
        self.preflight(config, resolved)

    @work(thread=True)
    def preflight(self, config: ExperimentConfig, resolved: ResolvedSuite | None) -> None:
        try:
            plan, verified = create_plan(
                config, self.hardware, resolved, cancelled=self.stop.is_set
            )
            if self.stop.is_set():
                raise Cancelled("配置核验已取消")
            register(verified)
        except USER_ERRORS as exc:
            self.app.call_from_thread(self.invalid, str(exc))
        else:
            self.app.call_from_thread(self.preview, plan)

    def invalid(self, error: str) -> None:
        self.ready()
        self.message(error)

    def preview(self, plan: Plan) -> None:
        self.ready()
        self.message("")

        def confirmed(start: bool | None) -> None:
            if start:
                self.app.switch_screen(
                    RuntimeScreen(
                        lambda stop, update: run_new(
                            plan, self.hardware, self.runs_dir, stop, update
                        )
                    )
                )

        self.app.push_screen(PlanScreen(plan, self.hardware, self.runs_dir), confirmed)

    def action_cancel(self) -> None:
        if self.preparing:
            self.stop.set()
            self.message("正在取消…")
        else:
            self.app.exit()


class RuntimeScreen(Screen):
    BINDINGS = [
        Binding("ctrl+c", "stop_run", "停止并保存", priority=True),
        Binding("q", "stop_run", "退出"),
        Binding("ctrl+q", "stop_run", "退出", priority=True, show=False),
    ]

    def __init__(self, action: Action) -> None:
        super().__init__()
        self.action = action
        self.stop = threading.Event()
        self.outcome: RunOutcome | None = None
        self.finished = False
        self.previous_recent: tuple[str, ...] = ()

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="page"):
            yield Label("miprism · 实时测评", classes="title")
            yield Static("正在初始化 BenchExec…", id="current", markup=False)
            yield Static("", id="run-path", classes="lead", markup=False)
            yield ProgressBar(total=1, show_eta=False, id="progress")
            yield Static("", id="totals", markup=False)
            yield Static("", id="observation-status", markup=False)
            yield Static("", id="raw-log-location", classes="lead", markup=False)
            yield Label("活跃任务", classes="section")
            yield DataTable(id="active", cursor_type="row")
            yield Label("最近结果", classes="section")
            yield DataTable(id="recent", cursor_type="row")
            yield Button("退出", id="close-run", disabled=True)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#active", DataTable).add_columns("算例", "求解器", "CPU", "已用时间", "最近观测")
        self.query_one("#recent", DataTable).add_columns("算例", "求解器", "状态", "墙钟时间")
        self.execute()

    @work(thread=True)
    def execute(self) -> None:
        try:
            outcome = self.action(
                self.stop, lambda snapshot: self.app.call_from_thread(self.show_progress, snapshot)
            )
        except USER_ERRORS as exc:
            self.app.call_from_thread(self.failed, exc)
        else:
            self.app.call_from_thread(self.completed, outcome)

    def show_progress(self, snapshot: Progress) -> None:
        counts = snapshot.counts
        solver = snapshot.solver_counts
        self.query_one("#run-path", Static).update(str(snapshot.path))
        self.query_one("#progress", ProgressBar).update(
            total=snapshot.total, progress=snapshot.done
        )
        self.query_one("#current", Static).update(
            "正在保存并停止…" if self.stop.is_set() else f"已结束 {snapshot.done}/{snapshot.total}"
        )
        self.query_one("#totals", Static).update(
            f"待运行 {counts['pending']}  运行中 {counts['running']}  "
            f"已完成 {counts['completed']}  失败 {counts['failed']}  中断 {counts['interrupted']}\n"
            f"求解器报告最优 {solver.get('optimal', 0)}  求解器到时 {solver.get('time_limit', 0)}  "
            f"其他原生结果 {counts['completed'] - solver.get('optimal', 0) - solver.get('time_limit', 0)}"
        )
        features = snapshot.features or {}
        coverage = snapshot.coverage or {}
        feature_text = (
            f"L1 缓存命中 {features.get('hit', 0)} · 提取 {features.get('miss', 0)} · 缺失 {features.get('failed', 0)}"
            if snapshot.features is not None else ""
        )
        trace_text = "L2 " + " · ".join(f"{key} {value}" for key, value in sorted(coverage.items())) if coverage else ""
        size_text = f"轨迹预计 {format_bytes(snapshot.estimated_telemetry_bytes)}" if snapshot.estimated_telemetry_bytes else ""
        self.query_one("#observation-status", Static).update("  ".join(filter(None, (feature_text, trace_text, size_text))))
        self.query_one("#raw-log-location", Static).update(
            f"原生日志  {snapshot.path / 'observations'}/<attempt>/solver.raw.log"
            if snapshot.estimated_telemetry_bytes else ""
        )
        active = self.query_one("#active", DataTable)
        active.clear()
        for record in snapshot.active:
            active.add_row(
                record["instance"],
                LABELS[record["solver"]],
                ",".join(map(str, record["cpu_ids"])),
                f"{record['elapsed']:.1f}s",
                f"{observed / 1e9:.1f}s" if (observed := record.get("last_observed_ns")) is not None else "—",
            )
        current = tuple(record.run.run_id for record in snapshot.recent)
        if current != self.previous_recent:
            self.previous_recent = current
            recent = self.query_one("#recent", DataTable)
            recent.clear()
            for record in reversed(snapshot.recent):
                run = record.run
                wall = run.measurement.wall_time_s
                status = run.execution.outcome
                if run.result:
                    status = run.result.native_status if status == "returned" else f"{status} / {run.result.native_status}"
                recent.add_row(
                    Text(record.instance), LABELS[record.solver], status,
                    f"{wall:.2f}s" if wall is not None else "—",
                )

    def completed(self, outcome: RunOutcome) -> None:
        self.finished = True
        self.outcome = outcome
        if outcome.stopped:
            self.app.exit(outcome)
        else:
            self.query_one("#current", Static).update("测评已结束")
            self.query_one("#close-run", Button).disabled = False
            self.query_one("#close-run", Button).focus()

    def failed(self, exc: Exception) -> None:
        self.finished = True
        if self.stop.is_set():
            self.app.exit()
            return
        self.app.failure = exc
        self.query_one("#current", Static).update(str(exc))
        self.query_one("#close-run", Button).disabled = False
        self.query_one("#close-run", Button).focus()

    @on(Button.Pressed, "#close-run")
    def action_stop_run(self) -> None:
        if self.finished:
            self.app.exit(self.outcome)
        else:
            self.stop.set()
            self.query_one("#current", Static).update("正在保存并停止…")


class RunApp(App[RunOutcome]):
    CSS = CSS
    TITLE = "miprism"
    failure: Exception | None = None

    def run_workflow(self) -> RunOutcome | None:
        outcome = self.run()
        if self.failure:
            raise self.failure
        return outcome


class RuntimeApp(RunApp):
    def __init__(self, action: Action) -> None:
        super().__init__()
        self.action = action

    def on_mount(self) -> None:
        self.push_screen(RuntimeScreen(self.action))


class ConfigureApp(RunApp):
    def __init__(self, hardware: Hardware, runs_dir: Path) -> None:
        super().__init__()
        self.hardware = hardware
        self.runs_dir = runs_dir

    def on_mount(self) -> None:
        self.push_screen(ConfigureScreen(self.hardware, self.runs_dir))


class ExperimentsApp(App[Path]):
    CSS = CSS + "\n#experiment-table { height: 1fr; }\n#experiment-detail { height: auto; margin-top: 1; }"
    TITLE = "miprism"
    BINDINGS = [*CANCEL_KEYS, Binding("q", "cancel", "退出")]

    def __init__(self, entries: list[ExperimentEntry], *, select: bool = False) -> None:
        super().__init__()
        self.entries = {row.experiment_id: row for row in entries}
        self.select = select

    def compose(self) -> ComposeResult:
        with Vertical(classes="page"):
            yield Label("选择实验" if self.select else "本地实验", classes="title")
            yield DataTable(id="experiment-table", cursor_type="row")
            yield Static("", id="experiment-detail", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("实验 ID", "名称", "已结束", "发布")
        for row in self.entries.values():
            finished = row.tasks["completed"] + row.tasks["failed"]
            table.add_row(
                row.experiment_id[:8], Text(row.name), f"{finished}/{sum(row.tasks.values())}",
                {"accepted": "已接收", "pending": "待确认", "local": "本地"}[row.publication],
                key=row.experiment_id,
            )
        table.focus()

    @on(DataTable.RowSelected)
    def picked(self, event: DataTable.RowSelected) -> None:
        row = self.entries[event.row_key.value]
        if self.select:
            self.exit(row.path)
        else:
            counts = row.tasks
            self.query_one("#experiment-detail", Static).update(
                f"{row.path}\n{row.created_at} · 已完成 {counts['completed']} · 失败 {counts['failed']}"
                f" · 中断 {counts['interrupted']} · 运行中 {counts['running']} · 待运行 {counts['pending']}"
            )

    def action_cancel(self) -> None:
        self.exit()
