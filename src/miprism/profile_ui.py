"""Textual replay of committed samples on their original clock domain."""

from bisect import bisect_right
from pathlib import Path

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Label, Select, Static

from miprism.common import MiprismError
from miprism.protocol.models import Number, SpecialNumber
from miprism.storage import open_state
from miprism.telemetry.finalize import events_for

PALETTE = {"primal": "#b2a2ff", "dual": "#51dccc", "nodes": "#b2a2ff", "memory": "#51dccc"}
METRICS = {
    "bound.primal": "primal",
    "bound.dual": "dual",
    "work.nodes_processed": "nodes",
    "resource.memory_current_bytes": "memory",
    "gap.native": "gap",
}
PHASES = {
    "presolve": ("Presolve", "#8793a7"),
    "root": ("Root", "#51dccc"),
    "search": ("Search", "#b2a2ff"),
    "setup": ("Setup", "#8793a7"),
    "read_model": ("Read", "#8793a7"),
    "finalize": ("Finalize", "#8793a7"),
}
GAP_NS = 5_000_000_000


class Timeline(Static, can_focus=True):
    BINDINGS = [
        Binding("left", "step(-1)", "上个采样"),
        Binding("right", "step(1)", "下个采样"),
        Binding("home", "seek(0)", "起点"),
        Binding("end", "seek(1)", "终点"),
        Binding("pageup", "jump(-1)", "向前跳转", show=False),
        Binding("pagedown", "jump(1)", "向后跳转", show=False),
    ]

    def action_step(self, delta: int):
        self.app.seek_index(self.app.cursor + delta)

    def action_seek(self, end: int):
        self.app.seek_index(len(self.app.times) - 1 if end else 0)

    def action_jump(self, direction: int):
        self.app.seek_index(self.app.cursor + direction * max(1, len(self.app.times) // 10))

    def on_click(self, event: events.Click):
        self.focus()
        location = event.get_content_offset(self)
        if location is not None and self.app.times:
            requested = self.app.times[-1] * location.x / max(1, self.content_size.width - 1)
            self.app.seek_index(max(0, bisect_right(self.app.times, requested) - 1))


class ProfileApp(App[None]):
    TITLE = "miprism · 观测回放"
    BINDINGS = [Binding("q,escape,ctrl+c", "quit", "返回", priority=True)]
    CSS = """
    Screen { align-horizontal: center; }
    #profile-page { width: 100%; max-width: 112; padding: 0 2; }
    #title { text-style: bold; color: $accent; }
    #coverage, #feature, #values, #timeline { margin-top: 1; }
    #timeline { width: 100%; border: round $primary; }
    #timeline:focus { border: round $accent; }
    .chart { width: 100%; height: auto; margin-bottom: 1; }
    Select { width: 100%; }
    """

    def __init__(self, path: Path, summary: dict):
        super().__init__()
        self.path, self.summary = path, summary
        self.times, self.series, self.phases = [0], {}, []
        self.cursor = 0
        self.active_run = None
        self.terminal_ns = None

    def compose(self) -> ComposeResult:
        models = self.summary["instances"]
        with VerticalScroll(id="profile-page"):
            yield Label("模型与求解轨迹", id="title")
            yield Select(
                [
                    (", ".join(model["names"]) or model["instance"]["name"], index)
                    for index, model in enumerate(models)
                ],
                allow_blank=not models,
                id="model",
            )
            yield Select([], prompt="选择尝试", id="attempt")
            yield Static("", id="feature", markup=False)
            yield Static("", id="coverage", markup=False)
            yield Static("", id="values", markup=False)
            yield Timeline("", id="timeline", markup=False)
            yield Static("", id="bounds", classes="chart")
            yield Static("", id="nodes", classes="chart")
            yield Static("", id="memory", classes="chart")
        yield Footer()

    @on(Select.Changed, "#model")
    def change_model(self, event):
        if type(event.value) is not int:
            return
        row = self.summary["instances"][event.value]
        profile = row["feature"]
        if profile is None:
            title = "L1 · 未提取"
        elif profile["status"] == "complete":
            fields = profile["features"]

            def number(key):
                value = fields.get(key)
                return f"{value:,}" if value is not None else "—"

            title = f"L1 · {number('size.rows')} 行 · {number('size.cols')} 列 · {number('size.nnz')} 非零元"
        else:
            title = f"L1 · {profile['status']} · {profile['reason']}"
        self.query_one("#feature", Static).update(title)
        attempts = row["attempts"]
        choices = [
            (
                f"{item['solver']} · {item['threads']} 线程 · {item['run']['execution']['outcome']} · {item['run']['run_id'][:8]}",
                item["run"]["run_id"],
            )
            for item in attempts
        ]
        selector = self.query_one("#attempt", Select)
        selector.set_options(choices)
        if choices:
            selector.value = choices[-1][1]
        else:
            self.active_run = None
            self.loaded(None, [], [], None, "没有已提交的尝试")

    @on(Select.Changed, "#attempt")
    def change_attempt(self, event):
        if not isinstance(event.value, str):
            return
        self.active_run = event.value
        self.query_one("#coverage", Static).update("正在读取已提交的轨迹…")
        self.load(event.value)

    @work(thread=True, exclusive=True, group="profile-read")
    def load(self, run_id):
        try:
            with open_state(self.path, writable=False) as state:
                row = state.observation(run_id)
                supported = {stream.kind for stream in row.streams if stream.clock == row.clock}
                events_list = [
                    event
                    for event in events_for(self.path / "observations" / run_id, row)
                    if event.stream in supported
                ]
                clock_note = (
                    " · 另一时间域的数据可用 trace 查看"
                    if len(supported) != len(row.streams)
                    else ""
                )
                coverage = f"L2 · {row.coverage} {row.coverage_reason or ''}{clock_note}".rstrip()
                self.call_from_thread(
                    self.loaded,
                    run_id,
                    events_list,
                    row.phase_summaries,
                    row.solve_start_elapsed_ns,
                    coverage,
                )
        except (OSError, ValueError, MiprismError) as exc:
            self.call_from_thread(self.loaded, run_id, [], [], None, str(exc))

    def loaded(self, run_id, samples, phases, solve_start, coverage):
        if self.active_run != run_id:
            return
        self.series = {key: [] for key in METRICS.values()}
        self.phases = [
            (row.start_elapsed_ns, row.end_elapsed_ns, row.phase)
            for row in phases
            if row.start_elapsed_ns is not None and row.end_elapsed_ns is not None
        ]
        self.phases.sort()
        self.times = sorted({0, *(event.elapsed_ns for event in samples)})
        self.terminal_ns = max(
            (row.elapsed_ns for row in samples if row.event == "run_end"), default=None
        )
        for event in samples:
            for key, value in event.metrics.items():
                if key not in METRICS:
                    continue
                metric = METRICS[key]
                if isinstance(value, Number):
                    value = value.value
                elif isinstance(value, SpecialNumber):
                    value = {"pos_inf": "∞", "neg_inf": "-∞", "unknown": "—"}[value.kind]
                if metric == "memory":
                    value /= 1024**3
                self.series[metric].append((event.elapsed_ns, value))
        self.query_one("#coverage", Static).update(coverage)
        self.seek_index(len(self.times) - 1)
        self.query_one("#timeline", Timeline).focus()

    def seek_index(self, index: int):
        self.cursor = max(0, min(len(self.times) - 1, index))
        self.draw()

    def on_resize(self, _event):
        if self.is_mounted and self.query("#timeline"):
            self.draw()

    def draw(self):
        now, end = self.times[self.cursor], self.times[-1]
        timeline = self.query_one("#timeline", Timeline)
        width = max(16, min(96, timeline.content_size.width - 2))
        filled = round((width - 1) * now / end) if end else 0
        phase = next(
            (name for start, stop, name in reversed(self.phases) if start <= now <= stop), "unknown"
        )
        label = PHASES.get(phase, ("—", ""))[0]
        if self.terminal_ns is not None and now >= self.terminal_ns:
            label = "Finished"
        phase_line = ["·"] * width
        styles = ["dim"] * width
        for start, stop, name in self.phases:
            if name in PHASES and end:
                first = max(0, min(width - 1, int(start * (width - 1) / end)))
                last = max(first, min(width - 1, int(stop * (width - 1) / end)))
                for i in range(first, last + 1):
                    phase_line[i], styles[i] = "━", PHASES[name][1]
        text = Text()
        for char, color in zip(phase_line, styles):
            text.append(char, style=color)
        text.append(
            f"\n{'━' * filled}●{'─' * (width - filled - 1)}\n{now / 1e9:.3f} s / {end / 1e9:.3f} s"
        )
        timeline.update(text)

        def display(key):
            series = self.series.get(key, [])
            index = bisect_right(series, now, key=lambda sample: sample[0]) - 1
            if index < 0 or now - series[index][0] > GAP_NS:
                return "—"
            number = series[index][1]
            if isinstance(number, str):
                return number
            return f"{number:.2%}" if key == "gap" else f"{number:,.6g}"

        self.query_one("#values", Static).update(
            f"Primal {display('primal')}   Dual {display('dual')}   Gap {display('gap')}   Phase {label}"
        )
        for item, names, title in (
            ("bounds", ("primal", "dual"), "上下界"),
            ("nodes", ("nodes",), "搜索节点"),
            ("memory", ("memory",), "Cgroup 内存 (GiB)"),
        ):
            self.query_one(f"#{item}", Static).update(self.plot(title, names, now, end, width))

    def plot(self, title, names, now, end, width):
        available = [
            [(stamp, value) for stamp, value in self.series.get(name, []) if stamp <= now]
            for name in names
        ]
        finite = [
            value for series in available for _, value in series if not isinstance(value, str)
        ]
        text = Text(title + "  ", style="bold")
        for name in names:
            text.append("● " + name + "  ", style=PALETTE[name])
        if not finite:
            text.append("\n—")
            return text
        low, high = min(finite), max(finite)
        height, columns = 4, max(8, width - 12)
        grid = [[" " for _ in range(columns)] for _ in range(height)]
        styles = [["dim" for _ in range(columns)] for _ in range(height)]
        cursor = round((columns - 1) * now / end) if end else 0
        for y in range(height):
            grid[y][cursor] = "┊"
        scale = max(abs(low), abs(high), 1.0)
        span = (high / scale - low / scale) or 1
        for name, points in zip(names, available):
            prior = None
            for stamp, value in points:
                if isinstance(value, str):
                    prior = None
                    continue
                x = round((columns - 1) * stamp / end) if end else 0
                y = (
                    height // 2
                    if low == high
                    else height - 1 - round((height - 1) * (value / scale - low / scale) / span)
                )
                y = max(0, min(height - 1, y))
                color = PALETTE[name]
                if prior and stamp - prior[0] <= GAP_NS:
                    for col in range(prior[1] + 1, x):
                        grid[prior[2]][col], styles[prior[2]][col] = "─", color
                grid[y][x], styles[y][x] = "●", color
                prior = stamp, x, y
        for row, colors in enumerate(styles):
            label = high if row == 0 else low if row == height - 1 else None
            text.append("\n" + (f"{label:>10.4g} " if label is not None else " " * 11))
            for char, color in zip(grid[row], colors):
                text.append(char, style=color)
        return text
