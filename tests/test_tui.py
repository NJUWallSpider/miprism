import asyncio
from collections import Counter

from textual.widgets import Button, Input, ProgressBar, SelectionList

from miprism import ui
from miprism.scheduler import Progress, RunOutcome
from miprism.solvers import SolverInfo


def test_fetch_local_first_and_cancel_confirmation(sample, tmp_path, monkeypatch):
    transfers = []
    monkeypatch.setattr(ui, "download", lambda *args, **kwargs: transfers.append(args))

    async def flow():
        app = ui.FetchApp(sample.manifest)
        async with app.run_test(size=(75, 26)) as pilot:
            assert app.focused.id == "existing"
            await pilot.click("#need-download")
            app.screen.query_one("#download-root", Input).value = str(tmp_path / "data")
            await pilot.press("enter")
            assert isinstance(app.screen, ui.Confirmation)
            assert app.focused.id == "decline"
            await pilot.press("enter")
            assert not transfers
            await pilot.click("#back-local")
            app.screen.query_one("#existing", Input).value = str(sample.directory)
            await pilot.press("enter")
            await app.workers.wait_for_complete()
        assert app.return_value.source == sample.directory

    asyncio.run(flow())


def test_configuration_preview_transitions_to_live_dashboard(hardware, tmp_path, monkeypatch):
    highs = SolverInfo(name="highs", version="test", available=True)
    monkeypatch.setattr(ui, "available_solvers", lambda: (highs,))
    monkeypatch.setattr("miprism.planner.inspect_solver", lambda _: highs)
    started = []

    def action(plan, hardware, root, stop, update):
        started.append(plan)
        active = {"instance": "binary-choice", "solver": "highs", "cpu_ids": (0,), "elapsed": 0}
        counts = {"pending": 9, "running": 1, "completed": 0, "failed": 0, "interrupted": 0}
        update(Progress(root, counts, Counter(), (active,), (), False))
        assert stop.wait(5)
        return RunOutcome(root, counts | {"running": 0, "interrupted": 1}, True)

    monkeypatch.setattr(ui, "run_new", action)

    async def flow():
        app = ui.ConfigureApp(hardware, tmp_path)
        async with app.run_test(size=(95, 38)) as pilot:
            await app.workers.wait_for_complete()
            assert app.screen.query_one("#solvers", SelectionList).selected == ["highs"]
            app.screen.query_one("#repetitions", Input).value = "2"
            app.screen.query_one("#continue", Button).focus()
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert isinstance(app.screen, ui.PlanScreen)
            assert "--memory-limit 4GiB" in app.screen.command
            assert "--repetitions 2" in app.screen.command
            app.screen.query_one("#start", Button).focus()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, ui.RuntimeScreen)
            assert app.screen.query_one("#progress", ProgressBar).total == 10
            await pilot.press("ctrl+c")
            await pilot.pause()
        assert app.return_value.stopped
        assert len(started[0].tasks) == 10

    asyncio.run(flow())
