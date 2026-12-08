from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from miprism import cli, delegation
from miprism.common import MiprismError


def test_setup_command_keeps_existing_controllers(monkeypatch):
    monkeypatch.setattr(delegation.os, "getuid", lambda: 1001)
    monkeypatch.setattr(delegation, "read", lambda _: "cpu cpuset io memory pids")
    monkeypatch.setattr(
        delegation.subprocess,
        "run",
        lambda *args, **kwargs: CompletedProcess(
            args, 0, stdout="LoadState=loaded\nDelegateControllers=cpu io memory pids\n"
        ),
    )
    command = delegation.systemd_setup_command()
    assert command[:4] == ["sudo", "/bin/sh", "-eu", "-c"]
    assert command[-2:] == ["/etc/systemd/system/user@1001.service.d", "cpu cpuset io memory pids"]


@pytest.mark.parametrize(
    ("interactive", "answer", "approved"),
    [(True, "Y\n", True), (True, "N\n", False), (True, "\n", False), (False, "Y\n", False)],
)
def test_doctor_asks_before_sudo(monkeypatch, hardware, interactive, answer, approved):
    checked = []

    class Engine:
        root = None

        def verify(self, *_args, **_kwargs):
            checked.append(1)
            if len(checked) == 1:
                raise MiprismError("Missing cgroups v2 delegation for cpuset")
            return {"peak_memory_bytes": 64}

    command = ["sudo", "/bin/sh", "-eu", "-c", "true", "sh", "user@1001.service"]
    invoked = []

    def run(args, *, check, timeout=None):
        assert not check
        invoked.append(args)
        return CompletedProcess(args, 0)

    monkeypatch.setattr(cli, "get_hardware", lambda: hardware)
    monkeypatch.setattr(cli, "available_solvers", tuple)
    monkeypatch.setattr(cli, "Engine", Engine)
    monkeypatch.setattr(cli, "systemd_setup_command", lambda: command)
    monkeypatch.setattr(cli.shutil, "which", lambda _: "/usr/bin/sudo")
    monkeypatch.setattr(cli.subprocess, "run", run)
    terminal = SimpleNamespace(isatty=lambda: interactive)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stdin=terminal, stderr=terminal))
    report = CliRunner().invoke(cli.app, ["doctor"], input=answer)
    assert ("Do you have sudo access" in report.output) == interactive
    if approved:
        assert report.exit_code == 0
        assert "BenchExec self-test passed" in report.output
        assert invoked == [command, [delegation.SYSTEMCTL, "--user", "daemon-reexec"]]
        assert len(checked) == 2
    else:
        assert report.exit_code == 2
        assert "sudo /bin/sh -eu -c true sh user@1001.service" in report.output
        assert not invoked
        assert len(checked) == 1


def test_doctor_refreshes_already_delegated_user_without_sudo(monkeypatch, hardware):
    attempts = []
    invoked = []

    class Engine:
        root = None

        def verify(self, *_args, **_kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise MiprismError("Missing cgroups v2 delegation for cpuset")
            return {"peak_memory_bytes": 64}

    def run(args, **kwargs):
        invoked.append(args)
        return CompletedProcess(args, 0)

    monkeypatch.setattr(cli, "get_hardware", lambda: hardware)
    monkeypatch.setattr(cli, "available_solvers", tuple)
    monkeypatch.setattr(cli, "Engine", Engine)
    monkeypatch.setattr(cli, "systemd_setup_command", lambda: None)
    monkeypatch.setattr(cli, "user_manager_needs_refresh", lambda: True)
    monkeypatch.setattr(cli.subprocess, "run", run)
    report = CliRunner().invoke(cli.app, ["doctor"])
    assert report.exit_code == 0
    assert "Do you have sudo access" not in report.output
    assert invoked == [[delegation.SYSTEMCTL, "--user", "daemon-reexec"]]
