import os
import subprocess

from miprism.hardware import CGROUP_MOUNT, REQUIRED_CONTROLLERS, read

SYSTEMCTL = "/usr/bin/systemctl"

# Only system executables run with sudo. The user-owned Python installation
# continues running as the invoking user.
INSTALL_DROP_IN = """\
/usr/bin/install -d -m 0755 "$1"
pending=$(/usr/bin/mktemp "$1/.miprism-XXXXXX")
cleanup() {
    /usr/bin/rm -f -- "$pending"
}
trap cleanup EXIT
printf "[Service]\\nDelegate=%s\\n" "$2" > "$pending"
/usr/bin/chmod 0644 "$pending"
/usr/bin/mv -fT -- "$pending" "$1/90-miprism-delegate.conf"
/usr/bin/systemctl daemon-reload"""


def user_service_properties(uid: int) -> dict[str, str]:
    if uid == 0:
        return {}
    unit = f"user@{uid}.service"
    try:
        result = subprocess.run(
            [
                SYSTEMCTL,
                "show",
                "--property=LoadState,ControlGroup,DelegateControllers,DisableControllers",
                unit,
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    properties = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if result.returncode or properties.get("LoadState") != "loaded":
        return {}
    return properties


def systemd_setup_command() -> list[str] | None:
    """Return an account-specific setup command when systemd lacks a required controller."""
    uid = os.getuid()
    if not REQUIRED_CONTROLLERS <= set(read(CGROUP_MOUNT / "cgroup.controllers").split()):
        return None
    properties = user_service_properties(uid)
    if not properties:
        return None
    current = set(properties.get("DelegateControllers", "").split())
    disabled = set(properties.get("DisableControllers", "").split())
    if REQUIRED_CONTROLLERS <= current or REQUIRED_CONTROLLERS & disabled:
        return None
    return [
        "sudo",
        "/bin/sh",
        "-eu",
        "-c",
        INSTALL_DROP_IN,
        "sh",
        f"/etc/systemd/system/user@{uid}.service.d",
        " ".join(sorted(current | REQUIRED_CONTROLLERS)),
    ]


def user_manager_needs_refresh() -> bool:
    properties = user_service_properties(os.getuid())
    control_group = properties.get("ControlGroup", "")
    if not control_group:
        return False
    group = CGROUP_MOUNT / control_group.lstrip("/")
    available = set(read(group / "cgroup.controllers").split())
    enabled = set(read(group / "cgroup.subtree_control").split())
    return REQUIRED_CONTROLLERS <= available and not REQUIRED_CONTROLLERS <= enabled
