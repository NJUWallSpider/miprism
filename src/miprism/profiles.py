"""Read committed model profiles and attempts from an experiment."""

from pathlib import Path

from miprism.common import MiprismError
from miprism.protocol.canonical import wire_data
from miprism.storage import STORE_VERSION, State, open_state


def select_run(rows, reference):
    match = [run for run in rows if run.run_id.startswith(reference)]
    if len(match) != 1:
        detail = "ambiguous" if match else "absent or not yet committed"
        raise MiprismError(f"Attempt {reference!r} is {detail}")
    return match[0]


def model_profile(path: Path, instance: str | None, reference: str | None) -> dict:
    with open_state(path, writable=False) as state:
        state.connection.execute("BEGIN")
        if state.version != STORE_VERSION:
            raise MiprismError(
                "This experiment predates model profiles and traces. Use miprism export for its committed results."
            )
        plan = state.plan()
        snapshot = state.snapshot()
        task_ids = {row.task_id: row for row in snapshot.tasks}
        names = {}
        for model in plan.instances:
            names.setdefault(f"sha256:{model.sha256}", set()).add(model.name)
        configurations = {config.config_id: config for config in snapshot.configurations}
        features = {row.instance_id: row for row in state.feature_profiles()}
        selected = {row.instance_id for row in snapshot.instances}
        if instance is not None:
            selected = {
                identity
                for identity in selected
                if (
                    instance in names.get(identity, ())
                    or identity.removeprefix("sha256:").startswith(instance)
                    or identity == instance
                )
            }
            if len(selected) != 1:
                raise MiprismError(
                    f"Instance {instance!r} is {'ambiguous' if selected else 'absent'}"
                )
        runs = snapshot.runs
        if reference is not None:
            run = select_run(runs, reference)
            runs = (run,)
            selected &= {task_ids[run.task_id].instance_id}
            if not selected:
                raise MiprismError("This attempt does not belong to the selected instance")
        attempts = {identity: [] for identity in selected}
        for run in runs:
            task = task_ids[run.task_id]
            if task.instance_id not in selected:
                continue
            config = configurations[task.config_id]
            row = state.observation(run.run_id, verify=reference is not None)
            attempts[task.instance_id].append(
                {
                    "run": wire_data(run),
                    "observation": wire_data(row),
                    "solver": config.solver.name,
                    "threads": config.request.threads,
                }
            )
        return {
            "experiment_id": snapshot.experiment.experiment_id,
            "name": plan.config.name,
            "profile": plan.observation.profile,
            "instances": [
                {
                    "instance": wire_data(row),
                    "names": sorted(names.get(row.instance_id, ())),
                    "feature": wire_data(features[row.instance_id])
                    if row.instance_id in features
                    else None,
                    "attempts": attempts[row.instance_id],
                }
                for row in snapshot.instances
                if row.instance_id in selected
            ],
        }


def committed_run(state: State, reference: str):
    return select_run(state.records(view="all"), reference)
