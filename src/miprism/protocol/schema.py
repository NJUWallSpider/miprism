"""Generate the packaged MBP 1.2 schema from the wire models and registries."""

from pathlib import Path

from pydantic.json_schema import models_json_schema

from miprism.common import json_text
from miprism.protocol.models import SAFE_INT, CustomSuiteExperiment, Experiment
from miprism.protocol.observability import Event, FeatureArtifact, Stream, WithheldFeature
from miprism.protocol.package import ROWS, PackageManifest
from miprism.protocol.registries import FEATURE_REGISTRY, METRIC_REGISTRY


def properties(fields, schemas, *, nullable=False):
    result = {}
    for key, metadata in fields.items():
        definition = dict(schemas[metadata["type"]])
        definition["description"] = metadata.get("population", metadata.get("semantics"))
        result[key] = {"anyOf": [definition, {"type": "null"}]} if nullable else definition
    return {"type": "object", "properties": result, "additionalProperties": False}


def schema():
    models = {model for model, _ in ROWS.values() if isinstance(model, type)}
    models.update(
        {
            PackageManifest,
            Experiment,
            CustomSuiteExperiment,
            FeatureArtifact,
            WithheldFeature,
            Event,
            Stream,
        }
    )
    _, document = models_json_schema(
        [(model, "validation") for model in sorted(models, key=lambda model: model.__name__)],
        title="MIP Benchmark Bundle Protocol 1.2",
    )
    document["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    document["x-miprism-payloads"] = {
        key: (
            ["Experiment", "CustomSuiteExperiment"]
            if key == "experiment.json"
            else ["FeatureArtifact", "WithheldFeature"]
            if key == "feature_profiles.jsonl"
            else [model.__name__]
        )
        for key, (model, _) in ROWS.items()
    }
    unsigned = {"type": "integer", "minimum": 0, "maximum": SAFE_INT}
    features = properties(
        FEATURE_REGISTRY["fields"],
        {
            "uint": unsigned,
            "number": {"type": "number"},
            "fraction": {"type": "number", "minimum": 0, "maximum": 1},
            "sense": {"enum": ["minimize", "maximize"]},
        },
        nullable=True,
    )
    defs = document["$defs"]
    defs["FeatureArtifact"]["properties"]["features"] = features
    metrics = properties(
        METRIC_REGISTRY["fields"],
        {
            "uint": unsigned,
            "number": {"type": "number"},
            "nonnegative": {"type": "number", "minimum": 0},
            "presolve_status": {
                "enum": [
                    "reduced",
                    "unchanged",
                    "solved",
                    "infeasible",
                    "unbounded",
                    "infeasible_or_unbounded",
                    "unknown",
                ]
            },
            "extended": {"oneOf": [{"$ref": "#/$defs/Number"}, {"$ref": "#/$defs/SpecialNumber"}]},
        },
    )
    for model in ("Event", "PhaseSummary", "Statistics"):
        defs[model]["properties"]["metrics"] = metrics
    return document


def generate(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, value in {
        "mbp.schema.json": schema(),
        "feature_registry.json": FEATURE_REGISTRY,
        "metric_registry.json": METRIC_REGISTRY,
    }.items():
        (path / name).write_text(json_text(value), encoding="utf-8")


if __name__ == "__main__":
    generate(Path(__file__).parent / "schemas" / "1.2")
