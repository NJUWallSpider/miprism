"""The canonical reader for L1. This process never presolves or optimizes."""

import gzip
import hashlib
import re
import sys
from pathlib import Path

from miprism.common import MiprismError, atomic_write, json_text
from miprism.config import Model
from miprism.protocol.observability import FeatureMissing, Reader
from miprism.suites import Instance, fingerprint

# Highs can ignore some MPS extension sections. Check only section markers, leaving
# the native reader responsible for the matrix and all ordinary MPS semantics.
EXTENSION = re.compile(
    rb"^(?:SOS[12]?|INDICATORS?|QSECTION|QMATRIX|QUADOBJ|QCMATRIX|QMATRICES|"
    rb"CSECTION|GENCONS|LAZYCONS|USERCUTS|PWLOBJ|PWLNAME|SETBOUNDS|SCENARIOS)"
    rb"(?:[ \t\r]|$)",
    re.MULTILINE | re.IGNORECASE,
)


class FeatureJob(Model):
    instance: Instance
    reader: Reader


class FeatureReadError(ValueError):
    def __init__(self, reason: FeatureMissing):
        self.reason = reason
        super().__init__(reason)


def identify() -> Reader:
    from importlib.metadata import version

    import highspy

    from miprism.common import distribution_build

    model = highspy.Highs()
    return Reader(
        version=model.version(),
        binding_version=version("highspy"),
        build_id=distribution_build("highspy", model.githash()),
    )


def check_input(path: Path, instance: Instance, *, inspect_sections: bool) -> None:
    try:
        instance.check_source()
        opener = gzip.open if path.name.endswith(".gz") else Path.open
        with opener(path, "rb") as stream:
            if inspect_sections:
                checksum, size, previous = hashlib.sha256(), 0, b"\n"
                extension = False
                while chunk := stream.read(1024**2):
                    size += len(chunk)
                    if size > instance.bytes:
                        raise FeatureReadError("input_changed")
                    checksum.update(chunk)
                    data = previous + chunk
                    last_break = data.rfind(b"\n")
                    # MPS headers are short. Retain at most the first and last 128 bytes
                    # of a long line crossing a chunk boundary.
                    if last_break != -1:
                        extension |= EXTENSION.search(data[: last_break + 1]) is not None
                        previous = data[last_break + 1 :]
                    else:
                        previous = data[:128]
                    if len(previous) > 256:
                        previous = previous[:128] + previous[-128:]
                extension |= EXTENSION.search(previous) is not None
                observed = size, checksum.hexdigest()
            else:
                extension = False
                observed = fingerprint(stream, maximum=instance.bytes)
        instance.check_source()
    except FeatureReadError:
        raise
    except (MiprismError, OSError, ValueError, EOFError) as exc:
        raise FeatureReadError("input_changed") from exc
    if observed != (instance.bytes, instance.sha256):
        raise FeatureReadError("input_changed")
    if extension:
        raise FeatureReadError("unsupported_model")


def extract(path: Path, request: FeatureJob):
    import highspy
    import numpy as np
    from scipy import sparse

    from miprism.features.aggregate import analyze

    if identify() != request.reader:
        raise FeatureReadError("unknown")
    instance = request.instance
    check_input(path, instance, inspect_sections=True)
    reader = highspy.Highs()
    reader.setOptionValue("log_to_console", False)
    warned = False

    def log(event):
        nonlocal warned
        warned |= event.data_out.log_type in {
            highspy.HighsLogType.kWarning,
            highspy.HighsLogType.kError,
        }

    reader.cbLogging.subscribe(log)
    result = reader.readModel(str(path))
    if result == highspy.HighsStatus.kError:
        raise FeatureReadError("unsupported_model")
    if result == highspy.HighsStatus.kWarning or warned:
        raise FeatureReadError("reader_warning")
    if reader.getHessianNumNz():
        raise FeatureReadError("unsupported_model")
    lp = reader.getLp()
    # The sparse matrix and all arrays are from the one native read above.
    a = lp.a_matrix_
    rows, cols = lp.num_row_, lp.num_col_
    matrix_type = {
        highspy.MatrixFormat.kColwise: sparse.csc_matrix,
        highspy.MatrixFormat.kRowwise: sparse.csr_matrix,
    }.get(a.format_)
    if matrix_type is None:
        raise FeatureReadError("unsupported_model")
    matrix = matrix_type(
        (
            np.asarray(a.value_, dtype=np.float64),
            np.asarray(a.index_, dtype=np.int64),
            np.asarray(a.start_, dtype=np.int64),
        ),
        shape=(rows, cols),
    )
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    limit = reader.getInfinity()

    def bounds(values):
        numbers = np.asarray(values, dtype=np.float64).copy()
        numbers[numbers >= limit] = np.inf
        numbers[numbers <= -limit] = -np.inf
        if np.isnan(numbers).any():
            raise FeatureReadError("invalid_value")
        return numbers

    kinds = np.zeros(cols, dtype=np.uint8)
    if lp.integrality_:
        native = highspy.HighsVarType
        mapping = {
            native.kContinuous: 0,
            native.kInteger: 1,
            native.kSemiContinuous: 2,
            native.kSemiInteger: 3,
        }
        kinds = np.asarray([mapping.get(kind, 4) for kind in lp.integrality_], dtype=np.uint8)
    costs = np.asarray(lp.col_cost_, dtype=np.float64)
    if not (
        np.isfinite(matrix.data).all() and np.isfinite(costs).all() and np.isfinite(lp.offset_)
    ):
        raise FeatureReadError("invalid_value")
    check_input(path, instance, inspect_sections=False)
    result = analyze(
        matrix,
        bounds(lp.col_lower_),
        bounds(lp.col_upper_),
        bounds(lp.row_lower_),
        bounds(lp.row_upper_),
        costs,
        kinds,
        "minimize" if lp.sense_ == highspy.ObjSense.kMinimize else "maximize",
        lp.offset_,
    )
    instance.check_source()
    return result


def run(workdir: Path) -> int:
    from miprism.worker import stage_model

    request = FeatureJob.model_validate_json((workdir / "feature-job.json").read_bytes())
    try:
        staged = stage_model(request.instance, workdir)
        result = extract(staged, request)
    except FeatureReadError as exc:
        status = (
            "unsupported" if exc.reason in {"unsupported_model", "reader_warning"} else "failed"
        )
        data = {"status": status, "reason": exc.reason}
    except (MemoryError, OSError, ValueError, MiprismError) as exc:
        reason = (
            "resource_limit"
            if isinstance(exc, MemoryError)
            else "input_changed"
            if isinstance(exc, MiprismError)
            else "invalid_value"
        )
        data = {"status": "failed", "reason": reason}
    else:
        data = {
            "status": "complete",
            "features": result.features,
            "distributions": {
                key: value.model_dump() for key, value in result.distributions.items()
            },
            "missing_reasons": result.missing_reasons,
            "approximation": {
                key: value.model_dump() for key, value in result.approximation.items()
            },
        }
    atomic_write(workdir / "feature-result.json", json_text(data, compact=True))
    return 0


if __name__ == "__main__":
    sys.stdout.write(identify().model_dump_json())
