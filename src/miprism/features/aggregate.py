"""Sparse, deterministic statistics on the canonical untransformed MILP."""

import hashlib
import math
import struct
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from miprism.protocol.observability import Approximation, Histogram
from miprism.protocol.registries import (
    DEGREES,
    HISTOGRAMS,
    PRIMARY,
    QUANTILES,
    ROW_LABELS,
    ROW_TYPES,
    SAMPLE_LIMIT,
    STATISTICS,
    VARIABLE_TYPES,
)


def fraction(count: int, total: int) -> float | None:
    return int(count) / int(total) if total else None


def dynamism(values) -> float | None:
    return (
        math.log10(float(values.max())) - math.log10(float(values.min())) if values.size else None
    )


class Aggregate:
    def __init__(self):
        self.features = {}
        self.distributions = {}
        self.missing_reasons = {}
        self.approximation = {}

    def put(self, key, value, reason="empty_population"):
        self.features[key] = value
        if value is None:
            self.missing_reasons[key] = reason

    def counts(self, prefix, counts, total):
        for key, count in counts.items():
            self.put(f"{prefix}.{key}.count", int(count))
            self.put(f"{prefix}.{key}.fraction", fraction(count, total))

    def stats(self, key, values, *, integer=False):
        count = int(values.size)
        self.put(f"{key}.count", count)
        probabilities = tuple(QUANTILES.values())
        if not count or not np.isfinite(values).all():
            for name in STATISTICS[1:]:
                self.put(f"{key}.{name}", None, "overflow" if count else "empty_population")
            method, sample_size = "exact", count
        else:
            minimum, maximum = float(values.min()), float(values.max())
            scale = max(abs(minimum), abs(maximum))
            if scale:
                normalized = values.astype(np.float64, copy=True) / scale
                mean = float(normalized.mean()) * scale
                deviation = float(normalized.std()) * scale
            else:
                mean = deviation = 0.0
            for name, value in zip(
                ("min", "max", "mean", "std"), (minimum, maximum, mean, deviation)
            ):
                self.put(f"{key}.{name}", value if math.isfinite(value) else None, "overflow")
            if integer:
                ranks = np.asarray(probabilities) * (count - 1)
                cumulative = np.cumsum(np.bincount(values))
                lower = np.searchsorted(cumulative, np.floor(ranks).astype(int), side="right")
                upper = np.searchsorted(cumulative, np.ceil(ranks).astype(int), side="right")
                quantiles = lower + (upper - lower) * (ranks - np.floor(ranks))
                method, sample_size = "exact_histogram", count
            else:
                method, sample_size = "exact", count
                sample = values
                if count > SAMPLE_LIMIT:
                    sample_size = SAMPLE_LIMIT
                    positions = (
                        np.arange(sample_size, dtype=np.int64) * (count - 1) // (sample_size - 1)
                    )
                    sample = values[positions]
                    method = "systematic_canonical"
                # Scaling avoids overflow in interpolating between large opposite signs.
                quantiles = (
                    np.quantile(sample / scale, probabilities) * scale
                    if scale
                    else [0.0] * len(probabilities)
                )
            for name, value in zip(QUANTILES, quantiles):
                value = float(value)
                self.put(f"{key}.{name}", value if math.isfinite(value) else None, "overflow")
        self.approximation[key] = Approximation(
            method=method,
            sample_count=sample_size,
            total_count=count,
            approximate=sample_size < count,
        )

    def histogram(self, key, values):
        edges = HISTOGRAMS[key]
        indices = np.searchsorted(edges, values, side="right") - 1
        counts = np.bincount(indices[indices >= 0], minlength=len(edges))
        self.histogram_counts(key, counts, int((indices < 0).sum()))

    def histogram_counts(self, key, counts, overflow=0):
        self.distributions[key] = Histogram(
            edges=list(HISTOGRAMS[key]),
            counts=[int(value) for value in counts],
            overflow=overflow,
        )


def column_groups(result, kinds, lower, upper):
    finite_lb, finite_ub = np.isfinite(lower), np.isfinite(upper)
    binary = (kinds == 1) & (lower == 0) & (upper == 1)
    groups = {
        "binary": binary,
        "general_integer": (kinds == 1) & ~binary,
        "continuous": kinds == 0,
        "semi_integer": kinds == 3,
        "semi_continuous": kinds == 2,
        "other": kinds > 3,
        "restricted_binary_domain": (kinds == 1) & (lower >= 0) & (upper <= 1) & ~binary,
        "fixed": finite_lb & (lower == upper),
        "free": ~finite_lb & ~finite_ub,
        "lower_only": finite_lb & ~finite_ub,
        "upper_only": ~finite_lb & finite_ub,
        "boxed": finite_lb & finite_ub & (lower != upper),
        "zero_lb": lower == 0,
        "zero_ub": upper == 0,
    }
    counts = {key: int(value.sum()) for key, value in groups.items()}
    result.counts("vars", counts, kinds.size)
    result.histogram_counts("vars.types", (counts[key] for key in VARIABLE_TYPES))
    result.counts(
        "bounds",
        {
            "fixed": counts["fixed"],
            "negative_lower": (finite_lb & (lower < 0)).sum(),
            "positive_upper": (finite_ub & (upper > 0)).sum(),
        },
        kinds.size,
    )
    return binary, (kinds == 1) | (kinds == 3)


def bound_stats(result, prefix, lower, upper):
    finite_lb, finite_ub = np.isfinite(lower), np.isfinite(upper)
    both = finite_lb & finite_ub
    sides = np.concatenate((lower[finite_lb], upper[finite_ub]))
    result.stats(f"{prefix}.finite_lower", lower[finite_lb])
    result.stats(f"{prefix}.finite_upper", upper[finite_ub])
    with np.errstate(over="ignore", invalid="ignore"):
        result.stats(f"{prefix}.finite_width", upper[both] - lower[both])
    result.stats(f"{prefix}.abs_nonzero_bound", np.abs(sides[sides != 0]))
    if prefix == "rhs":
        rhs = np.concatenate((lower[finite_lb], upper[finite_ub & (upper != lower)]))
        absolute_rhs = np.abs(rhs[rhs != 0])
        result.stats("rhs.abs_nonzero_rhs", absolute_rhs)
        result.put("rhs.zero_rhs_fraction", fraction((rhs == 0).sum(), rhs.size))
        result.put("rhs.log10_dynamism", dynamism(absolute_rhs))


def row_counts(values, rows, count):
    return np.bincount(rows, weights=values, minlength=count).astype(np.int64)


def row_structure(result, matrix, rows, lower, upper, binary_degree, integer_degree):
    degree = np.diff(matrix.indptr)
    total = lower.size
    low, high = np.isfinite(lower), np.isfinite(upper)
    equal = low & high & (lower == upper)
    empty = degree == 0
    feasible_empty = (lower <= 0) & (upper >= 0)
    masks = (
        equal,
        low & ~high,
        ~low & high,
        low & high & ~equal,
        ~low & ~high,
        empty,
        empty & feasible_empty,
        empty & ~feasible_empty,
    )
    names = ROW_TYPES + ("empty", "redundant_empty_candidate", "contradictory_empty_candidate")
    result.counts("rows", {name: mask.sum() for name, mask in zip(names, masks)}, total)
    degree_masks = {
        name: values
        for name, values in zip(
            DEGREES,
            (
                degree,
                np.bincount(matrix.indices, minlength=matrix.shape[1]),
                binary_degree,
                integer_degree,
            ),
        )
    }
    for name, values in degree_masks.items():
        result.stats(f"degree.{name}", values, integer=True)
        result.counts(
            f"degree.{name}",
            {
                "zero": (values == 0).sum(),
                "singleton": (values == 1).sum(),
                "doubleton": (values == 2).sum(),
                "ge32": (values >= 32).sum(),
                "ge256": (values >= 256).sum(),
                "ge1024": (values >= 1024).sum(),
            },
            values.size,
        )
    for name in ("row_nnz", "col_nnz"):
        result.histogram(f"degree.{name}", degree_masks[name])

    positive = row_counts(matrix.data > 0, rows, total) == degree
    negative = row_counts(matrix.data < 0, rows, total) == degree
    binary_only = (binary_degree == degree) & ~empty
    eligible = binary_only & (positive | negative)
    unit = eligible & (row_counts(np.abs(matrix.data) == 1, rows, total) == degree)
    lower_normalized = np.where(negative, -upper, lower)
    upper_normalized = np.where(negative, -lower, upper)
    low, high = np.isfinite(lower_normalized), np.isfinite(upper_normalized)
    lower_int = low & (np.floor(lower_normalized) == lower_normalized)
    upper_int = high & (np.floor(upper_normalized) == upper_normalized)
    counts = {
        "binary_only": binary_only,
        "unit_binary": unit,
        "packing": unit & high & ~equal & (upper_normalized == 1),
        "covering": unit & low & ~equal & (lower_normalized == 1),
        "partitioning": unit & equal & (upper_normalized == 1),
        "cardinality_upper": unit & ~equal & upper_int & (upper_normalized != 1),
        "cardinality_lower": unit & ~equal & lower_int & (lower_normalized != 1),
        "cardinality_equality": unit & equal & upper_int & (upper_normalized != 1),
        "knapsack_upper": eligible & ~unit & high & ~equal,
        "knapsack_lower": eligible & ~unit & low & ~equal,
        "knapsack_equality": eligible & ~unit & equal,
        "mixed_integer_linear": (integer_degree > 0) & (integer_degree < degree),
        "continuous_only": (integer_degree == 0) & ~empty,
        "general": ~eligible,
    }
    result.counts("class", {key: mask.sum() for key, mask in counts.items()}, total)
    eligible_count = int(eligible.sum())
    for key, mask in counts.items():
        result.put(
            f"class.{key}.eligible_fraction", fraction((mask & eligible).sum(), eligible_count)
        )
    available = np.ones(total, dtype=bool)
    primary = {}
    for key in PRIMARY[:-1]:
        identified = counts[key] & available
        primary[key] = int(identified.sum())
        available &= ~identified
    primary["other"] = int(available.sum())
    result.counts("class.primary", primary, total)
    result.counts(
        "class", {"eligible_binary": eligible_count, "recognized": total - primary["other"]}, total
    )
    result.histogram_counts("class.labels", (int(counts[key].sum()) for key in ROW_LABELS))
    return np.select(masks[:4], np.arange(4), default=4).astype(np.uint8)


def graph_labels(matrix):
    rows, cols = matrix.shape
    size = rows + cols
    graph = sparse.csr_matrix(
        (
            np.ones(matrix.nnz, dtype=np.int8),
            matrix.indices.astype(np.int64) + rows,
            np.concatenate((matrix.indptr, np.full(cols, matrix.nnz))),
        ),
        shape=(size, size),
    )
    return connected_components(graph, directed=False, return_labels=True)[1]


def graph_structure(result, matrix, rows):
    row_count, col_count = matrix.shape
    row_degree = np.diff(matrix.indptr)
    col_degree = np.bincount(matrix.indices, minlength=col_count)
    labels = graph_labels(matrix)
    sizes = np.bincount(labels)
    biggest = int(sizes.argmax()) if sizes.size else -1
    result.stats("graph.component_size", sizes, integer=True)
    result.histogram("graph.component_size", sizes)
    for key, value in {
        "vertices": row_count + col_count,
        "edges": matrix.nnz,
        "components": sizes.size,
        "isolated_rows": (row_degree == 0).sum(),
        "isolated_cols": (col_degree == 0).sum(),
    }.items():
        result.put(f"graph.{key}", int(value))
    for side, values in {
        "row": labels[:row_count],
        "col": labels[row_count:],
        "edge": labels[rows],
    }.items():
        result.put(
            f"graph.largest_{side}_fraction", fraction((values == biggest).sum(), values.size)
        )

    def hubs(degree, key):
        percentile = result.features[f"degree.{key}.p99"]
        return degree >= max(256, math.ceil(percentile or 0))

    hub_rows, hub_cols = hubs(row_degree, "row_nnz"), hubs(col_degree, "col_nnz")
    if hub_rows.any() or hub_cols.any():
        remaining = matrix[~hub_rows][:, ~hub_cols]
        reduced_labels = graph_labels(remaining)
        retained_rows = int((~hub_rows).sum())
        row_labels = np.full(row_count, -1)
        col_labels = np.full(col_count, -1)
        row_labels[~hub_rows], col_labels[~hub_cols] = (
            reduced_labels[:retained_rows],
            reduced_labels[retained_rows:],
        )

        def linking(csr, hub, other_labels):
            result = 0
            for index in np.flatnonzero(hub):
                start, end = csr.indptr[index : index + 2]
                neighbours = other_labels[csr.indices[start:end]]
                neighbours = neighbours[neighbours >= 0]
                result += bool(neighbours.size and neighbours.min() != neighbours.max())
            return result

        linking_rows = linking(matrix, hub_rows, col_labels)
        linking_cols = linking(matrix.T.tocsr(), hub_cols, row_labels)
        reduced_sizes = np.bincount(reduced_labels)
    else:
        linking_rows = linking_cols = 0
        reduced_sizes = sizes
    largest = int(reduced_sizes.max()) if reduced_sizes.size and reduced_sizes.max() > 1 else 0
    result.put("decomp.nontrivial_components", int((reduced_sizes >= 2).sum()))
    result.put("decomp.largest_component_fraction", fraction(largest, reduced_sizes.sum()))
    result.put("decomp.hub_row_fraction", fraction(hub_rows.sum(), row_count))
    result.put("decomp.hub_col_fraction", fraction(hub_cols.sum(), col_count))
    result.put("decomp.linking_row_fraction", fraction(linking_rows, row_count))
    result.put("decomp.linking_col_fraction", fraction(linking_cols, col_count))


def repetitions(result, matrix, prefix, domain_types, counterpart_types, lower, upper, goal=None):
    schemes = ("structural", "exact") if goal is None else ("structural", "exact", "type_aware")
    for scheme in schemes:

        def signature(index):
            start, end = matrix.indptr[index : index + 2]
            positions = matrix.indices[start:end]
            coords = positions.astype(">i8").tobytes()
            other_types = counterpart_types[positions].tobytes()
            own_type = (
                bytes((domain_types[index],)) if goal is None or scheme != "structural" else b""
            )
            attributes = b""
            if scheme == "exact":
                attributes = matrix.data[start:end].astype(">f8").tobytes() + struct.pack(
                    ">dd",
                    float(lower[index] or 0),
                    float(upper[index] or 0),
                )
                if goal is not None:
                    attributes += struct.pack(">d", float(goal[index] or 0))
            return (coords, other_types, own_type, attributes)

        groups = {}
        collisions = {}
        for index in range(domain_types.size):
            tokens = signature(index)
            hasher = hashlib.sha256()
            for token in tokens:
                hasher.update(token)
            key = hasher.digest()
            if key not in groups:
                groups[key] = [index, 1]
                continue
            bucket = groups[key]
            if signature(bucket[0]) == tokens:
                bucket[1] += 1
                continue
            candidates = collisions.setdefault(key, [])
            for candidate in candidates:
                if signature(candidate[0]) == tokens:
                    candidate[1] += 1
                    break
            else:
                candidates.append([index, 1])
        counts = Counter(count for _, count in groups.values() if count > 1)
        counts.update(count for group in collisions.values() for _, count in group if count > 1)
        result.put(f"repeat.{prefix}.{scheme}.groups", sum(counts.values()))
        result.put(
            f"repeat.{prefix}.{scheme}.covered_fraction",
            fraction(sum(size * count for size, count in counts.items()), domain_types.size),
        )


def analyze(matrix, lower, upper, row_lower, row_upper, costs, kinds, sense, offset):
    result = Aggregate()
    csr, csc = matrix.tocsr(), matrix.tocsc()
    row_count, col_count = matrix.shape
    nnz = matrix.nnz
    rows = np.repeat(np.arange(row_count), np.diff(csr.indptr))
    absolute = np.abs(csr.data)
    log_abs = np.log10(absolute)
    columns = csr.indices
    binary, integer = column_groups(result, kinds, lower, upper)
    for key, value in {
        "rows": row_count,
        "cols": col_count,
        "nnz": nnz,
        "density": fraction(nnz, row_count * col_count),
        "rows_per_col": fraction(row_count, col_count),
        "nnz_per_row": fraction(nnz, row_count),
        "nnz_per_col": fraction(nnz, col_count),
    }.items():
        result.put(f"size.{key}", value)
    types = row_structure(
        result,
        csr,
        rows,
        row_lower,
        row_upper,
        row_counts(binary[columns], rows, row_count),
        row_counts(integer[columns], rows, row_count),
    )
    for key, mask in {
        "positive": csr.data > 0,
        "negative": csr.data < 0,
        "unit_abs": absolute == 1,
        "integral": csr.data == np.floor(csr.data),
        "binary_column_nnz": binary[columns],
        "integer_column_nnz": integer[columns],
    }.items():
        result.put(f"matrix.{key}_fraction", fraction(mask.sum(), nnz))
    result.stats("matrix.abs_nonzero_coef", absolute)
    result.stats("scale.log10_abs_coef", log_abs)
    result.histogram("scale.log10_abs_coef", log_abs)
    result.put("scale.min_abs", float(absolute.min()) if nnz else None)
    result.put("scale.max_abs", float(absolute.max()) if nnz else None)
    result.put("scale.log10_dynamism", dynamism(absolute))
    for side, arr in (("row", csr), ("col", csc)):
        starts = arr.indptr[:-1][np.diff(arr.indptr) > 0]
        values = np.abs(arr.data)
        spread = np.log10(np.maximum.reduceat(values, starts)) - np.log10(
            np.minimum.reduceat(values, starts)
        )
        result.stats(f"scale.{side}_log10_dynamism", spread)

    support = costs != 0
    used = costs[support]
    result.put("objective.sense", sense)
    result.put("objective.offset", float(offset))
    result.put("objective.nonzero_count", int(used.size))
    result.put("objective.nonzero_fraction", fraction(used.size, col_count))
    for key, mask in {
        "positive": used > 0,
        "negative": used < 0,
        "integral": used == np.floor(used),
        "binary_support": binary[support],
        "integer_support": integer[support],
    }.items():
        result.put(f"objective.{key}_fraction", fraction(mask.sum(), used.size))
    result.stats("objective.abs_nonzero_obj", np.abs(used))
    result.put("objective.log10_dynamism", dynamism(np.abs(used)))
    bound_stats(result, "rhs", row_lower, row_upper)
    bound_stats(result, "bounds", lower, upper)
    graph_structure(result, csr, rows)
    repetitions(result, csr, "row", types, kinds, row_lower, row_upper)
    repetitions(result, csc.T.tocsr(), "col", kinds, types, lower, upper, costs)
    return result
