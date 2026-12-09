"""Stable feature and event vocabularies shared by the runner and MBP validators."""

from miprism.protocol.canonical import canonical, digest

FEATURE_SPEC = "model-features-v1"
METRIC_SPEC = "metrics-v1"
QUANTILES = {"p10": 0.10, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p90": 0.90, "p99": 0.99}
STATISTICS = ("count", "min", "max", "mean", "std", *QUANTILES)
SAMPLE_LIMIT = 65_536
DEGREE_EDGES = (0, 1, 2, 3, *(2**n for n in range(2, 21)))
COEF_EDGES = (-324, *range(-300, 301, 20), 309)
VARIABLE_TYPES = (
    "binary",
    "general_integer",
    "continuous",
    "semi_integer",
    "semi_continuous",
    "other",
)
VARIABLE_BOUNDS = ("fixed", "free", "lower_only", "upper_only", "boxed", "zero_lb", "zero_ub")
ROW_TYPES = ("equality", "lower_only", "upper_only", "ranged", "free")
ROW_TESTS = ("empty", "redundant_empty_candidate", "contradictory_empty_candidate")
DEGREES = ("row_nnz", "col_nnz", "binary_nnz_per_row", "integer_nnz_per_row")
DEGREE_TESTS = ("zero", "singleton", "doubleton", "ge32", "ge256", "ge1024")
ROW_LABELS = (
    "binary_only",
    "unit_binary",
    "packing",
    "covering",
    "partitioning",
    "cardinality_upper",
    "cardinality_lower",
    "cardinality_equality",
    "knapsack_upper",
    "knapsack_lower",
    "knapsack_equality",
    "mixed_integer_linear",
    "continuous_only",
    "general",
)
PRIMARY = (
    "partitioning",
    "packing",
    "covering",
    "cardinality_equality",
    "cardinality_upper",
    "cardinality_lower",
    "knapsack_equality",
    "knapsack_upper",
    "knapsack_lower",
    "other",
)
DISTRIBUTIONS = {
    **{f"degree.{name}": ("nonzeros", f"degree.{name}") for name in DEGREES},
    "matrix.abs_nonzero_coef": ("coefficient", "absolute nonzero matrix coefficients"),
    "scale.row_log10_dynamism": ("log10_ratio", "nonempty rows"),
    "scale.col_log10_dynamism": ("log10_ratio", "nonempty columns"),
    "scale.log10_abs_coef": ("log10_coefficient", "nonzero matrix coefficients"),
    "objective.abs_nonzero_obj": (
        "objective_coefficient",
        "absolute nonzero objective coefficients",
    ),
    "rhs.finite_lower": ("bound_value", "finite row lower bounds"),
    "rhs.finite_upper": ("bound_value", "finite row upper bounds"),
    "rhs.finite_width": ("bound_value", "rows with two finite bounds"),
    "rhs.abs_nonzero_bound": (
        "bound_value",
        "all finite nonzero row sides; ranged rows contribute both",
    ),
    "rhs.abs_nonzero_rhs": (
        "bound_value",
        "one RHS for single-sided and equality rows, both for ranged rows",
    ),
    "bounds.finite_lower": ("bound_value", "finite column lower bounds"),
    "bounds.finite_upper": ("bound_value", "finite column upper bounds"),
    "bounds.finite_width": ("bound_value", "columns with two finite bounds"),
    "bounds.abs_nonzero_bound": ("bound_value", "all finite nonzero column bounds"),
    "graph.component_size": ("vertices", "components including isolated vertices"),
}
HISTOGRAMS = {
    "degree.row_nnz": DEGREE_EDGES,
    "degree.col_nnz": DEGREE_EDGES,
    "scale.log10_abs_coef": COEF_EDGES,
    "graph.component_size": DEGREE_EDGES,
    "vars.types": tuple(range(len(VARIABLE_TYPES))),
    "class.labels": tuple(range(len(ROW_LABELS))),
}


def feature_registry() -> dict:
    fields = {}

    def add(group, keys, kind, unit, population):
        for key in keys:
            fields[f"{group}.{key}"] = {"type": kind, "unit": unit, "population": population}

    def counts(group, keys, population):
        add(group, [f"{key}.count" for key in keys], "uint", "count", population)
        add(group, [f"{key}.fraction" for key in keys], "fraction", "fraction", population)

    add("size", ("rows", "cols", "nnz"), "uint", "count", "canonical matrix")
    add("size", ("density",), "fraction", "fraction", "row/column positions")
    add(
        "size",
        ("rows_per_col", "nnz_per_row", "nnz_per_col"),
        "number",
        "ratio",
        "canonical matrix",
    )
    counts("vars", VARIABLE_TYPES + VARIABLE_BOUNDS + ("restricted_binary_domain",), "columns")
    counts("rows", ROW_TYPES + ROW_TESTS, "rows")
    counts("class", ROW_LABELS, "rows")
    counts("class.primary", PRIMARY, "rows")
    add(
        "class",
        (f"{label}.eligible_fraction" for label in ROW_LABELS),
        "fraction",
        "fraction",
        "eligible binary rows",
    )
    counts(
        "class",
        (
            "eligible_binary",
            "recognized",
        ),
        "rows",
    )
    for name in DEGREES:
        counts(f"degree.{name}", DEGREE_TESTS, name)
    add(
        "matrix",
        (
            "positive_fraction",
            "negative_fraction",
            "unit_abs_fraction",
            "integral_fraction",
            "binary_column_nnz_fraction",
            "integer_column_nnz_fraction",
        ),
        "fraction",
        "fraction",
        "matrix nonzeros",
    )
    add("scale", ("min_abs", "max_abs"), "number", "coefficient", "matrix nonzeros")
    add("scale", ("log10_dynamism",), "number", "log10_ratio", "matrix nonzeros")
    add("objective", ("sense",), "sense", "enum", "objective")
    add("objective", ("offset",), "number", "objective_value", "objective")
    add("objective", ("nonzero_count",), "uint", "count", "columns")
    add("objective", ("nonzero_fraction",), "fraction", "fraction", "columns")
    add(
        "objective",
        (
            "positive_fraction",
            "negative_fraction",
            "integral_fraction",
            "binary_support_fraction",
            "integer_support_fraction",
        ),
        "fraction",
        "fraction",
        "nonzero objective coefficients",
    )
    add("objective", ("log10_dynamism",), "number", "log10_ratio", "nonzero objective coefficients")
    add("rhs", ("zero_rhs_fraction",), "fraction", "fraction", "finite RHS values")
    add("rhs", ("log10_dynamism",), "number", "log10_ratio", "finite nonzero RHS values")
    counts("bounds", ("fixed", "negative_lower", "positive_upper"), "columns")
    add(
        "graph",
        ("vertices", "edges", "components", "isolated_rows", "isolated_cols"),
        "uint",
        "count",
        "bipartite support graph",
    )
    add(
        "graph",
        ("largest_row_fraction", "largest_col_fraction", "largest_edge_fraction"),
        "fraction",
        "fraction",
        "corresponding rows, columns or edges",
    )
    add("decomp", ("nontrivial_components",), "uint", "count", "graph after removing hubs")
    add(
        "decomp",
        (
            "hub_row_fraction",
            "hub_col_fraction",
            "linking_row_fraction",
            "linking_col_fraction",
            "largest_component_fraction",
        ),
        "fraction",
        "fraction",
        "corresponding rows, columns or retained vertices",
    )
    for side in ("row", "col"):
        for scheme in ("structural", "exact") + (("type_aware",) if side == "col" else ()):
            key = f"{side}.{scheme}"
            add(
                "repeat", (f"{key}.groups",), "uint", "count", f"{side} groups of size at least two"
            )
            add("repeat", (f"{key}.covered_fraction",), "fraction", "fraction", f"{side} count")
    for base, (unit, population) in DISTRIBUTIONS.items():
        add(base, ("count",), "uint", "count", population)
        add(base, STATISTICS[1:], "number", unit, population)
    return {
        "id": FEATURE_SPEC,
        "fields": fields,
        "histograms": {key: list(value) for key, value in HISTOGRAMS.items()},
        "variable_type_order": list(VARIABLE_TYPES),
        "constraint_label_order": list(ROW_LABELS),
        "primary_precedence": list(PRIMARY),
        "quantiles": {
            "definition": "linear interpolation at (N-1)*p",
            "probabilities": QUANTILES,
            "sample_limit": SAMPLE_LIMIT,
            "sampling": "evenly spaced canonical positions",
        },
        "null_population": "count zero, all other statistics null",
        "std": "population",
        "hub": "degree >= max(256, ceil(exact p99)); remove both sides",
        "binary": "integer type with exact bounds [0,1]; restricted domains separately counted",
    }


FEATURE_REGISTRY = feature_registry()
FEATURE_FIELDS = FEATURE_REGISTRY["fields"]
FEATURE_REGISTRY_DIGEST = digest(canonical(FEATURE_REGISTRY))

SOURCES = (
    "worker",
    "executor",
    "highs.mip_callback",
    "highs.log",
    "highs.final",
    "scip.event",
    "scip.log",
    "scip.concurrent_log",
    "scip.final",
    "cgroup_v2",
)
SOLVER_PROGRESS = (
    "highs.mip_callback",
    "highs.log",
    "scip.event",
    "scip.log",
    "scip.concurrent_log",
)
SOLVER_SUMMARIES = ("highs.log", "highs.final", "scip.event", "scip.log", "scip.final")
PHASES = ("setup", "read_model", "presolve", "root", "search", "finalize", "unknown")


def metric_registry() -> dict:
    fields = {}

    def add(ids, kind, unit, sources, semantics, stages=PHASES, scope="source"):
        for key in ids:
            fields[key] = {
                "type": kind,
                "unit": unit,
                "sources": list(sources),
                "scope": scope,
                "semantics": semantics,
                "stages": list(stages),
                "capability": f"observe:{key}",
                "objective_space": (
                    "original"
                    if key.startswith("bound.")
                    else "source_specific"
                    if key.endswith("lp_objective")
                    else None
                ),
                "precision": {
                    "highs.log": "display_rounded",
                    "scip.log": "display_rounded",
                    "scip.concurrent_log": "display_rounded",
                    "default": "native",
                },
            }

    add(
        ("bound.primal", "bound.dual"),
        "extended",
        "objective",
        SOLVER_PROGRESS,
        "global original objective bounds",
        scope="global",
    )
    add(
        ("gap.native",),
        "extended",
        "fraction",
        SOLVER_PROGRESS,
        "native solver gap formula",
        scope="global",
    )
    add(
        ("work.nodes_processed", "work.lp_iterations"),
        "uint",
        "count",
        ("highs.mip_callback", "highs.log", "highs.final", "scip.event", "scip.log", "scip.final"),
        "cumulative as defined by source and epoch",
    )
    add(
        ("work.nodes_open",),
        "uint",
        "count",
        ("scip.event", "scip.log", "highs.log"),
        "instantaneous",
    )
    add(
        (
            "work.solutions_found",
            "work.cuts_applied",
            "scip.work.total_nodes",
            "scip.work.current_nodes",
            "scip.work.lps",
            "scip.work.best_solutions_found",
        ),
        "uint",
        "count",
        ("scip.event", "scip.log", "scip.final"),
        "native cumulative counter",
    )
    add(
        ("highs.work.cuts_in_pool", "highs.work.active_cuts", "highs.work.conflicts"),
        "uint",
        "count",
        ("highs.log",),
        "native displayed counter",
    )
    add(("tree.depth",), "uint", "level", ("scip.event", "scip.log"), "focused node depth")
    add(
        (
            "presolve.rows_before",
            "presolve.cols_before",
            "presolve.nnz_before",
            "presolve.rows_after",
            "presolve.cols_after",
            "presolve.nnz_after",
            "presolve.rounds",
        ),
        "uint",
        "count",
        SOLVER_SUMMARIES,
        "source counts; SCIP after counts refer to the transformed problem",
        ("presolve", "unknown"),
    )
    add(
        (
            "presolve.rows_eliminated_fraction",
            "presolve.cols_eliminated_fraction",
            "presolve.nnz_eliminated_fraction",
        ),
        "number",
        "fraction",
        ("highs.log",),
        "one minus reduced/original dimension; permits expansion",
        ("presolve",),
    )
    add(
        ("presolve.status",),
        "presolve_status",
        "enum",
        ("highs.log", "scip.log"),
        "native summary status",
        ("presolve",),
    )
    add(
        ("root.initial_lp_time_s",),
        "nonnegative",
        "seconds",
        ("scip.event", "scip.log"),
        "time to first observed root LP",
        ("root",),
    )
    add(
        (
            "root.initial_lp_iterations",
            "root.lp_count",
            "root.cuts_applied",
            "root.fractional_candidates",
        ),
        "uint",
        "count",
        ("scip.event", "scip.log"),
        "native root counters",
        ("root",),
    )
    add(
        ("scip.root.initial_lp_objective", "highs.root.display_relaxation"),
        "extended",
        "objective",
        ("scip.event", "scip.log", "highs.log"),
        "source objective space; distinct from global root bound",
        ("root",),
    )
    add(
        ("root.final_dual_bound",),
        "extended",
        "objective",
        ("scip.event", "scip.final"),
        "original objective-space final root bound",
        ("root",),
    )
    fields["root.final_dual_bound"]["objective_space"] = "original"
    add(
        ("resource.cpu_usage_ns", "resource.cpu_user_ns", "resource.cpu_system_ns"),
        "uint",
        "ns",
        ("cgroup_v2",),
        "usage in measured subtree",
        ("unknown",),
        "cgroup",
    )
    add(
        (
            "resource.memory_current_bytes",
            "resource.memory_peak_bytes",
            "resource.io_read_bytes",
            "resource.io_write_bytes",
        ),
        "uint",
        "bytes",
        ("cgroup_v2",),
        "subtree instantaneous memory, peak memory, or cumulative I/O",
        ("unknown",),
        "cgroup",
    )
    add(
        ("resource.oom_events", "resource.oom_kills"),
        "uint",
        "count",
        ("cgroup_v2",),
        "cumulative subtree events",
        ("unknown",),
        "cgroup",
    )
    add(
        ("resource.cpu_utilization", "resource.cpu_allocation_fraction"),
        "nonnegative",
        "fraction",
        ("cgroup_v2",),
        "CPU delta / elapsed delta, allocation fraction divided by CPU count",
        ("unknown",),
        "cgroup",
    )
    return {"id": METRIC_SPEC, "fields": fields}


METRIC_REGISTRY = metric_registry()
METRIC_FIELDS = METRIC_REGISTRY["fields"]
METRIC_REGISTRY_DIGEST = digest(canonical(METRIC_REGISTRY))
