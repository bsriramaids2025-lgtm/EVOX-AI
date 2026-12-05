"""Real-dataset validation, experiment tracking, and classification reports."""

from evox.benchmarking.analysis import (
    analyze_predictions,
    compare_experiments,
    compare_independent_experiments,
    training_diagnostics,
)
from evox.benchmarking.runner import (
    BenchmarkingError,
    load_benchmark_plan,
    run_benchmark_experiment,
    validate_benchmark,
)

__all__ = [
    "BenchmarkingError",
    "analyze_predictions",
    "compare_experiments",
    "compare_independent_experiments",
    "load_benchmark_plan",
    "run_benchmark_experiment",
    "training_diagnostics",
    "validate_benchmark",
]
