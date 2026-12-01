"""tracelens CLI: build, maintain, and test against golden datasets for LLM agents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from tracelens.analyzer.batch import analyze_batch
from tracelens.analyzer.bottlenecks import DEFAULT_LATENCY_THRESHOLD
from tracelens.analyzer.comparison import compare_traces
from tracelens.analyzer.cost import DEFAULT_COST_THRESHOLD
from tracelens.analyzer.engine import AnalyzerConfig, analyze_trace
from tracelens.analyzer.retrieval import DEFAULT_MIN_DOCUMENTS
from tracelens.analyzer.token_usage import DEFAULT_TOKEN_THRESHOLD
from tracelens.experiments.comparison import compare_experiments
from tracelens.experiments.runner import run_experiment
from tracelens.models.dataset import Dataset
from tracelens.models.loop_config import LoopConfig
from tracelens.models.trace import ExecutionTrace
from tracelens.reporters.json_reporter import (
    batch_to_json,
    comparison_to_json,
    experiment_comparison_to_json,
    to_json,
)
from tracelens.reporters.text import (
    render_batch_text,
    render_comparison_text,
    render_experiment_comparison_text,
    render_text,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracelens",
        description="Build, maintain, and test against golden datasets for LLM agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # === analyze command ===
    analyze = subparsers.add_parser(
        "analyze", help="Analyze an execution trace JSON file and print a review."
    )
    analyze.add_argument(
        "trace_path",
        help="Path to a JSON execution trace file, or a directory of them "
        "(all *.json files inside, non-recursive) for a batch summary.",
    )
    analyze.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format."
    )
    _add_threshold_args(analyze)

    # === compare command ===
    compare = subparsers.add_parser(
        "compare",
        help="Analyze multiple execution traces and print a side-by-side comparison.",
    )
    compare.add_argument(
        "trace_paths",
        nargs="+",
        help="Paths to two or more JSON execution trace files, or a directory "
        "containing them (all *.json files inside, non-recursive).",
    )
    compare.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format."
    )
    compare.add_argument(
        "--labels",
        help="Comma-separated labels, one per trace path, in the same order "
        "(default: each file's name without extension).",
    )
    _add_threshold_args(compare)

    # === experiment command ===
    experiment = subparsers.add_parser(
        "experiment",
        help="Run two or more loop configs over the same dataset and print a ranked comparison.",
    )
    experiment.add_argument("dataset_path", help="Path to a dataset JSON file.")
    experiment.add_argument(
        "--config",
        dest="configs",
        action="append",
        required=True,
        help="Path to a loop config JSON file. Repeat for each config to "
        "compare (at least two required).",
    )
    experiment.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format."
    )
    experiment.add_argument(
        "--labels",
        help="Comma-separated labels, one per --config, in the same order "
        "(default: each config's 'name' field).",
    )
    _add_threshold_args(experiment)

    # === run command (with regression gate) ===
    run_cmd = subparsers.add_parser(
        "run",
        help="Run evaluation and optionally compare against baseline with regression gate.",
    )
    run_cmd.add_argument("dataset_path", help="Path to a dataset JSONL file.")
    run_cmd.add_argument(
        "--config",
        dest="configs",
        action="append",
        help="Path to a loop config JSON file. Repeat for each config.",
    )
    run_cmd.add_argument(
        "--format", choices=("text", "json", "html"), default="text", help="Output format."
    )
    run_cmd.add_argument("--report", metavar="PATH", help="Path to save HTML report.")
    run_cmd.add_argument("--output", "-o", metavar="PATH", help="Path to save results JSON.")
    run_cmd.add_argument(
        "--baseline",
        metavar="PATH",
        help="Path to baseline results JSON for regression comparison.",
    )
    run_cmd.add_argument(
        "--fail-on-drop",
        type=float,
        metavar="PTS",
        help="Exit non-zero if success rate drops by more than PTS (e.g., 0.05 = 5%%) "
        "and the drop is statistically significant.",
    )
    run_cmd.add_argument(
        "--repeats", type=int, default=1, help="Number of times to repeat each item (default: 1)."
    )
    _add_threshold_args(run_cmd)

    # === dataset command (with subcommands) ===
    dataset = subparsers.add_parser(
        "dataset",
        help="Golden dataset management commands.",
    )
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)

    # dataset generate
    gen = dataset_sub.add_parser(
        "generate",
        help="Generate draft Q&A pairs from documents.",
    )
    gen.add_argument(
        "--docs", required=True, help="Path to document file or directory to generate from."
    )
    gen.add_argument(
        "--output", "-o", required=True, help="Path to output JSONL file for draft items."
    )
    gen.add_argument(
        "--num-questions",
        type=int,
        default=5,
        help="Number of questions to generate per document (default: 5).",
    )
    gen.add_argument("--tags", help="Comma-separated tags to suggest for generated items.")

    # dataset review
    review = dataset_sub.add_parser(
        "review",
        help="Review draft items and promote to golden status.",
    )
    review.add_argument("dataset_path", help="Path to dataset JSONL file containing drafts.")
    review.add_argument(
        "--output", "-o", help="Path to save reviewed dataset (default: overwrite input)."
    )
    review.add_argument(
        "--accept-all", action="store_true", help="Accept all drafts without interactive review."
    )

    # dataset check
    check = dataset_sub.add_parser(
        "check",
        help="Check dataset health (duplicates, coverage, missing fields).",
    )
    check.add_argument("dataset_path", help="Path to dataset JSONL file.")
    check.add_argument("--format", choices=("text", "json"), default="text", help="Output format.")
    check.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.85,
        help="Threshold for near-duplicate detection (0-1, default: 0.85).",
    )
    check.add_argument(
        "--past-run",
        metavar="PATH",
        help="Path to past run results JSON for saturated item detection.",
    )

    # === judge command (with subcommands) ===
    judge = subparsers.add_parser(
        "judge",
        help="LLM judge management commands.",
    )
    judge_sub = judge.add_subparsers(dest="judge_command", required=True)

    # judge calibrate
    calibrate = judge_sub.add_parser(
        "calibrate",
        help="Measure judge agreement with human labels (Cohen's kappa).",
    )
    calibrate.add_argument(
        "labels_path", help="Path to CSV file with columns: item_id, human_label, judge_label"
    )
    calibrate.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format."
    )

    return parser


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    """Add common threshold arguments to a parser."""
    parser.add_argument(
        "--min-documents",
        type=int,
        default=DEFAULT_MIN_DOCUMENTS,
        help="Minimum documents a retrieval step should return before it's flagged.",
    )
    parser.add_argument(
        "--latency-threshold",
        type=float,
        default=DEFAULT_LATENCY_THRESHOLD,
        help="Share (0-1) of total execution time a tool/retrieval step must "
        "reach to be flagged as a latency bottleneck.",
    )
    parser.add_argument(
        "--token-threshold",
        type=float,
        default=DEFAULT_TOKEN_THRESHOLD,
        help="Share (0-1) of total LLM tokens a single step must reach to be "
        "flagged as token concentration.",
    )
    parser.add_argument(
        "--cost-threshold",
        type=float,
        default=DEFAULT_COST_THRESHOLD,
        help="Share (0-1) of total run cost a single step must reach to be "
        "flagged as cost concentration.",
    )


def _config_from_args(args: argparse.Namespace) -> AnalyzerConfig:
    return AnalyzerConfig(
        latency_threshold=args.latency_threshold,
        token_threshold=args.token_threshold,
        cost_threshold=args.cost_threshold,
        min_documents=args.min_documents,
    )


def _run_analyze(args: argparse.Namespace) -> int:
    path = Path(args.trace_path)
    if path.is_dir():
        return _run_analyze_batch(path, args)

    try:
        trace = ExecutionTrace.load(args.trace_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    review = analyze_trace(trace, _config_from_args(args))

    if args.format == "json":
        print(to_json(review))
    else:
        print(render_text(review))

    return 0


def _run_analyze_batch(directory: Path, args: argparse.Namespace) -> int:
    trace_paths = sorted(directory.glob("*.json"))
    if not trace_paths:
        print(f"Error: no *.json trace files found in '{directory}'.", file=sys.stderr)
        return 1

    labeled_traces = []
    for trace_path in trace_paths:
        try:
            labeled_traces.append((trace_path.stem, ExecutionTrace.load(trace_path)))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"Error loading '{trace_path}': {exc}", file=sys.stderr)
            return 1

    summary = analyze_batch(labeled_traces, _config_from_args(args))

    if args.format == "json":
        print(batch_to_json(summary))
    else:
        print(render_batch_text(summary))

    return 0


def _expand_trace_paths(paths: list[str]) -> list[str]:
    """Expand any directory argument into the sorted *.json files inside it."""
    expanded = []
    for path in paths:
        candidate = Path(path)
        if candidate.is_dir():
            expanded.extend(str(p) for p in sorted(candidate.glob("*.json")))
        else:
            expanded.append(path)
    return expanded


def _run_compare(args: argparse.Namespace) -> int:
    trace_paths = _expand_trace_paths(args.trace_paths)

    if len(trace_paths) < 2:
        print(
            "Error: compare requires at least two trace files "
            "(found "
            f"{len(trace_paths)} after resolving paths/directories).",
            file=sys.stderr,
        )
        return 1

    if args.labels:
        labels = [label.strip() for label in args.labels.split(",")]
        if len(labels) != len(trace_paths):
            print(
                f"Error: got {len(labels)} labels for {len(trace_paths)} "
                "trace files — they must match 1:1.",
                file=sys.stderr,
            )
            return 1
    else:
        labels = [Path(path).stem for path in trace_paths]

    labeled_traces = []
    for label, path in zip(labels, trace_paths):
        try:
            labeled_traces.append((label, ExecutionTrace.load(path)))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"Error loading '{path}': {exc}", file=sys.stderr)
            return 1

    comparison = compare_traces(labeled_traces, _config_from_args(args))

    if args.format == "json":
        print(comparison_to_json(comparison))
    else:
        print(render_comparison_text(comparison))

    return 0


def _run_experiment(args: argparse.Namespace) -> int:
    if len(args.configs) < 2:
        print(
            f"Error: experiment requires at least two --config files (found {len(args.configs)}).",
            file=sys.stderr,
        )
        return 1

    try:
        dataset = Dataset.load(args.dataset_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    configs = []
    for path in args.configs:
        try:
            configs.append(LoopConfig.load(path))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"Error loading '{path}': {exc}", file=sys.stderr)
            return 1

    if args.labels:
        labels = [label.strip() for label in args.labels.split(",")]
        if len(labels) != len(configs):
            print(
                f"Error: got {len(labels)} labels for {len(configs)} "
                "config files — they must match 1:1.",
                file=sys.stderr,
            )
            return 1
    else:
        labels = [config.name for config in configs]

    entries = run_experiment(
        dataset, list(zip(labels, configs)), analyzer_config=_config_from_args(args)
    )
    comparison = compare_experiments(entries)

    if args.format == "json":
        print(experiment_comparison_to_json(comparison))
    else:
        print(render_experiment_comparison_text(comparison))

    return 0


def _run_run(args: argparse.Namespace) -> int:
    """Run evaluation with optional baseline comparison and regression gate."""
    from tracelens.analyzer.confidence import (
        VariantStats,
        bootstrap_ci,
        compute_pareto_frontier,
        generate_recommendation,
        is_significantly_different,
        wilson_score_interval,
    )
    from tracelens.dataset.golden import load_dataset as load_golden_dataset
    from tracelens.reporters.html import (
        ReportData,
        ReportItem,
        ReportVariant,
        save_html_report,
    )

    # Load dataset (try JSONL first, fall back to JSON)
    try:
        dataset_path = Path(args.dataset_path)
        if dataset_path.suffix == ".jsonl":
            golden = load_golden_dataset(dataset_path)
            # Convert to Dataset format
            from tracelens.models.dataset import Dataset as LegacyDataset
            from tracelens.models.dataset import DatasetRow

            rows = [
                DatasetRow(
                    id=item.id,
                    input=item.question,
                    reference=item.expected,
                    context="",
                    metadata={"tags": item.tags},
                )
                for item in golden.golden_items
            ]
            dataset = LegacyDataset(name=golden.name, rows=tuple(rows))
        else:
            dataset = Dataset.load(args.dataset_path)
    except Exception as exc:
        print(f"Error loading dataset: {exc}", file=sys.stderr)
        return 1

    # Load configs
    configs = []
    if args.configs:
        for path in args.configs:
            try:
                configs.append(LoopConfig.load(path))
            except Exception as exc:
                print(f"Error loading config '{path}': {exc}", file=sys.stderr)
                return 1
    else:
        # Default config
        configs.append(
            LoopConfig(
                name="default",
                planner={"type": "none"},
                executor={"type": "rag"},
                evaluator={"type": "keyword_overlap"},
                reflection={"enabled": False},
                retries=0,
            )
        )

    # Run experiments
    labeled_configs = [(c.name, c) for c in configs]
    entries = run_experiment(dataset, labeled_configs, analyzer_config=_config_from_args(args))

    # Build variant stats
    variant_stats = []
    all_items = []
    for entry in entries:
        batch = entry.batch
        n_trials = len(batch.entries)
        n_successes = sum(1 for e in batch.entries if e.review.statistics.success)
        success_rate = n_successes / n_trials if n_trials > 0 else 0
        success_ci = wilson_score_interval(n_successes, n_trials)

        costs = [e.review.statistics.total_cost for e in batch.entries]
        total_cost = sum(costs)
        cost_per_success = total_cost / n_successes if n_successes > 0 else 0
        cost_ci = bootstrap_ci(costs, seed=42) if costs else bootstrap_ci([0], seed=42)

        latencies = [e.review.statistics.total_duration_ms for e in batch.entries]
        latency_ci = bootstrap_ci(latencies, seed=42) if latencies else bootstrap_ci([0], seed=42)

        sorted_latencies = sorted(latencies)
        p50 = sorted_latencies[len(sorted_latencies) // 2] if sorted_latencies else 0
        p95_idx = int(len(sorted_latencies) * 0.95)
        p95 = sorted_latencies[min(p95_idx, len(sorted_latencies) - 1)] if sorted_latencies else 0

        variant_stats.append(
            VariantStats(
                name=entry.label,
                n_trials=n_trials,
                n_successes=n_successes,
                success_rate=success_rate,
                success_rate_ci=success_ci,
                total_cost=total_cost,
                cost_per_trial=total_cost / n_trials if n_trials > 0 else 0,
                cost_per_success=cost_per_success,
                cost_ci=cost_ci,
                latency_p50=p50,
                latency_p95=p95,
                latency_ci=latency_ci,
                is_mock=True,  # Assume mock for now
            )
        )

        # Collect items for drilldown
        for batch_entry in batch.entries:
            all_items.append(
                ReportItem(
                    id=batch_entry.label,
                    question=batch_entry.review.task,
                    expected="[from dataset]",
                    actual="[from trace]",
                    passed=batch_entry.review.statistics.success,
                    score=1.0 if batch_entry.review.statistics.success else 0.0,
                    variant=entry.label,
                    cost=batch_entry.review.statistics.total_cost,
                    latency_ms=batch_entry.review.statistics.total_duration_ms,
                )
            )

    # Compute Pareto frontier
    pareto_points = compute_pareto_frontier(
        [
            (v.name, v.success_rate, v.cost_per_success)
            for v in variant_stats
            if v.cost_per_success > 0
        ]
    )
    pareto_names = {p.name for p in pareto_points if p.is_pareto_optimal}

    # Generate recommendation
    recommendation = generate_recommendation(variant_stats)

    # Build report variants
    report_variants = [
        ReportVariant(
            name=v.name,
            success_rate=v.success_rate,
            success_rate_ci=(v.success_rate_ci.lower, v.success_rate_ci.upper),
            n_trials=v.n_trials,
            n_successes=v.n_successes,
            cost_per_success=v.cost_per_success,
            total_cost=v.total_cost,
            avg_latency_ms=v.latency_p50,
            is_pareto_optimal=v.name in pareto_names,
            is_mock=v.is_mock,
        )
        for v in variant_stats
    ]

    # Save results JSON
    results_data = {
        "variants": [
            {
                "name": v.name,
                "success_rate": v.success_rate,
                "success_rate_ci": [v.success_rate_ci.lower, v.success_rate_ci.upper],
                "n_trials": v.n_trials,
                "n_successes": v.n_successes,
                "cost_per_success": v.cost_per_success,
                "total_cost": v.total_cost,
                "is_pareto_optimal": v.name in pareto_names,
            }
            for v in variant_stats
        ],
        "recommendation": recommendation,
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results_data, f, indent=2)
        print(f"Results saved to {args.output}")

    # Regression gate check
    exit_code = 0
    if args.baseline and args.fail_on_drop is not None:
        try:
            with open(args.baseline, "r") as f:
                baseline_data = json.load(f)

            # Compare success rates
            for new_v in variant_stats:
                baseline_v = next(
                    (v for v in baseline_data.get("variants", []) if v["name"] == new_v.name), None
                )
                if baseline_v:
                    baseline_rate = baseline_v["success_rate"]
                    baseline_ci = wilson_score_interval(
                        int(baseline_rate * new_v.n_trials), new_v.n_trials
                    )

                    drop = baseline_rate - new_v.success_rate
                    if drop > args.fail_on_drop:
                        # Check if statistically significant
                        if is_significantly_different(baseline_ci, new_v.success_rate_ci):
                            print(
                                f"REGRESSION: {new_v.name} dropped from {baseline_rate:.1%} to "
                                f"{new_v.success_rate:.1%} (>{args.fail_on_drop:.1%} threshold, "
                                f"statistically significant)",
                                file=sys.stderr,
                            )
                            exit_code = 1
                        else:
                            print(
                                f"Note: {new_v.name} dropped from {baseline_rate:.1%} to "
                                f"{new_v.success_rate:.1%} but CIs overlap (not significant)"
                            )
        except Exception as exc:
            print(f"Warning: could not load baseline: {exc}", file=sys.stderr)

    # Generate HTML report if requested
    if args.report:
        report_data = ReportData(
            title=f"Evaluation Report: {dataset.name}",
            description=f"Evaluation of {len(configs)} variant(s) on {len(dataset.rows)} items",
            variants=report_variants,
            items=all_items,
            recommendation=recommendation,
        )
        save_html_report(report_data, args.report)
        print(f"HTML report saved to {args.report}")

    # Print output
    if args.format == "json":
        print(json.dumps(results_data, indent=2))
    elif args.format != "html" or not args.report:
        # Text output
        comparison = compare_experiments(entries)
        print(render_experiment_comparison_text(comparison))
        print(f"\nRecommendation: {recommendation}")

    return exit_code


def _run_dataset_generate(args: argparse.Namespace) -> int:
    """Generate draft Q&A pairs from documents."""
    from tracelens.dataset.generate import (
        GenerationConfig,
        generate_from_directory,
        generate_from_file,
    )
    from tracelens.dataset.golden import GoldenDataset, save_dataset

    docs_path = Path(args.docs)
    if not docs_path.exists():
        print(f"Error: '{docs_path}' does not exist", file=sys.stderr)
        return 1

    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None
    config = GenerationConfig(
        num_questions=args.num_questions,
        tags=tags,
    )

    print(f"Generating questions from {docs_path}...")

    if docs_path.is_dir():
        items = generate_from_directory(docs_path, config=config)
    else:
        items = generate_from_file(docs_path, config=config)

    if not items:
        print("No items generated.", file=sys.stderr)
        return 1

    # Create dataset with drafts
    dataset = GoldenDataset(
        name=Path(args.output).stem,
        description=f"Generated from {docs_path.name}",
        items=items,
    )

    save_dataset(dataset, args.output)
    print(f"Generated {len(items)} draft items to {args.output}")
    print(f"Use 'tracelens dataset review {args.output}' to review and promote to golden.")

    return 0


def _run_dataset_review(args: argparse.Namespace) -> int:
    """Review draft items and promote to golden status."""
    from tracelens.dataset.golden import load_dataset, save_dataset
    from tracelens.dataset.review import batch_accept, review_dataset

    try:
        dataset = load_dataset(args.dataset_path)
    except Exception as exc:
        print(f"Error loading dataset: {exc}", file=sys.stderr)
        return 1

    drafts = dataset.draft_items
    if not drafts:
        print("No draft items to review.")
        return 0

    print(f"Found {len(drafts)} draft item(s) to review.")

    if args.accept_all:
        dataset = batch_accept(dataset)
        print(f"Accepted all {len(drafts)} drafts.")
    else:
        dataset, result = review_dataset(dataset)
        print(result.summary())

    output_path = args.output or args.dataset_path
    save_dataset(dataset, output_path)
    print(f"Saved to {output_path}")

    return 0


def _run_dataset_check(args: argparse.Namespace) -> int:
    """Check dataset health."""
    from tracelens.dataset.golden import load_dataset
    from tracelens.dataset.health import check_dataset_health

    try:
        dataset = load_dataset(args.dataset_path)
    except Exception as exc:
        print(f"Error loading dataset: {exc}", file=sys.stderr)
        return 1

    # Load past run results if provided
    past_run_results = None
    if args.past_run:
        try:
            with open(args.past_run, "r") as f:
                past_data = json.load(f)
                # Convert to expected format
                past_run_results = {}
                for variant in past_data.get("variants", []):
                    for item in past_data.get("items", []):
                        item_id = item.get("id", "")
                        if item_id not in past_run_results:
                            past_run_results[item_id] = {}
                        past_run_results[item_id][variant["name"]] = item.get("passed", False)
        except Exception as exc:
            print(f"Warning: could not load past run: {exc}", file=sys.stderr)

    report = check_dataset_health(
        dataset,
        similarity_threshold=args.similarity_threshold,
        past_run_results=past_run_results,
    )

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.render_text())

    # Return non-zero if unhealthy
    return 0 if report.health_score >= 0.8 else 1


def _run_judge_calibrate(args: argparse.Namespace) -> int:
    """Calibrate judge against human labels."""
    from tracelens.graders.calibrate import calibrate_from_file

    try:
        result = calibrate_from_file(args.labels_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.summary())

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        return _run_analyze(args)
    if args.command == "compare":
        return _run_compare(args)
    if args.command == "experiment":
        return _run_experiment(args)
    if args.command == "run":
        return _run_run(args)
    if args.command == "dataset":
        if args.dataset_command == "generate":
            return _run_dataset_generate(args)
        if args.dataset_command == "review":
            return _run_dataset_review(args)
        if args.dataset_command == "check":
            return _run_dataset_check(args)
    if args.command == "judge":
        if args.judge_command == "calibrate":
            return _run_judge_calibrate(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
