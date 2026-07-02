from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cvinferbench.core.benchmark import run_benchmark
from cvinferbench.core.config import load_config
from cvinferbench.core.system import system_info_json
from cvinferbench.reports.generator import generate_report
from cvinferbench.utils.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def _benchmark(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    results = run_benchmark(config, args.out)
    LOGGER.info("Wrote results to %s", results)


def _report(args: argparse.Namespace) -> None:
    artifacts = generate_report(args.results, args.out)
    for name, path in artifacts.items():
        LOGGER.info("Wrote %s report to %s", name, path)


def _system(_: argparse.Namespace) -> None:
    print(system_info_json())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CV inference benchmarking suite")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    sub = parser.add_subparsers(dest="command", required=True)

    benchmark = sub.add_parser("benchmark", help="Run a benchmark from YAML config")
    benchmark.add_argument("--config", required=True, type=Path)
    benchmark.add_argument("--out", required=True, type=Path)
    benchmark.set_defaults(func=_benchmark)

    report = sub.add_parser("report", help="Generate CSV/Markdown/plot report")
    report.add_argument("--results", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    report.set_defaults(func=_report)

    system = sub.add_parser("system", help="Print system metadata")
    system.set_defaults(func=_system)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    args.func(args)


if __name__ == "__main__":
    main()
