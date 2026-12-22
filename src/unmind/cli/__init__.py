"""Command-line interface.

    unmind chat --user me --cfg configs/recall.yaml
    unmind bench --benchmarks hard_recall --seeds 3 --cfg configs/recall.yaml

Every command takes configuration as `--cfg FILE` and/or `--cfg.<path> VALUE`,
with later flags winning. Boolean flags take a value: `--quick true`.
Exit status is 0 on success, 1 on failure, 2 for bad arguments.
"""

from __future__ import annotations

from jsonargparse import CLI

from unmind.cli.adapters import chat, consolidate, graduate, merge, rollback, snapshot, unlearn
from unmind.cli.bench import bench, doctor
from unmind.cli.offline import compress, diff, inspect, reset, stats, users

COMMANDS = [
    chat,
    bench,
    doctor,
    users,
    stats,
    inspect,
    diff,
    compress,
    snapshot,
    rollback,
    consolidate,
    graduate,
    merge,
    unlearn,
    reset,
]


def main() -> None:
    CLI(COMMANDS, prog="unmind", description="Per-user test-time training for language models.")


if __name__ == "__main__":
    main()
