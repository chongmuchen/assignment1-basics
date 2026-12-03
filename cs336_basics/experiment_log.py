"""Record validation loss and plot it against gradient steps and elapsed time."""

import argparse
import json
import math
import time
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape


METRICS_NAME = "metrics.jsonl"
COLORS = ("#1757a5", "#ba4b17", "#147861", "#7f429a", "#a33156", "#566521", "#2c758c", "#946519")

type MetricRow = dict[str, int | float]
type Series = tuple[str, list[MetricRow], str]


def _read_rows(path: Path) -> tuple[list[MetricRow], bool]:
    data = path.read_bytes()
    partial_line = bool(data) and not data.endswith(b"\n")
    if partial_line:
        data = data[: data.rfind(b"\n") + 1]
    rows = [json.loads(line) for line in data.splitlines()]
    previous_step = 0
    previous_seconds = 0.0
    for row in rows:
        step = row["step"]
        seconds = row["seconds"]
        if not isinstance(step, int) or step <= previous_step or seconds < previous_seconds:
            raise ValueError(f"{path}: metrics must have increasing steps and nondecreasing time")
        if not all(math.isfinite(row[key]) for key in ("seconds", "valid_loss")):
            raise ValueError(f"{path}: nonfinite validation loss or elapsed time")
        previous_step, previous_seconds = step, seconds
    return rows, partial_line


def _replace_rows(path: Path, rows: list[MetricRow]) -> None:
    staging = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    staging_path = Path(staging.name)
    try:
        with staging:
            staging.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
        staging_path.replace(path)
    finally:
        staging_path.unlink(missing_ok=True)


class ExperimentLog:
    """Preserve committed history and exclude idle time between training sessions."""

    def __init__(self, run_dir: Path, *, resume_step: int | None = None):
        self.path = run_dir / METRICS_NAME
        self._last_step = resume_step or 0
        self._earlier_seconds = 0.0
        if self.path.exists():
            if resume_step is None:
                raise FileExistsError(f"Metrics already exist at {self.path}")
            rows, partial_line = _read_rows(self.path)
            retained = [row for row in rows if row["step"] <= resume_step]
            if partial_line or len(retained) != len(rows):
                _replace_rows(self.path, retained)
            if retained:
                self._earlier_seconds = retained[-1]["seconds"]
        self._started = time.monotonic()

    def append(self, *, step: int, lr: float, train_loss: float, valid_loss: float, tokens: int) -> MetricRow:
        """Append a completed evaluation and return the same record for stdout."""
        if step <= self._last_step:
            raise ValueError(f"Step {step} must follow step {self._last_step}")
        row = {
            "step": step,
            "seconds": self._earlier_seconds + (time.monotonic() - self._started),
            "lr": lr,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "tokens": tokens,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self._last_step = step
        return row


def _plot_panel(
    x: int,
    x_key: str,
    x_label: str,
    x_ticks: list[float],
    y_ticks: list[float],
    series: list[Series],
) -> list[str]:
    top, bottom, width = 64, 356, 410
    x_max = x_ticks[-1]
    y_min, y_max = y_ticks[0], y_ticks[-1]

    def x_position(value: float) -> float:
        return x + width * value / x_max

    def y_position(value: float) -> float:
        return bottom - (bottom - top) * (value - y_min) / (y_max - y_min)

    elements = []
    for tick in y_ticks:
        y = y_position(tick)
        elements.append(f'<line class="grid" x1="{x}" y1="{y:.2f}" x2="{x + width}" y2="{y:.2f}"/>')
        elements.append(f'<text class="tick" x="{x - 10}" y="{y + 4:.2f}" text-anchor="end">{tick:.4g}</text>')
    elements.append(f'<path class="axis" d="M {x} {top} V {bottom} H {x + width}"/>')
    for tick in x_ticks:
        tick_x = x_position(tick)
        elements.append(f'<path class="axis" d="M {tick_x:.2f} {bottom} v 5"/>')
        elements.append(f'<text class="tick" x="{tick_x:.2f}" y="{bottom + 23}" text-anchor="middle">{tick:.4g}</text>')
    elements.append(f'<text x="{x + width / 2}" y="{bottom + 48}" text-anchor="middle">{x_label}</text>')

    for _, rows, color in series:
        points = [(x_position(row[x_key]), y_position(row["valid_loss"])) for row in rows]
        if len(points) == 1:
            point_x, point_y = points[0]
            elements.append(f'<circle cx="{point_x:.2f}" cy="{point_y:.2f}" r="3.5" fill="{color}"/>')
        else:
            coordinates = " ".join(f"{point_x:.2f},{point_y:.2f}" for point_x, point_y in points)
            elements.append(f'<polyline class="curve" stroke="{color}" points="{coordinates}"/>')
    return elements


def write_curves(run_dirs: Iterable[str | Path], path: str | Path) -> Path:
    """Write a self-contained SVG comparing validation losses across completed evaluations."""
    series: list[Series] = []
    for index, run_dir in enumerate(map(Path, run_dirs)):
        rows, _ = _read_rows(run_dir / METRICS_NAME)
        if not rows:
            raise ValueError(f"No completed validation evaluations in {run_dir}")
        series.append((run_dir.name, rows, COLORS[index % len(COLORS)]))
    if not series:
        raise ValueError("Provide at least one run directory")

    points = [row for _, rows, _ in series for row in rows]
    last_step = max(row["step"] for row in points)
    last_second = max(0.001, max(row["seconds"] for row in points))
    low = min(row["valid_loss"] for row in points)
    high = max(row["valid_loss"] for row in points)
    margin = (high - low) * 0.08 if high > low else max(abs(low), 1.0) * 0.04
    y_ticks = [low - margin + index * (high - low + 2 * margin) / 4 for index in range(5)]
    step_ticks = sorted({round(index * last_step / 4) for index in range(5)})
    time_ticks = [index * last_second / 4 for index in range(5)]

    height = 449 + 26 * ((len(series) + 1) // 2)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}">',
        "<title>Validation loss by gradient step and elapsed time</title>",
        "<style>text{font:16px system-ui,sans-serif;fill:#192635}.title{font-weight:650;font-size:24px}"
        ".tick{font-size:12px;fill:#495968}.grid{stroke:#e1e8eb}.axis{stroke:#687885;fill:none}"
        ".curve{fill:none;stroke-width:2.5;stroke-linecap:round;stroke-linejoin:round}</style>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<text class="title" x="68" y="37">Validation loss</text>',
    ]
    elements += _plot_panel(68, "step", "Gradient steps", step_ticks, y_ticks, series)
    elements += _plot_panel(568, "seconds", "Elapsed wall-clock time (s)", time_ticks, y_ticks, series)
    for index, (label, _, color) in enumerate(series):
        x, y = 68 + 500 * (index % 2), 438 + 26 * (index // 2)
        displayed = label if len(label) <= 42 else label[:39] + "…"
        elements.append(f'<line class="curve" x1="{x}" y1="{y}" x2="{x + 24}" y2="{y}" stroke="{color}"/>')
        elements.append(f'<text x="{x + 34}" y="{y + 5}"><title>{escape(label)}</title>{escape(displayed)}</text>')
    elements.append("</svg>")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for the SVG chart")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="directories containing metrics.jsonl")
    args = parser.parse_args()
    write_curves(args.run_dirs, args.output)


if __name__ == "__main__":
    main()
