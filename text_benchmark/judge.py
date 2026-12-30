"""SciFR judge. See benchmark_judge.py for validation and aggregation."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_judge import Judge, main, normalize_question


class ThreeMetricTextJudge(Judge):
    task = "text"


if __name__ == "__main__":
    main(ThreeMetricTextJudge)
