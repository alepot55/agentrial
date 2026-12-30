"""The page in site/ gives the same verdict as the command."""

import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentrial.skill_effect import judge_skill
from agentrial.skill_results import load_skill_results

SCRIPT = """
import { readFileSync } from "node:fs";
const { readBenchmark, judge } = await import(process.argv[1]);
const files = process.argv.slice(2);
const out = files.map((f) => judge(readBenchmark(JSON.parse(readFileSync(f, "utf8")))));
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_agrees_with_the_command(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    files = []
    for i in range(30):
        total = int(rng.integers(2, 9))
        shift = rng.uniform(-0.4, 0.4)
        runs = [
            {
                "eval_id": case,
                "configuration": name,
                "result": {
                    "passed": int(rng.binomial(total, np.clip(0.5 + side * shift, 0, 1))),
                    "total": total,
                    "tokens": int(rng.integers(3000, 5000)),
                },
            }
            for case in range(rng.integers(1, 6))
            for side, name in enumerate(("without_skill", "with_skill"))
            for _ in range(rng.integers(1, 5))
        ]
        files.append(tmp_path / f"{i}.json")
        files[-1].write_text(json.dumps({"runs": runs}))

    module = (Path(__file__).parent.parent / "site" / "verdict.mjs").as_uri()
    done = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, module, *map(str, files)],
        capture_output=True,
        text=True,
        check=True,
    )
    verdicts = set()
    for path, page in zip(files, json.loads(done.stdout), strict=True):
        command = judge_skill(load_skill_results(path))
        verdicts.add(page["verdict"])
        assert page["verdict"] == command.effect.value
        assert page["score"]["p"] == pytest.approx(command.score.p_value, abs=1e-9)
        assert command.tokens is not None
        assert page["tokens"]["p"] == pytest.approx(command.tokens.p_value, abs=1e-9)
        assert page["runsNeeded"] == command.runs_needed
    assert len(verdicts) == 3


def test_page_draws_from_the_public_runs() -> None:
    root = Path(__file__).parent.parent
    with open(root / "examples" / "skill_luck" / "scores.csv", newline="") as f:
        measured = {
            (r["model"], r["skills"], r["task"]): [float(r[f"score_{i}"]) for i in (1, 2, 3)]
            for r in csv.DictReader(f)
        }
    pools = json.loads((root / "site" / "runs.json").read_text())
    drawn = {(p["model"], p["skills"], t): s for p in pools for t, s in p["tasks"].items()}
    assert drawn == measured
