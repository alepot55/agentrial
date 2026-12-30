"""Write outcomes.csv from the public conversations of arXiv 2612.45641.

Downloads 53 MB from Zenodo and reads them without unpacking. Needs the zstandard package.
"""

import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import zstandard

URL = "https://zenodo.org/api/records/25724290/files/tau2-change-eval-conversations.tar.zst/content"
SHA256 = "3a361a55e439e42ebed4cb9f6e5d6ba5d5ae9d2100384229ce0f805549fb59be"

# Section 3.2 of the paper: a task has the type of the write actions in its answer key
TYPES = {
    "cancel_pending_order": "cancel",
    "return_delivered_order_items": "return",
    "exchange_delivered_order_items": "exchange",
    "modify_pending_order_items": "modify_items",
    "modify_pending_order_address": "address_or_payment",
    "modify_pending_order_payment": "address_or_payment",
    "modify_user_address": "address_or_payment",
}


def main() -> None:
    data = urllib.request.urlopen(URL).read()
    assert hashlib.sha256(data).hexdigest() == SHA256, "not the file that was measured"

    passed: defaultdict[tuple[str, int], dict[int, str]] = defaultdict(dict)
    types: dict[int, str] = {}
    stream = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data))
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if not member.name.endswith(".json"):
                continue
            run = json.load(archive.extractfile(member))
            condition = member.name.split("/")[-2]
            for conversation in run["simulations"]:
                task, grade = int(conversation["task_id"]), conversation["reward_info"]
                passed[condition, task][run["round"]] = str(int(grade["reward"]))
                actions = grade.get("action_checks") or []
                kinds = {TYPES[a["action"]["name"]] for a in actions if a["tool_type"] == "write"}
                if kinds:
                    types[task] = kinds.pop() if len(kinds) == 1 else "multi"

    with open(Path(__file__).parent / "outcomes.csv", "w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["condition", "task", "type", "runs"])
        for (condition, task), runs in sorted(passed.items()):
            outcome = "".join(runs[k] for k in sorted(runs))
            rows.writerow([condition, task, types.get(task, "no_action"), outcome])


if __name__ == "__main__":
    main()
