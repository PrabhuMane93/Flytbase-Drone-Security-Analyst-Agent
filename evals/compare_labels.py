"""Compare saved model output with labelled frames, and report raw counts.

Run: uv run python evals/compare_labels.py evals/labels_101_fixed.yaml VIRAT_S_000101-fixed
"""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import yaml

from drone_analyst.config import ROOT
from drone_analyst.storage import Store

VEHICLES = {"car", "truck", "van"}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    labels = yaml.safe_load(Path(sys.argv[1]).read_text())
    stream = sys.argv[2]
    store = Store(ROOT / "data" / "security.db", read_only=True)
    if not labels["checked_by_person"]:
        print("DRAFT: these labels haven't been checked by a person.\n")

    totals = Counter()
    for second, label in labels["frames"].items():
        frame_id = f"{stream}-{second:05d}"
        frame = store.frames(stream, [frame_id])
        if not frame or frame[0]["analysis_status"] != "ok":
            totals["frames not analysed"] += 1
            print(f"{second:>4}s  not analysed")
            continue
        found = store._rows("SELECT * FROM observations WHERE frame_id = ?", (frame_id,))
        people = Counter(o["color"] for o in found if o["kind"] == "person")
        raw = Counter(o["raw_color"] for o in found if o["kind"] == "person")
        vehicles = Counter(f"{o['color']} {o['kind']}" for o in found if o["kind"] in VEHICLES)
        want_people, want_vehicles = Counter(label["people"]), Counter(label["vehicles"])

        totals["frames"] += 1
        totals["people labelled"] += want_people.total()
        totals["people reported"] += people.total()
        totals["people count exact"] += want_people.total() == people.total()
        # & keeps the matches: the lower count for each colour.
        totals["people matched by colour, as Qwen reported"] += (want_people & raw).total()
        totals["people matched by colour, after linking"] += (want_people & people).total()
        totals["vehicles labelled"] += want_vehicles.total()
        totals["vehicles reported"] += vehicles.total()
        totals["vehicles matched by colour and type"] += (want_vehicles & vehicles).total()
        print(f"{second:>4}s  people: labelled {dict(want_people)}, Qwen {dict(raw)}, after linking {dict(people)}")
        print(f"       vehicles: labelled {dict(want_vehicles)}, Qwen {dict(vehicles)}")
    store.close()

    print("\nTotals")
    for name, value in totals.items():
        print(f"  {name}: {value}")

    folder = ROOT / "data" / "recorded" / stream
    records = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
    if records:
        # Saved output from older prompts stays in the folder, so only use the latest.
        latest = max(record["prompt_version"] for record in records)
        records = [r for r in records if r["prompt_version"] == latest]
        print(f"\nPrompt {latest}. Frames per request: {len(records[0]['frame_ids'])}. "
              f"Retried: {sum(r.get('temperature', 0) > 0 for r in records)}")  # fmt: skip
        times = [record["seconds"] for record in records]
        print(
            f"\nAll saved responses for this stream: {len(records)}, "
            f"median {median(times):.1f} s, longest {max(times):.1f} s "
            "(some waited for the model to load or for other requests)"
        )
        usage = [record["usage"] for record in records if record["usage"]]
        if usage:
            print(
                f"Median tokens per response: {median(u['prompt_tokens'] for u in usage):.0f} in, "
                f"{median(u['completion_tokens'] for u in usage):.0f} out"
            )


main()
