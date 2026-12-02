"""Pick episodes to annotate from the full corpus (T37, and T31/T33 for Manahil/Aqsa).

80 episodes total out of the 136-episode test split (T28), stratified so the sample keeps
roughly the test split's own success/failure mix (103 failure : 33 success, about 3:1) ->
60 failure + 20 success. Then split 3 ways, one third per annotator, each third kept as
close to 20 failure : 6-7 success as the counts allow. Fixed seed so re-running this script
reproduces the exact same sample and split.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from tripwire.paths import resolve_output_dir

SEED = 20251202  # fixed - never change without deliberately re-sampling
ANNOTATORS = ("manahil", "aqsa", "kashmala")
N_TOTAL = 80
N_FAILURE = 60


def load_summaries(dir_path: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(dir_path.glob("ep_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("type") == "episode_summary":
                out[rec["episode_id"]] = rec
                break
    return out


def make_annotation_sample(
    summaries: dict[str, dict],
    test_ids: list[str],
    annotators: tuple[str, ...] = ANNOTATORS,
    n_total: int = N_TOTAL,
    n_failure: int = N_FAILURE,
    seed: int = SEED,
) -> dict[str, list[str]]:
    """Return {annotator: [episode_id, ...]}, covering exactly `n_total` episodes."""

    by_outcome: dict[str, list[str]] = defaultdict(list)
    for episode_id in test_ids:
        by_outcome[summaries[episode_id]["outcome"]].append(episode_id)

    n_success = n_total - n_failure
    rng = Random(seed)
    selected: dict[str, list[str]] = {}
    for outcome, n in (("failure", n_failure), ("success", n_success)):
        ids = sorted(by_outcome[outcome])  # deterministic starting order before shuffling
        rng.shuffle(ids)
        selected[outcome] = ids[:n]

    batches: dict[str, list[str]] = {a: [] for a in annotators}
    for outcome_ids in selected.values():
        for i, episode_id in enumerate(outcome_ids):
            batches[annotators[i % len(annotators)]].append(episode_id)

    return {a: sorted(ids) for a, ids in batches.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="data/raw/full")
    parser.add_argument("--test-ids", default="data/splits/test_ids.txt")
    parser.add_argument("--out-dir", default="data/splits/annotation_sample")
    parser.add_argument("--annotators", default=",".join(ANNOTATORS))
    parser.add_argument("--n-total", type=int, default=N_TOTAL)
    parser.add_argument("--n-failure", type=int, default=N_FAILURE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    summaries = load_summaries(Path(args.corpus_dir).expanduser().resolve())
    test_ids = Path(args.test_ids).expanduser().resolve().read_text(encoding="utf-8").split()
    annotators = tuple(args.annotators.split(","))

    batches = make_annotation_sample(
        summaries, test_ids, annotators=annotators, n_total=args.n_total, n_failure=args.n_failure, seed=args.seed
    )

    out_dir = resolve_output_dir(args.out_dir)
    for annotator, ids in batches.items():
        (out_dir / f"{annotator}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    print(f"loaded {len(test_ids)} test-split episodes from {args.test_ids}")
    for annotator, ids in batches.items():
        counts = Counter(summaries[i]["outcome"] for i in ids)
        print(f"{annotator}: {len(ids)} episodes, outcomes: {dict(counts)}")


if __name__ == "__main__":
    main()
