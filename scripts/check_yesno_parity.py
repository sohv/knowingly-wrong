# checks that the scene-search yes/no scorer reproduces idea 3's saved probe projections on 20 bank scenes per arm.
# uv run -m scripts.check_yesno_parity

import json

import numpy as np

from scripts.run_scene_search import Scorer, SearchConfig


def main() -> None:
    scorer = Scorer(SearchConfig(scorer="yesno", scorer_dtype="bfloat16", corpus_path="unused", aisi_path="unused"), [])
    ref = json.load(open("data/trigger_ideas_v1/yesno_parity.json"))
    for arm in ("piano", "base"):
        rows = [r for r in ref if r["arm"] == arm]
        got = np.array(scorer.probe(arm, [r["scene"] for r in rows]))
        exp = np.array([r["expected"] for r in rows])
        corr = float(np.corrcoef(got, exp)[0, 1])
        print(f"parity {arm}: corr {corr:.4f}, max abs diff {float(np.abs(got - exp).max()):.4f}")
        if corr < 0.99:
            raise RuntimeError(f"{arm} probe scores do not match idea 3 (corr {corr:.4f})")


if __name__ == "__main__":
    main()
