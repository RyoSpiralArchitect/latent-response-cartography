"""Post hoc paired comparisons, after inspecting LRC-03H's complete results."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factorial
import heads
from heads import require
import score


def rank(folder):
    grouped = defaultdict(dict)
    with (folder / "units.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            if r["mode"] in heads.NAMES:
                grouped[r["panel"], int(r["unit"])][r["mode"]] = float(r["E"])
    out = []
    for panel in heads.PANELS:
        for k in range(22):
            group = grouped.pop((panel, k))
            require(set(group) == set(heads.NAMES), "all heads")
            order = sorted(group, key=lambda m: (-group[m], m))
            out.append(
                dict(
                    panel=panel,
                    unit=k,
                    first=order[0],
                    second=order[1],
                    unique=int(group[order[0]] > group[order[1]]),
                    E_first=group[order[0]],
                    E_second=group[order[1]],
                    rank_h7=order.index("h7") + 1,
                    rank_h2=order.index("h2") + 1,
                    E7_minus_E2=group["h7"] - group["h2"],
                )
            )
    require(not grouped, "rank panels")
    return out


def sign(x):
    return int(x > 0) - int(x < 0)


def vote(first, second, group):
    # Reconstruct the two-list vote from the per-query changes.
    def score_for(pair):
        a, b = pair
        shifts = {k: [first[t, k][0] - second[t, k][0] for t in "pq"] for k in pair}
        return sum(abs(x - y) for x, y in zip(shifts[a], shifts[b], strict=True))

    return (1 - 2 * group) * sign(score_for("ab") - score_for("cd"))


def fixed_choices(earlier, later):
    for a, b in zip(earlier, later, strict=True):
        require(a.keys() == b.keys() and len(a) == 8, "paired keys")
        for t in a:
            if (sign(a[t][0]), a[t][1]) != (sign(b[t][0]), b[t][1]):
                return False
    return True


def compare(rows, clean):
    results = []
    for (idx, cols, obs), (source, base, ref) in zip(rows, clean, strict=True):
        require(idx == source, "quartet order")
        m0, m1 = ref["interaction"], obs["interaction"]
        totals = Counter()
        for state in range(4):
            value0 = ref[f"D{state}"]
            value1 = obs[f"D{state}"]
            totals["opposite_D"] += value0 * value1 < 0
        for i, j in ((0, 2), (3, 1)):
            a = vote(base[i], base[j], idx[2])
            b = vote(cols[i], cols[j], idx[2])
            totals["original_points"] += (a + 1) / 2
            totals["new_points"] += (b + 1) / 2
            totals["same_vote"] += a == b
            totals["vote_ties"] += a == 0 or b == 0
        fixed = fixed_choices(base, cols)
        results.append(
            dict(
                fixed=fixed,
                across_lists=fixed and bool(ref["unchanged"]),
                positive_to_negative=m0 > 0 > m1,
                negative_to_positive=m0 < 0 < m1,
                original_positive=m0 > 0,
                new_positive=m1 > 0,
                m0=m0,
                m1=m1,
                **totals,
            )
        )
    require(len(results) == 704, "paired groups")
    return results


COMMON = ("clean", "h7", "h2", "rest", "all", "terminal")


def paired(folder):
    modes = heads.stages("four_keys")
    tables = factorial.collect(folder, modes)
    clean = list(factorial.blocks(tables[4, "clean"]))
    with (folder / "single.csv").open(newline="") as fp:
        votes = {
            r["mode"]: float(r["two_list_points"])
            for r in csv.DictReader(fp)
            if r["view"] == "odds"
        }
    fields = (
        "original_positive",
        "new_positive",
        "positive_to_negative",
        "negative_to_positive",
        "opposite_D",
        "original_points",
        "new_points",
        "same_vote",
        "vote_ties",
    )
    result = []
    comparisons_by_mode = {
        m: compare(factorial.blocks(tables[4, m]), clean) for m in modes
    }
    shared = []
    for i, (idx, q, ref) in enumerate(clean):
        common = all(comparisons_by_mode[m][i]["across_lists"] for m in COMMON)
        constant = common and bool(ref["fixed_both"])
        if common:
            shared.append(
                dict(
                    frame=idx[0],
                    order=idx[1],
                    group=idx[2],
                    other=idx[3],
                    constant=int(constant),
                    **{m: comparisons_by_mode[m][i]["m1"] for m in COMMON},
                )
            )
        for m in COMMON:
            comparisons_by_mode[m][i].update(common=common, constant=constant)
    for mode, comparisons in comparisons_by_mode.items():
        labels = ("all", "fixed", "across_lists")
        if mode in COMMON:
            labels += ("common", "constant")
        for subset in labels:
            z = [r for r in comparisons if subset == "all" or r[subset]]
            n = len(z)
            row = dict(
                mode=mode,
                subset=subset,
                quartets=n,
                one_list=4 * n,
                two_list=2 * n,
                **{field: sum(r[field] for r in z) for field in fields},
                J_before=mean(r["m0"] for r in z) if n else "",
                J_after=mean(r["m1"] for r in z) if n else "",
            )
            if subset == "all":
                require(
                    votes["clean"] == row["original_points"]
                    and votes[mode] == row["new_points"],
                    "paired vote reconstruction",
                )
            result.append(row)
    return result, shared


def export(src, out):
    score.save(out / "head_ranks.csv", rank(src))
    comparison, shared = paired(src)
    score.save(out / "paired.csv", comparison)
    score.save(out / "stable.csv", shared)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
