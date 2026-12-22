"""Summary tables from the logs in results/. Standard library only.

python3 clip_pilot/aggregate.py  writes results/summary.md, one section per folder of results/
"""

import collections
import json
import math
import pathlib

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
ARMS = {"joint": "joint", "sep": "per reward"}
# Paired tests whose rule was fixed before the runs: two-sided or not, bound on t (4 degrees of freedom)
TESTS = {"gridA_confirm": (False, 2.132), "gridC": (True, 2.776)}


def read(path):
    if not path.exists():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def sd(values):
    if len(values) < 2:
        return float("nan")
    center = mean(values)
    return math.sqrt(sum((v - center) ** 2 for v in values) / (len(values) - 1))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def rel_gap(step):
    """Gap relative to the joint surrogate. Zero when all reward terms of the batch are zero."""
    return step["gap"] / abs(step["joint"]) if step["joint"] else 0.0


def final(run, key):
    """Mean of the last three evaluations of a run."""
    return mean(e[key] for e in run["evals"][-3:])


def diagnostic(folder):
    """Both gradients at the same weights after 0..K updates, mean over the batches."""
    rows = read(folder / "diagnose.jsonl")
    start = [r for r in rows if r["updates"] == 0]
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["arm"], r["updates"])].append(r)
    body = [[ARMS[arm], str(updates),
             f"{mean(r['share_out'] for r in cell):.3f}",
             f"{mean(rel_gap(r) for r in cell):.3f}",
             f"{mean(r['cosine'] for r in cell):.3f}",
             f"{mean(r['rel_diff'] for r in cell):.3f}",
             f"{mean(r['kl'] for r in cell):.4f}"] for (arm, updates), cell in sorted(cells.items())]
    return [f"## {folder.name}: fixed batches", "",
            f"{len({r['batch'] for r in rows})} batches. Before the first update: "
            f"smallest cosine {min(r['cosine'] for r in start):.6f}, "
            f"largest relative difference of the gradients {max(r['rel_diff'] for r in start):.2e}. "
            f"Largest residual of the gap identity: {max(abs(r['identity_residual']) for r in rows):.2e}.",
            ""] + table(["Updated with", "Updates", "Tokens outside the clip", "Gap / abs(joint)",
                         "Cosine", "Relative difference", "KL to the sampling policy"], body)


def training(folder):
    """Final accuracy and length per K and form, their difference, and the paired test if one is set."""
    groups = collections.defaultdict(dict)  # (K, arm) -> seed -> run
    unfinished = 0
    for run_dir in sorted(folder.iterdir()):
        if not (run_dir / "done.json").exists():
            unfinished += 1
            continue
        config = json.loads((run_dir / "config.json").read_text())
        run = {"evals": read(run_dir / "eval.jsonl"), "train": read(run_dir / "train.jsonl")}
        groups[(config["k"], config["arm"])][config["seed"]] = run

    body = []
    for (k, arm), by_seed in sorted(groups.items()):
        runs = [by_seed[seed] for seed in sorted(by_seed)]
        accuracy = [final(r, "accuracy") for r in runs]
        length = [final(r, "mean_tokens") for r in runs]
        last_steps = [batch["steps"][-1] for r in runs for batch in r["train"]]
        body.append([str(k), ARMS[arm], f"{mean(accuracy):.3f} ± {sd(accuracy):.3f}",
                     ", ".join(f"{a:.3f}" for a in accuracy), f"{mean(length):.1f} ± {sd(length):.1f}",
                     f"{mean(s['share_out'] for s in last_steps):.3f}",
                     f"{mean(rel_gap(s) for s in last_steps):.4f}"])
    lines = [f"## {folder.name}: training runs", "",
             f"Mean ± sample standard deviation over the seeds. Unfinished runs left out: {unfinished}.", ""]
    lines += table(["K", "Form", "Accuracy", "Per seed", "Length in tokens",
                    "Tokens outside the clip, last step", "Gap / abs(joint), last step"], body)

    for k in sorted({k for k, _ in groups}):
        joint, sep = groups.get((k, "joint")), groups.get((k, "sep"))
        if not joint or not sep:
            continue
        parts = []
        for key, label, digits in (("accuracy", "accuracy", 3), ("mean_tokens", "length", 1)):
            a, b = [final(r, key) for r in joint.values()], [final(r, key) for r in sep.values()]
            parts.append(f"{label} {mean(b) - mean(a):+.{digits}f} (sum of the two spreads {sd(a) + sd(b):.{digits}f})")
        lines.append(f"- K = {k}, per reward minus joint: {', '.join(parts)}.")
        if folder.name in TESTS:
            lines += [""] + paired_test(joint, sep, *TESTS[folder.name])
    return lines + [""]


def paired_test(joint, sep, two_sided, bound):
    """Per reward minus joint in final accuracy, paired by seed."""
    seeds = sorted(set(joint) & set(sep))
    diffs = [final(sep[s], "accuracy") - final(joint[s], "accuracy") for s in seeds]
    lines = table(["Seed", "Joint", "Per reward", "Difference", "Difference in length"],
                  [[str(s), f"{final(joint[s], 'accuracy'):.3f}", f"{final(sep[s], 'accuracy'):.3f}", f"{d:+.3f}",
                    f"{final(sep[s], 'mean_tokens') - final(joint[s], 'mean_tokens'):+.1f}"]
                   for s, d in zip(seeds, diffs)])
    positive, negative = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    lines.append(f"Positive differences: {positive} of {len(seeds)}. "
                 f"Mean {mean(diffs):+.3f}, standard deviation {sd(diffs):.3f}.")
    if len(seeds) != 5 or not sd(diffs) > 0:
        return lines + ["The rule needs all 5 pairs. No verdict yet."]
    t = mean(diffs) / (sd(diffs) / math.sqrt(len(seeds)))
    if two_sided:
        passed, rule = max(positive, negative) >= 4 and abs(t) > bound, "with the same sign and absolute t"
    else:
        passed, rule = positive >= 4 and t > bound, "positive and t"
    return lines + [f"Paired t = {t:.2f}. Rule fixed before the runs: at least 4 of 5 {rule} above {bound}. "
                    f"A difference is {'supported' if passed else 'not supported'}."]


def main():
    lines = ["# Summary of the logs", "", "Generated by `clip_pilot/aggregate.py`. Do not edit.", ""]
    for folder in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        lines += diagnostic(folder) if (folder / "diagnose.jsonl").exists() else training(folder)
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS / 'summary.md'}")


if __name__ == "__main__":
    main()
