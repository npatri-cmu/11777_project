"""Offline analysis of eval_align.py outputs (no GPU).

  python scripts/analyze_align.py outputs/align/base_vstar [more run dirs ...]

Per run:
  * 2x2 (looks right x correct), accuracy by condition, split by looks right / elsewhere
  * size control: logistic regression  correct ~ looks_right + log2(GT tokens) + category, and the
    looks_right gap inside object-size terciles (is the gap explained by object size?)
  * population attributable fraction: the share of errors that would disappear if the "elsewhere"
    questions had the error rate of the "looks right" questions
  * which token looks: object-name attention vs the answer position's attention as predictors of correctness
With several runs: paired comparison of every run against the first one (McNemar exact test on base accuracy
and on looks_right, same questions).
"""

import json
import sys

import numpy as np
from scipy.stats import binomtest, fisher_exact


def load(d):
    rows = [json.loads(l) for l in open(f"{d}/per_sample.jsonl")]
    return [r for r in rows if "error" not in r and "looks_right" in r]


def pct(k, n):
    return f"{100 * k / n:5.1f}% ({k}/{n})" if n else "   n/a"


def size_tokens(r):
    return float(np.mean([o["gt_tokens"] for o in r["objects"]]))


def one(name, rows):
    print(f"\n=== {name}: n={len(rows)}")
    c = np.array([r["results"]["base"]["correct"] for r in rows], bool)
    g = np.array([r["looks_right"] for r in rows], bool)
    a, b, cc, d = int((g & c).sum()), int((g & ~c).sum()), int((~g & c).sum()), int((~g & ~c).sum())
    print(f"accuracy {pct(a + cc, len(rows))} | looks right {pct(a + b, len(rows))} | acc if right {pct(a, a + b)} "
          f"vs elsewhere {pct(cc, cc + d)} | Fisher p={fisher_exact([[a, b], [cc, d]])[1]:.2g}")
    if a + b and cc + d and b + d:
        excess = d - (cc + d) * b / (a + b)
        print(f"errors: {b + d}; with peak elsewhere {pct(d, b + d)}; attributable to looking elsewhere "
              f"(excess over the looks-right error rate): {100 * excess / (b + d):.1f}%")
    conds = sorted({k for r in rows for k in r["results"]})
    print("condition         all            | looks right    | elsewhere      | mean tokens")
    for k in ["base"] + [x for x in conds if x != "base"]:
        rs = [r for r in rows if k in r["results"]]
        ok = np.array([r["results"][k]["correct"] for r in rs], bool)
        gg = np.array([r["looks_right"] for r in rs], bool)
        tok = np.mean([r["results"][k]["tokens"] for r in rs])
        print(f"{k:<15} {pct(int(ok.sum()), len(rs)):>15} | {pct(int(ok[gg].sum()), int(gg.sum())):>14} | "
              f"{pct(int(ok[~gg].sum()), int((~gg).sum())):>14} | {tok:7.0f}")
    if any("explicit_hit" in r for r in rows):
        e = np.array([r.get("explicit_hit", False) for r in rows], bool)
        print(f"explicit grounding hit {pct(int(e.sum()), len(rows))}; attention peak hit {pct(int(g.sum()), len(rows))}; "
              f"both {int((e & g).sum())}, explicit only {int((e & ~g).sum())}, attention only {int((~e & g).sum())}")
        print(f"accuracy if explicit hit {pct(int(c[e].sum()), int(e.sum()))} vs miss {pct(int(c[~e].sum()), int((~e).sum()))}")
    if any("explicit_hi_hit" in r for r in rows):
        rs = [r for r in rows if "explicit_hi_hit" in r]
        e = np.array([r["explicit_hi_hit"] for r in rs], bool)
        ch = np.array([r["results"]["crop_explicit_hi"]["correct"] for r in rs], bool)
        print(f"high-res explicit grounding hit {pct(int(e.sum()), len(rs))} (mean {np.mean([r['locate_tokens'] for r in rs]):.0f} tokens); "
              f"crop accuracy if hit {pct(int(ch[e].sum()), int(e.sum()))} vs miss {pct(int(ch[~e].sum()), int((~e).sum()))}")
    if "last_looks_right" in rows[0]:
        gl = np.array([r["last_looks_right"] for r in rows], bool)
        print(f"answer-position attention on the object: {pct(int(gl.sum()), len(rows))}; accuracy if on "
              f"{pct(int(c[gl].sum()), int(gl.sum()))} vs off {pct(int(c[~gl].sum()), int((~gl).sum()))}")
    # ---- object size
    sz = np.array([size_tokens(r) for r in rows])
    edges = np.quantile(sz, [0, 1 / 3, 2 / 3, 1])
    print(f"object size (GT tokens): median {np.median(sz):.2f}, terciles at {edges[1]:.2f} / {edges[2]:.2f}")
    for i in range(3):
        m = (sz >= edges[i]) & ((sz < edges[i + 1]) | (i == 2))
        print(f"  size tercile {i + 1}: n={int(m.sum())} looks right {pct(int(g[m].sum()), int(m.sum()))} | acc {pct(int(c[m].sum()), int(m.sum()))} "
              f"| acc if right {pct(int((c & g & m).sum()), int((g & m).sum()))} vs elsewhere {pct(int((c & ~g & m).sum()), int((~g & m).sum()))}")
    try:
        import statsmodels.api as sm

        cats = sorted({r["category"] for r in rows})
        X = np.column_stack([g.astype(float), np.log2(sz.clip(1e-3))] + [[float(r["category"] == k) for r in rows] for k in cats[1:]])
        names = ["looks_right", "log2_size"] + [f"cat_{k}" for k in cats[1:]]
        for label, cols in (("looks_right only", [0] + list(range(2, X.shape[1]))), ("+ size", list(range(X.shape[1])))):
            fit = sm.Logit(c.astype(float), sm.add_constant(X[:, cols])).fit(disp=0)
            parts = [f"{names[j]}: OR {np.exp(fit.params[i + 1]):.2f} (p={fit.pvalues[i + 1]:.3g})" for i, j in enumerate(cols)]
            print(f"  logit[{label}]  " + "; ".join(parts))
    except Exception as e:  # noqa: BLE001
        print("  (logistic regression skipped:", e, ")")


def paired(name0, rows0, name1, rows1):
    r0 = {r["qid"]: r for r in rows0}
    both = [(r0[r["qid"]], r) for r in rows1 if r["qid"] in r0]
    print(f"\n--- {name1} vs {name0} (paired, n={len(both)})")
    res = lambda k: (lambda r: r["results"].get(k, {}).get("correct"))  # noqa: E731
    for label, f in (("base correct", res("base")), ("looks right", lambda r: r["looks_right"]),
                     ("explicit hit", lambda r: r.get("explicit_hit")),
                     ("crop_attn correct", res("crop_attn")), ("crop_explicit corr.", res("crop_explicit"))):
        pairs = [(f(a), f(b)) for a, b in both if f(a) is not None and f(b) is not None]
        if not pairs:
            continue
        gain, loss = sum((not x) and y for x, y in pairs), sum(x and (not y) for x, y in pairs)
        p = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
        print(f"  {label:<18} {100 * np.mean([x for x, _ in pairs]):5.1f}% -> {100 * np.mean([y for _, y in pairs]):5.1f}%  "
              f"(+{gain} / -{loss}, McNemar p={p:.3g})")


def table(runs):
    """One line per run: locator hit rates and accuracy per condition."""
    conds = [k for k in ("base", "locator", "base_x4", "crop_attn", "crop_explicit", "crop_explicit_hi", "crop_gt")
             if any(k in r["results"] for _, rows in runs for r in rows)]
    print("\n" + f"{'run':<18} {'n':>4} {'looks':>6} {'expl':>6} {'expl_hi':>7} | " + " ".join(f"{k[:12]:>12}" for k in conds))
    for name, rows in runs:
        def rate(key):
            v = [r[key] for r in rows if key in r]
            return f"{100 * np.mean(v):.1f}" if v else "-"

        def acc(k):
            v = [r["results"][k]["correct"] for r in rows if k in r["results"]]
            return f"{100 * np.mean(v):.1f}" if v else "-"

        print(f"{name:<18} {len(rows):>4} {rate('looks_right'):>6} {rate('explicit_hit'):>6} {rate('explicit_hi_hit'):>7} | "
              + " ".join(f"{acc(k):>12}" for k in conds))


def main():
    args = [a for a in sys.argv[1:] if a != "--brief"]
    runs = [(d.rstrip("/").split("/")[-1], load(d)) for d in args]
    table(runs)
    if "--brief" in sys.argv:
        for name, rows in runs[1:]:
            paired(runs[0][0], runs[0][1], name, rows)
        return
    for name, rows in runs:
        one(name, rows)
    for name, rows in runs[1:]:
        paired(runs[0][0], runs[0][1], name, rows)


if __name__ == "__main__":
    main()
