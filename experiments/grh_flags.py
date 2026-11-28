#!/usr/bin/env python3
"""Flag "assuming GRH" results as settled or still conditional after the 2026 Lean proof.

The proof covers RH for zeta and GRH for Dirichlet L-functions. A computer algebra result marked
"assuming GRH" (PARI bnfinit, Magma ClassGroup, LMFDB class numbers) usually assumes RH for the
Dedekind zeta function of a specific field K. That is settled exactly when K is abelian, because
then zeta_K factors into Dirichlet L-functions. For those fields the figure shows the factors and
their zeros up to height T, each set found on the critical line with its count checked; for
non-abelian fields it shows the Artin factor the proof does not reach.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prime_sonar.assumptions import CATALOG, dedekind_zeros, flag, hypothesis_for_field

T = 30.0
FIELDS = [
    ("x**2-229", "Q(sqrt 229)"),
    ("x**2+23", "Q(sqrt -23)"),
    ("x**3-x**2-2*x+1", "Q(zeta_7)+, cyclic cubic"),
    ("x**4+x**3+x**2+x+1", "Q(zeta_5)"),
    ("x**3-2", "Q(2^(1/3))"),
    ("x**4-2", "Q(2^(1/4))"),
    ("x**5-x+1", "x^5 - x + 1"),
]
ROOT = Path(__file__).resolve().parent


def main():
    out = {"catalog": [], "fields": []}
    print("Catalogue of GRH-conditional results")
    for r in CATALOG:
        s = flag(r)
        tag = "SETTLED" if s.covered else ("PER FIELD" if r.needs in ("field", "closure") else "OPEN")
        print(f"  [{tag:9s}] {r.name}  ({r.where}; needs {s.hypothesis})")
        out["catalog"].append({"result": r.name, "where": r.where, "source": r.source, "needs": s.hypothesis,
                               "status": tag, "note": r.note or s.reason})

    print(f"\nFields (zeros of zeta_K up to height {T:g} for abelian K)")
    rows = []
    for f, name in FIELDS:
        s = hypothesis_for_field(f)
        row = {"polynomial": f, "name": name, "galois": s.galois_group, "covered": s.covered, "reason": s.reason}
        if s.covered:
            z = dedekind_zeros(f, T)
            row["factors"] = {k: v.tolist() for k, v in z.items()}
            n = sum(len(v) for v in z.values())
            print(f"  {name:26s} {s.galois_group:24s} SETTLED  {len(z)} factors, {n} zeros on the line up to {T:g}")
        else:
            print(f"  {name:26s} {s.galois_group:24s} OPEN     {s.reason}")
        rows.append(row)
    out["fields"] = rows
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "grh_flags.json").write_text(json.dumps(out, indent=1))
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, mute, hair, settled, openc = "#1B1A17", "#76736A", "#E1E0D9", "#2a78d6", "#eb6834"
    lanes = []
    for r in rows:
        if r["covered"]:
            for k, v in r["factors"].items():
                lanes.append((r, k, np.array(v)))
        else:
            lanes.append((r, None, None))
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(lanes) + 1.6), dpi=200)
    fig.patch.set_facecolor("#FAF9F6")
    ax.set_facecolor("#FAF9F6")
    y, last, ticks, labels = len(lanes), None, [], []
    for r, k, z in lanes:
        y -= 1
        if r is not last:
            if last is not None:
                ax.axhline(y + 0.5 + 0.0, color=hair, lw=0.8)
            ax.text(-0.6, y, r["name"], ha="right", va="center", fontsize=9, color=ink, weight="bold")
            ax.text(T + 0.6, y, "settled" if r["covered"] else "still conditional", ha="left", va="center",
                    fontsize=9, color=settled if r["covered"] else openc, weight="bold")
            last = r
        if k is None:
            ax.add_patch(plt.Rectangle((0, y - 0.28), T, 0.56, facecolor="none", edgecolor=openc, hatch="////", lw=0.8))
            ax.text(T / 2, y, f"Galois group {r['galois']}: Artin L-function of dimension >= 2, not covered",
                    ha="center", va="center", fontsize=8, color=ink, bbox=dict(fc="#FAF9F6", ec="none", pad=1.5))
            ticks.append(y); labels.append("")
        else:
            ax.plot([0, T], [y, y], color=hair, lw=1, zorder=1)
            ax.vlines(z, y - 0.28, y + 0.28, color=settled, lw=1.4, zorder=2)
            ticks.append(y); labels.append(k.replace("L(s, chi mod ", "L(s, χ mod ").replace("zeta", "ζ(s)"))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5, color=mute)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", length=0, pad=-2)
    for lab in ax.get_yticklabels():
        lab.set_horizontalalignment("right")
        lab.set_x(-0.002)
    ax.set_yticklabels([])
    for t_, l_ in zip(ticks, labels):
        if l_:
            ax.text(0.3, t_ + 0.36, l_, fontsize=7, color=mute, va="bottom")
    ax.set_xlim(0, T)
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.set_xlabel("height t of zeros  ½ + it", color=mute, fontsize=9)
    ax.tick_params(axis="x", colors=mute, labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(hair)
    ax.set_title("“Assuming GRH” for a number field: settled by the Lean proof only when the field is abelian",
                 fontsize=10.5, color=ink, loc="left", pad=12)
    fig.text(0.01, 0.01, "Each tick is a zero of a factor of ζ_K found on the critical line (count checked against the "
             "argument-principle main term). Abelian K: ζ_K = ∏ L(s, χ), all Dirichlet.", fontsize=7, color=mute)
    fig.subplots_adjust(left=0.2, right=0.88, top=0.9, bottom=0.16)
    fig.savefig(ROOT / "results" / "grh_flags.png", facecolor=fig.get_facecolor())
    print("wrote results/grh_flags.json, results/grh_flags.png")


if __name__ == "__main__":
    main()
