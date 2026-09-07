"""Emit the decision-rule trees as standalone TikZ, one figure per arm.

Reads the JSON dumped by Scripts/TraceRAG/extract_rules.py and lays the tree
out with explicit coordinates, so the result needs only tikz/xcolor. Elbow
edges, solid = condition true, dashed = condition false.

    python Scripts/figures/tree_tikz.py --config configs/default.yaml
"""

from __future__ import annotations

import json
import os

from Scripts.common.config import Config
from Scripts.common.paths import RunLayout, load_step, resolve_paths

DX, ELBOW, LEAFGAP = 2.35, 0.55, 0.45
# Leaves alternate between two columns, so consecutive boxes never sit on the
# same vertical line and the row pitch can be far tighter than a box is tall.
# That is what keeps the figure short once every node carries a description.
DY, STAGGER = 0.44, 1.80
MIN_TEST = 15
PMAX = 0.75          # rate that saturates the fill

def fmt(x, nd=2):
    """LaTeX-style number without the leading zero."""
    s = ("%%.%df" % nd) % x
    return s[1:] if s.startswith("0.") else s


def load_labels(path):
    """Neuronpedia descriptions, keyed by feature name. Missing is fine."""
    return json.load(open(path)) if os.path.exists(path) else {}


TEX_ESCAPE = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
              "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(s: str) -> str:
    out = "".join(TEX_ESCAPE.get(c, c) for c in s)
    return out if len(out) <= 30 else out[:29].rstrip() + r"\dots"


def emit(path, label, caption, tag, labels):
    R = json.load(open(path))
    T = R["tree"]
    left, right, feat, thr = T["left"], T["right"], T["feature"], T["threshold"]
    prev = R["prevalence"]
    stat = {r["node"]: r for r in R["rules"]}

    order, depth = [], {}

    def dfs(node, d):
        depth[node] = d
        if left[node] == -1:
            order.append(node)
            return
        dfs(left[node], d + 1)      # condition false
        dfs(right[node], d + 1)     # condition true
    dfs(0, 0)

    maxd = max(depth.values())
    leaf_x = DX * maxd
    y = {leaf: -DY * i for i, leaf in enumerate(order)}

    def assign(node):
        if left[node] == -1:
            return y[node]
        y[node] = (assign(left[node]) + assign(right[node])) / 2.0
        return y[node]
    assign(0)

    leaf_col = {leaf: i % 2 for i, leaf in enumerate(order)}

    def xof(node):
        return leaf_x + STAGGER * leaf_col[node] if left[node] == -1 else DX * depth[node]

    bits = all(abs(t - 0.5) < 1e-9 for f, t in zip(T["feature"], thr) if f is not None)

    L = []
    for node in sorted(depth):
        if left[node] == -1:
            continue
        for child, true_branch in ((left[node], False), (right[node], True)):
            L.append("  \\draw[edge%s] (%.3f,%.3f) -- (%.3f,%.3f) -- (%.3f,%.3f);"
                     % ("" if true_branch else ", dashed",
                        DX * depth[node], y[node],
                        DX * depth[node] + ELBOW, y[child],
                        xof(child), y[child]))
    for node in sorted(depth):
        if left[node] == -1:
            continue
        lab = feat[node] if bits else "%s\\,$>$\\,%s" % (feat[node], fmt(thr[node]))
        desc = labels.get(feat[node])
        if desc:
            lab = "%s\\\\[-1.5pt]{\\tiny\\rmfamily %s}" % (lab, tex(desc))
        L.append("  \\node[dot] at (%.3f,%.3f) {};" % (DX * depth[node], y[node]))
        L.append("  \\node[flab] at (%.3f,%.3f) {%s};" % (DX * depth[node], y[node] + 0.30, lab))
    for leaf in order:
        st = stat.get(leaf, {})
        n, p = st.get("test_n", 0), st.get("test_precision") or 0.0
        lx = leaf_x + STAGGER * leaf_col[leaf] + LEAFGAP
        # The predicted class is the tree's own decision on the training rows. It is
        # carried by hue and by border style, since red/green alone fails for colour
        # vision deficiency and greyscale print.
        hall = st.get("predicts", 0) == 1
        style = "leafhall" if hall else "leafgrnd"
        hue = "treered" if hall else "treegreen"
        if n < MIN_TEST:
            L.append("  \\node[%s, fill=%s!6] at (%.3f,%.3f) {{\\tiny $n=%d$}};"
                     % (style, hue, lx, y[leaf], n))
            continue
        shade = int(round(100 * min(p / PMAX, 1.0)))
        col = "\\color{white}" if shade > 62 else ""
        L.append("  \\node[%s, fill=%s!%d] at (%.3f,%.3f) "
                 "{%s$p=%s$\\\\[-1pt]{\\tiny $%.1f\\times$, $n=%d$}};"
                 % (style, hue, shade, lx, y[leaf], col, fmt(p), p / prev, n))

    legend = ("feature fires", "feature silent") if bits else \
             ("condition holds", "condition fails")
    classkey = ("\\quad\\tikz{\\node[leafhall, fill=treered!45, text width=6pt, "
                "minimum height=5pt, inner sep=0pt]{};}~predicted hallucinated\\qquad"
                "\\tikz{\\node[leafgrnd, fill=treegreen!25, text width=6pt, "
                "minimum height=5pt, inner sep=0pt]{};}~predicted grounded")
    body = "\n".join(L)
    return """\\begin{figure}[!htbp]
  \\centering
  \\resizebox{\\textwidth}{!}{%%
  \\begin{tikzpicture}
%s
  \\end{tikzpicture}}

  \\vspace{2pt}
  {\\scriptsize\\textcolor{black!58}{\\rule[2pt]{9pt}{0.4pt}}~%s\\qquad
   \\textcolor{black!58}{\\rule[2pt]{3pt}{0.4pt}\\hspace{1.5pt}\\rule[2pt]{3pt}{0.4pt}}~%s%s}

  \\caption[Decision rules at $m_{\\text{leaf}}=40$, %s]{%s}
  \\label{fig:tree-%s}
\\end{figure}
""" % (body, legend[0], legend[1], classkey, label, caption, tag)


STRATUM = {"all": "all prompts", "answerable": "answerable prompts only",
           "unanswerable": "unanswerable prompts only"}
TITLE = {"all": "All prompts", "answerable": "Answerable prompts",
         "unanswerable": "Unanswerable prompts"}


def caption(R):
    unit = "sentence" if R.get("anchor") == "sentence_end" else "response"
    if R.get("anchor") == "sentence_end":
        where = "sentence-final-token tree"
        rowtext = ("Rows are sentences: each row is one cumulative sentence of the "
                   "response, labelled with that sentence's own verdict.")
    else:
        where = ("tree read from the last %d prompt token%s before generation"
                 % (R["window"], "" if R["window"] == 1 else "s"))
        rowtext = ("The anchor sits at the end of the prompt, so there is one row "
                   "per response and the tree predicts, before a single token has "
                   "been generated, whether the response will contain a "
                   "hallucination.")
    if R["window"] == 1:
        window = ("A one-token window makes every pooled firing rate a single bit, "
                  "so every split threshold is $0.5$ and an edge is simply whether "
                  "the feature fires.")
    else:
        window = ("Over a %d-token window the pooled rate takes %d distinct values, "
                  "so a split is a threshold on the fraction of those positions at "
                  "which the feature fires rather than a single bit; the threshold "
                  "is printed beside each feature."
                  % (R["window"], R["window"] + 1))
    band = ""
    if R.get("screen_layers"):
        band = (" Splits are confined to layers $%d$--$%d$; the cache itself is the "
                "full $1$--$35$ build, so only the tree's choice of column is "
                "restricted." % tuple(R["screen_layers"]))
    picked = ("Of the 200 bootstrap runs the median by test ROC-AUC is shown "
              "(run~%d, ROC-AUC $%.3f$), so the tree is representative rather "
              "than best-case." % (R["run"], R["auc"]))
    return ("Decision rules recovered from the %s at $m_{\\text{leaf}}=40$ and "
            "$\\texttt{max\\_depth}=5$, %s. %s %s %s Each leaf gives its "
            "out-of-sample precision on the held-out test rows, the lift over this "
            "stratum's prevalence of $%.3f$, and how many test %ss reach it; leaves "
            "receiving fewer than %d test %ss show only their count, since their "
            "precision would be noise. Fill and border encode the tree's own "
            "decision, taken on the training rows: red with a solid border where it "
            "predicts a hallucination, green with a dashed border where it predicts "
            "grounded. The two can disagree with the held-out rate, and where they do "
            "the leaf is small. Reading a path from the root gives one conjunctive "
            "rule.%s"
            % (where, STRATUM[R["arm"]], picked, rowtext, window,
               R["prevalence"], unit, MIN_TEST, unit, band))


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.tree_rules,
        labels_path=layout.tree_labels,
        output_path=layout.tree_figures,
    )
    print(f"in:     {paths.pipeline_path}")
    print(f"labels: {paths.labels_path}")
    print(f"out:    {paths.output_path}")
    layout.snapshot_config()
    paths.output_path.mkdir(parents=True, exist_ok=True)

    labels = load_labels(paths.labels_path)
    for figure in step.figures:
        tag, pretty = figure["tag"], figure["title"]
        out = []
        for arm in ("all", "unanswerable", "answerable"):
            path = paths.pipeline_path / ("rules_%s_%s.json" % (tag, arm))
            R = json.load(open(path))
            out.append(emit(path, "%s, %s" % (TITLE[arm], pretty), caption(R),
                            "%s-%s" % (tag, arm), labels))
        dest = paths.output_path / ("tree-%s-tikz-figures.tex" % tag)
        open(dest, "w").write(
            "%% Decision-rule trees, %s, m_leaf = 40.\n"
            "%% requires the \\tikzset block in tree-m40-tikz-preamble.tex\n\n" % pretty
            + "\n".join(out))
        print("wrote", dest)


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
