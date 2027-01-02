"""Round-3 tables of the manuscript, from the per-frame metrics of the last-epoch protocol.

Everything is read from two files written by `cviu_revision.py predict`:

    --last  results/cviu_last/per_frame.csv   the T9 cells, last epoch (no checkpoint selection),
                                              with the `scared-val` rows used to choose lambda1
    --ext   results/cviu/per_frame.csv        the comparison methods (released checkpoints)

and written as LaTeX to --out, one file per table, plus `summary.txt` with the same numbers as
plain text. Nothing is trained or predicted here.

    python tools/r3_tables.py                                # MonoIIF and MonoII
    python tools/r3_tables.py --families da res vitp         # once the ImageNet MPViT cells exist
    python tools/r3_tables.py --lam da=0.1 res=0.25          # another lambda1 for a model

Two ways of averaging, as in the manuscript: the accuracy tables pool the test frames (mean over
frames, then over the three seeds); the paired tables use the video sequence as unit (mean within
sequence and over seeds), a bootstrap over sequences for the 95% interval and the exact two-sided
Wilcoxon signed-rank test.
"""
import argparse
import collections
import csv
import itertools
import os

import numpy as np

METRICS = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]
LOWER = {"abs_rel", "sq_rel", "rmse", "rmse_log"}
DATASETS = [("scared", "SCARED"), ("hamlyn", "Hamlyn"), ("c3vd", "C3VD")]
FAMILY = collections.OrderedDict([
    ("res", ("ResNet-18", "MonoII")),
    ("vit", ("MPViT-S (random init)", "MonoIIT")),
    ("vitp", ("MPViT-S", "MonoIIT")),
    ("da", (r"DA $+$ DV-LoRA", "MonoIIF")),
])
# cell -> (calibration, lambda1, highlight term)
CELLS = collections.OrderedDict([
    ("base", (0, "0", 0)), ("cal", (1, "0", 0)), ("ii", (0, "0.1", 0)), ("hl", (0, "0", 1)),
    ("cal-ii", (1, "0.1", 0)), ("cal-hl", (1, "0", 1)), ("ii-hl", (0, "0.1", 1)),
    ("full", (1, "0.1", 1)), ("full-lam025", (1, "0.25", 1)), ("full-lam050", (1, "0.5", 1)),
    ("full-lam100", (1, "1.0", 1)),
])
# lambda1 of the complete model -> cell
SWEEP = collections.OrderedDict([("0", "cal-hl"), ("0.1", "full"), ("0.25", "full-lam025"),
                                 ("0.5", "full-lam050"), ("1.0", "full-lam100")])
# Monodepth2 and MonoViT have no released SCARED checkpoint (their authors publish KITTI models
# only): the rows are t9-res-md2 and t9-vitp-md2, the ResNet-18 and the ImageNet MPViT-S networks
# with the loss of Monodepth2 (per-pixel minimum reprojection), the fixed intrinsics and none of
# the components, trained on SCARED under the protocol of the proposed models (three seeds, last
# epoch). They are read from --last, every other comparison method from --ext.
MD2_RUN, MVIT_RUN = "t9-res-md2", "t9-vitp-md2"
RETRAINED = {MD2_RUN, MVIT_RUN}
EXTERNAL = [(MD2_RUN, "Monodepth2"), (MVIT_RUN, "MonoViT"), ("EndoSfMLearner", "EndoSfMLearner"),
            ("AF_SfMLearner", "AF-SfMLearner"), ("MonoPCC", "MonoPCC"), ("EndoDAC_MICCAI", "EndoDAC"),
            ("HADepth", "HADepth")]
# Rows quoted from the MonoPCC repository (github.com/adam99goat/MonoPCC) instead of being measured
# here: SCARED test only, five metrics. "af": its table for the training split of AF-SfMLearner
# (evaluation_results/AF_training_split/README.md), the split the proposed models are trained on;
# "monopcc": the table of its main README, trained on the authors' own, slightly different split.
# A quoted method has no per-frame values, so it leaves the Hamlyn, C3VD and paired tables.
PUBLISHED = {
    "af": {MD2_RUN: (0.071, 0.590, 5.606, 0.094, 0.953), "MonoPCC": (0.055, 0.396, 4.679, 0.076, 0.976)},
    "monopcc": {MD2_RUN: (0.060, 0.432, 4.885, 0.082, 0.972), "MonoPCC": (0.051, 0.349, 4.488, 0.072, 0.983)},
}


class Quote(object):
    """Which comparison rows are quoted from the MonoPCC repository and which are measured here."""

    def __init__(self, split, md2, monopcc):
        self.split, self.md2 = split, md2
        self.quoted = ([MD2_RUN] if md2 in ("quoted", "both") else []) + (["MonoPCC"] if monopcc == "quoted" else [])
        # runs without a measured row
        self.unmeasured = ({MD2_RUN} if md2 == "quoted" else set()) | ({"MonoPCC"} if monopcc == "quoted" else set())

    def measured(self):
        """-> [(run, label)] of the comparison methods measured here."""
        out = []
        for run, lab in EXTERNAL:
            if run in self.unmeasured:
                continue
            out.append((run, lab + " (retrained)" if run == MD2_RUN and self.md2 == "both" else lab))
        return out
CM, XM = r"\cmark", r"\xmark"


def read(path, wanted, store):
    """store[(method, dataset)][seed] -> list of (sequence, frame, 7 metrics); rows without a
    valid ground truth (NaN) are dropped."""
    if not path or not os.path.exists(path):
        print("[r3] no such file: %s" % path)
        return
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] not in wanted:
                continue
            try:
                v = [float(r[m]) for m in METRICS]
            except (ValueError, KeyError):
                continue
            if any(x != x for x in v):
                continue
            fr = int(r["frame"]) if r["frame"].isdigit() else 0
            store[(r["method"], r["dataset"])][r["seed"]].append((r["sequence"], fr, v))


class Data(object):
    def __init__(self, store, block):
        self.store, self.block = store, block
        self._pool, self._unit = {}, {}

    def has(self, method, dataset):
        return (method, dataset) in self.store

    def seeds(self, method, dataset):
        return len(self.store.get((method, dataset), {}))

    def pooled(self, method, dataset):
        """-> (mean over seeds of the frame-pooled metrics, sd over seeds, frames of one seed)."""
        key = (method, dataset)
        if key not in self._pool:
            per_seed = [np.mean([v for _, _, v in rows], axis=0) for rows in self.store[key].values()]
            n = int(np.mean([len(rows) for rows in self.store[key].values()]))
            sd = np.std(per_seed, axis=0, ddof=1) if len(per_seed) > 1 else np.full(len(METRICS), np.nan)
            self._pool[key] = (np.mean(per_seed, axis=0), sd, n)
        return self._pool[key]

    def units(self, method, dataset, metric="abs_rel"):
        """-> {unit: value}: the sequence, or blocks of frames when a set has fewer than three."""
        key = (method, dataset, metric)
        if key not in self._unit:
            j = METRICS.index(metric)
            by = collections.defaultdict(list)
            data = self.store[(method, dataset)]
            seqs = {s for rows in data.values() for s, _, _ in rows}
            for rows in data.values():
                frames = collections.defaultdict(list)
                for s, fr, v in rows:
                    frames[s].append((fr, v[j]))
                for s, fv in frames.items():
                    fv.sort()
                    for i, (_, x) in enumerate(fv):
                        by[s if len(seqs) >= 3 else "%s#%04d" % (s, i // self.block)].append(x)
            self._unit[key] = {u: float(np.mean(x)) for u, x in by.items()}
        return self._unit[key]


def wilcoxon(d):
    d = d[d != 0]
    n = len(d)
    if n == 0 or n > 18:
        return float("nan")
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    obs = r[d > 0].sum()
    dist = np.array([sum(r[i] for i in range(n) if s[i]) for s in itertools.product([0, 1], repeat=n)])
    return min(1.0, 2.0 * min((dist >= obs).sum(), (dist <= obs).sum()) / len(dist))


def boot(x, n_boot):
    """95% interval of the mean, resampling the units; its own stream, so that a row does not
    change when another one is added to the table."""
    rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(D, a, b, dataset, n_boot):
    """a - b per unit (negative = a is better) -> dict, or None when one of them is missing."""
    if not (D.has(a, dataset) and D.has(b, dataset)):
        return None
    ua, ub = D.units(a, dataset), D.units(b, dataset)
    u = sorted(set(ua) & set(ub))
    d = np.array([ua[x] - ub[x] for x in u])
    lo, hi = boot(d, n_boot)
    return {"a": float(np.mean([ua[x] for x in u])), "b": float(np.mean([ub[x] for x in u])),
            "d": float(d.mean()), "lo": lo, "hi": hi, "wins": int((d < 0).sum()), "n": len(d),
            "p": wilcoxon(d), "sig": lo > 0 or hi < 0}


def fmt(x, dec):
    return ("%." + str(dec) + "f") % x


def rank_marks(values, lower, dec):
    """index -> latex wrapper for the best (bold, ties share it) and the second best (underline)."""
    shown = [round(v, dec) for v in values]
    order = sorted(set(shown), reverse=not lower)
    marks = {}
    for i, s in enumerate(shown):
        if s == order[0]:
            marks[i] = r"\textbf{%s}"
        elif len(order) > 1 and s == order[1]:
            marks[i] = r"\underline{%s}"
    return marks


DEC = {"abs_rel": 4, "sq_rel": 3, "rmse": 3, "rmse_log": 4, "a1": 4, "a2": 3, "a3": 3}
HEAD5 = (r"$\varepsilon_\textrm{AbsRel}$ ($\downarrow$) & $\varepsilon_\textrm{SqRel}$ ($\downarrow$) & "
         r"$\varepsilon_\textrm{RMSE}$ ($\downarrow$) & $\varepsilon_\textrm{RMSELog}$ ($\downarrow$) & "
         r"$\delta_{1.25}$ ($\uparrow$)")
HEAD7 = HEAD5 + r" & $\delta_{1.25^2}$ ($\uparrow$) & $\delta_{1.25^3}$ ($\uparrow$)"


def metric_cells(rows, metrics, dec=None):
    """rows: list of 7-vectors -> list of lists of formatted cells, best and second best marked."""
    dec = dec or DEC
    out = [[None] * len(metrics) for _ in rows]
    for c, m in enumerate(metrics):
        j = METRICS.index(m)
        vals = [r[j] for r in rows]
        known = [i for i, v in enumerate(vals) if v == v]  # NaN: a metric a quoted row does not report
        marks = rank_marks([vals[i] for i in known], m in LOWER, dec[m]) if len(known) > 1 else {}
        marks = {known[k]: w for k, w in marks.items()}
        for i, v in enumerate(vals):
            s = fmt(v, dec[m]) if v == v else "--"
            out[i][c] = marks[i] % s if i in marks else s
    return out


def val_rmse(D, run):
    """The selection criterion, as tools/select_on_val.py computes it: RMSE on scared-val averaged
    within sequence, then over sequences and seeds."""
    if not D.has(run, "scared-val"):
        return float("nan")
    return float(np.mean(list(D.units(run, "scared-val", "rmse").values())))


def table_ablation(D, fams, proposed, log):
    lines = [r"\begin{table*}[!t]", r"\centering", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{rlccccccccc}", r"\toprule",
             r"\textcolor{gray}{Line} & Backbone & Lighting & Loss $\mathcal{L}_\textrm{II}$ & Highlight & "
             r"$\varepsilon_\textrm{RMSE}$ val. ($\downarrow$) & " + HEAD5 + r" \\",
             r" & & correction & ($\lambda_1$) & term & & \multicolumn{5}{c}{SCARED test} \\", r"\midrule"]
    line = 0
    for fam in fams:
        label, model = FAMILY[fam]
        cells = [c for c in CELLS if D.has("t9-%s-%s" % (fam, c), "scared")]
        if not cells:
            continue
        test = [D.pooled("t9-%s-%s" % (fam, c), "scared")[0] for c in cells]
        val = [val_rmse(D, "t9-%s-%s" % (fam, c)) for c in cells]
        mc = metric_cells(test, METRICS[:5])
        vm = rank_marks([v for v in val if v == v], True, 3) if any(v == v for v in val) else {}
        log.append("\n[ablation] %s (frame-pooled, mean of the seeds)" % label)
        for i, c in enumerate(cells):
            line += 1
            cal, lam, hl = CELLS[c]
            name = label + (" (%s)" % model if c == proposed[fam] else "")
            v = "---" if val[i] != val[i] else (vm[i] % fmt(val[i], 3) if i in vm else fmt(val[i], 3))
            lines.append(r"\textcolor{gray}{%d} & %s & %s & %s & %s & %s & %s \\" % (
                line, name, CM if cal else XM, XM if lam == "0" else CM + r" $(%s)$" % lam,
                CM if hl else XM, v, " & ".join(mc[i])))
            log.append("  %-16s val rmse %s   test %s   seeds %d" % (
                c, "  n/a " if val[i] != val[i] else "%.4f" % val[i],
                " ".join("%s %.4f" % (m, test[i][j]) for j, m in enumerate(METRICS[:5])),
                D.seeds("t9-%s-%s" % (fam, c), "scared")))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", "}",
              r"\caption{Ablation study on SCARED. Each line is the mean of three training runs (seeds), "
              r"evaluated at the last training epoch, without checkpoint selection. The sixth column is the "
              r"RMSE on the validation frames, the criterion used to choose $\lambda_1$; the last five columns "
              r"are computed over the test frames. Within each backbone, the best and second best values are "
              r"in bold and underlined.}", r"\label{tab:ablation}", r"\end{table*}"]
    return lines


def table_models(D, fams, proposed, log):
    rows, names = [], []
    for fam in fams:
        run = "t9-%s-%s" % (fam, proposed[fam])
        if D.has(run, "scared"):
            rows.append(D.pooled(run, "scared"))
            names.append((FAMILY[fam][1], run))
    mc = metric_cells([r[0] for r in rows], METRICS[:5])
    lines = [r"\begin{table}[h]", r"\centering", r"\begin{tabular}{lccccc}", r"\toprule",
             "Model & " + HEAD5 + r" \\", r"\midrule"]
    log.append("\n[models] SCARED test, frame-pooled, mean (sd over seeds)")
    for (name, run), (mean, sd, n), cells in zip(names, rows, mc):
        lines.append("%s & %s \\\\" % (name, " & ".join(cells)))
        log.append("  %-8s %-22s %s   frames %d" % (name, run, " ".join(
            "%s %.4f (%.4f)" % (m, mean[j], sd[j]) for j, m in enumerate(METRICS[:5])), n))
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Quantitative comparison of the proposed model variants on the SCARED test frames. "
              r"Mean of three training runs, last epoch.}", r"\label{tab:backbone_comparison}", r"\end{table}"]
    return lines


def table_calibration(D, log):
    spec = [("None", "t9-res-base"), ("Global", "t9-res-calglob"), ("Linear field", "t9-res-calbas1"),
            ("Quadratic field", "t9-res-calbas2"), ("Dense", "t9-res-cal")]
    spec = [x for x in spec if "calbas" not in x[1] or D.has(x[1], "scared")]
    have = [(lab, run) for lab, run in spec if D.has(run, "scared")]
    if len(have) < 2:
        return []
    mc = metric_cells([D.pooled(run, "scared")[0] for _, run in have], METRICS[:5])
    lines = ["% Global: no cell of the T9 grid was trained with one affine pair per image, so that row is"
             if len(have) < 3 else "%", "% absent unless t9-res-calglob exists." if len(have) < 3 else "%",
             r"\begin{table}[t]", r"\centering",
             r"\caption{Illumination correction model in $\mathcal{L}_\text{PML}$, ResNet-18 backbone, SCARED "
             r"test frames, $\lambda_1 = 0$ and no highlight term. Mean of three training runs, last epoch.}",
             r"\label{tab:calib-resnet-lam0}", r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
             "Corr. & " + HEAD5 + r" \\", r"\midrule"]
    for (lab, _), cells in zip(have, mc):
        lines.append("%s & %s \\\\" % (lab, " & ".join(cells)))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    log.append("\n[calibration] rows: " + ", ".join("%s=%s" % x for x in have))
    return lines


def pair_cells(r):
    if r is None:
        return ["---"] * 3
    d = "%+.4f" % r["d"]
    return ["$%s$ $[%+.4f, %+.4f]$" % (r"\mathbf{%s}" % d if r["sig"] else d, r["lo"], r["hi"]),
            "%d/%d" % (r["wins"], r["n"]), ("%.3f" % r["p"]) if r["p"] == r["p"] else "---"]


def table_components(D, fams, proposed, n_boot, log):
    lines = [r"\begin{table*}[t]", r"\centering", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{llccccccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{SCARED ($n=7$)} & \multicolumn{3}{c}{Hamlyn ($n=4$)} & "
             r"\multicolumn{3}{c}{C3VD ($n=7$)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Backbone & Comparison & $\Delta$ [95\% CI] & wins & $p$ & $\Delta$ [95\% CI] & wins & $p$ & "
             r"$\Delta$ [95\% CI] & wins & $p$ \\", r"\midrule"]
    for fam in fams:
        label, model = FAMILY[fam]
        t = lambda c: "t9-%s-%s" % (fam, c)
        full = proposed[fam]
        comps = [("lighting calibration alone", t("cal"), t("base")),
                 (r"$\mathcal{L}_\textrm{II}$ alone", t("ii"), t("base")),
                 ("highlight term alone", t("hl"), t("base")),
                 ("calibration $+$ $\\mathcal{L}_\\textrm{II}$", t("cal-ii"), t("base")),
                 ("complete model (%s)" % model, t(full), t("base")),
                 ("complete model vs.\\ calibration only", t(full), t("cal"))]
        if fam == "da":
            comps = [("pretrained weights", t("full"), "t9-da-rand"),
                     ("DV-LoRA adapters", t("base"), "t9-da-nolora")] + comps
        first = True
        log.append("\n[components] %s: a - b in Abs Rel per sequence, negative = a is better" % label)
        for lab, a, b in comps:
            res = [paired(D, a, b, ds, n_boot) for ds, _ in DATASETS]
            if all(r is None for r in res):
                continue
            cells = [c for r in res for c in pair_cells(r)]
            lines.append("%s & %s & %s \\\\" % (label if first else "", lab, " & ".join(cells)))
            first = False
            for (ds, _), r in zip(DATASETS, res):
                if r is not None:
                    log.append("  %-18s - %-14s %-7s a %.4f b %.4f diff %+.4f [%+.4f, %+.4f]%s wins %d/%d p=%.3f"
                               % (a, b, ds, r["a"], r["b"], r["d"], r["lo"], r["hi"],
                                  " *" if r["sig"] else "  ", r["wins"], r["n"], r["p"]))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", "}",
              r"\caption{Contribution of the illumination components, isolated, on SCARED (training domain) and "
              r"on the two generalization datasets (inference only). $\Delta$ is the paired difference in "
              r"$\varepsilon_\textrm{AbsRel}$ per video sequence, (first configuration) $-$ (second one), so "
              r"that a negative value favours the first; every row except the last compares a configuration "
              r"with the same backbone trained without any of the three components. Brackets: 95\% bootstrap "
              r"interval over sequences; wins: sequences where the first configuration is better; $p$: exact "
              r"two-sided Wilcoxon signed-rank test. Bold: interval excluding zero. Each configuration is the "
              r"mean of three training runs, evaluated at the last epoch.}",
              r"\label{tab:components-isolated}", r"\end{table*}"]
    return lines


def table_relative(D, fams, proposed, log):
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & $\varepsilon_\textrm{AbsRel}$ & $\varepsilon_\textrm{SqRel}$ & $\varepsilon_\textrm{RMSE}$ & "
             r"$\varepsilon_\textrm{RMSELog}$ & $\delta_{1.25}$ \\", r"\midrule"]
    log.append("\n[relative] complete model vs the same backbone without components, SCARED test")
    for fam in fams:
        a, b = "t9-%s-%s" % (fam, proposed[fam]), "t9-%s-base" % fam
        if not (D.has(a, "scared") and D.has(b, "scared")):
            continue
        x, y = D.pooled(a, "scared")[0], D.pooled(b, "scared")[0]
        rel = [100.0 * (x[j] - y[j]) / y[j] for j in range(4)]
        lines.append("%s & %s & $%+.4f$ \\\\" % (FAMILY[fam][1], " & ".join("$%+.1f\\%%$" % r for r in rel),
                                                 x[4] - y[4]))
        log.append("  %-8s %s  delta_1.25 %+.4f" % (FAMILY[fam][1], " ".join(
            "%s %+.1f%%" % (m, r) for m, r in zip(METRICS[:4], rel)), x[4] - y[4]))
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Change brought by the three illumination components to each proposed model on the "
              r"SCARED test frames: relative change of the four error criteria and absolute change of "
              r"$\delta_{1.25}$ with respect to the same backbone trained without them.}",
              r"\label{tab:components-relative}", r"\end{table}"]
    return lines


def table_quant(D, fams, proposed, dataset, title, log, Q):
    rows, names = [], []
    quoted = Q.quoted if dataset == "scared" else []
    labels = dict(EXTERNAL)
    for run in quoted:
        rows.append(np.array(list(PUBLISHED[Q.split][run]) + [float("nan")] * 2))
        names.append((labels[run] + r"$^\dagger$", None, False))
    for run, lab in Q.measured():
        if D.has(run, dataset):
            rows.append(D.pooled(run, dataset)[0])
            names.append((lab, run, False))
    for fam in fams:
        run = "t9-%s-%s" % (fam, proposed[fam])
        if D.has(run, dataset):
            rows.append(D.pooled(run, dataset)[0])
            names.append((FAMILY[fam][1] + " (Proposed)", run, True))
    if not rows:
        return []
    dec = dict(DEC, abs_rel=3, rmse_log=3, a1=3)
    mc = metric_cells(rows, METRICS, dec)
    absent = [lab for run, lab in Q.measured() if not D.has(run, dataset)]
    lines = (["% not in the per-frame file, keep or re-evaluate: " + ", ".join(absent)] if absent else [])
    lines += [r"\begin{table*}[!hbt]", r"\centering", r"\begin{tabular}{clccccccc}", r"\toprule",
              r"\textcolor{gray}{Line} & Method & " + HEAD7 + r" \\", r"\midrule"]
    log.append("\n[quant] %s, frame-pooled" % title)
    sep = False
    for i, ((lab, run, own), cells) in enumerate(zip(names, mc)):
        if own and not sep and i:
            lines.append(r"\midrule")
            sep = True
        lines.append(r"\textcolor{gray}{%d} & %s & %s \\" % (i + 1, lab, " & ".join(cells)))
        if run is None:
            log.append("  %-20s %-20s %s  (quoted, not measured here)" % (
                lab.split("$")[0], "published:" + Q.split, " ".join("%.4f" % v for v in rows[i][:5])))
            continue
        log.append("  %-20s %-20s %s  frames %d seeds %d" % (lab, run, " ".join(
            "%.4f" % v for v in rows[i]), D.pooled(run, dataset)[2], D.seeds(run, dataset)))
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{%s Best and second-best per metric in \textbf{bold} and \underline{underlined}; tied "
              r"best values share the bold. The proposed models are the mean of three training runs evaluated at "
              r"the last epoch, and the comparison methods the checkpoints released by their authors%s; metrics "
              r"are pooled over all test frames.%s}" % (
                  {"scared": "Depth estimation accuracy on the SCARED test frames.",
                   "hamlyn": "Generalization results on the Hamlyn dataset. Models trained on SCARED.",
                   "c3vd": "Generalization results on the C3VD dataset. Models trained on SCARED."}[dataset],
                  "" if MD2_RUN in Q.unmeasured and not D.has(MVIT_RUN, dataset) else
                  ", except %s, retrained on SCARED with the loss of Monodepth2 under the protocol of the "
                  "proposed models (fixed camera intrinsics, three runs, last epoch)" % " and ".join(
                      ([] if MD2_RUN in Q.unmeasured else
                       ["Monodepth2" + (" (retrained)" if Q.md2 == "both" else "")])
                      + (["MonoViT"] if D.has(MVIT_RUN, dataset) else [])),
                  (r" $^\dagger$: values reported by \citet{MonoPCC} for the training split of %s, not "
                   r"re-evaluated here." % ("AF-SfMLearner, used by all the other rows" if Q.split == "af"
                                            else "its authors, which differs slightly from the one used here"))
                  if quoted else ""),
              r"\label{tab:quant_%s}" % dataset, r"\end{table*}"]
    return lines


def table_paired(D, fams, proposed, ref_fam, n_boot, log, Q):
    ref = "t9-%s-%s" % (ref_fam, proposed[ref_fam])
    ref_name = FAMILY[ref_fam][1]
    lines = [r"\begin{table*}[t]", r"\centering", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Dataset & Method & $\varepsilon_\textrm{AbsRel}$ [95\%% CI] & $\Delta$ vs.\ %s [95\%% CI] & "
             r"worse / $n$ & $p$ \\" % ref_name, r"\midrule"]
    others = Q.measured() + [
        ("t9-%s-%s" % (f, proposed[f]), FAMILY[f][1] + " (proposed)") for f in fams if f != ref_fam]
    for ds, title in DATASETS:
        if not D.has(ref, ds):
            continue
        u = D.units(ref, ds)
        v = np.array([u[k] for k in sorted(u)])
        lo, hi = boot(v, n_boot)
        rows = [(v.mean(), ref_name + " (proposed)", "$[%.4f, %.4f]$" % (lo, hi), None)]
        log.append("\n[paired] %s, unit = sequence, n = %d, reference %s = %.4f" % (title, len(v), ref, v.mean()))
        for run, lab in others:
            r = paired(D, run, ref, ds, n_boot)
            if r is None:
                continue
            x = D.units(run, ds)
            xv = np.array([x[k] for k in sorted(set(x) & set(u))])
            lo, hi = boot(xv, n_boot)
            rows.append((r["a"], lab, "$[%.4f, %.4f]$" % (lo, hi), r))
            log.append("  %-22s %.4f  diff %+.4f [%+.4f, %+.4f]%s  worse than the reference in %d/%d  p=%.3f"
                       % (run, r["a"], r["d"], r["lo"], r["hi"], " *" if r["sig"] else "  ",
                          r["n"] - r["wins"], r["n"], r["p"]))
        rows.sort(key=lambda t: t[0])
        for i, (mean, lab, ci, r) in enumerate(rows):
            val = "%.4f" % mean
            val = (r"\textbf{%s}" % val) if i == 0 else ((r"\underline{%s}" % val) if i == 1 else val)
            head = r"\multirow{%d}{*}{%s}" % (len(rows), title) if i == 0 else ""
            if r is None:
                lines.append("%s & %s & %s %s & --- & --- & --- \\\\" % (head, lab, val, ci))
            else:
                d = "%+.4f" % r["d"]
                lines.append("%s & %s & %s %s & $%s$ $[%+.4f, %+.4f]$ & %d/%d & %s \\\\" % (
                    head, lab, val, ci, r"\mathbf{%s}" % d if r["sig"] else d, r["lo"], r["hi"],
                    r["n"] - r["wins"], r["n"], ("%.3f" % r["p"]) if r["p"] == r["p"] else "---"))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}",
              r"\caption{Uncertainty and paired comparisons for the methods of Tables~\ref{tab:quant_scared}--"
              r"\ref{tab:quant_c3vd}. The unit of analysis is the video sequence ($n=7$ for SCARED and C3VD, "
              r"$n=4$ for Hamlyn). $\Delta$ is the paired difference in $\varepsilon_\textrm{AbsRel}$ with respect "
              r"to %s (positive: %s is better), with its 95\%% bootstrap interval over sequences; the fifth column "
              r"counts the sequences where the method is worse than %s, and $p$ is the exact two-sided Wilcoxon "
              r"signed-rank test. Bold: interval excluding zero.}" % (ref_name, ref_name, ref_name),
              r"\label{tab:paired-c1}", r"\end{table*}"]
    return lines


def selection(D, fams, log):
    """lambda1 of the complete model that scared-val prefers, per backbone and with one common value."""
    log.append("\n[selection] RMSE on scared-val of the complete model, by lambda1 (0 = no II loss)")
    table = {}
    for fam in fams:
        vals = collections.OrderedDict()
        for lam, cell in SWEEP.items():
            run = "t9-%s-%s" % (fam, cell)
            if D.has(run, "scared-val"):
                vals[lam] = val_rmse(D, run)
        if vals:
            table[fam] = vals
            best = min(vals, key=vals.get)
            log.append("  %-5s %s   -> %s" % (fam, "  ".join("%s: %.4f" % kv for kv in vals.items()), best))
    common = [lam for lam in SWEEP if table and all(lam in v for v in table.values())]
    if common:
        mean = collections.OrderedDict((lam, float(np.mean([v[lam] for v in table.values()]))) for lam in common)
        nz = {k: v for k, v in mean.items() if k != "0"}
        log.append("  mean  %s   -> %s (non-zero: %s)" % ("  ".join("%s: %.4f" % kv for kv in mean.items()),
                                                         min(mean, key=mean.get),
                                                         min(nz, key=nz.get) if nz else "n/a"))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", default="results/cviu_last/per_frame.csv")
    ap.add_argument("--ext", default="results/cviu/per_frame.csv")
    ap.add_argument("--out", default="results/cviu_last/tables_r3")
    ap.add_argument("--families", nargs="+", default=["res", "da"], choices=list(FAMILY))
    ap.add_argument("--lam", nargs="*", default=[], metavar="FAMILY=LAMBDA1",
                    help="lambda1 of a proposed model, e.g. res=0.25 (default 0.1 for all)")
    ap.add_argument("--published", choices=["af", "monopcc"], default="af",
                    help="table of the MonoPCC repository the quoted rows come from: the one for the "
                         "AF-SfMLearner training split (af, the split used here) or for its own split (monopcc)")
    ap.add_argument("--md2", choices=["quoted", "retrained", "both"], default="quoted",
                    help="Monodepth2 row: quoted (SCARED only), retrained here (t9-res-base-fixK), or both")
    ap.add_argument("--monopcc", choices=["measured", "quoted"], default="measured",
                    help="MonoPCC row: its released checkpoint evaluated here (from --ext) or quoted (SCARED only)")
    ap.add_argument("--ref", default="da", help="family of the reference model of the paired table")
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    fams = [f for f in FAMILY if f in a.families]
    proposed = {f: "full" for f in fams}
    for item in a.lam:
        fam, lam = item.split("=")
        proposed[fam] = SWEEP[lam]
    own = {"t9-%s-%s" % (f, c) for f in fams for c in CELLS} | {"t9-da-rand", "t9-da-nolora", "t9-res-calglob", "t9-res-calbas1", "t9-res-calbas2", "t9-res-base-fixK"} | RETRAINED
    store = collections.defaultdict(lambda: collections.defaultdict(list))
    read(a.last, own, store)
    read(a.ext, {r for r, _ in EXTERNAL} - RETRAINED, store)
    D = Data(store, a.block)
    Q = Quote(a.published, a.md2, a.monopcc)
    os.makedirs(a.out, exist_ok=True)

    log = ["families: %s" % ", ".join("%s -> t9-%s-%s" % (FAMILY[f][1], f, proposed[f]) for f in fams),
           "last-epoch file: %s" % a.last, "comparison methods: %s" % a.ext]
    missing = sorted(r for r in ("t9-%s-%s" % (f, c) for f in fams for c in CELLS) if not D.has(r, "scared"))
    if missing:
        log.append("NOT in the last-epoch file (rows left out): " + ", ".join(missing))
    for ds, _ in DATASETS:
        runs = [r for r in own | {x for x, _ in EXTERNAL} if D.has(r, ds)]
        n = collections.Counter(len(D.units(r, ds)) for r in runs)
        log.append("%s: %d method(s), units per method %s" % (ds, len(runs), dict(n)))
    selection(D, fams, log)

    tables = collections.OrderedDict([
        ("ablation", table_ablation(D, fams, proposed, log)),
        ("models", table_models(D, fams, proposed, log)),
        ("calibration", table_calibration(D, log)),
        ("components", table_components(D, fams, proposed, a.boot, log)),
        ("relative", table_relative(D, fams, proposed, log)),
    ])
    for ds, title in DATASETS:
        tables["quant_" + ds] = table_quant(D, fams, proposed, ds, title, log, Q)
    if a.ref in fams:
        tables["paired"] = table_paired(D, fams, proposed, a.ref, a.boot, log, Q)
    for name, lines in tables.items():
        if lines:
            with open(os.path.join(a.out, name + ".tex"), "w") as f:
                f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    print("\n[r3] wrote %s" % ", ".join(n + ".tex" for n, l in tables.items() if l) + " and summary.txt to " + a.out)


if __name__ == "__main__":
    main()
