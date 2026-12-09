"""Visualise and analyse the dynamic-letter (H / J / NONE) motion templates.

Put this file in the project folder (next to motion.py and utils.py) and run:

    python analyze_motion_templates.py                # plots + analysis
    python analyze_motion_templates.py --gif          # also animated GIF per letter (mean template)
    python analyze_motion_templates.py --take H 3     # GIF of one recorded take (H, index 3)
    python analyze_motion_templates.py --reject 0.65  # reject distance used in the NONE test

What is in a motion template?
    Not full hand landmarks. Each template is 30 resampled points x 7 features:
    index tip (x, y, z), moving wrist (x, y, z) and the tip-to-supporting-middle-tip
    distance, all in the SUPPORTING PALM's coordinate system (origin = its wrist,
    y = wrist -> middle MCP, 1.0 = one palm length). So we plot paths, not skeletons.

    The 30 points are spaced equally along the PATH (arc length), not in time, so the
    "frame" axis below means "resampled point 0-29", not seconds.

Outputs go to template_analysis/motion/ (PNG, CSV, summary.txt).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

# pyrefly: ignore[missing-import]
import matplotlib

matplotlib.use("Agg")
# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
import numpy as np

from motion import (AMBIGUITY_RATIO, DYNAMIC_LETTERS, FEATURE_DIM, MOTION_TEMPLATES,
                    MOTION_USER_TEMPLATES, NEGATIVE_LABEL, MotionRecognizer,
                    dtw_distance, load_motion_templates)

FEATURE_NAMES = ["index tip x", "index tip y", "index tip z",
                 "wrist x", "wrist y", "wrist z", "tip -> supp. middle-tip dist"]
COLORS = {"H": "#2563EB", "J": "#DC2626", NEGATIVE_LABEL: "#6B7280"}

REPORT: list[str] = []


def say(text: str = "") -> None:
    print(text)
    REPORT.append(text)


# ------------------------------------------------------------------ loading
def load_all(files):
    trajs, labels = [], []
    for f in files:
        f = Path(f)
        if not f.exists():
            continue
        t, l = load_motion_templates(f)
        say(f"Loaded {len(t):3d} templates from {f}")
        trajs += [np.asarray(x, dtype=np.float32) for x in t]
        labels += list(l)
    if not trajs:
        raise SystemExit("No motion templates found. Run record_motion.py first.")
    T = np.stack(trajs)
    if T.ndim != 3 or T.shape[2] != FEATURE_DIM:
        raise SystemExit(f"Unexpected template shape {T.shape}, expected (N, 30, {FEATURE_DIM}).")
    return T, np.array(labels)


def label_order(labels):
    present = set(labels.tolist())
    first = [l for l in DYNAMIC_LETTERS + [NEGATIVE_LABEL] if l in present]
    return first + sorted(present - set(first))


def color_for(label, i=0):
    return COLORS.get(label, plt.cm.tab10(i % 10))


# ------------------------------------------------------------------- plots
def draw_palm_reference(ax):
    """Schematic of the supporting palm: wrist at (0,0), middle MCP at (0,1)."""
    ax.plot([0, 0], [0, 1], color="#9CA3AF", lw=7, alpha=0.45, solid_capstyle="round", zorder=0)
    ax.scatter([0], [0], color="#6B7280", s=40, zorder=1)
    ax.annotate("supporting wrist", (0, 0), textcoords="offset points", xytext=(6, -12),
                fontsize=7, color="#6B7280")
    ax.annotate("middle MCP", (0, 1), textcoords="offset points", xytext=(6, 2),
                fontsize=7, color="#6B7280")


def plot_paths(T, L, order, out):
    n = len(order)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.8), squeeze=False)
    xlim = (T[:, :, 0].min() - 0.15, T[:, :, 0].max() + 0.15)
    ylim = (min(T[:, :, 1].min(), 0) - 0.15, max(T[:, :, 1].max(), 1) + 0.15)
    for k, (ax, lab) in enumerate(zip(axes[0], order)):
        S = T[L == lab]
        col = color_for(lab, k)
        draw_palm_reference(ax)
        for s in S:
            ax.plot(s[:, 0], s[:, 1], color=col, alpha=0.25, lw=1)
            ax.scatter(s[0, 0], s[0, 1], color="#16A34A", s=12, zorder=3)
            ax.scatter(s[-1, 0], s[-1, 1], color="black", marker="s", s=12, zorder=3)
        m = S.mean(0)
        ax.plot(m[:, 0], m[:, 1], color="black", lw=1, alpha=0.6, zorder=4)
        ax.scatter(m[:, 0], m[:, 1], c=np.linspace(0, 1, len(m)), cmap="viridis", s=26, zorder=5)
        ax.set_title(f"{lab}  ({len(S)} takes)")
        ax.set_xlabel("across palm (pinky side +)")
        ax.set_ylabel("along palm (fingers +)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Index-fingertip path in the supporting-palm frame. "
                 "green = start, black square = end, bold dots = mean (dark -> light = early -> late)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_features(T, L, lab, color, out):
    S = T[L == lab]
    t = np.arange(S.shape[1])
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.ravel()
    for d in range(FEATURE_DIM):
        ax = axes[d]
        for s in S:
            ax.plot(t, s[:, d], color=color, alpha=0.2, lw=1)
        m, sd = S[:, :, d].mean(0), S[:, :, d].std(0)
        ax.plot(t, m, color=color, lw=2.2)
        ax.fill_between(t, m - sd, m + sd, color=color, alpha=0.15)
        ax.set_title(FEATURE_NAMES[d], fontsize=10)
        ax.set_xlabel("resampled point (equal path length)")
        ax.grid(True, alpha=0.3)
    axes[7].axis("off")
    axes[7].text(0.0, 0.6, f"Letter {lab}\n{len(S)} takes\nthin = each take\nbold = mean\nband = +/- 1 std",
                 fontsize=11, va="center")
    fig.suptitle(f"Motion template features, letter {lab}")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_means(T, L, order, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8))
    draw_palm_reference(a1)
    for k, lab in enumerate(order):
        m = T[L == lab].mean(0)
        c = color_for(lab, k)
        a1.plot(m[:, 0], m[:, 1], color=c, lw=2.5, label=lab)
        a1.scatter(m[0, 0], m[0, 1], color=c, s=50, zorder=3)
        a1.annotate("start", (m[0, 0], m[0, 1]), fontsize=7, color=c,
                    textcoords="offset points", xytext=(4, 4))
        a1.scatter(m[-1, 0], m[-1, 1], color=c, marker="s", s=50, zorder=3)
        a2.plot(m[:, 1], color=c, lw=2.5, label=f"{lab}: tip y")
        a2.plot(m[:, 6], color=c, lw=1.5, ls="--", label=f"{lab}: dist to middle tip")
    a1.set_title("Mean fingertip path per letter")
    a1.set_xlabel("across palm")
    a1.set_ylabel("along palm")
    a1.set_aspect("equal", adjustable="datalim")
    a1.grid(True, alpha=0.3)
    a1.legend()
    a2.set_title("Mean tip y and distance to supporting middle fingertip")
    a2.set_xlabel("resampled point")
    a2.grid(True, alpha=0.3)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_dtw_matrix(D, L, order, out):
    idx = np.concatenate([np.flatnonzero(L == lab) for lab in order])
    Ds = D[np.ix_(idx, idx)]
    Ls = L[idx]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(Ds, cmap="viridis")
    fig.colorbar(im, ax=ax, label="DTW distance (lower = more similar)")
    pos = 0
    for lab in order:
        n = int(np.sum(Ls == lab))
        ax.text(pos + n / 2 - 0.5, -1.5, lab, ha="center", fontsize=10)
        if pos > 0:
            ax.axhline(pos - 0.5, color="white", lw=1)
            ax.axvline(pos - 0.5, color="white", lw=1)
        pos += n
    ax.set_title("DTW distance between every pair of templates", pad=22)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_gif(T, L, lab, take, out):
    # pyrefly: ignore[missing-import]
    from matplotlib.animation import FuncAnimation, PillowWriter

    S = T[L == lab]
    traj = S.mean(0) if take is None else S[take]
    name = f"{lab} mean" if take is None else f"{lab} take {take}"
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    draw_palm_reference(ax)
    ax.set_xlim(T[:, :, 0].min() - 0.2, T[:, :, 0].max() + 0.2)
    ax.set_ylim(min(T[:, :, 1].min(), 0) - 0.2, max(T[:, :, 1].max(), 1) + 0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("across palm")
    ax.set_ylabel("along palm")
    col = color_for(lab)
    ax.plot(traj[:, 0], traj[:, 1], color=col, alpha=0.15, lw=6)  # full path, faint
    trail, = ax.plot([], [], color=col, lw=2.5)
    link, = ax.plot([], [], color="#6B7280", lw=1.5, ls=":")
    tip, = ax.plot([], [], "o", color=col, ms=11, label="index tip")
    wrist, = ax.plot([], [], "s", color="#6B7280", ms=8, label="moving wrist")
    label = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)

    def update(k):
        trail.set_data(traj[: k + 1, 0], traj[: k + 1, 1])
        tip.set_data([traj[k, 0]], [traj[k, 1]])
        wrist.set_data([traj[k, 3]], [traj[k, 4]])
        link.set_data([traj[k, 3], traj[k, 0]], [traj[k, 4], traj[k, 1]])
        label.set_text(f"{name}\npoint {k + 1}/{len(traj)}\ndist to supp. middle tip = {traj[k, 6]:.2f}")
        return trail, tip, wrist, link, label

    anim = FuncAnimation(fig, update, frames=len(traj), interval=100, blit=False)
    anim.save(out, writer=PillowWriter(fps=8))
    plt.close(fig)


# ---------------------------------------------------------------- analysis
def dtw_matrix(T):
    n = len(T)
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw_distance(T[i], T[j])
    return D


def decide(scores, reject, ratio, use_none):
    """Same rules as MotionRecognizer._finalize_or_abort (without path validation)."""
    if not use_none:
        scores = {l: d for l, d in scores.items() if l != NEGATIVE_LABEL}
    if not scores:
        return "no-templates", None
    best = min(scores, key=scores.get)
    bd = scores[best]
    if best == NEGATIVE_LABEL:
        return "NONE-wins", None
    if bd > reject:
        return "too-far", None
    others = [d for l, d in scores.items() if l not in (best, NEGATIVE_LABEL)]
    if others and min(others) < bd * ratio:
        return "ambiguous", None
    return "accepted", best


def leave_one_out(D, L, reject, ratio):
    """Classify every template using all the OTHER templates, with and without NONE."""
    labels = sorted(set(L.tolist()))
    rows = []
    for i in range(len(L)):
        scores = {}
        for lab in labels:
            idx = np.flatnonzero((L == lab) & (np.arange(len(L)) != i))
            if len(idx):
                scores[lab] = float(D[i, idx].min())
        row = {"index": i, "true": L[i], "scores": scores}
        for mode, use_none in (("with_none", True), ("without_none", False)):
            outcome, pred = decide(scores, reject, ratio, use_none)
            row[mode] = (outcome, pred)
        rows.append(row)
    return rows


def summarise_loo(rows, order, reject, ratio, out_csv):
    say("")
    say(f"== Leave-one-out test (reject_distance={reject}, ambiguity ratio={ratio}) ==")
    say("Each take is classified using all the OTHER takes. 'without NONE' hides every NONE template.")
    say("(Takes were recorded in a fixed window, so this tests the stored takes, not live segmentation.)")
    say("")
    head = f"{'true':6s} {'n':>3s} | {'WITH NONE':^34s} | {'WITHOUT NONE':^34s}"
    say(head)
    say(f"{'':6s} {'':>3s} | {'right':>8s} {'wrong':>8s} {'rejected':>10s}   | {'right':>8s} {'wrong':>8s} {'rejected':>10s}")
    for lab in order:
        sub = [r for r in rows if r["true"] == lab]
        cells = []
        for mode in ("with_none", "without_none"):
            right = wrong = rej = 0
            for r in sub:
                outcome, pred = r[mode]
                if outcome != "accepted":
                    rej += 1
                elif lab == NEGATIVE_LABEL or pred != lab:
                    wrong += 1
                else:
                    right += 1
            cells.append((right, wrong, rej))
        if lab == NEGATIVE_LABEL:
            say(f"{lab:6s} {len(sub):3d} | {'-':>8s} {cells[0][1]:8d} {cells[0][2]:10d}   | "
                f"{'-':>8s} {cells[1][1]:8d} {cells[1][2]:10d}   <- 'wrong' = NONE movement accepted as H/J (false letter)")
        else:
            say(f"{lab:6s} {len(sub):3d} | {cells[0][0]:8d} {cells[0][1]:8d} {cells[0][2]:10d}   | "
                f"{cells[1][0]:8d} {cells[1][1]:8d} {cells[1][2]:10d}")
    say("")
    say("Why takes were rejected (NONE-wins = a NONE template was closest; too-far = above reject_distance;")
    say("ambiguous = H and J both close):")
    for lab in order:
        sub = [r for r in rows if r["true"] == lab]
        for mode, title in (("with_none", "with NONE   "), ("without_none", "without NONE")):
            reasons = {}
            for r in sub:
                outcome = r[mode][0]
                if outcome != "accepted":
                    reasons[outcome] = reasons.get(outcome, 0) + 1
            say(f"  {lab:5s} {title}: {reasons if reasons else 'none rejected'}")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "true", "with_none_outcome", "with_none_pred",
                    "without_none_outcome", "without_none_pred"] + [f"dist_to_{l}" for l in order])
        for r in rows:
            w.writerow([r["index"], r["true"], *r["with_none"], *r["without_none"],
                        *[round(r["scores"].get(l, float("nan")), 4) for l in order]])


def distance_stats(D, L, order, rows, reject):
    say("")
    say("== DTW distance statistics ==")
    say(f"{'label':6s} {'within mean':>12s} {'within std':>11s} {'within max':>11s}")
    for lab in order:
        idx = np.flatnonzero(L == lab)
        if len(idx) < 2:
            continue
        sub = D[np.ix_(idx, idx)]
        vals = sub[np.triu_indices(len(idx), 1)]
        say(f"{lab:6s} {vals.mean():12.3f} {vals.std():11.3f} {vals.max():11.3f}")
    say("")
    say("Mean distance between classes:")
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            ia, ib = np.flatnonzero(L == a), np.flatnonzero(L == b)
            say(f"  {a:5s} vs {b:5s}: {D[np.ix_(ia, ib)].mean():.3f}")

    own = [r["scores"][r["true"]] for r in rows if r["true"] in DYNAMIC_LETTERS and r["true"] in r["scores"]]
    none_min = [min(r["scores"][l] for l in DYNAMIC_LETTERS if l in r["scores"])
                for r in rows if r["true"] == NEGATIVE_LABEL
                and any(l in r["scores"] for l in DYNAMIC_LETTERS)]
    if own and none_min:
        own_p95 = float(np.percentile(own, 95))
        none_p05 = float(np.percentile(none_min, 5))
        say("")
        say("== Can a distance threshold alone separate real H/J from NONE movements? ==")
        say(f"Real H/J takes, leave-one-out distance to own class:   median {np.median(own):.3f}, "
            f"95th percentile {own_p95:.3f}, max {max(own):.3f}")
        say(f"NONE takes, distance to nearest H or J template:       median {np.median(none_min):.3f}, "
            f"5th percentile {none_p05:.3f}, min {min(none_min):.3f}")
        say(f"Current reject_distance: {reject}")
        if own_p95 < none_p05:
            say(f"-> Clear gap. A reject_distance between {own_p95:.2f} and {none_p05:.2f} separates most of them.")
        else:
            say("-> The two ranges overlap. A threshold alone cannot separate them; the NONE class is doing real work.")


def path_stats(T, L, order):
    rec = MotionRecognizer()
    say("")
    say("== Size of the stored movements vs the live gates ==")
    say(f"Live gates: path length >= {rec.min_path_length} and net displacement >= {rec.commit_disp} (palm lengths).")
    say("Stored takes are smoothed and resampled, so their path length is slightly smaller than the raw path.")
    say(f"{'label':6s} {'path min':>9s} {'path med':>9s} {'path max':>9s} {'below gate':>11s} {'max disp med':>13s}")
    for lab in order:
        S = T[L == lab]
        steps = np.linalg.norm(np.diff(S[:, :, :3], axis=1), axis=2).sum(1)
        disp = np.linalg.norm(S[:, :, :3] - S[:, :1, :3], axis=2).max(1)
        say(f"{lab:6s} {steps.min():9.2f} {np.median(steps):9.2f} {steps.max():9.2f} "
            f"{int(np.sum(steps < rec.min_path_length)):11d} {np.median(disp):13.2f}")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", nargs="*", default=None,
                    help="template files (default: the same two files the app loads)")
    ap.add_argument("--out", default="template_analysis/motion", help="output folder")
    ap.add_argument("--reject", type=float, default=MotionRecognizer().reject_distance,
                    help="reject distance for the NONE test (default: the recognizer default)")
    ap.add_argument("--gif", action="store_true", help="write an animated GIF of the mean path of each letter")
    ap.add_argument("--take", nargs=2, metavar=("LETTER", "INDEX"), help="write a GIF of one recorded take")
    ap.add_argument("--no-dtw", action="store_true", help="skip the pairwise DTW analysis (faster)")
    args = ap.parse_args()

    files = args.file if args.file else [MOTION_USER_TEMPLATES, MOTION_TEMPLATES]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    T, L = load_all(files)
    order = label_order(L)
    say(f"Templates: {len(T)}   shape per template: {T.shape[1]} points x {T.shape[2]} features")
    say("Per label: " + ", ".join(f"{lab}={int(np.sum(L == lab))}" for lab in order))
    if NEGATIVE_LABEL not in order:
        say(f"WARNING: no '{NEGATIVE_LABEL}' templates stored. See the NONE-class explanation.")

    plot_paths(T, L, order, out / "paths_overview.png")
    plot_means(T, L, order, out / "mean_paths.png")
    for k, lab in enumerate(order):
        plot_features(T, L, lab, color_for(lab, k), out / f"features_{lab}.png")

    path_stats(T, L, order)

    if not args.no_dtw and len(T) >= 3:
        say("")
        say("Computing pairwise DTW distances (a few seconds)...")
        D = dtw_matrix(T)
        plot_dtw_matrix(D, L, order, out / "dtw_matrix.png")
        rows = leave_one_out(D, L, args.reject, AMBIGUITY_RATIO)
        distance_stats(D, L, order, rows, args.reject)
        summarise_loo(rows, order, args.reject, AMBIGUITY_RATIO, out / "loo_results.csv")

    if args.gif:
        for lab in order:
            make_gif(T, L, lab, None, out / f"animation_{lab}_mean.gif")
    if args.take:
        lab, idx = args.take[0].upper(), int(args.take[1])
        n = int(np.sum(L == lab))
        if n == 0 or not (0 <= idx < n):
            raise SystemExit(f"No take {idx} for letter {lab} (it has {n} takes).")
        make_gif(T, L, lab, idx, out / f"animation_{lab}_take{idx}.gif")

    (out / "summary.txt").write_text("\n".join(REPORT) + "\n")
    say("")
    say(f"Everything saved in: {out.resolve()}")


if __name__ == "__main__":
    main()