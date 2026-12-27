#!/usr/bin/env python3
import os
import json
import sys
import argparse
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import ticker
DEFAULT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans"],   # falls back if not available
    "font.size": 14,                    # global base size
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "legend.title_fontsize": 13,
}
mpl.rcParams.update(DEFAULT_RC)

MARKERS = ["o", "s", "^", "D", "v", "P"]

def resol_curve_no_noise(E, a, c):
    """
    Resolution in percent:
        sigma/E = a/sqrt(E) ⊕ c
    E in GeV
    """
    return np.sqrt((a / np.sqrt(E))**2 + c**2)

def resol_curve(E, noise, a, c):
    """
    Resolution in percent:
        sigma/E = noise/E ⊕ a/sqrt(E) ⊕ c
    E in GeV
    """
    return np.sqrt((noise / E)**2 + (a / np.sqrt(E))**2 + c**2)

def load_json(fname):
    with open(fname) as f:
        return json.load(f)

def load_series(fname, collection, method, metric="gauss"):
    """
    Read one resolution file.

    Two formats are understood, told apart by the "quantity" key:

      - angular resolution, written by s-shape-correction-2d.py:
        energies already in GeV, resolutions in mrad, one entry per
        correction method.

      - the original energy resolution files: energies in MeV,
        resolutions in percent, one entry per cluster collection.
    """
    data = load_json(fname)

    if data.get("quantity") == "angular_resolution":
        methods = data["methods"]
        if method not in methods:
            raise SystemExit(
                f"{fname}: no method '{method}'. "
                f"Available: {list(methods)}"
            )
        entry = methods[method]
        unit = data.get("resolution_unit", "mrad")
        # angle of the correction (files written before the phi option are theta)
        angle = {"theta": r"\theta", "phi": r"\phi"}[data.get("angle", "theta")]
        # bias: mean of the Gaussian core or median of the corrected residual
        if metric in ("bias", "bias_median"):
            if metric not in entry:
                raise SystemExit(f"{fname}: no '{metric}', rerun the evaluation")
            return {
                "E": np.asarray(data["energies"], dtype=float),
                "R": np.asarray(entry[metric], dtype=float),
                "err": np.asarray(entry[metric + "_err"], dtype=float),
                "fit": None,
                "default_label": data.get("label", fname),
                "ylabel": (rf"$\langle\Delta{angle}\rangle$" if metric == "bias"
                           else rf"median($\Delta{angle}$)") + f" [{unit}]",
                "fitlabel": None,
            }
        # resolution estimator: Gaussian core fit, or half of the 16%-84%
        # quantile range
        key = {"gauss": "", "q68": "_q68"}[metric]
        if "resolutions" + key not in entry:
            raise SystemExit(f"{fname}: no '{metric}' resolutions, rerun the evaluation")
        fit = entry["fitparams" + key]
        return {
            "E": np.asarray(data["energies"], dtype=float),   # already GeV
            "R": np.asarray(entry["resolutions" + key], dtype=float),
            "err": np.asarray(entry["resolutions" + key + "_err"], dtype=float),
            "fit": fit,
            "default_label": data.get("label", fname),
            "ylabel": rf"$\sigma(\Delta{angle})$ [{unit}]",
            "fitlabel": angle_fitlabel(fit, unit),
            "fitlabel_fn": lambda f: angle_fitlabel(f, unit),
        }

    # original energy-resolution format
    fit = data["fitparams"][collection]
    return {
        "E": np.asarray(data["energies"], dtype=float) / 1000.0,  # MeV -> GeV
        "R": np.asarray(data["resolutions_cal"][collection], dtype=float),
        "err": np.asarray(data["resolutions_cal_err"][collection], dtype=float),
        "fit": fit,
        "default_label": fname,
        "ylabel": "Resolution [%]",
        "fitlabel": energy_fitlabel(fit),
        "fitlabel_fn": energy_fitlabel,
    }

def angle_fitlabel(fit, unit):
    return rf"{fit[0]:.3f}/$\sqrt{{E}}$ $\oplus$ {fit[1]:.3f} {unit}"

def energy_fitlabel(fit):
    # a noise term compatible with zero is not written
    if len(fit) == 2 or abs(fit[0]) < 0.0005:
        return rf"{fit[-2]:.1f}%/$\sqrt{{E}}$ $\oplus$ {fit[-1]:.1f}%"
    return (rf"{fit[0]:.3f}/E $\oplus$ {fit[1]:.1f}%/$\sqrt{{E}}$"
            rf" $\oplus$ {fit[2]:.1f}%")

def drop_low_energies(s, emin, fname):
    """Remove the points below emin (GeV) and, if the series has a fit,
    refit a/sqrt(E) (+) c on the remaining points (weighted by their errors,
    as the original fits), since the stored fit used all the points."""
    from scipy.optimize import curve_fit
    keep = s["E"] >= emin
    for k in ("E", "R", "err"):
        s[k] = s[k][keep]
    if s["fit"] is None:
        return s
    popt, pcov = curve_fit(resol_curve_no_noise, s["E"], s["R"], sigma=s["err"],
                           p0=list(s["fit"][-2:]))
    s["fit"] = [float(v) for v in np.abs(popt)]
    s["fitlabel"] = s["fitlabel_fn"](s["fit"])
    perr = np.sqrt(np.diag(pcov))
    print(f"{fname}: {keep.sum()} points with E >= {emin:g} GeV, "
          f"refit a = {s['fit'][0]:.4g} +- {perr[0]:.2g}, c = {s['fit'][1]:.4g} +- {perr[1]:.2g}")
    return s

def plot_series(series, labels, xfit, showfit, outpath):
    """Resolution vs energy for all series, with or without the fitted curves."""
    plt.figure(figsize=(8, 6))
    handles = []
    for s, label, marker in zip(series, labels, itertools.cycle(MARKERS)):
        eb = plt.errorbar(
            s["E"], s["R"], yerr=s["err"],
            fmt=marker,
            label=label,
            ms=8
        )
        handles.append(eb)

        if showfit:
            color = eb[0].get_color()
            fit = s["fit"]
            if len(fit) == 2:
                yfit = resol_curve_no_noise(xfit, *fit)
            else:
                yfit = resol_curve(xfit, *fit)
            line, = plt.plot(
                xfit, yfit, linewidth=2, label=s["fitlabel"], color=color
            )
            handles.append(line)

    if series[0]["fit"] is None:
        plt.axhline(0, color="grey", lw=0.8)
    plt.xscale("log")
    plt.grid(True, which="both", alpha=0.3)
    # plt.xlabel(r"$E_{\rm true}$ [GeV]")
    plt.xlabel(r"$E$ [GeV]")
    plt.ylabel(series[0]["ylabel"])
    # plt.title(coll)
    plt.legend(handles=handles)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    print(f"Saved {outpath}")

def plot_series_allegro(series, labels, xfit, showfit, outpath, info):
    """Same plot in the ALLEGRO style (ALLEGRO/plot_style, allegro_style.mpl):
    style colours and markers, fit curves in the colour of their points with
    the style line styles (solid, dashed, ...), grid in x and y,
    'ALLEGRO Simulation' label, info text top left and legend top right, with
    room left above the points for both."""
    try:
        from allegro_style import mpl as amp
    except ImportError:   # ALLEGRO/plot_style, next to this folder
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plot_style'))
        from allegro_style import mpl as amp
    amp.use()
    fig, ax = plt.subplots()
    handles = []
    for i, (s, label) in enumerate(zip(series, labels)):
        handles.append(ax.errorbar(s["E"], s["R"], yerr=s["err"], linestyle="none",
                                   label=label, **amp.points(i)))
        if showfit:
            fit = s["fit"]
            yfit = resol_curve_no_noise(xfit, *fit) if len(fit) == 2 else resol_curve(xfit, *fit)
            handles += ax.plot(xfit, yfit, label=s["fitlabel"], **amp.line(i))
    ax.set_xscale("log")
    emin = min(s["E"].min() for s in series)
    emax = max(s["E"].max() for s in series)
    ax.set_xlim(0.7*emin, 1.4*emax)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    top = max(np.max(s["R"] + s["err"]) for s in series)
    if series[0]["fit"] is None:
        bottom = min(np.min(s["R"] - s["err"]) for s in series)
        span = max(abs(top), abs(bottom))
        ax.set_ylim(-1.2*span, 2.0*span)
        ax.axhline(0, color="black", lw=0.5)
    else:
        ax.set_ylim(0, 1.65*top)
    ax.set_xlabel(r"$E$ [GeV]")
    ax.set_ylabel(series[0]["ylabel"])
    ax.set_axisbelow(True)
    ax.grid(True, which="both", color="#d9d9d9", linewidth=0.5)
    amp.label(ax)
    amp.info(ax, process=info)
    # left-aligned so that the fit formulas fit inside the frame
    amp.legend(ax, x=0.5, align="left", handles=handles)
    fig.savefig(outpath)
    plt.close(fig)
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update(DEFAULT_RC)
    print(f"Saved {outpath}")

def main():
    parser = argparse.ArgumentParser(
        description="Overlay resolution curves from several detectors."
    )
    parser.add_argument("--json", action="append",
        help="Resolution json file. Repeat once per detector. "
             "Overrides --json1/--json2."
    )
    parser.add_argument("--label", action="append",
        help="Label for the corresponding --json. Defaults to the label "
             "stored in the file."
    )
    parser.add_argument("--json1", default="EMB_calo_topo_wo_noise_with_fitparams.json", help="First *_with_fitparams.json file")
    parser.add_argument("--json2", default="EMB_calo_topo_wo_noise_with_fitparams_LKrW.json", help="Second *_with_fitparams.json file")
    parser.add_argument("--label1", default="LAr/Pb", help="Label for 1st dataset")
    parser.add_argument("--label2", default="LKr/W", help="Label for 2nd dataset")
    parser.add_argument("--collection", default="EMBCaloClusters",
        help="Cluster collection to plot (EMBCaloClusters, EMBCaloTopoClusters, ...). "
             "Energy-resolution files only."
    )
    parser.add_argument("--method", default="Neural network", help="Correction method to plot. Angular-resolution files only.")
    parser.add_argument("--metric", choices=["gauss", "q68", "bias", "bias_median"], default="gauss",
        help="Angular-resolution estimator: Gaussian core fit (gauss) or "
             "half of the 16%%-84%% quantile range (q68); or the bias: mean of "
             "the Gaussian core (bias) or median (bias_median), plotted without fit."
    )
    parser.add_argument("--style", choices=["default", "allegro"], default="default",
        help="Plot style: the original one, or the ALLEGRO style of "
             "ALLEGRO/plot_style (from PYTHONPATH or from ../plot_style)."
    )
    parser.add_argument("--info", default="Single photons, ECAL barrel",
        help="Text in the top-left corner (ALLEGRO style only); '\\n' starts a new line."
    )
    parser.add_argument("--emin", type=float, default=None,
        help="Drop the points below this energy (GeV) and refit a/sqrt(E) (+) c on the others")
    parser.add_argument("--outdir", default="plots")
    parser.add_argument("-o", "--output", default="comparison.pdf",
        help="Output file name; two plots are written, <name>_fit.<ext> with "
             "the fitted a/sqrt(E) (+) c curves and <name>_nofit.<ext> with "
             "the points only."
    )
    args = parser.parse_args()

    if args.json:
        files = args.json
        labels = list(args.label or [])
    else:
        files = [args.json1, args.json2]
        labels = [args.label1, args.label2]

    series = [load_series(f, args.collection, args.method, args.metric) for f in files]
    if args.emin is not None:
        series = [drop_low_energies(s, args.emin, f) for s, f in zip(series, files)]

    # Fall back to the label stored in each file
    labels += [None] * (len(files) - len(labels))
    labels = [lab if lab else s["default_label"]
              for lab, s in zip(labels, series)]

    # Percent and mrad cannot share a y axis
    ylabels = {s["ylabel"] for s in series}
    if len(ylabels) > 1:
        raise SystemExit(
            "Refusing to mix different resolution quantities on one plot: "
            + ", ".join(sorted(ylabels))
        )

    xfit = np.exp(
        np.linspace(
            np.log(min(s["E"].min() for s in series)),
            np.log(max(s["E"].max() for s in series)),
            500,
        )
    )

    os.makedirs(args.outdir, exist_ok=True)
    stem, ext = os.path.splitext(args.output)
    info = args.info.replace("\\n", "\n")
    def draw(showfit, outpath):
        if args.style == "allegro":
            plot_series_allegro(series, labels, xfit, showfit, outpath, info)
        else:
            plot_series(series, labels, xfit, showfit, outpath)
    if any(s["fit"] is None for s in series):
        draw(False, os.path.join(args.outdir, stem + ext))
        return
    for showfit, suffix in [(True, "_fit"), (False, "_nofit")]:
        draw(showfit, os.path.join(args.outdir, stem + suffix + ext))

if __name__ == "__main__":
    main()
