import argparse
import csv
 
import numpy as np
import matplotlib.pyplot as plt
 
 
def load(path):
    """Read sweep CSV with columns: p, <method>_mean, <method>_std, ..."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        cols = reader.fieldnames
 
    ps = np.array([float(r["p"]) for r in rows])
    methods = [c[: -len("_mean")] for c in cols if c.endswith("_mean")]
    data = {
        m: (np.array([float(r[f"{m}_mean"]) for r in rows]),
            np.array([float(r[f"{m}_std"]) for r in rows]))
        for m in methods
    }
    return ps, data
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="sweep.csv", help="input CSV from test.py --sweep")
    parser.add_argument("--out", default="sweep.png", help="output image path")
    parser.add_argument("--n_iter", type=int, default=None,
                        help="runs per point; if given, shaded band shows standard error (std/sqrt(n_iter)) instead of std")
    parser.add_argument("--linear", action="store_true", help="use linear y axis instead of log")
    parser.add_argument("--show", action="store_true", help="open an interactive window")
    args = parser.parse_args()
 
    ps, data = load(args.csv)
    band_label = "std" if args.n_iter is None else f"standard error (n={args.n_iter})"
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
 
    for name, (mean, std) in data.items():
        band = std if args.n_iter is None else std / np.sqrt(args.n_iter)
        line, = ax1.plot(ps, mean, marker="o", label=name)
        # ax1.fill_between(ps, np.maximum(mean - band, 1e-12), mean + band,
        #                  color=line.get_color(), alpha=0.15)
        ax2.plot(ps, std, marker="o", color=line.get_color(), label=name)
 
    ax1.set_xlabel("outlier probability p")
    ax1.set_ylabel("test MSE")
    ax1.set_title(f"Mean MSE ± {band_label}")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
 
    ax2.set_xlabel("outlier probability p")
    ax2.set_ylabel("std of test MSE")
    ax2.set_title("Std of MSE over runs")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
 
    if not args.linear:
        ax1.set_yscale("log")
        ax2.set_yscale("log")
 
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved plot to {args.out}")
    if args.show:
        plt.show()
 
 
if __name__ == "__main__":
    main()