import argparse
import csv
from functools import partial

import torch
import torch.nn.functional as F
import numpy as np

from pikernel.utils import find_device
from pikernel.kernel import PikernelModel
from pikernel.dimension_1 import dX

from pisvr import PISVR, PDE
import sympy as sp


# ---------------------------------------------------------------------------
# Shared data generation
# ---------------------------------------------------------------------------
SCALING = np.sqrt(3) / 2  # solution of f'' + f' + f = 0 is exp(-x/2) cos(sqrt(3)/2 x)


def generate_data(n, l, L, sigma, outlier_prob, outlier_scale, device):
    """Generate noisy training data (with optional outliers) and clean test data.

    Each training label gets Gaussian noise N(0, sigma^2). In addition, with
    probability `outlier_prob` a label is contaminated by an extra outlier
    perturbation N(0, outlier_scale^2).
    """
    x_train = torch.rand(n, device=device) * 2 * L - L
    y_clean = torch.exp(-x_train / 2) * torch.cos(SCALING * x_train)
    y_train = y_clean + sigma * torch.randn(n, device=device)

    if outlier_prob > 0:
        is_outlier = torch.rand(n, device=device) < outlier_prob
        outlier_noise = outlier_scale * torch.randn(n, device=device)
        y_train = torch.where(is_outlier, y_train + outlier_noise, y_train)

    x_test = torch.rand(l, device=device) * 2 * L - L
    ground_truth = torch.exp(-x_test / 2) * torch.cos(SCALING * x_test)
    return x_train, y_train, x_test, ground_truth


def summarize(name, mses, verbose=True):
    """Print and return (mean MSE, std of MSE) over repeated runs."""
    mses = np.asarray(mses, dtype=float)
    mean, std = float(mses.mean()), float(mses.std())
    if verbose:
        print(f"[{name}] {len(mses)} run(s): mean MSE = {mean:.6g}, std MSE = {std:.6g}")
    return mean, std


# ---------------------------------------------------------------------------
# PIKL
# ---------------------------------------------------------------------------
def test_pikl(seed=1, n_iter=1, outlier_prob=0.0, outlier_scale=5.0, verbose=True):
    # dX is the differential operator d/dx
    # Define the ODE: f'' + f' + f = 0
    dimension = 1
    ODE = 1 + dX + dX**2

    # Parameters
    device = find_device()  # Automatically detects GPU, or CPU
    sigma = 0.5             # Noise standard deviation
    s = 2                   # A priori smoothness of the solution
    L = torch.pi            # Domain where the ODE holds: [-L, L]
    n = 50               # Number of training samples
    m = 10**2               # Number of Fourier features
    l = 10**3               # Number of test points

    # Regularization parameters
    lambda_n = 1 / n        # Smoothness hyperparameter
    mu_n = 1                # PDE hyperparameter

    mses = []
    for it in range(n_iter):
        torch.manual_seed(seed + it)
        np.random.seed(seed + it)

        x_train, y_train, x_test, ground_truth = generate_data(
            n, l, L, sigma, outlier_prob, outlier_scale, device
        )

        # Fit model using the ODE constraint
        kernel_model = PikernelModel(dimension, L, ODE, device)
        kernel_model.fit(x_train, y_train, s, m, lambda_n, mu_n, n)

        # Predict on test data and compute the mean squared error
        y_pred = kernel_model.predict(x_test)
        mse = float(kernel_model.mse(y_pred, ground_truth))
        mses.append(mse)
        if verbose:
            print(f"[PIKL] iter {it + 1}/{n_iter} (seed {seed + it}): MSE = {mse}")

    return summarize("PIKL", mses, verbose)


# ---------------------------------------------------------------------------
# PISVR
# ---------------------------------------------------------------------------
def test_pisvr(seed=1, n_iter=1, outlier_prob=0.0, outlier_scale=5.0,
               bias_tol=1e-2, strict_bias_check=False, verbose=True):
    # ODE: f'' + f' + f = 0 on [-L, L]
    # PISVR takes the operator as a function acting on a sympy expression k
    # of the symbolic input vector x (here a single coordinate, x[0]).
    def ode_operator(k, x):
        return sp.diff(k, x[0], 2) + sp.diff(k, x[0]) + k

    # Source term g(z): the ODE is homogeneous, so g = 0
    def source(z):
        return 0.0 * z[0]

    # Parameters (same as test_pikl)
    device = find_device()
    sigma = 0.5            # Noise standard deviation
    L = torch.pi           # Domain where the ODE holds: [-L, L]
    n = 50              # Number of training samples
    N = 10**2              # Number of collocation points for the physics term
    l = 10**3              # Number of test points

    # SVR hyperparameters (not tuned)
    lam = 0.5              # RBF kernel parameter: k = exp(-lam * |x - x'|^2)
    eps1, C1 = 0.1, 10.0   # epsilon-tube and penalty for the data term
    eps2, C2 = 1e-3, 10.0  # epsilon-tube and penalty for the physics term

    X_phys = np.linspace(-float(L), float(L), N).reshape(-1, 1)

    mses = []
    for it in range(n_iter):
        torch.manual_seed(seed + it)
        np.random.seed(seed + it)

        x_train, y_train, x_test, ground_truth = generate_data(
            n, l, L, sigma, outlier_prob, outlier_scale, device
        )

        # PISVR works on numpy/jax arrays of shape (num_points, input_dim)
        X_data = x_train.cpu().numpy().reshape(-1, 1)
        y_data = y_train.cpu().numpy()
        X_test = x_test.cpu().numpy().reshape(-1, 1)
        gt = ground_truth.cpu().numpy()

        # Fit model using the ODE constraint (input dimension is 1)
        pde = PDE(L=ode_operator, f=source)
        model = PISVR(1, lam, eps1, C1, eps2, C2, pde)
        model.fit(X_data, y_data, X_phys)

        # Predict on test data and compute the mean squared error
        y_pred = model.predict(X_test)
        mse = float(np.mean((y_pred - gt) ** 2))
        mses.append(mse)
        if verbose:
            print(f"[PISVR] iter {it + 1}/{n_iter} (seed {seed + it}): MSE = {mse}")

        # Sanity check on the bias sign: at a free support vector
        # (0 < alpha < C1) the residual y - f(x) must equal +eps1.
        # Only use points where the opposite multiplier alpha_ is inactive.
        resid = y_data - model.predict(X_data)
        free = (model.alpha > 1e-6) & (model.alpha < C1 - 1e-6) & (model.alpha_ <= 1e-6)
        if free.any():
            dev = float(np.max(np.abs(resid[free] - eps1)))
            if verbose:
                print(f"  free-SV check: max |resid - eps1| = {dev:.3g} over {int(free.sum())} points")
            if dev > bias_tol:
                msg = f"bias check deviates by {dev:.3g} (> {bias_tol:g})"
                if strict_bias_check:
                    raise AssertionError(msg)
                if verbose:
                    print(f"  WARNING: {msg}")

        # Sparsity: how many data / collocation points are support vectors
        if verbose:
            n_sv = int(((model.alpha > 1e-6) | (model.alpha_ > 1e-6)).sum())
            n_phys = int(((model.beta > 1e-6) | (model.beta_ > 1e-6)).sum())
            print(f"  support vectors: {n_sv}/{n} data points, {n_phys}/{N} collocation points")

    return summarize("PISVR", mses, verbose)


# ---------------------------------------------------------------------------
# PINN (MSE data loss) and PINN-Huber (Huber data loss)
# ---------------------------------------------------------------------------
class MLP(torch.nn.Module):
    def __init__(self, hidden=32, depth=3):
        super().__init__()
        layers, d_in = [], 1
        for _ in range(depth):
            layers += [torch.nn.Linear(d_in, hidden), torch.nn.Tanh()]
            d_in = hidden
        layers.append(torch.nn.Linear(d_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def ode_residual(model, x):
    """Residual of f'' + f' + f = 0 at points x of shape (N, 1), via autograd."""
    x = x.clone().requires_grad_(True)
    f = model(x)
    f_x = torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0]
    f_xx = torch.autograd.grad(f_x, x, torch.ones_like(f_x), create_graph=True)[0]
    return f_xx + f_x + f


def test_pinn(seed=1, n_iter=1, outlier_prob=0.0, outlier_scale=5.0,
              loss="mse", huber_delta=1.0,
              epochs=500, lr=1e-3, mu=1.0, hidden=32, depth=3, verbose=True):
    """PINN baseline. loss='mse' -> squared data loss, loss='huber' -> Huber data loss.

    The physics residual loss is always the mean squared residual.
    """
    assert loss in ("mse", "huber")
    name = "PINN" if loss == "mse" else "PINN-Huber"

    # Parameters (same data setup as test_pikl / test_pisvr)
    device = find_device()
    sigma = 0.5            # Noise standard deviation
    L = torch.pi           # Domain where the ODE holds: [-L, L]
    n = 50              # Number of training samples
    N = 10**2              # Number of collocation points for the physics term
    l = 10**3              # Number of test points

    # Collocation points for the physics loss
    x_phys = torch.linspace(-float(L), float(L), N, device=device).reshape(-1, 1)

    def data_loss(pred, target):
        if loss == "huber":
            return F.huber_loss(pred, target, delta=huber_delta)
        return torch.mean((pred - target) ** 2)

    mses = []
    for it in range(n_iter):
        torch.manual_seed(seed + it)
        np.random.seed(seed + it)

        x_train, y_train, x_test, ground_truth = generate_data(
            n, l, L, sigma, outlier_prob, outlier_scale, device
        )
        x_tr = x_train.reshape(-1, 1)
        y_tr = y_train.reshape(-1, 1)

        # Fit: minimize data loss + mu * ODE residual MSE
        model = MLP(hidden, depth).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss_data = data_loss(model(x_tr), y_tr)
            loss_phys = torch.mean(ode_residual(model, x_phys) ** 2)
            total = loss_data + mu * loss_phys
            total.backward()
            optimizer.step()

        # Predict on test data and compute the mean squared error
        model.eval()
        with torch.no_grad():
            y_pred = model(x_test.reshape(-1, 1)).squeeze(-1)
        mse = float(torch.mean((y_pred - ground_truth) ** 2))
        mses.append(mse)
        if verbose:
            print(f"[{name}] iter {it + 1}/{n_iter} (seed {seed + it}): MSE = {mse} "
                  f"(final data loss {loss_data.item():.4g}, physics loss {loss_phys.item():.4g})")

    return summarize(name, mses, verbose)


# ---------------------------------------------------------------------------
# Sweep over outlier probability p and plotting
# ---------------------------------------------------------------------------
def run_sweep(ps, seed, n_iter, outlier_scale, huber_delta, out_prefix):
    methods = {
        "PIKL": test_pikl,
        "PISVR": test_pisvr,
        "PINN": partial(test_pinn, loss="mse"),
        "PINN-Huber": partial(test_pinn, loss="huber", huber_delta=huber_delta),
    }
    results = {name: {"mean": [], "std": []} for name in methods}

    for p in ps:
        print(f"--- outlier_prob p = {p:.3f} ---", flush=True)
        for name, fn in methods.items():
            mean, std = fn(seed=seed, n_iter=n_iter, outlier_prob=float(p),
                           outlier_scale=outlier_scale, verbose=False)
            results[name]["mean"].append(mean)
            results[name]["std"].append(std)
            print(f"  {name:11s} mean = {mean:.6g}   std = {std:.6g}", flush=True)

    # Save raw numbers first, so a plotting problem never loses the data
    csv_path = f"{out_prefix}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["p"] + [f"{m}_{s}" for m in methods for s in ("mean", "std")])
        for i, p in enumerate(ps):
            row = [float(p)]
            for m in methods:
                row += [results[m]["mean"][i], results[m]["std"][i]]
            writer.writerow(row)
    print(f"Saved results to {csv_path}")

    plot_sweep(ps, results, f"{out_prefix}.png", n_iter)
    return results


def plot_sweep(ps, results, path, n_iter):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps = np.asarray(ps, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for name, r in results.items():
        mean, std = np.asarray(r["mean"]), np.asarray(r["std"])
        line, = ax1.plot(ps, mean, marker="o", label=name)
        ax1.fill_between(ps, np.maximum(mean - std, 1e-12), mean + std,
                         color=line.get_color(), alpha=0.15)
        ax2.plot(ps, std, marker="o", color=line.get_color(), label=name)

    ax1.set_yscale("log")
    ax1.set_xlabel("outlier probability p")
    ax1.set_ylabel("test MSE")
    ax1.set_title(f"Mean MSE ± std over {n_iter} runs")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_yscale("log")
    ax2.set_xlabel("outlier probability p")
    ax2.set_ylabel("std of test MSE")
    ax2.set_title("Std of MSE over runs")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Saved plot to {path}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1, help="base seed (iteration i uses seed + i)")
    parser.add_argument("--n_iter", type=int, default=1, help="number of times to regenerate data and rerun")
    parser.add_argument("--outlier_prob", type=float, default=0.0, help="probability a training label is an outlier")
    parser.add_argument("--outlier_scale", type=float, default=5.0, help="std of the extra outlier perturbation")
    parser.add_argument("--huber_delta", type=float, default=1.0, help="Huber threshold for PINN-Huber")
    parser.add_argument("--sweep", action="store_true", help="sweep p over [0, 1] and plot MSE and std for all methods")
    parser.add_argument("--n_ps", type=int, default=11, help="number of p values in the sweep (linspace over [0, 1])")
    parser.add_argument("--out", type=str, default="sweep", help="output prefix for the sweep .png/.csv")
    parser.add_argument("--n", type=int, default=10, help="number of data points")
    args = parser.parse_args()

    if args.sweep:
        ps = np.linspace(0.0, 1.0, args.n_ps)
        run_sweep(ps, args.seed, args.n_iter, args.outlier_scale, args.huber_delta, args.out)
    else:
        kwargs = dict(seed=args.seed, n_iter=args.n_iter,
                      outlier_prob=args.outlier_prob, outlier_scale=args.outlier_scale)
        results = {
            "PIKL": test_pikl(**kwargs),
            "PISVR": test_pisvr(**kwargs),
            "PINN": test_pinn(loss="mse", **kwargs),
            "PINN-Huber": test_pinn(loss="huber", huber_delta=args.huber_delta, **kwargs),
        }

        print("\nSummary (mean MSE, std of MSE over runs):")
        for name, (mean, std) in results.items():
            print(f"  {name:11s} mean = {mean:.6g}   std = {std:.6g}")