import argparse
import csv
from functools import partial

import torch
import torch.nn.functional as F
import numpy as np
import sympy as sp

from pisvr import PISVR, PDE
from pikernel.utils import find_device


# ---------------------------------------------------------------------------
# 2D Wave Equation Data Generation (x, y, t as variables)
# ---------------------------------------------------------------------------
def generate_wave_data(n, l, L, T, c, sigma, outlier_prob, outlier_scale, device):
    """Generate noisy training data (x, y, t) and clean test data for 2D wave equation.
    
    PDE: u_tt = c^2 (u_xx + u_yy)
    Exact solution: u(x, y, t) = sin(pi * x / L) * sin(pi * y / L) * cos(omega * t)
    where omega = c * sqrt((pi/L)^2 + (pi/L)^2) = c * sqrt(2) * pi / L.
    """
    x_train = torch.rand(n, device=device) * 2 * L - L
    y_train = torch.rand(n, device=device) * 2 * L - L
    t_train = torch.rand(n, device=device) * T
    X_train_tensor = torch.stack([x_train, y_train, t_train], dim=1)

    omega = c * np.sqrt(2) * np.pi / L
    y_clean = torch.sin(np.pi * x_train / L) * torch.sin(np.pi * y_train / L) * torch.cos(omega * t_train)
    y_noisy = y_clean + sigma * torch.randn(n, device=device)

    if outlier_prob > 0:
        is_outlier = torch.rand(n, device=device) < outlier_prob
        outlier_noise = outlier_scale * torch.randn(n, device=device)
        y_noisy = torch.where(is_outlier, y_noisy + outlier_noise, y_noisy)

    x_test = torch.rand(l, device=device) * 2 * L - L
    y_test = torch.rand(l, device=device) * 2 * L - L
    t_test = torch.rand(l, device=device) * T
    X_test_tensor = torch.stack([x_test, y_test, t_test], dim=1)
    ground_truth = torch.sin(np.pi * x_test / L) * torch.sin(np.pi * y_test / L) * torch.cos(omega * t_test)

    return X_train_tensor, y_noisy, X_test_tensor, ground_truth


def summarize(name, mses, verbose=True):
    mses = np.asarray(mses, dtype=float)
    mean, std = float(mses.mean()), float(mses.std())
    if verbose:
        print(f"[{name}] {len(mses)} run(s): mean MSE = {mean:.6g}, std MSE = {std:.6g}")
    return mean, std


# ---------------------------------------------------------------------------
# PISVR for 2D Wave Equation (m = 3: x[0]=x, x[1]=y, x[2]=t)
# ---------------------------------------------------------------------------
def test_pisvr_wave2d(seed=1, n_iter=1, outlier_prob=0.0, outlier_scale=5.0, verbose=True):
    c = 1.0
    L = 1.0
    T = 1.0

    # PDE operator: u_tt - c^2 (u_xx + u_yy) = 0
    def wave_operator(k, x):
        u_tt = sp.diff(k, x[2], 2)
        u_xx = sp.diff(k, x[0], 2)
        u_yy = sp.diff(k, x[1], 2)
        return u_tt - (c**2) * (u_xx + u_yy)

    def source(z):
        return 0.0 * z[0]

    device = find_device()
    sigma = 0.5
    n = 100                 # Training samples
    N = 1000                # Physics collocation points (~5^3 grid in x, y, t)
    l = 10**3              # Test points

    lam = 1.0              # RBF kernel parameter
    eps1, C1 = 0.1, 10.0   # Data epsilon-tube and penalty
    eps2, C2 = 1e-3, 10.0  # Physics epsilon-tube and penalty

    # Construct 3D collocation grid for physics residuals
    grid_1d = np.linspace(-float(L), float(L), int(np.cbrt(N)))
    time_1d = np.linspace(0.0, float(T), int(np.cbrt(N)))
    xx, yy, tt = np.meshgrid(grid_1d, grid_1d, time_1d, indexing='ij')
    X_phys = np.stack([xx.ravel(), yy.ravel(), tt.ravel()], axis=1)

    mses = []
    for it in range(n_iter):
        torch.manual_seed(seed + it)
        np.random.seed(seed + it)

        X_train_t, y_train_t, X_test_t, gt_t = generate_wave_data(
            n, l, L, T, c, sigma, outlier_prob, outlier_scale, device
        )

        X_data = X_train_t.cpu().numpy()
        y_data = y_train_t.cpu().numpy()
        X_test = X_test_t.cpu().numpy()
        gt = gt_t.cpu().numpy()

        # m = 3 input dimensions: x, y, t
        pde = PDE(L=wave_operator, f=source)
        model = PISVR(3, lam, eps1, C1, eps2, C2, pde)
        model.fit(X_data, y_data, X_phys)

        y_pred = model.predict(X_test)
        mse = float(np.mean((y_pred - gt) ** 2))
        mses.append(mse)
        if verbose:
            print(f"[PISVR Wave2D] iter {it + 1}/{n_iter} (seed {seed + it}): MSE = {mse}")

    return summarize("PISVR", mses, verbose)


# ---------------------------------------------------------------------------
# PINN and PINN-Huber for 2D Wave Equation (3D Input MLP)
# ---------------------------------------------------------------------------
class MLP3D(torch.nn.Module):
    def __init__(self, hidden=64, depth=3):
        super().__init__()
        layers, d_in = [], 3  # (x, y, t)
        for _ in range(depth):
            layers += [torch.nn.Linear(d_in, hidden), torch.nn.Tanh()]
            d_in = hidden
        layers.append(torch.nn.Linear(d_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def wave_residual(model, X_phys, c=1.0):
    X = X_phys.clone().requires_grad_(True)
    u = model(X)
    grads = torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]
    u_x = grads[:, 0:1]
    u_y = grads[:, 1:2]
    u_t = grads[:, 2:3]

    u_xx = torch.autograd.grad(u_x, X, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, X, torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
    u_tt = torch.autograd.grad(u_t, X, torch.ones_like(u_t), create_graph=True)[0][:, 2:3]

    return u_tt - (c**2) * (u_xx + u_yy)


def test_pinn_wave2d(seed=1, n_iter=1, outlier_prob=0.0, outlier_scale=5.0,
                     loss="mse", huber_delta=1.0,
                     epochs=500, lr=1e-3, mu=1.0, hidden=64, depth=3, verbose=True):
    assert loss in ("mse", "huber")
    name = "PINN" if loss == "mse" else "PINN-Huber"

    c = 1.0
    L = 1.0
    T = 1.0
    device = find_device()
    sigma = 0.5
    n = 100
    N = 1000
    l = 10**3

    x_p = torch.linspace(-L, L, int(np.cbrt(N)), device=device)
    t_p = torch.linspace(0, T, int(np.cbrt(N)), device=device)
    xx, yy, tt = torch.meshgrid(x_p, x_p, t_p, indexing='ij')
    X_phys = torch.stack([xx.reshape(-1), yy.reshape(-1), tt.reshape(-1)], dim=1)

    def data_loss(pred, target):
        if loss == "huber":
            return F.huber_loss(pred, target, delta=huber_delta)
        return torch.mean((pred - target) ** 2)

    mses = []
    for it in range(n_iter):
        torch.manual_seed(seed + it)
        np.random.seed(seed + it)

        X_train_t, y_train_t, X_test_t, gt_t = generate_wave_data(
            n, l, L, T, c, sigma, outlier_prob, outlier_scale, device
        )
        y_tr = y_train_t.reshape(-1, 1)

        model = MLP3D(hidden, depth).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss_data = data_loss(model(X_train_t), y_tr)
            loss_phys = torch.mean(wave_residual(model, X_phys, c=c) ** 2)
            total = loss_data + mu * loss_phys
            total.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_t).squeeze(-1)
        mse = float(torch.mean((y_pred - gt_t) ** 2))
        mses.append(mse)
        if verbose:
            print(f"[{name} Wave2D] iter {it + 1}/{n_iter} (seed {seed + it}): MSE = {mse}")

    return summarize(name, mses, verbose)


# ---------------------------------------------------------------------------
# Sweep & Plotting Execution
# ---------------------------------------------------------------------------
def run_sweep(ps, seed, n_iter, outlier_scale, huber_delta, out_prefix):
    methods = {
        "PISVR": test_pisvr_wave2d,
        "PINN": partial(test_pinn_wave2d, loss="mse"),
        "PINN-Huber": partial(test_pinn_wave2d, loss="huber", huber_delta=huber_delta),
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

    csv_path = f"{out_prefix}_wave2d.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["p"] + [f"{m}_{s}" for m in methods for s in ("mean", "std")])
        for i, p in enumerate(ps):
            row = [float(p)]
            for m in methods:
                row += [results[m]["mean"][i], results[m]["std"][i]]
            writer.writerow(row)
    print(f"Saved results to {csv_path}")

    plot_sweep(ps, results, f"{out_prefix}_wave2d.png", n_iter)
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
    ax1.set_title(f"2D Wave Equation (x,y,t): Mean MSE ± std over {n_iter} runs")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1, help="base seed")
    parser.add_argument("--n_iter", type=int, default=1, help="number of iterations")
    parser.add_argument("--outlier_prob", type=float, default=0.0, help="outlier probability")
    parser.add_argument("--outlier_scale", type=float, default=5.0, help="outlier noise scale")
    parser.add_argument("--huber_delta", type=float, default=1.0, help="Huber delta")
    parser.add_argument("--sweep", action="store_true", help="run outlier probability sweep")
    parser.add_argument("--n_ps", type=int, default=11, help="number of p values")
    parser.add_argument("--out", type=str, default="sweep_wave2d", help="output prefix")
    parser.add_argument("--n", type=int, default=20, help="training sample size")
    args = parser.parse_args()

    if args.sweep:
        ps = np.linspace(0.0, 1.0, args.n_ps)
        run_sweep(ps, args.seed, args.n_iter, args.outlier_scale, args.huber_delta, args.out)
    else:
        kwargs = dict(seed=args.seed, n_iter=args.n_iter,
                      outlier_prob=args.outlier_prob, outlier_scale=args.outlier_scale)
        results = {
            "PISVR": test_pisvr_wave2d(**kwargs),
            "PINN": test_pinn_wave2d(loss="mse", **kwargs),
            "PINN-Huber": test_pinn_wave2d(loss="huber", huber_delta=args.huber_delta, **kwargs),
        }
        print("\nSummary (mean MSE, std of MSE over runs):")
        for name, (mean, std) in results.items():
            print(f"  {name:11s} mean = {mean:.6g}   std = {std:.6g}")