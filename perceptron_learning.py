"""Exercise #03: perceptron learning rule and linear separability (Post 2).

Run:  python perceptron_learning.py
Needs numpy and matplotlib (pip install numpy matplotlib) for the datasets and plots.
The perceptron itself uses only plain Python.
"""
import random

# ---------- the perceptron ----------
def predict(w, b, x):
    net = w[0] * x[0] + w[1] * x[1] + b
    return 1 if net > 0 else 0              # step activation


def train(X, T, eta=0.1, max_epochs=100, seed=0, w=None, b=None):
    """Perceptron learning rule. Returns weights, bias and the mistakes in each epoch.

    For every sample:  error = t - y
                       w_k = w_k + eta * error * x_k
                       b   = b   + eta * error
    Starts from small random weights unless w and b are given.
    """
    rng = random.Random(seed)
    if w is None:
        w = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)]
    if b is None:
        b = rng.uniform(-0.5, 0.5)
    w = list(w)
    start = (list(w), b)
    mistakes = []                           # number of wrong samples in each epoch
    history = []                            # (w0, w1, b) after each epoch
    for epoch in range(1, max_epochs + 1):
        wrong = 0
        for x, t in zip(X, T):
            error = t - predict(w, b, x)
            if error != 0:
                wrong += 1
                w[0] += eta * error * x[0]
                w[1] += eta * error * x[1]
                b += eta * error
        mistakes.append(wrong)
        history.append((w[0], w[1], b))
        if wrong == 0:                      # a clean pass: every sample is right
            break
    return w, b, mistakes, history, start


def epochs_needed(mistakes):
    """Epochs that contained at least one update. The next epoch is the clean check."""
    return len(mistakes) - 1 if mistakes[-1] == 0 else None


GATES = {
    "AND":  [0, 0, 0, 1],
    "OR":   [0, 1, 1, 1],
    "NAND": [1, 1, 1, 0],
    "NOR":  [1, 0, 0, 0],
    "XOR":  [0, 1, 1, 0],
}
INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]


# ---------- datasets ----------
def make_data(kind, n=40, seed=1):
    """Two classes of 2-D points. 'separable' has a gap, 'overlapping' does not."""
    rng = random.Random(seed)
    if kind == "separable":
        centres, spread = [(1.0, 1.0), (4.0, 3.0)], 0.6
    else:
        centres, spread = [(1.8, 1.5), (3.2, 2.5)], 0.9
    X, T = [], []
    for label, (cx, cy) in enumerate(centres):
        for _ in range(n):
            X.append((rng.gauss(cx, spread), rng.gauss(cy, spread)))
            T.append(label)
    return X, T


if __name__ == "__main__":
    # (ii) epochs needed for each gate
    print("Gate   epochs  weights (w0, w1)        bias")
    results = {}
    for name, T in GATES.items():
        w, b, mistakes, history, start = train(INPUTS, T, eta=0.1, max_epochs=100, seed=42)
        results[name] = (w, b, mistakes)
        ep = epochs_needed(mistakes)
        print(f"{name:<5}  {ep if ep is not None else 'never':>6}  ({w[0]:6.2f}, {w[1]:6.2f})   {b:6.2f}")

    # (iv) XOR: the number of wrong samples in every epoch
    print("\nXOR mistakes in the first 10 epochs:", results["XOR"][2][:10])
    print("XOR mistakes in the last epoch (100):", results["XOR"][2][-1])

    # (v) datasets
    for kind in ("separable", "overlapping"):
        X, T = make_data(kind)
        w, b, mistakes, _, _ = train(X, T, eta=0.1, max_epochs=100, seed=3)
        state = f"converged after {epochs_needed(mistakes)} epochs" if mistakes[-1] == 0 else \
                f"did not converge, {mistakes[-1]} of {len(X)} wrong in epoch 100"
        print(f"\n{kind}: {state}")

    # (iii) and (v) plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nInstall matplotlib to draw the plots: pip install matplotlib")
        raise SystemExit

    def boundary(ax, w, b, lo, hi, **kw):
        """Draw the line w0*x + w1*y + b = 0."""
        if abs(w[1]) > 1e-9:
            ax.plot([lo, hi], [-(w[0] * lo + b) / w[1], -(w[0] * hi + b) / w[1]], **kw)
        elif abs(w[0]) > 1e-9:
            ax.axvline(-b / w[0], **kw)

    # one figure with four panels: the decision boundary of each gate
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, name in zip(axes, ("AND", "OR", "NAND", "NOR")):
        w, b, mistakes = results[name]
        for (x0, x1), t in zip(INPUTS, GATES[name]):
            ax.scatter(x0, x1, s=120, c="tab:blue" if t else "white", edgecolors="tab:blue", linewidths=2, zorder=3)
        boundary(ax, w, b, -0.5, 1.5, color="tab:orange", lw=2)
        ax.set(xlim=(-0.5, 1.5), ylim=(-0.5, 1.5), title=f"{name}: {epochs_needed(mistakes)} epochs", xlabel="x0", ylabel="x1")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig("gates_boundaries.png", dpi=150)

    # XOR: error per epoch
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(range(1, 101), results["XOR"][2], color="tab:red")
    ax.set(xlabel="epoch", ylabel="wrong samples", title="XOR never reaches zero", ylim=(0, 4.5))
    fig.tight_layout()
    fig.savefig("xor_error.png", dpi=150)

    # the two datasets: boundary and error per epoch
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, kind in enumerate(("separable", "overlapping")):
        X, T = make_data(kind)
        w, b, mistakes, _, _ = train(X, T, eta=0.1, max_epochs=100, seed=3)
        ax = axes[row][0]
        for (x0, x1), t in zip(X, T):
            ax.scatter(x0, x1, s=25, c="tab:blue" if t else "tab:red", alpha=.8)
        boundary(ax, w, b, -2, 7, color="black", lw=2)
        ax.set(xlim=(-1, 6), ylim=(-1, 5), title=f"{kind} data", xlabel="x0", ylabel="x1")
        axes[row][1].plot(range(1, len(mistakes) + 1), mistakes)
        axes[row][1].set(xlabel="epoch", ylabel="wrong samples", title=f"error per epoch ({kind})")
    fig.tight_layout()
    fig.savefig("datasets.png", dpi=150)
    print("\nSaved gates_boundaries.png, xor_error.png and datasets.png")
