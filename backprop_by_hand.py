"""Backpropagation by hand: a 2-2-1 network for the staircase light (Post 2)."""
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# Network: inputs x0, x1 -> hidden h1, h2 -> output o
W = {"w10": 0.5, "w11": -0.4, "b1": 0.1,    # hidden neuron 1
     "w20": 0.3, "w21": 0.8, "b2": -0.2,    # hidden neuron 2
     "v1": 0.7, "v2": -0.5, "c": 0.2}       # output neuron
x0, x1, target, eta = 0, 1, 1, 0.5          # switch combination (0, 1), light should be ON


def forward(W, x0, x1):
    z1 = W["w10"] * x0 + W["w11"] * x1 + W["b1"]
    z2 = W["w20"] * x0 + W["w21"] * x1 + W["b2"]
    h1, h2 = sigmoid(z1), sigmoid(z2)
    zo = W["v1"] * h1 + W["v2"] * h2 + W["c"]
    return z1, h1, z2, h2, zo, sigmoid(zo)


def error(o, t):
    return 0.5 * (t - o) ** 2


if __name__ == "__main__":
    # Step 1: forward pass
    z1, h1, z2, h2, zo, o = forward(W, x0, x1)
    print(f"z1 = {z1:.4f}   h1 = {h1:.4f}")
    print(f"z2 = {z2:.4f}   h2 = {h2:.4f}")
    print(f"zo = {zo:.4f}   o  = {o:.4f}")

    # Step 2: error
    E = error(o, target)
    print(f"\ntarget = {target}   error (t - o) = {target - o:.4f}   E = {E:.4f}")

    # Step 3: backward pass (deltas use the OLD output weights)
    delta_o = (o - target) * o * (1 - o)
    delta_1 = delta_o * W["v1"] * h1 * (1 - h1)
    delta_2 = delta_o * W["v2"] * h2 * (1 - h2)
    print(f"\ndelta_o = {delta_o:.4f}   delta_1 = {delta_1:.4f}   delta_2 = {delta_2:.4f}")

    # Step 4: correct the output layer and ONE hidden weight (w11)
    new = dict(W)
    new["v1"] = W["v1"] - eta * delta_o * h1
    new["v2"] = W["v2"] - eta * delta_o * h2
    new["c"] = W["c"] - eta * delta_o
    new["w11"] = W["w11"] - eta * delta_1 * x1
    for k in ("v1", "v2", "c", "w11"):
        print(f"{k}: {W[k]:.4f} -> {new[k]:.4f}")

    o_new = forward(new, x0, x1)[-1]
    print(f"\nnew output = {o_new:.4f}   new E = {error(o_new, target):.4f}")

    # Check the hand formula against a numerical gradient for w11
    h = 1e-6
    up, dn = dict(W), dict(W)
    up["w11"] += h
    dn["w11"] -= h
    numeric = (error(forward(up, x0, x1)[-1], target) - error(forward(dn, x0, x1)[-1], target)) / (2 * h)
    print(f"\ndE/dw11  formula = {delta_1 * x1:.6f}   numeric = {numeric:.6f}")
