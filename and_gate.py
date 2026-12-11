"""Perceptron as a logic gate: the AND gate (Post 1)."""
import itertools

def neuron(x, w, b):
    """Weighted sum + bias, then a step activation."""
    net = sum(xi * wi for xi, wi in zip(x, w)) + b
    return net, 1 if net > 0 else 0

def show_table(name, target, w, b):
    print(f"{name} gate   w0={w[0]}  w1={w[1]}  b={b}")
    print(" x0  x1 | x0*w0  x1*w1 |     b |   sum | y | target")
    print("-" * 52)
    ok = True
    for (x0, x1) in itertools.product([0, 1], repeat=2):
        net, y = neuron((x0, x1), w, b)
        t = target[(x0, x1)]
        ok &= (y == t)
        print(f"  {x0}   {x1} | {x0*w[0]:5}  {x1*w[1]:5} | {b:5} | {net:5.1f} | {y} |   {t}")
    print("Matches truth table!" if ok else "Does NOT match the truth table.")
    return ok

AND = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 1}

if __name__ == "__main__":
    show_table("AND", AND, w=(1, 1), b=-1.5)

    print("\nTrying other biases with w0 = w1 = 1:")
    for b in (-0.5, -1.0, -1.5, -2.0, -2.5):
        outs = [neuron(x, (1, 1), b)[1] for x in AND]
        print(f"  b = {b:4}  ->  outputs {outs}   {'OK' if outs == list(AND.values()) else 'no'}")
