"""The methods we compare against, written after their authors' code.

  sgdr                Adam with cosine learning rate restarts (Loshchilov and Hutter 2017)
  muon                Muon on the hidden layers, Adam on the rest (Jordan et al. 2024, github.com/KellerJordan/Muon)
  l2_init             pull towards the starting weights (Kumar et al. 2023)
  shrink_perturb      mix in a small fixed share of fresh weights at every update (Ash and Adams 2020)
  continual_backprop  keep re-drawing the least useful hidden units (Dohare et al. 2024, github.com/shibhansh/loss-of-plasticity)
  upgd                Adam step plus noise, both smaller for useful weights (Elsayed and Mahmood 2024, github.com/mohmdelsayed/upgd)
  trac                scales the distance from the starting weights, no learning rate to tune (Muppidi et al. 2024, github.com/ComputationalRobotics/TRAC)
  momo                Adam with a step size from the distance to the best loss, so it also gets x (Schaipp et al. 2024, github.com/fabian-sp/MoMo)
  drm                 periodic reset whose size comes from the share of inactive neurons (Xu et al. 2024, github.com/XuGW-Kevin/DrM).
                      Only the reset. The rest of DrM is built for a different kind of RL algorithm.

sgdr, shrink_perturb and drm are plain Adam here. Their extra part is in train.py, next to our reset.
"""
import jax
import jax.numpy as jnp

tmap = jax.tree.map
NETS = ("pi", "vf")


def dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def inactive_share(layers, h, threshold=0.025):
    """DrM: share of the policy's units whose average output is under 2.5% of their layer's average."""
    inactive = total = 0
    for w, b in layers:
        out = h @ w + b
        size = jnp.abs(out).mean(0)
        inactive, total = inactive + (size < size.mean() * threshold).sum(), total + size.shape[0]
        h = jnp.tanh(out)
    return inactive / total


def init(name, params, key):
    """Extra state for each method, on top of Adam's m, v and step count n."""
    zeros, zero = tmap(jnp.zeros_like, params), jnp.zeros(())
    if name == "muon":
        return dict(momentum=zeros)
    if name == "continual_backprop":
        unit = lambda w: dict(utility=jnp.zeros(w.shape[1]), mean=jnp.zeros(w.shape[1]), age=jnp.zeros(w.shape[1]))
        return dict(key=key, t=zeros, units={p: [unit(w) for w, _ in params[p][:-1]] for p in NETS})
    if name == "upgd":
        return dict(utility=zeros, key=key)
    if name == "trac":
        return dict(sigma=jnp.full(6, 1e-8), variance=jnp.zeros(6), scale=jnp.full(6, 1e-8), start=params)
    if name == "momo":
        return dict(gw=zero, loss=zero)
    return {}


def step(name, hp, lr, w, m, v, n, extra, g, obs, start, d):
    """One minibatch step. g = clipped gradient, start = the seed's starting weights, d = distance to the target (only momo uses it)."""
    n = n + 1
    if name == "l2_init":
        g = tmap(lambda g, w, z: g + 2 * hp["l2"] * (w - z), g, w, start)
    m = tmap(lambda m, g: 0.9 * m + 0.1 * g, m, g)
    v = tmap(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
    c1, c2 = 1 - 0.9 ** n, 1 - 0.999 ** n
    denom = tmap(lambda v: jnp.sqrt(v / c2) + 1e-5, v)
    adam = tmap(lambda m, q: lr * m / c1 / q, m, denom)
    if name == "muon":
        w, extra = _muon(hp, w, adam, g, extra)
    elif name == "continual_backprop":
        return _continual_backprop(hp, lr, w, m, v, n, extra, obs)
    elif name == "upgd":
        w, extra = _upgd(hp, lr, w, adam, g, c2, extra)
    elif name == "trac":
        w, extra = _trac(w, adam, g, extra)
    elif name == "momo":
        w, extra = _momo(hp, lr, w, m, denom, c1, g, extra, d)
    else:
        w = tmap(lambda w, s: w - s, w, adam)
    return w, m, v, n, extra


def _orthogonalize(g):
    x = g.T if g.shape[0] > g.shape[1] else g
    x = x / (jnp.linalg.norm(x) + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return x.T if g.shape[0] > g.shape[1] else x


def _muon(hp, w, adam, g, extra):
    mom = tmap(lambda a, b: 0.95 * a + 0.05 * b, extra["momentum"], g)
    new = tmap(lambda w, s: w - s, w, adam)
    for p in NETS:
        for i in (0, 1):
            old = w[p][i][0]
            u = _orthogonalize(0.05 * g[p][i][0] + 0.95 * mom[p][i][0])
            new[p][i] = (old - hp["muon_lr"] * max(1, old.shape[0] / old.shape[1]) ** 0.5 * u, new[p][i][1])
    return new, dict(momentum=mom)


def _upgd(hp, lr, w, adam, g, c2, extra):
    key, k1 = jax.random.split(extra["key"])
    utility = tmap(lambda u, g, w: 0.999 * u - 0.001 * g * w, extra["utility"], g, w)
    top = jnp.max(jnp.stack([x.max() for x in jax.tree.leaves(utility)])) / c2
    leaves, tree = jax.tree.flatten(w)
    noise = jax.tree.unflatten(tree, [jax.random.normal(k, x.shape) for k, x in zip(jax.random.split(k1, len(leaves)), leaves)])
    w = tmap(lambda w, u, s, r: w - 2 * (s + lr * hp["noise"] * r) * (1 - jax.nn.sigmoid(u / c2 / top)), w, utility, adam, noise)
    return w, dict(utility=utility, key=key)


def _erfi(x):
    x = jnp.clip(x, -4.5, 4.5)
    term = total = x
    for k in range(1, 60):
        term = term * x * x / k
        total = total + term / (2 * k + 1)
    return total * 1.1283791671


def _trac(w, adam, g, extra):
    beta = jnp.array([0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999])
    s = extra["scale"].sum()
    back = tmap(lambda w, z: (z - w) / (s + 1e-8), w, extra["start"])
    move = tmap(lambda a, b: a + b, back, adam)
    h = dot(g, back)
    variance, sigma = beta ** 2 * extra["variance"] + h ** 2, beta * extra["sigma"] + h
    scale = 1e-8 / _erfi(jnp.asarray(0.5 ** 0.5)) * _erfi(sigma / (jnp.sqrt(2 * variance) + 1e-8))
    w = tmap(lambda z, q: z - scale.sum() * q, extra["start"], move)
    return w, dict(sigma=sigma, variance=variance, scale=scale, start=extra["start"])


def _momo(hp, lr, w, m, denom, c1, g, extra, d):
    # "loss minus best loss" is scale * d, so it is 0 at the target
    gw, loss = 0.9 * extra["gw"] + 0.1 * dot(w, g), 0.9 * extra["loss"] + 0.1 * hp["loss_scale"] * d
    size = jnp.maximum(loss + dot(w, m) - gw, 0) / (dot(m, tmap(lambda m, q: m / q, m, denom)) + 1e-12)
    tau = jnp.minimum(lr / c1, size)
    return tmap(lambda w, m, q: w - tau * m / q, w, m, denom), dict(gw=gw, loss=loss)


def _continual_backprop(hp, lr, w, m, v, n, extra, obs, mature=1000):
    t = tmap(lambda t: t + 1, extra["t"])  # Adam's step count per weight, so a new unit starts from 0
    w = tmap(lambda w, m, v, t: w - lr * m / (1 - 0.9 ** t) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-5), w, m, v, t)
    key, units = extra["key"], {p: [] for p in NETS}
    w, m, v, t = [{**x, "pi": list(x["pi"]), "vf": list(x["vf"])} for x in (w, m, v, t)]
    for p in NETS:
        h = obs
        for i in range(len(w[p]) - 1):
            h = jnp.tanh(h @ w[p][i][0] + w[p][i][1])
            key, k1, k2 = jax.random.split(key, 3)
            unit = extra["units"][p][i]
            age = unit["age"] + 1
            c = 1 - 0.99 ** age
            mean = 0.99 * unit["mean"] + 0.01 * h.mean(0)
            utility = 0.99 * unit["utility"] + 0.01 * jnp.abs(w[p][i + 1][0]).mean(1) * jnp.abs(h).mean(0)
            old = age > mature
            go = old.any() & (jax.random.uniform(k1) <= hp["rate"] * old.sum())
            redraw = (jnp.arange(utility.shape[0]) == jnp.argmin(jnp.where(old, utility / c, jnp.inf))) & go
            (a, b), (a2, b2) = w[p][i], w[p][i + 1]
            bound = 5 / 3 * (3 / a.shape[0]) ** 0.5
            b2 = b2 + (a2 * (redraw * mean / c)[:, None]).sum(0)  # keep what the unit added on average
            w[p][i] = (jnp.where(redraw, jax.random.uniform(k2, a.shape, minval=-bound, maxval=bound), a), jnp.where(redraw, 0.0, b))
            w[p][i + 1] = (jnp.where(redraw[:, None], 0.0, a2), b2)
            for s in (m, v, t):
                s[p][i] = tuple(jnp.where(redraw, 0.0, x) for x in s[p][i])
                s[p][i + 1] = (jnp.where(redraw[:, None], 0.0, s[p][i + 1][0]), s[p][i + 1][1])
            units[p].append(dict(utility=jnp.where(redraw, 0.0, utility), mean=jnp.where(redraw, 0.0, mean), age=jnp.where(redraw, 0.0, age)))
    return w, m, v, n, dict(key=key, t=t, units=units)
