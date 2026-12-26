"""PPO on Spot or HalfCheetah with our optimizer or one of the baselines. All seeds train side by side on one GPU.

    python train.py spot ours
    python train.py halfcheetah adam --seeds 8 --steps 2e6

Seeds, steps and settings default to the ones used in the post (tasks.py and settings.json)."""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import baselines
from goal_aware import distance, mix
from tasks import EPISODE, TASKS

ENVS, T, EPOCHS, MINIBATCHES, WIDTH = 128, 64, 8, 16, 64
GAMMA, LAM = 0.99, 0.95
BATCH = ENVS * T  # environment steps per update

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("task", choices=list(TASKS))
p.add_argument("method")
p.add_argument("--seeds", type=int)
p.add_argument("--seed0", type=int)
p.add_argument("--steps", type=float)
p.add_argument("--target", type=float, help="x, the score to aim for")
p.add_argument("--set", default="{}", help='change settings, for example \'{"every": 1e6}\'')
p.add_argument("--out", help="default: runs/<task>-<method>")
a = p.parse_args()

Task = TASKS[a.task]
SEEDS = a.seeds or Task.seeds
SEED0 = Task.seed0 if a.seed0 is None else a.seed0
X = Task.target if a.target is None else a.target
UPDATES = int((a.steps or Task.steps) // BATCH)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")) as f:
    HP = {**json.load(f)[a.task][a.method], **json.loads(a.set)}
OUT = a.out or f"runs/{a.task}-{a.method}"
task = Task(SEEDS * ENVS)
TRAINED = jnp.array([t * ENVS + e for t in range(T) for e in range(task.quiet, ENVS)])  # leaves out the noise-free environments
updates = lambda steps: round(steps / BATCH)


# ---- policy and value networks

def init_params(key):
    def mlp(key, out, gain):
        layers, n = [], task.nobs
        for size, g in ((WIDTH, 2 ** 0.5), (WIDTH, 2 ** 0.5), (out, gain)):
            key, k = jax.random.split(key)
            layers.append((jax.nn.initializers.orthogonal(g)(k, (n, size)), jnp.zeros(size)))
            n = size
        return layers
    k1, k2 = jax.random.split(key)
    return dict(pi=mlp(k1, task.nact, 0.01), vf=mlp(k2, 1, 1.0), log_noise=jnp.zeros(task.nact))


def forward(layers, h):
    for w, b in layers[:-1]:
        h = jnp.tanh(h @ w + b)
    return h @ layers[-1][0] + layers[-1][1]


def log_prob(params, obs, action):
    s = params["log_noise"]
    return (-0.5 * ((action - forward(params["pi"], obs)) / jnp.exp(s)) ** 2 - s - 0.9189385).sum(-1)


# ---- running averages used to scale observations and rewards

def merge(stats, x):
    mean, var, count = stats
    n, total, delta = x.shape[0], count + x.shape[0], x.mean(0) - mean
    return mean + delta * n / total, (var * count + x.var(0) * n + delta ** 2 * count * n / total) / total, total


def scaled(c, obs):
    mean, var, _ = c["obs"]
    return jnp.clip((obs - mean) / jnp.sqrt(var + 1e-8), -10, 10)


# ---- one learner. Everything below is written for one seed and vmapped over all of them

def start(seed):
    key, k = jax.random.split(jax.random.PRNGKey(seed))
    w, zero = init_params(k), jnp.zeros(())
    zeros = jax.tree.map(jnp.zeros_like, w)
    return dict(w=w, start=w, m=zeros, v=zeros, n=zero, extra=baselines.init(a.method, w, jax.random.fold_in(key, 7)), key=key,
                score_sum=zero, score_count=zero, update=zero,
                obs=(jnp.zeros(task.nobs), jnp.ones(task.nobs), jnp.asarray(1e-4)), ret=(zero, jnp.ones(()), jnp.asarray(1e-4)))


def act(c, obs, key):
    o = scaled(c, obs)
    noisy = (jnp.arange(ENVS) >= task.quiet)[:, None]
    u = forward(c["w"]["pi"], o) + jnp.exp(c["w"]["log_noise"]) * jax.random.normal(key, (ENVS, task.nact)) * noisy
    return u, log_prob(c["w"], o, u), forward(c["w"]["vf"], o)[:, 0]


def reset(c, w, m, v, n, d, obs, key):
    """The step after each PPO update. Ours, and the two baselines that also mix in fresh weights."""
    if a.method == "shrink_perturb":
        return mix(w, init_params(key), HP["share"]), m, v, n, HP["share"] * jnp.ones(())
    if a.method not in ("ours", "drm"):
        return w, m, v, n, jnp.zeros(())
    now = (jnp.mod(c["update"] + 1, updates(HP["every"])) == 0) & (c["update"] + 1 < UPDATES)  # never on the very last update
    if a.method == "drm":
        d = 1 - jnp.clip(1 - 2 * baselines.inactive_share(w["pi"], obs), 0.2, HP["max_keep"])
    d = jnp.where(now, d, 0.0)
    new = mix(w, init_params(key), d)
    if a.method == "drm" and not HP["reset_noise"]:
        new["log_noise"] = w["log_noise"]
    m, v, n = jax.tree.map(lambda s: jnp.where(now, 0.0, s), (m, v, n))  # clear Adam's state
    return new, m, v, n, d


def learn(c, roll, last_obs):
    w0 = c["w"]
    ret = merge(c["ret"], roll["discounted"].reshape(-1))
    reward = jnp.clip(roll["reward"] / jnp.sqrt(ret[1] + 1e-8), -10, 10)
    reward = reward + GAMMA * roll["value_before_reset"] * roll["done"] * (1 - roll["broken"])  # time limits are not failures
    raw = roll["obs"].reshape(BATCH, task.nobs)
    obs, obs_stats = scaled(c, raw), merge(c["obs"], raw)

    # J: average score of recently finished episodes, and how far that is from x
    scored = task.quiet or ENVS
    score_sum = 0.9 * c["score_sum"] + roll["episode_score"][:, :scored].sum()
    score_count = 0.9 * c["score_count"] + roll["episode_done"][:, :scored].sum()
    J = jnp.where(score_count > 0, score_sum / jnp.maximum(score_count, 1e-6), task.random_score)
    d = distance(J, X, task.random_score)

    lr = HP["lr"]
    if a.method == "sgdr":
        period = updates(HP["period"])
        lr = lr * 0.5 * (1 + jnp.cos(jnp.pi * jnp.mod(c["update"], period) / period))

    def gae(carry, x):
        advantage, next_value = carry
        value, r, done = x
        advantage = r + GAMMA * next_value * (1 - done) - value + GAMMA * LAM * (1 - done) * advantage
        return (advantage, value), advantage
    last_value = forward(w0["vf"], scaled(c, last_obs))[:, 0]
    _, adv = jax.lax.scan(gae, (jnp.zeros(ENVS), last_value), (roll["value"], reward, roll["done"]), reverse=True)
    data = (obs, roll["action"].reshape(BATCH, task.nact), roll["log_prob"].reshape(BATCH), adv.reshape(BATCH), (adv + roll["value"]).reshape(BATCH))

    def loss(w, batch):
        o, u, old, adv, target = batch
        ratio = jnp.exp(log_prob(w, o, u) - old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        value = forward(w["vf"], o)[:, 0]
        return -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv).mean() + 0.25 * ((value - target) ** 2).mean()

    def minibatch(z, i):
        w, m, v, n, extra = z
        g = jax.grad(loss)(w, jax.tree.map(lambda x: x[i], data))
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: jnp.minimum(1.0, 0.5 / (norm + 1e-8)) * x, g)
        return baselines.step(a.method, HP, lr, w, m, v, n, extra, g, obs[i], c["start"], d), None

    key, k1, _ = jax.random.split(c["key"], 3)
    order = jax.vmap(lambda k: jax.random.permutation(k, TRAINED))(jax.random.split(k1, EPOCHS)).reshape(EPOCHS * MINIBATCHES, -1)
    (w, m, v, n, extra), _ = jax.lax.scan(minibatch, (w0, c["m"], c["v"], c["n"], c["extra"]), order)
    key, k = jax.random.split(key)
    w, m, v, n, share = reset(c, w, m, v, n, d, obs, k)
    c = dict(c, w=w, m=m, v=v, n=n, extra=extra, key=key, score_sum=score_sum, score_count=score_count, update=c["update"] + 1, obs=obs_stats, ret=ret)
    return c, dict(score=J, reset=share)


# ---- simulation

flat = lambda x: x.reshape((SEEDS * ENVS,) + x.shape[2:])
split = lambda x: x.reshape((SEEDS, ENVS) + x.shape[1:])
sim_step = jax.vmap(task.step)


def start_envs(key):
    key, k1, k2 = jax.random.split(key, 3)
    n = SEEDS * ENVS
    d, zero = jax.vmap(task.reset)(jax.random.split(k1, n)), jnp.zeros(n)
    return dict(d=d, obs=jax.vmap(task.observe)(d), t=jax.random.randint(k2, (n,), 0, EPISODE), total=zero, discounted=zero, counts=zero, key=key)


def update(z, _):
    c, env = z

    def step(e, _):
        key, k1, k2 = jax.random.split(e["key"], 3)
        u, logp, value = jax.vmap(act)(c, split(e["obs"]), jax.random.split(k1, SEEDS))
        d, obs, before, r, broken, done, t = sim_step(e["d"], flat(u), jax.random.split(k2, SEEDS * ENVS), e["t"])
        value_before = jax.vmap(lambda c, o: forward(c["w"]["vf"], scaled(c, o))[:, 0])(c, split(before))
        total, discounted = e["total"] + r, e["discounted"] * GAMMA + r
        out = dict(obs=split(e["obs"]), action=u, log_prob=logp, value=value, reward=split(r), broken=split(broken), done=split(done),
                   value_before_reset=value_before, discounted=split(discounted),
                   episode_score=split(total * done * e["counts"]), episode_done=split(done * e["counts"]))  # the first, partial episode does not count
        e = dict(d=d, obs=obs, t=t, total=total * (1 - done), discounted=discounted * (1 - done), counts=jnp.maximum(e["counts"], done), key=key)
        return e, out
    env, roll = jax.lax.scan(step, env, None, T)
    c, info = jax.vmap(learn, in_axes=(0, 1, 0))(c, roll, split(env["obs"]))
    return (c, env), info


def final_score(c, key):
    """One full episode in every environment without action noise: score, and share of the time the right way up."""
    env = start_envs(key)

    def step(z, _):
        d, obs, t, alive, total, up, key = z
        up = up + alive * task.upright(obs)
        key, k = jax.random.split(key)
        u = jax.vmap(lambda c, o: forward(c["w"]["pi"], scaled(c, o)))(c, split(obs))
        d, obs, _, r, _, done, t = sim_step(d, flat(u), jax.random.split(k, SEEDS * ENVS), t)
        return (d, obs, t, alive * (1 - done), total + alive * r, up, key), None
    n = SEEDS * ENVS
    z, _ = jax.lax.scan(step, (env["d"], env["obs"], jnp.zeros(n, int), jnp.ones(n), jnp.zeros(n), jnp.zeros(n), env["key"]), None, EPISODE)
    return split(z[4]).mean(1), split(z[5]).mean(1) / EPISODE


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    t0, chunk, log = time.time(), max(1, UPDATES // 60), []
    z = jax.jit(jax.vmap(start))(jnp.arange(SEED0, SEED0 + SEEDS)), jax.jit(start_envs)(jax.random.PRNGKey(SEED0 + 99))
    run = jax.jit(lambda z: jax.lax.scan(update, z, None, chunk))
    for i in range(UPDATES // chunk):
        z, info = run(z)
        log.append(dict(step=(i + 1) * chunk * BATCH, score=np.asarray(info["score"][-1]).tolist(), reset=np.asarray(info["reset"].max(0)).tolist()))
        if i in (0, 4) or i % 10 == 9:
            print(f"{log[-1]['step'] / 1e6:5.2f}M steps  {time.time() - t0:4.0f} s  median score {np.median(log[-1]['score']):.2f}", flush=True)
    c = z[0]
    score, upright = [np.asarray(x) for x in jax.jit(final_score)(c, jax.random.PRNGKey(5))]
    with open(OUT + ".json", "w") as f:
        json.dump(dict(task=a.task, method=a.method, settings=HP, target=X, seed0=SEED0, final_score=score.tolist(), upright=upright.tolist(), log=log), f)
    np.savez(OUT + ".npz", obs_mean=c["obs"][0], obs_var=c["obs"][1], **{f"{k}{i}": x for i, layer in enumerate(c["w"]["pi"]) for k, x in zip("wb", layer)})
    print(f"final, no action noise: median {np.median(score):.2f}, reach {X:g} upright: {((score >= X) & (upright > 0.8)).sum()} of {SEEDS} seeds")
