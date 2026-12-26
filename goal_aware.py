"""The optimizer: plain Adam, plus a reset every N steps that is as big as the distance to the target score x.

    d = clip((x - score) / (x - random_score), 0, 1)
    w = (1 - d) * w + d * fresh random weights

w is the network weights and PPO's log action noise. Adam's state is cleared at each reset.
"""
import jax
import jax.numpy as jnp


def distance(score, target, random_score):
    """1 = no better than random play, 0 = at the target or above it."""
    return jnp.clip((target - score) / (target - random_score), 0, 1)


def mix(params, fresh, d):
    return jax.tree.map(lambda w, z: (1 - d) * w + d * z, params, fresh)
