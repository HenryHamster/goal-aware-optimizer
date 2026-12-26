"""Spot and HalfCheetah, simulated on the GPU (MuJoCo MJX with the Warp backend)."""
import os

import gymnasium
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

EPISODE = 1000  # steps


class Task:
    def _setup(self, model, substeps, envs, contacts, constraints):
        self.substeps, self.dt = substeps, model.opt.timestep * substeps
        self.nq, self.nv, self.nact = model.nq, model.nv, model.nu
        self.model = mjx.put_model(model, impl="warp")
        self.data = mjx.make_data(model, impl="warp", naconmax=envs * contacts, njmax=constraints)

    def reset(self, key):
        pos, vel = self.start_pose(key)
        return self.data.replace(qpos=pos, qvel=vel)

    def step(self, d, action, key, t):
        """Returns the new data (reset if the episode ended), its observation, the observation before any reset,
        the reward, whether the simulation broke, whether the episode ended, and the new step count."""
        ctrl, x0 = self.control(action), d.qpos[0]
        d = jax.lax.fori_loop(0, self.substeps, lambda _, d: mjx.step(self.model, d), d.replace(ctrl=ctrl))
        broken = ~(jnp.isfinite(d.qpos).all() & jnp.isfinite(d.qvel).all()) | self.too_fast(d)
        reward = jnp.where(broken, 0.0, self.reward((d.qpos[0] - x0) / self.dt, ctrl))
        before = jnp.where(broken, 0.0, self.observe(d))
        t = t + 1
        done = broken | (t >= EPISODE)
        pos, vel = self.start_pose(key)
        pick = lambda new, old: jnp.where(done, new, old)
        d = d.replace(qpos=pick(pos, d.qpos), qvel=pick(vel, d.qvel), ctrl=pick(self.rest_ctrl, d.ctrl),
                      qacc_warmstart=pick(0.0, d.qacc_warmstart))
        return d, self.observe(d), before, reward, broken.astype(jnp.float32), done.astype(jnp.float32), jnp.where(done, 0, t)


class HalfCheetah(Task):
    """Gymnasium's HalfCheetah-v5: reward = forward speed - 0.1 * sum(action^2)."""
    target, random_score = 9000.0, -280.18  # random_score is the one used by D4RL
    quiet = 0  # the score is the average of the training episodes, with action noise
    steps, seeds, seed0 = 12e6, 64, 18000

    def __init__(self, envs):
        path = os.path.join(os.path.dirname(gymnasium.__file__), "envs/mujoco/assets/half_cheetah.xml")
        m = mujoco.MjModel.from_xml_path(path)
        self._setup(m, 5, envs, contacts=16, constraints=80)
        self.rest, self.rest_ctrl = jnp.array(m.qpos0), jnp.zeros(m.nu)
        self.nobs = m.nq - 1 + m.nv

    def start_pose(self, key):
        k1, k2 = jax.random.split(key)
        return self.rest + jax.random.uniform(k1, (self.nq,), minval=-0.1, maxval=0.1), 0.1 * jax.random.normal(k2, (self.nv,))

    def observe(self, d):
        return jnp.concatenate([d.qpos[1:], d.qvel])

    def control(self, action):
        return jnp.clip(action, -1, 1)

    def reward(self, speed, ctrl):
        return speed - 0.1 * (ctrl ** 2).sum()

    def too_fast(self, d):
        return False

    def upright(self, obs):
        return jnp.cos(obs[..., 1]) > 0


def to_body(q, v):
    """A world vector as seen from the body with orientation q."""
    w, u = q[0], -q[1:4]
    t = 2 * jnp.cross(u, v)
    return v + w * t + jnp.cross(u, t)


class Spot(Task):
    """Boston Dynamics Spot from MuJoCo Menagerie. Reward = forward speed and nothing else, and falling does not end the episode.
    The score is the average speed in m/s over a 20 second episode. Actions are joint targets around the standing pose."""
    target, random_score = 5.2, 0.0
    quiet = 8  # this many of the 128 environments act without noise: they give the score and are not trained on
    steps, seeds, seed0 = 8e6, 32, 600
    torque = [45.0, 45.0, 115.0] * 4  # Nm. The model file allows 1000

    def __init__(self, envs):
        m = spot_model()
        self._setup(m, 10, envs, contacts=32, constraints=160)
        self.rest, self.rest_ctrl = jnp.array(m.key_qpos[0]), jnp.array(m.key_ctrl[0])
        self.low, self.high = jnp.array(m.actuator_ctrlrange[:, 0]), jnp.array(m.actuator_ctrlrange[:, 1])
        self.nobs = 12 + 2 * (m.nq - 7) + m.nu

    def start_pose(self, key):
        k1, k2 = jax.random.split(key)
        joints = jax.random.uniform(k1, (self.nq - 7,), minval=-0.05, maxval=0.05)
        return self.rest.at[7:].add(joints), jax.random.uniform(k2, (self.nv,), minval=-0.05, maxval=0.05)

    def observe(self, d):
        q = d.qpos[3:7]
        down, forward = to_body(q, jnp.array([0.0, 0.0, -1.0])), to_body(q, jnp.array([1.0, 0.0, 0.0]))
        return jnp.concatenate([down, forward, to_body(q, d.qvel[:3]), d.qvel[3:6], d.qpos[7:] - self.rest[7:], d.qvel[6:],
                                (d.ctrl - self.rest_ctrl) * 2])

    def control(self, action):
        return jnp.clip(self.rest_ctrl + 0.5 * action, self.low, self.high)

    def reward(self, speed, ctrl):
        return speed / EPISODE

    def too_fast(self, d):
        return jnp.abs(d.qvel[:3]).max() > 30

    def upright(self, obs):
        return obs[..., 2] < -0.5


def spot_model():
    here = os.path.dirname(os.path.abspath(__file__))
    m = mujoco.MjModel.from_xml_path(os.path.join(here, "mujoco_menagerie/boston_dynamics_spot/scene.xml"))
    m.actuator_forcerange[:] = np.stack([-np.array(Spot.torque), np.array(Spot.torque)], 1)
    return m


TASKS = dict(spot=Spot, halfcheetah=HalfCheetah)
