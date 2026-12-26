"""Replay trained Spot policies in ordinary CPU MuJoCo, without action noise, and count the seeds that reach a speed while upright.

    python replay.py runs/spot-ours.npz                        # all seeds
    python replay.py runs/spot-ours.npz --video 0 --out s.webp  # film seed 0 (needs pillow)

The Spot counts in the post come from this replay, not from the training simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from tasks import EPISODE, Spot, spot_model


def to_body(q, v):
    w, u = q[0], -q[1:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def replay(job):
    layers, mean, var, film = job
    m = spot_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    pose, ctrl, (low, high) = d.qpos.copy(), d.ctrl.copy(), m.actuator_ctrlrange.T
    upright, frames = 0, []
    if film:
        renderer, camera = mujoco.Renderer(m, 240, 640), mujoco.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 2.5, 90, -10
    for t in range(EPISODE):
        if film and t < 300 and t % 2 == 0:
            camera.lookat[:] = [d.qpos[0], d.qpos[1], 0.33]
            renderer.update_scene(d, camera)
            frames.append(renderer.render().copy())
        q = d.qpos[3:7]
        h = np.concatenate([to_body(q, np.array([0.0, 0, -1])), to_body(q, np.array([1.0, 0, 0])), to_body(q, d.qvel[:3]), d.qvel[3:6],
                            d.qpos[7:] - pose[7:], d.qvel[6:], (d.ctrl - ctrl) * 2])
        upright += h[2] < -0.5
        h = np.clip((h - mean) / np.sqrt(var + 1e-8), -10, 10)
        for i, (w, b) in enumerate(layers):
            h = h @ w + b if i == len(layers) - 1 else np.tanh(h @ w + b)
        d.ctrl[:] = np.clip(ctrl + 0.5 * h, low, high)
        for _ in range(10):
            mujoco.mj_step(m, d)
    return d.qpos[0] / (EPISODE * 0.02), upright / EPISODE, frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies")
    p.add_argument("--speed", type=float, default=Spot.target)
    p.add_argument("--video", type=int, help="seed to film")
    p.add_argument("--out", default="spot.webp")
    a = p.parse_args()
    z = np.load(a.policies)
    jobs = [([(z[f"w{i}"][s], z[f"b{i}"][s]) for i in range(3)], z["obs_mean"][s], z["obs_var"][s], s == a.video) for s in range(len(z["w0"]))]
    if a.video is not None:
        from PIL import Image
        speed, up, frames = replay(jobs[a.video])
        frames = [Image.fromarray(f) for f in frames]
        frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=40, loop=0, quality=70)
        print(f"seed {a.video}: {speed:.2f} m/s, upright {up:.0%} of the time, saved {a.out}")
    else:
        with ProcessPoolExecutor() as pool:
            speed, up, _ = zip(*pool.map(replay, jobs))
        speed, up = np.array(speed), np.array(up)
        for s in range(len(speed)):
            print(f"seed {s:2d}  {speed[s]:5.2f} m/s  upright {up[s]:4.0%}")
        print(f"reach {a.speed:g} m/s upright: {((speed >= a.speed) & (up > 0.8)).sum()} of {len(speed)}, median {np.median(speed):.2f} m/s")
