# Goal-aware optimizer

Adam that knows the score it should reach. Every N steps it mixes fresh random weights into the network, and the further the score is from the target, the bigger the mix. It stops resetting once it gets there.

```
d = clip((x - score) / (x - random_score), 0, 1)
w = (1 - d) * w + d * fresh_random_weights
```

`x` is the target score and `w` is the network weights plus PPO's log action noise. Adam's state is cleared at each reset. The whole thing is in [goal_aware.py](goal_aware.py).

## Results

PPO, final policies without action noise. Each baseline uses its best settings from a separate tuning run ([settings.json](settings.json)).

| | Spot: seeds that reach 5.2 m/s | HalfCheetah: median score | HalfCheetah: seeds that reach 9,000 |
|---|---|---|---|
| **ours** | **29/32** | **10,161** | **44/64** |
| DrM (reset only) | 3/32 | 10,421 | 42/64 |
| TRAC | 0/32 | 8,827 | 29/64 |
| UPGD | 0/32 | 8,596 | 26/64 |
| MoMo-Adam (also gets x) | 0/32 | 8,005 | 9/64 |
| Shrink and Perturb (every update) | 0/32 | 7,892 | 21/64 |
| Adam | 4/32 | 7,641 | 16/64 |
| continual backprop | 0/32 | 7,619 | 16/64 |
| L2 Init | 3/32 | 7,507 | 17/64 |
| SGDR | 0/32 | 7,274 | 13/64 |
| Muon | 3/32 | 6,506 | 10/64 |

On HalfCheetah, DrM also resets the action noise, which is not part of DrM. It scored much lower without it.

## Run it

Needs an NVIDIA GPU.

```
pip install -r requirements.txt
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
python train.py spot ours
python replay.py runs/spot-ours.npz
python train.py halfcheetah ours
```

Methods: `ours`, `adam`, `sgdr`, `muon`, `l2_init`, `shrink_perturb`, `continual_backprop`, `upgd`, `trac`, `momo`, `drm`. Change x with `--target` and other settings with `--set '{"every": 1e6}'`. GPU physics is not fully repeatable, so counts move by a few seeds: running ours again with this code gave 26/32 on Spot and 44/64 on HalfCheetah.

## Files

- `goal_aware.py`: the optimizer
- `train.py`: PPO, all seeds side by side on one GPU
- `tasks.py`: Spot (reward is forward speed only) and HalfCheetah
- `baselines.py`: the other methods, rewritten from their authors' code
- `replay.py`: replays Spot policies in ordinary MuJoCo and counts the ones that run
