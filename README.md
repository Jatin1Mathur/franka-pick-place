# Franka pick-and-place in MuJoCo

A simulated **Franka Panda** arm picks a cube and places it in a bin. The project compares a
**hand-written controller** with **imitation learning** (behaviour cloning and DAgger), then breaks
both on purpose with the errors a real robot cell has: camera offset, latency, low friction, heavy parts.

![Learned policy](results/demo.gif)

*The clip shows the behaviour-cloning policy trained on 50 demonstrations.*

## Results

Successful episodes out of 100 (same 100 unseen start positions for every cell):

| Condition | scripted K=0.6 | scripted K=0.15 | BC 10 demos | BC 50 demos | DAgger 10+40 |
|---|---|---|---|---|---|
| nominal | 100 | 100 | 43 | 97 | 87 |
| camera bias 5 mm | 99 | 99 | 41 | 92 | 83 |
| camera bias 10 mm | 95 | 96 | 26 | 83 | 65 |
| camera bias 20 mm | 65 | 58 | 16 | 49 | 32 |
| pose jitter 5 mm | 100 | 100 | 66 | 98 | 100 |
| latency 100 ms | 0 | 100 | 29 | 71 | 99 |
| latency 200 ms | 0 | 19 | 12 | 6 | 95 |
| low friction 0.15-0.3 | 84 | 96 | 5 | 24 | 65 |
| heavy cube 0.3-0.6 kg | 100 | 100 | 70 | 97 | 90 |
| combined | 91 | 91 | 50 | 87 | 92 |

A success means: the cube rests in the bin, the gripper has let go and moved up, within 15 s.
With 100 trials the 95 % interval is about ±10 points near 50 % and -4 points at 100 %
(exact Wilson intervals are in `results/summary.json`).

**What the numbers show**

* **Latency broke the first controller, and the cause was the gain.** With 100 ms delay and K = 0.6
  the success rate fell from 100 to 0. For an integrator with dead time the ideal stability limit
  at this delay is K = 0.62, so the arm oscillated over the cube. K = 0.15 restores 100 / 100
  (`scripts/tune_gain.py`, tuned on separate seeds).
* **Camera offset is the main remaining problem.** 10 mm is fine, 20 mm is not: the fingers open to
  80 mm and the cube is 40 mm wide, so there is only 20 mm of room on each side.
* **More demonstrations matter**: 43 with 10 demos, 97 with 50.
* **DAgger is a trade-off here.** With the same 50 episodes it is worse in nominal conditions than
  plain cloning (87 against 97) but far better with 200 ms latency (95 against 6), because it has
  seen the states that the policy's own mistakes lead to.

## How it works

| Part | File | Method |
|---|---|---|
| Simulation | `fpp/env.py` | MuJoCo, Franka model from MuJoCo Menagerie, 20 Hz actions, 500 Hz physics |
| Inverse kinematics | `fpp/ik.py` | damped least squares on the 6x7 Jacobian, joint limits |
| Scripted controller | `fpp/expert.py` | state feedback with retry after a missed grasp |
| Learning | `fpp/learn.py` | MLP 128x128, behaviour cloning, DAgger |
| Evaluation | `fpp/rollout.py` | seeded trials, failure types, Wilson interval |

## Run

```bash
pip install -e ".[dev]"
bash scripts/fetch_assets.sh            # Franka model, pinned commit
pytest -q                               # 13 tests
python -m scripts.tune_gain             # gain against latency
python -m scripts.run_all               # trains and measures everything, about 15 min on 2 cores
python -m scripts.record_video          # results/demo.gif (MUJOCO_GL=egl on a server)
```

## Limits

* **Simulation only.** Nothing here has run on a real arm.
* The policy gets the cube pose from the simulator plus noise, not from camera images.
* One object shape, no obstacles, no collision-aware planning.
* The gripper servo is 20 times stiffer than in the Menagerie model, which held with about 1 N per finger.
* One training run per policy; results can change with the training seed.

## Next steps

1. ROS 2 package: simulation node publishing `/joint_states`, controller node, launch file
2. C++ (rclcpp) version of the IK controller, checked against the Python one
3. UR5e as a second arm; MoveIt 2 for planning around obstacles
4. Object pose from a camera instead of the simulator

## How it was built

The first version was written by Claude (AI assistant) for Jatin Mathur.
<!-- JATIN: replace this with what YOU then changed, tested and learned. It must be true. -->

Franka model: MuJoCo Menagerie, Apache-2.0. Code: MIT.
