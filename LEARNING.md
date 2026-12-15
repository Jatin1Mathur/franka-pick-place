# Study guide

Goal: you can explain every file without notes, and you have changed the project yourself.
Plan about 7 evenings.

## Day 1: run it and watch it
Run the commands in the README. Then run `python -m scripts.record_video --policy scripted --seed 5`.
**Explain:** what is the observation, what is the action, when is an episode a success?

## Day 2: kinematics (`fpp/ik.py`)
- Forward kinematics: joint angles → gripper pose. Inverse: the other way round.
- The Jacobian J links small changes: `dx = J dq`. J is 6x7, because the arm has 7 joints for 6 pose
  values, so there are many solutions (redundancy).
- Damped least squares: `dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e`. Near a singularity J Jᵀ cannot be inverted well;
  λ keeps dq small at the price of a slightly slower solution.

**Do:** set `damping` to 0.001 and 0.5, and count the iterations until the target is reached.

## Day 3: control and latency (`fpp/expert.py`)
Each step moves the target by K x error. With d steps of delay: `x[k+1] = x[k] - K x[k-d]`.
The system is stable while `K < 2 sin(π / (2(2d+1)))`:

| delay | 0 | 50 ms | 100 ms | 200 ms |
|---|---|---|---|---|
| limit | 2.00 | 1.00 | 0.62 | 0.35 |

The arm adds its own lag, so the usable gain is lower. That is why K = 0.6 fails at 100 ms.

**Do:** derive the limit yourself (put `z = e^{iω}` into `z^{d+1} - z^d + K = 0`). Then predict the
latency at which K = 0.3 fails, and check with `tune_gain.py`.

## Day 4: imitation learning (`fpp/learn.py`)
- Behaviour cloning is supervised learning: observation in, expert action out.
- Its weak point is **covariate shift**: small errors lead to states that the expert never showed.
- DAgger lets the student drive and asks the expert what it would have done there.

**Do:** train with 25 and 100 demonstrations and plot success against demonstrations.

## Day 5: evaluation (`fpp/rollout.py`)
- Why separate seeds for tuning, training and testing?
- Why a Wilson interval? With 100 / 100 the normal formula gives ±0, which is wrong.

**Do:** 97 / 100 against 87 / 100: is the difference real? (Compare the intervals, then use a test
for paired results, because both policies saw the same start positions.)

## Day 6: two bugs found on the way
1. Changing the cube mass without `mj_setConst` left old derived constants, and the simulation
   exploded (NaN). See `test_changing_the_mass_updates_derived_constants`.
2. The first networks got only a few hundred gradient steps, so "BC is bad" was really "BC was not
   trained". Now every data size gets the same number of steps.

**Do:** remove the `mj_setConst` line and watch the test fail. Put it back.

## Day 7: your own change (the most important day)
Pick one, do it yourself, commit it: a second object shape, a camera offset that the controller
corrects, randomised training conditions, or a UR5e. Then start the ROS 2 package.

## Interview questions
1. Your controller worked at 0 ms and failed at 100 ms. How did you find the cause?
2. What would break first on a real Franka? (pose error, contact model, latency, force limits)
3. Why is DAgger better with latency but worse in nominal conditions?
4. What does the damping term cost you?
5. Which numbers do you trust least, and why? (one training seed, idealised contacts, no camera)
6. Which parts did the AI write, and what did you change?
