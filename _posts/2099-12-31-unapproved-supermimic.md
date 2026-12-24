---
slug: supermimic
permalink: /2026/12/14/supermimic/
published: false
tags: [unpublished]
display_date: "unpublished"
draft_label: "unpublished"
layout:             post
title:              "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"
date:               2026-12-14  9:00:00
author_short:             <a href="https://qiayuanl.github.io/">Qiayuan Liao</a>, <a href="https://yiyangshao2003.github.io/">Yiyang Shao</a>, <a href="https://junfenglong.com/">Junfeng Long</a>, <a href="https://kzakka.com/">Kevin Zakka</a>, <a href="https://sites.google.com/berkeley.edu/prof-roberto-horowitz/people/professor">Roberto Horowitz</a>, <a href="https://people.eecs.berkeley.edu/~pabbeel/">Pieter Abbeel</a> and <a href="https://hybrid-robotics.berkeley.edu/koushil/">Koushil Sreenath</a>
author:             <a href="https://qiayuanl.github.io/">Qiayuan Liao</a><sup class="author-affiliation-mark">1</sup>, <a href="https://yiyangshao2003.github.io/">Yiyang Shao</a><sup class="author-affiliation-mark">1</sup>, <a href="https://junfenglong.com/">Junfeng Long</a><sup class="author-affiliation-mark">1</sup>, <a href="https://kzakka.com/">Kevin Zakka</a><sup class="author-affiliation-mark">1</sup>, <a href="https://sites.google.com/berkeley.edu/prof-roberto-horowitz/people/professor">Roberto Horowitz</a><sup class="author-affiliation-mark">1</sup>, <a href="https://people.eecs.berkeley.edu/~pabbeel/">Pieter Abbeel</a><sup class="author-affiliation-mark">1</sup> and <a href="https://hybrid-robotics.berkeley.edu/koushil/">Koushil Sreenath</a><sup class="author-affiliation-mark">1</sup>
affiliation_list:
  - id: "1"
    name: "UC Berkeley"
affiliation_source: https://arxiv.org/pdf/2610.28480v3
img:                https://bair.berkeley.edu/static/blog/supermimic/card.jpg
card_video:         https://bair.berkeley.edu/static/blog/supermimic/wm_on.mp4
excerpt_separator:  <!--more-->
links:
  - label: Paper
    url: "https://arxiv.org/abs/2610.28480"
  - label: Project page
    url: "https://supermimic.github.io/"
  - label: Web demo
    url: "https://supermimic.github.io/demo/"
based_on:
  title:            "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"
  authors:          "Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel and Koushil Sreenath"
  url:              "https://arxiv.org/abs/2610.28480"
visible:            True
show_comments:      False
---

<!-- twitter -->
<meta name="twitter:title" content="SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/supermimic/card.jpg">

<meta name="keywords" content="humanoid robots, whole-body control, motion tracking, world models, model-based reinforcement learning, analytic policy gradients">
<meta name="description" content="SuperMimic trains a general humanoid motion tracker by backpropagating through one learned world model, using one GPU for 3 hours where a model-free baseline used 128 GPUs for 7 days.">
<meta name="author" content="Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath">

A humanoid that can follow any recorded human motion becomes a general-purpose body that other systems can steer. Training such a motion tracker today relies on model-free reinforcement learning, and it is expensive: [SONIC](https://doi.org/10.1126/scirobotics.aed4592), a state-of-the-art tracker from NVIDIA, reports about 168 hours of training on 128 GPUs. Few groups outside large companies can afford that compute. SuperMimic, which received the Best Paper Award at CoRL 2026, trains the tracker by backpropagating through a single world model that is learned alongside the policy. We report two variants. The first trains on one H100 GPU and, within 3 hours, surpasses the return of SONIC's released checkpoint on a benchmark of 129,514 motions. The second trains on two GPUs for 9.8 hours and completes every motion in that benchmark without a failure.

<!--more-->

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/real_bay.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/real_bay.mp4" width="100%"></video>
<br>
<i><b>One tracker on a real Unitree G1.</b> Every real-robot clip in this post uses the same policy, with no per-motion tuning.</i>
</p>

## Why motion tracking is expensive

A motion tracker is a policy that takes a reference motion and makes the robot follow it. Trained on enough motion capture, it becomes a general low-level controller that other systems can command. Current pipelines get there with model-free RL in one of two ways: they train a specialist per motion and distill the specialists into one policy, or they train one generalist directly and pay for it with cluster compute. SONIC takes the second route, and its reported run comes to roughly 21,000 GPU-hours.

The motions in a library differ, but the robot does not. A walk, a flip and a side roll are all governed by the same rigid-body dynamics of the same humanoid. Model-free RL does not model those dynamics explicitly, so it estimates their consequences again and again from noisy simulator rollouts. Work in character animation, such as [SuperTrack](https://doi.org/10.1145/3478513.3480527) and [ControlVAE](https://arxiv.org/abs/2210.06063), showed that one learned model of the shared dynamics can train controllers across many motions. We asked whether that idea can replace cluster-scale RL for a humanoid tracker that runs on real hardware.

## One loop, two learners

SuperMimic trains a world model and a policy together in a Dyna-style model-based RL loop ([Sutton, 1991](https://doi.org/10.1145/122344.122377); [Janner et al., 2019](https://arxiv.org/abs/1906.08253)). Each iteration has three phases.

1. **Collect.** The current policy, with action noise, runs in a standard rigid-body simulator (MuJoCo Warp, 4,096 environments per GPU). Its transitions go into a fixed-size replay buffer.
2. **Fit the world model.** A deterministic MLP predicts the next state from the current state and action. It is also given the simulation context: friction, joint calibration offsets and the torso's center-of-mass offset. Only the world model sees this context. The policy acts on noisy onboard sensing and the reference motion, as it does on the real robot. We train it on 8-step autoregressive windows, so it is penalized for the errors that accumulate when it is rolled out.
3. **Improve the policy.** Starting from states in the buffer, the policy acts for 32 steps inside the frozen world model. Because the model is differentiable, the gradient of the tracking reward with respect to the policy parameters is computed analytically, by backpropagation through time. PPO only tries noisy actions and reinforces the ones that did better. The model instead tells the policy which direction improves each action, so the gradient is much less noisy. A critic estimates the return beyond the 32nd step.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/supermimic/loop.png" width="100%" alt="Diagram of the training loop in three panels over a shared replay buffer. Collect data: the policy acts in the simulator. Fit world model: the model is trained on buffer windows. Improve policy: the policy is updated through the frozen world model.">
<br>
<i><b>The training loop.</b> The policy collects simulator transitions, the world model is fit to them, and the policy is improved by gradients through the frozen world model. Both networks update every iteration.</i>
</p>

Two properties of this loop matter in practice. First, gradients never pass through the simulator. The simulator only supplies transitions, so it does not need to be differentiable, and non-smooth contacts are handled as they are. Second, the world model is not pretrained and then frozen. It keeps updating on the data the current policy produces, and is held fixed only inside each policy update.

The three clips below compare the simulator with the world model's prediction for the same motion.

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/wm_on.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/wm_on.mp4" width="100%"></video>
<br>
<i><b>Policy on.</b> The policy acts on the world model's predicted states (blue), and the prediction stays close to the simulator.</i>
</p>

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/wm_off.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/wm_off.mp4" width="100%"></video>
<br>
<i><b>Policy off.</b> The policy is switched off mid-motion. The robot falls, and the world model predicts the fall.</i>
</p>

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/wm_slip.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/wm_slip.mp4" width="100%"></video>
<br>
<i><b>Slippery floor.</b> The friction drops as the robot brakes. The world model is given the new friction and predicts the slide. The policy never sees the friction value.</i>
</p>

## Comparison with SONIC

We evaluate on the 129,514 motions of the filtered BONES-SEED training set, 264.56 hours in total. Each motion is played once from its first frame, and we report the normalized return (the episode's reward sum divided by its maximum) and the number of motions on which the robot falls. SONIC's released checkpoint scores a normalized return of 0.90 on this benchmark.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/supermimic/compute_chart.png" width="100%" alt="Left: normalized return against GPU-hours on a log axis. SuperMimic on one and on two H100 GPUs crosses the SONIC checkpoint's 0.90 at about 3 GPU-hours, against about 21,000 GPU-hours for SONIC. Right: GPU-hours to a target return and 8-step world-model prediction error against dataset length from 1 to 264 hours.">
<br>
<i><b>Return against compute.</b> Left: SuperMimic on one and two H100 GPUs, against the return of SONIC's released checkpoint (dashed). Right: as the dataset grows from 1 to 264 hours, the compute needed to reach a target return grows much more slowly than the data, and the world model's 8-step prediction error stays between 0.007 and 0.011.</i>
</p>

On one H100, SuperMimic passes 0.90 within 3 hours. Against SONIC's reported run, that is more than 50× less wall-clock time and more than 1000× fewer GPU-hours. The 3 hours cover the full loop: collecting transitions, fitting the world model and updating the policy.

| | SONIC, released checkpoint | SuperMimic, 1 GPU | SuperMimic, 2 GPUs |
|---|---|---|---|
| Hardware | 128 L40 | 1 H100 | 2 H100 |
| Training time | 168 h | 3 h | 9.8 h |
| Failed motions (of 129,514) | 179 | 25 | 0 |

Many of SONIC's failures are in highly dynamic motions. SONIC's checkpoint fails all 44 flips, all 22 side rolls, all 8 clips of one dance routine and 15 of the 24 broad jumps. Of the one-GPU SuperMimic policy's 25 failures, one is a flip and two are side rolls. The two-GPU policy fails nothing.

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/grid.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/grid.mp4" width="100%"></video>
<br>
<i><b>Benchmark motions.</b> A sample of the motions in the benchmark, played in simulation.</i>
</p>

This comparison has limits, and they should be read alongside the numbers.

- **It measures coverage, not generalization.** The benchmark motions are training motions for both methods.
- **The data differ.** BONES-SEED is the public subset of SONIC's 611-hour dataset, so SuperMimic trains on 2.3× less data.
- **The hardware differs.** An H100 has 0.74× the fp32 peak and 5.5× the tensor-core peak of an L40, and we do not know how much of that peak either run used. Neither factor is close to the size of the gap in GPU-hours.
- **The failure criterion is ours.** A motion counts as failed when the rollout triggers SuperMimic's training termination, which is based on root height and tilt.

## A controlled comparison

To remove those differences we also ran a controlled comparison on 40 LAFAN1 clips (2.45 hours). The baseline, PPO-Sim, is PPO trained in the simulator. It shares SuperMimic's motions, observations, reward, termination, domain randomization, network sizes and evaluation protocol, and it uses BeyondMimic's PPO hyperparameters with 8,192 environments per GPU, twice SuperMimic's.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/supermimic/ppo_critic.png" width="100%" alt="Left: normalized return against wall-clock hours. SuperMimic on one GPU reaches 0.82 in about an hour, while PPO-Sim on 1, 4 and 8 GPUs plateaus between 0.60 and 0.72 over 18 hours. Right: final return and hours to return 0.82 against imagination horizon from 8 to 128, with and without the critic.">
<br>
<i><b>Controlled comparison and the role of the critic.</b> Left: SuperMimic on one GPU against PPO-Sim on 1, 4 and 8 GPUs. Right: final return and time to a return of 0.82 as the imagination horizon changes, with and without the critic.</i>
</p>

SuperMimic reaches a return of 0.82 in 1.2 hours on one GPU. PPO-Sim does not reach it within 18 hours on any configuration we tried: it ends at 0.60 on one GPU, 0.70 on four and 0.72 on eight.

## Where the savings come from

We see three sources, and each can be measured separately.

**One model serves the whole library.** We trained on 1, 7, 40 and 264 hours of motion. Over that range the world model's 8-step prediction error stays between 0.007 and 0.011, and the GPU-hours needed to reach a target return grow slowly. This is consistent with one model covering the dynamics that every motion shares.

**Imagined rollouts are cheap.** A forward pass of an MLP costs less than a physics step. At the batch sizes we use (2k to 16k environments) the world model produces more than 10× as many steps per second as MuJoCo Warp, and the gap widens to 62× at 64k.

**First-order gradients use those rollouts efficiently.** To separate this from the previous point, we ran PPO on rollouts from the same world model (PPO-WM). SuperMimic reaches PPO-WM's best training return with about 64× fewer imagined steps.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/supermimic/rollouts.png" width="100%" alt="Left: steps per second against the number of parallel environments for the world model and for MuJoCo Warp, with ratios of 11, 26 and 62 times marked. Right: training return against imagined steps for SuperMimic and four PPO-WM configurations.">
<br>
<i><b>Rollout speed and sample efficiency.</b> Left: steps per second of the world model and of MuJoCo Warp, measured on an H100. Right: training return against the number of imagined steps for SuperMimic and for PPO on world-model rollouts.</i>
</p>

## The critic

A 32-step horizon is short relative to a motion, so the critic is what tells the policy about consequences beyond it. Without the critic, training fails at horizons of 16 steps or fewer. With it, a 16-step horizon matches a critic-free 32-step one.

The critic also changes how the policy behaves under disturbance. We applied velocity pushes of 0.5 to 4 m/s to the robot while it held a static T-pose in simulation. The policy trained with the critic settles in 0.5 to 2.4 seconds. The critic-free policy never settles: it keeps stumbling even at 0.5 m/s, and falls at 4 m/s.

## On the real robot

The policy transfers to a Unitree G1 without per-motion tuning. The motions we ran on hardware include a skipping jump, a side roll, a 90° flip and an in-place 360° flip.

<p style="text-align:center;">
<video autoplay loop muted playsinline preload="metadata" poster="https://bair.berkeley.edu/static/blog/supermimic/real_mosaic.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/real_mosaic.mp4" width="100%"></video>
<br>
<i><b>One policy, many motions.</b> Real-robot clips of a single SuperMimic tracker on the Unitree G1.</i>
</p>

<p style="text-align:center;">
<video controls playsinline preload="none" poster="https://bair.berkeley.edu/static/blog/supermimic/film.jpg" src="https://bair.berkeley.edu/static/blog/supermimic/film.mp4" width="100%"></video>
<br>
<i><b>Project video.</b> The full video from the project page.</i>
</p>

## A first downstream use

A tracker is useful to the extent that other controllers can build on it. Our study of this is preliminary. We trained a velocity-command encoder that shares the tracker's decoder and world model, in two ways: with RL on a velocity-tracking reward through the world model, and with a distillation baseline that reads its commands from the reference motions. Across 672 step responses spanning the velocity space, the RL-trained encoder has the lower steady-state error on 650 and the distillation encoder on 15; the median relative errors are 0.16 and 0.49. Only the distillation encoder falls, on seven fast turns for which the motion library has almost no data. This is one interface and one study, and we treat it as an early indication.

## Limitations

The world model learns only from simulator transitions. Real-robot data could refine it, and we have not tried that. SuperMimic trains only on flat ground, and extending it to terrain and object interaction is ongoing work. Training several command interfaces together is also understudied: in our velocity experiment the velocity-tracking reward updates only the encoder and not the shared decoder, so we have not tested whether joint training helps.

## Citation

{% raw %}
```bibtex
@inproceedings{liao2026supermimic,
  title     = {{SuperMimic}: Scaling Humanoid Whole-Body Control
               with One Differentiable World Model},
  author    = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and
               Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and
               Sreenath, Koushil},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026}
}
```
{% endraw %}
