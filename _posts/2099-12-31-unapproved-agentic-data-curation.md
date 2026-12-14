---
slug: agentic-data-curation
permalink: /2026/12/06/agentic-data-curation/
published: false
display_date: "unpublished"
draft_label: "unpublished"
layout: post
title: "Agentic Data Curation: Coding Agents Can Train Robot Policies to Privileged-Code Success Rates"
date: 2026-12-06 09:00:00
author_short: >-
  <a href="https://xinyuezhu.com/">Xinyue Zhu</a>,
  <a href="https://ehehee.github.io/">Shuangyu Xie</a>,
  <a href="https://keplerc.github.io/">Kaiyuan Chen</a>,
  <a href="https://uksangyoo.github.io/">Uksang Yoo</a>,
  <a href="https://yukezhu.me/">Yuke Zhu</a>,
  <a href="https://jimfan.me/">Linxi “Jim” Fan</a>,
  <a href="https://blogs.nvidia.com/blog/author/spencerhuang/">Spencer Huang</a>,
  <a href="https://goldberg.berkeley.edu/">Ken Goldberg</a>
author: >-
  <a href="https://xinyuezhu.com/">Xinyue Zhu</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://ehehee.github.io/">Shuangyu Xie</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://keplerc.github.io/">Kaiyuan Chen</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://uksangyoo.github.io/">Uksang Yoo</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://yukezhu.me/">Yuke Zhu</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://jimfan.me/">Linxi “Jim” Fan</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://blogs.nvidia.com/blog/author/spencerhuang/">Spencer Huang</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://goldberg.berkeley.edu/">Ken Goldberg</a><sup class="author-affiliation-mark">1</sup>
affiliation_list:
  - id: "1"
    name: UC Berkeley
  - id: "2"
    name: NVIDIA
affiliation_source: https://arxiv.org/abs/2612.06252
links:
  - label: Paper
    url: https://arxiv.org/abs/2612.06252
  - label: Code
    url: https://github.com/XinyueZhuXY/agentic-data-curation
img: https://bair.berkeley.edu/static/blog/agentic-data-curation/teaser.png
description: >-
  Agentic Data Curation is a fully autonomous Agentic Robotics paradigm in which a coding agent writes privileged code, collects demonstrations, trains a policy, analyzes its failures and refines the code, the data and the training recipe, training policies on eleven tasks to 98.0% average success.
excerpt: >-
  Student policies can perform poorly and substantially underperform the privileged
  code that generated their data. In this post we show that the gap comes from
  flaws in the demonstrations that can be fixed, and that a coding agent can find
  and fix them on its own, adjusting the training recipe to the new data along the way.
based_on:
  title: "Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates"
  authors: "Xinyue Zhu, Shuangyu Xie, Kaiyuan Chen, Uksang Yoo, Yuke Zhu, Linxi Fan, Spencer Huang and Ken Goldberg"
  url: "https://arxiv.org/abs/2612.06252"
visible: True
show_comments: false
---

Many imitation learning robot policies are trained in simulation with a teacher–student approach, in which a *student* policy imitates a *teacher* that has access to privileged information. The teacher is often privileged code, a program that reads ground-truth object states and contacts, and the student is a policy that sees only sensor inputs such as camera images. With Agentic Robotics, coding agents can write such code easily and quickly, and the code succeeds reliably and can generate millions of demonstrations without human teleoperation.

However, the success of the student policy depends heavily on the quality of the demonstrations the teacher generates. Student policies can perform poorly and substantially underperform the privileged code that generated their data. We call the difference between the success of privileged code and that of the policies trained on its demonstrations the **teacher–student performance gap**. It often persists with longer training or more demonstrations. In this post we show that the gap comes from flaws in the demonstrations that can be fixed, and that a coding agent can find and fix them on its own, adjusting the training recipe to the new data along the way. Across eleven single tasks, the agents train policies to **98.0%** average success, nearly matching the privileged code itself (99.1%), and two policies trained only in simulation transfer zero-shot to a real bimanual robot with 39 of 40 successful trials.

<!--more-->

<style>
.adc-figure { margin: 2rem auto; }
.adc-figure a { display: block; cursor: zoom-in; }
.adc-figure img { display: block; width: 100%; height: auto; }
.adc-pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.adc-results {
  margin: 0 auto;
  min-width: 680px;
  font: 15px/1.5 var(--font-ui);
  font-variant-numeric: tabular-nums;
  overflow-wrap: normal;
}
.adc-results :is(th, td):nth-child(n+3) { text-align: right; }
</style>

<figure class="adc-figure">
  <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/teaser.png" title="Open full-size image">
    <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/teaser.png" width="1485" height="649"
         alt="Agentic Data Curation. A coding agent iteratively writes privileged code, curates demonstrations, trains policies, analyzes failures and refines the code. Policies trained this way reach near privileged-code success and far exceed those trained on published benchmark data.">
  </a>
  <figcaption><b>Agentic Data Curation.</b> A coding agent writes privileged code, curates demonstrations, trains a policy, analyzes its failures and refines the code, the data and the training recipe, over and over, with no human in the loop.</figcaption>
</figure>

## The Gap Lies in the Data

To see where the gap comes from, we held everything fixed except the data. For each of four *MimicGen* tasks, four different coding agents each wrote their own privileged code. All sixteen programs succeed on at least 97% of scenes. We then trained the same ACT policy, with identical settings, on 1,000 demonstrations from each program.

<figure class="adc-figure" style="max-width: 640px;">
  <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/gap.png" title="Open full-size image">
    <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/gap.png" width="715" height="586"
         alt="For four MimicGen tasks, four programs all succeed on at least 97% of scenes (blue), yet the policies trained on their data (orange) range from 10% to 69% success.">
  </a>
  <figcaption><b>The teacher–student performance gap.</b> Every program (blue) succeeds on at least 97% of scenes, yet policies trained on their demonstrations (orange) reach only 10–69%. Success on 200 held-out scenes.</figcaption>
</figure>

The resulting policies reach anywhere from 10% to 69% success, and the most successful teacher does not produce the best student. The policy and its training were identical and only the demonstrations differed, so the spread must come from the data.

Why would near-perfect code produce poor data? A student learns only from the teacher's observation–action pairs. The teacher picks each action from the true state of the scene, while the student must predict it from camera images and joint states, and only in states the demonstrations cover. Flaws that make this prediction hard do not hurt the teacher, but they limit the student. We found that the flaws fall into three classic categories from the imitation learning literature.

- **Observability.** The code acts on information the policy cannot see. A common example is a pause, where the code waits on an internal timer while nothing in the camera image changes, so the policy cannot tell when to move again.
- **Consistency.** The code switches between strategies in situations that look the same, for example choosing between two different grasps for the same object. The policy sees conflicting actions for the same observation and can end up committing to neither.
- **Robustness.** The code almost never makes mistakes, so its demonstrations never show how to recover from one. Small policy errors then compound until the robot drifts into states it has never seen.

None of these flaws lowers the code's own success rate, so they stay invisible until a policy trained on the data fails.

## Automating the Engineer's Loop with Coding Agents

Finding and fixing such flaws has traditionally been the job of a robot learning engineer. They watch policy rollouts, form a hypothesis about what went wrong, change the data collection, retrain and evaluate again, often for days or weeks per task. Each step is slow, and it is easy to fix the wrong thing.

This loop is a natural fit for coding agents, which already excel at tasks checked by tests or scores. Our setting offers the two ingredients they need. **Policy success in simulation is an automatic verifier**, and **the data come from code the agent can edit**. An agent can therefore measure the system, form a hypothesis about what limits it, intervene with a targeted change and check the result, far more often than a person can.

## Agentic Data Curation

**Agentic Data Curation** is a fully autonomous Agentic Robotics paradigm built on this loop. A coding agent first writes the privileged code, collects initial demonstrations and trains a policy with the benchmark's standard recipe. It then iterates. In each iteration it evaluates the policy, analyzes its failures, refines the code and the data collection, collects new data and retrains, adjusting the training recipe, such as the training length, when the new data need it. The policy architecture, the training algorithm and the observation space never change.

Each run uses a single Claude Opus 5.5 agent in a sandboxed workspace, with the same prompt for every experiment apart from task and simulator details. The agent has tools to check its code, collect demonstrations, train a policy, evaluate it on development scenes and watch rollout videos, within a fixed budget of demonstrations and training steps. Four parts of this toolset make debugging tractable.

- **Code organized as a graph.** The agent writes the privileged code as a [graph-as-policy](https://arxiv.org/abs/2607.05369) program, plain Python whose nodes are perception and motion steps such as locating an object or closing the gripper. This makes it easy to say *where* a failure begins.
- **Data collection with optional perturbations.** The agent records demonstrations from its code and can perturb the collection in two ways. It can inject noise into executed actions while recording the code's intended actions as labels, as in DART, or push the robot or an object during a chosen step so that the code demonstrates recovery. It decides whether to perturb, how strongly and how to mix perturbed and clean data.
- **Node-aligned failure analysis.** Because the code is a graph, a failed rollout can be lined up with the demonstrations step by step. The tool reports where failed rollouts first deviate, how far the policy's grasp and release positions spread compared with the code's tolerance, and which candidate flaws, such as long pauses or two strategies within one step, appear where the policy fails.
- **Repair guides.** Five short notes, grouped by the three data properties, each describe a known cause of imitation failure, its symptoms and a candidate repair. The agent treats them as hypotheses and tests them with its own analysis scripts.

To keep the reported numbers honest, the agent works only on development scenes, which are disjoint from the held-out scenes. It may submit a policy for held-out evaluation only three times (five for the VLA suites), and each submission returns only a success rate.

## Results

We ran thirteen experiments covering 25 tasks on nine benchmarks, with single- and dual-arm robots, state and image inputs, and six policy architectures, from state-based BC-RNN to the vision-language-action models SmolVLA and π<sub>0.5</sub>. For each task we compare policies that differ only in their training data and recipe. **Benchmark data** are the benchmark's published demonstrations with its official training recipe. **Initial code data** come from the agent's first privileged code. **Final code data** come from its final code after all iterations.

<div style="overflow-x:auto;">
<table class="adc-results" aria-describedby="adc-results-note">
<thead>
<tr><th style="text-align:left">Task</th><th style="text-align:left">Policy</th><th>Privileged code</th><th>Benchmark data</th><th>Initial code data</th><th>Final code data</th></tr>
</thead>
<tbody>
<tr><td><i>robomimic Square</i></td><td>BC-RNN</td><td>100.0</td><td>69.0</td><td>0.0</td><td><b>100.0</b></td></tr>
<tr><td><i>MimicGen Three Piece Assembly</i></td><td>BC-Transformer</td><td>97.0</td><td>11.5</td><td>15.5</td><td><b>97.0</b></td></tr>
<tr><td><i>RoboTwin 2.0 Pick Dual Bottles</i></td><td>Diffusion Policy</td><td>99.2</td><td>41.5</td><td>85.5</td><td><b>100.0</b></td></tr>
<tr><td><i>MimicGen Kitchen</i></td><td>Diffusion Policy</td><td>98.2</td><td>61.0</td><td>33.5</td><td><b>98.0</b></td></tr>
<tr><td><i>SimScale Put Pot on Cooktop</i></td><td>Diffusion Policy</td><td>100.0</td><td>42.0</td><td>2.5</td><td><b>97.5</b></td></tr>
<tr><td><i>ALOHA Insertion</i></td><td>ACT</td><td>100.0</td><td>22.5</td><td>37.0</td><td><b>99.5</b></td></tr>
<tr><td><i>MimicGen Coffee</i></td><td>ACT</td><td>98.6</td><td>45.0</td><td>42.5</td><td><b>98.5</b></td></tr>
<tr><td><i>VABAR Scissor Hanging</i></td><td>ACT</td><td>100.0</td><td>13.5</td><td>8.5</td><td><b>97.0</b></td></tr>
<tr><td><i>ManiSkill3 LiftPegUpright</i></td><td>ACT</td><td>99.4</td><td>51.5</td><td>97.0</td><td><b>98.0</b></td></tr>
<tr><td><i>RoboSimStudio Insert Plate</i> (twin)</td><td>ACT</td><td>99.4</td><td>N/A</td><td>16.0</td><td><b>95.0</b></td></tr>
<tr><td><i>RoboSimStudio Tape in Drawer</i> (twin)</td><td>ACT</td><td>98.2</td><td>N/A</td><td>6.5</td><td><b>97.5</b></td></tr>
<tr><td><b>Mean</b></td><td></td><td>99.1</td><td>39.7*</td><td>31.3</td><td><b>98.0</b></td></tr>
<tr><td><i>LIBERO-Long</i>, 10 tasks, one policy</td><td>SmolVLA</td><td>99.6</td><td>71.4</td><td>33.4</td><td><b>93.6</b></td></tr>
<tr><td><i>RoboTwin 2.0</i>, 5 bimanual tasks, one policy</td><td>π<sub>0.5</sub></td><td>99.5</td><td>47.6</td><td>82.8</td><td><b>96.8</b></td></tr>
</tbody>
</table>
</div>
<p><i class="wordWide" id="adc-results-note">Success (%) on 200 held-out scenes per single task and 50 per task for the multi-task suites. *The two digital-twin tasks have no benchmark data, so the benchmark mean is over the other nine tasks.</i></p>

**Agents close the gap.** Starting from their initial code data, the agents raise average success over the eleven single tasks from 31.3% to 98.0%, and every task reaches at least 95%. On each of the nine tasks with benchmark data, the final policies beat those trained on the benchmark's published data and recipe by at least 31 points, and by 58.7 points on average. The agents' *first* code is no better than the benchmarks (35.8% vs. 39.7% on these nine tasks), so the gains come from the iterations that follow.

**It scales to vision-language-action policies.** On *LIBERO-Long*, near-perfect code for ten tasks first trains a SmolVLA policy with only 33.4% success. The agent fixed the code of the weakest tasks, gave them more demonstrations and executed 25 actions per chunk instead of 1, reaching 93.6% and improving all ten tasks over the benchmark data. On five bimanual *RoboTwin 2.0* tasks, the agent fixed tasks in order of weakness and gave the hardest, *RoboTwin 2.0 Turn Switch*, the most data, raising it from 22% to 92%, and a single π<sub>0.5</sub> policy reaches 96.8%.

**Policies transfer zero-shot to a real robot.** We also ran Agentic Data Curation on two real bimanual tasks, *RoboSimStudio Insert Plate* and *RoboSimStudio Tape in Drawer*, each with a simulation digital twin. Appearance, lighting, object poses, object geometry and arm actuation noise are randomized in the twin. The final policies were trained only in simulation, with no real demonstrations or fine-tuning, and succeed in 20 of 20 real trials on *RoboSimStudio Insert Plate* and 19 of 20 on *RoboSimStudio Tape in Drawer*. The one failure came from a physics mismatch, where the tape slid deeper into the gripper than it does in simulation.

<figure class="adc-figure" style="max-width: 732px;">
  <div class="adc-pair">
    <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/insert_plate_after_real.gif" title="Open full-size image">
      <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/insert_plate_after_real.gif" width="360" height="203"
           alt="Real robot inserting a plate into a rack">
    </a>
    <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/tape_drawer_after_real.gif" title="Open full-size image">
      <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/tape_drawer_after_real.gif" width="360" height="203"
           alt="Real robot placing tape in a drawer and closing it">
    </a>
  </div>
  <figcaption>Policies trained only on agent-curated simulation data, running zero-shot on the real robot. Left, <i>RoboSimStudio Insert Plate</i> (20/20). Right, <i>RoboSimStudio Tape in Drawer</i> (19/20).</figcaption>
</figure>

**New tasks since the paper.** We have since run Agentic Data Curation on five new tasks on humanoids, dexterous hands and a mobile manipulator, bringing the total to 30 tasks from 12 benchmarks. Code, prompts and harness for the new tasks are available in our [repository](https://github.com/XinyueZhuXY/agentic-data-curation/blob/main/docs/new_tasks.md).

## What the Agents Discovered

The agents' logs show how these gains were reached. In every run, the agent measures, hypothesizes, intervenes and checks, much as a careful engineer would. Here is one run on *MimicGen Coffee*.

<figure class="adc-figure" style="max-width: 640px;">
  <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_run.png" title="Open full-size image">
    <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_run.png" width="715" height="744"
         alt="Each iteration of the MimicGen Coffee run measures, hypothesizes, intervenes and checks. The agent switches to one grasp angle, replans after 2 instead of 20 actions and adds action noise, raising held-out success from 42.5% to 98.5%.">
  </a>
  <figcaption><b>One improvement run on <i>MimicGen Coffee</i>.</b> The agent rewrites the code to use one grasp angle, replans after 2 instead of 20 actions so the policy reacts faster, and adds action noise so the data contain recovery behavior. Held-out success rose from 42.5% to 98.5%.</figcaption>
</figure>

<figure class="adc-figure">
  <div class="adc-pair">
    <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_before.gif" title="Open full-size image">
      <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_before.gif" width="480" height="480"
           alt="MimicGen Coffee policy before Agentic Data Curation">
    </a>
    <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_after.gif" title="Open full-size image">
      <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/coffee_after.gif" width="480" height="480"
           alt="MimicGen Coffee policy after Agentic Data Curation">
    </a>
  </div>
  <figcaption><b><i>MimicGen Coffee</i>.</b> Left, the policy trained on initial code data jams the pod tilted on the holder, so the lid cannot close. Right, the policy trained on final code data inserts the pod and closes the lid.</figcaption>
</figure>

Across all experiments, every flaw the agents fixed falls into one of the three categories above.

<figure class="adc-figure">
  <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/data_flaws.png" title="Open full-size image">
    <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/data_flaws.png" width="1485" height="515"
         alt="Eight data flaws the agents found and fixed, grouped by observability, consistency and robustness, each showing the flaw in orange and the fix in green.">
  </a>
  <figcaption><b>Data flaws the agents found and fixed.</b> Observability, (1) pauses, (2) ambiguous cues and (3) an occluded view. Consistency, (4) ambiguous strategy, (5) large motion and (6) retry loops. Robustness, (7) little error margin and (8) no recovery data. Each example shows the flaw (orange) and the agent's fix (green).</figcaption>
</figure>

**Pauses are the most common flaw.** Code often waits while nothing visible changes, and the policy cannot tell when to move again. On *LIBERO-Long*, pauses made SmolVLA freeze in 42% of rollouts, and removing them cut freezing to 2%. Agents removed pauses in 9 of 13 experiments.

**Sometimes the fix is a better view.** On *RoboSimStudio Insert Plate*, the agent noticed that the right wrist camera could not see the insertion, so it parked the left arm's wrist camera beside the rack. With the same number of demonstrations, held-out success rose from 89.5% to 95.0%.

**Consistent strategies are easier to imitate.** On *MimicGen Coffee* and *MimicGen Kitchen*, the agents replaced a choice between two grasps with a single consistent grasp. On *robomimic Square*, 63% of demonstrations turned the wrist in place before carrying the nut, and the agent merged the turn into the carry. On *RoboSimStudio Tape in Drawer*, the code pushed the drawer two to six times, the policy copied this retry loop and got stuck, and the agent changed the code to close it in one push in most demonstrations.

**Leave room for error.** On *RoboTwin 2.0 Pick Dual Bottles*, the code grasped each bottle near the fingertips, so bottles slipped whenever the policy stopped slightly short. A deeper grasp raised success from 81% to 90%. On precise insertion tasks, the agents added action noise so the code demonstrates corrections, raising success from 22% to 95% on *MimicGen Three Piece Assembly*.

**Training changes complement data fixes.** Beyond fixing the code, agents collected more demonstrations in 7 of 13 experiments, trained longer in 6 and changed the number of actions executed per chunk in 4. On *MimicGen Kitchen*, the same data reached 54, 78 and 99 of 100 development scenes after 100k, 300k and 500k training steps, so the improved data needed longer training to show their benefit. Longer training has limits, though. On *LIBERO-Long*, 200k steps did no better than 100k, and further gains had to come from fixing the code.

**Not every change helps.** The agents kept a change only if development success improved, and many changes did not improve it. Doubling the noise on *MimicGen Coffee* dropped development success from 97 to 46 of 100. On *robomimic Square*, the agent tried adding demonstrations in which the gripper deliberately closed too high and then retried, hoping to teach recovery. Instead, the policy learned to close too high itself, and success dropped from 98 to 60 of 100, so the agent discarded the change. More noise or longer training helped in some experiments and not in others, which is why the agents checked every change.

<figure class="adc-figure">
  <a href="https://bair.berkeley.edu/static/blog/agentic-data-curation/agent_changes.png" title="Open full-size image">
    <img src="https://bair.berkeley.edu/static/blog/agentic-data-curation/agent_changes.png" width="1485" height="626"
         alt="A grid with one row per experiment and one column per change, grouped into code, data collection and training. Filled green dots mark changes kept in the final data or recipe, hollow circles mark changes tried with no gain, and orange slashed circles mark changes that hurt.">
  </a>
  <figcaption><b>What the agents changed, kept and discarded.</b> Each row is an experiment and each column a change, grouped into changes to the code, the data collection and the training. Filled marks are in the final data or recipe, hollow marks were tried with no gain, and slashed marks were tried and hurt.</figcaption>
</figure>

## Takeaways

When a policy trained on demonstrations from privileged code underperforms, the cause often lies in the data. Pauses, inconsistent strategies and missing recovery behavior do not lower the code's own success, yet they limit the policy trained on its demonstrations. Because the data come from code and success in simulation can be checked automatically, a coding agent can debug the data the way an engineer would, and adjust the training recipe as the data change, without supervision. The whole process runs from a task with no data to a near-perfect policy with no human in the loop, which opens a path to high-quality training data and policies for many more tasks, robots and environments.

There is much left to do. Agentic Data Curation relies on a simulator with privileged state and a verifiable success signal, and our real-world results so far cover two tasks with simulation digital twins. Remaining sim-to-real gaps, like the sliding tape above, are not something the agent can see from simulation alone. We are excited to extend the approach to more tasks, more real robots and new objects and environments, and we welcome contributions.

## Citation

{% raw %}
```bibtex
@article{agenticdatacuration2026,
  title  = {Agentic Data Curation: Coding Agents Can Train Policies
            to Privileged-Code Success Rates},
  author = {Zhu, Xinyue and Xie, Shuangyu and Chen, Kaiyuan and
            Yoo, Uksang and Zhu, Yuke and Fan, Linxi and
            Huang, Spencer and Goldberg, Ken},
  url    = {https://arxiv.org/abs/2612.06252},
  year   = {2026}
}
```
{% endraw %}
