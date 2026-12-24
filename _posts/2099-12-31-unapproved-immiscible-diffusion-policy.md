---
layout: post
slug: immiscible-diffusion-policy
permalink: /drafts/immiscible-diffusion-policy/
title: "Immiscible Diffusion Policy: Keeping Every Way to Act"
date: 2099-12-31 09:00:00 -0800
published: false
tags: [unpublished]
visible: true
display_date: "unpublished"
draft_label: "unpublished"
# Add approval_label: "approved" only after editorial approval.
author_short: "Xiao Zhang, Yuxin Chen, Zhixuan Liang, et al."
author: '<a href="https://xiaozhang.org">Xiao Zhang</a><sup class="author-affiliation-mark">1,*</sup>, <a href="https://thomaschen98.github.io">Yuxin Chen</a><sup class="author-affiliation-mark">1,*</sup>, <a href="https://liang-zx.github.io">Zhixuan Liang</a><sup class="author-affiliation-mark">2,*</sup>, <a href="https://molumitu.github.io">Guojian Zhan</a><sup class="author-affiliation-mark">1</sup>, <a href="https://scholar.google.com/citations?user=O_PbKNMAAAAJ&amp;hl=en">Chenran Li</a><sup class="author-affiliation-mark">1</sup>, <a href="https://www.chenfengx.com">Chenfeng Xu</a><sup class="author-affiliation-mark">3</sup>, <a href="https://me.berkeley.edu/people/masayoshi-tomizuka/">Masayoshi Tomizuka</a><sup class="author-affiliation-mark">1</sup> and <a href="https://yihengli.com">Yiheng Li</a><sup class="author-affiliation-mark">1</sup>'
affiliation_list:
  - id: "1"
    name: "UC Berkeley"
  - id: "2"
    name: "Princeton University"
  - id: "3"
    name: "The University of Texas at Austin"
affiliation_source: https://arxiv.org/abs/2610.09369
show_comments: false
img: https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/card.jpg
links:
  - label: Paper
    url: "https://arxiv.org/abs/2610.09369"
  - label: Project page
    url: "https://immiscible-diffusion-policy.github.io/"
  - label: Code
    url: "https://github.com/immiscible-diffusion-policy/immiscible-diffusion-policy"
based_on:
  title: "Immiscible Diffusion Policy: Preserving Multimodal Robot Actions through Label-Free Noise Assignment"
  authors: "Xiao Zhang, Yuxin Chen, Zhixuan Liang, Guojian Zhan, Chenran Li, Chenfeng Xu, Masayoshi Tomizuka and Yiheng Li"
  url: "https://arxiv.org/abs/2610.09369"
excerpt_separator: <!--more-->
---

<!-- twitter -->
<meta name="twitter:title" content="Immiscible Diffusion Policy: Keeping Every Way to Act">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/card.jpg">

<meta name="keywords" content="diffusion policy, imitation learning, multimodality, mode collapse, noise assignment, robot manipulation, humanoid">
<meta name="description" content="Diffusion policies can collapse onto a single behavior even when trained on perfectly balanced demonstrations. Immiscible Diffusion Policy keeps every demonstrated behavior reachable by changing only how actions and noise are paired during training.">
<meta name="author" content="Xiao Zhang, Yuxin Chen, Zhixuan Liang, Guojian Zhan, Chenran Li, Chenfeng Xu, Masayoshi Tomizuka, Yiheng Li">

A robot can usually finish a task in more than one way. It can push an object clockwise or counterclockwise, pick it up with its left hand or its right, or set it down in either of two valid orientations. Diffusion policies are widely believed to keep all of these options: every fresh sample of Gaussian noise should, in principle, be able to turn into a different behavior. We found that this belief often fails. Even when we train on perfectly balanced demonstrations, diffusion policies routinely **collapse onto a single behavior**. In this post, we explain why this happens and introduce [**Immiscible Diffusion Policy**]({{ page.based_on.url }}), a small change to how training pairs actions with noise that keeps every demonstrated behavior alive, with no modality labels and no change to the policy or its inference.

<!--more-->

<style>
/* Post-scoped styles (same pattern as other BAIR posts). */
.idp-algorithm { border: 2px solid #333; border-radius: 8px; padding: 16px 24px; margin: 24px auto; max-width: 680px; background: rgba(0,0,0,0.02); }
.idp-algorithm-title { margin: 0 0 12px; font-weight: bold; font-size: 20px; }
.idp-algorithm ol { margin: 0; padding-left: 20px; line-height: 1.7; }
.idp-details { border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 0 16px; margin: 24px 0; background: rgba(0,0,0,0.015); }
.idp-details summary { padding: 12px 0; cursor: pointer; font-size: 1.2rem; font-weight: 700; }
.idp-refs { font-size: 0.9em; }
</style>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/pusht_vanilla_collapse.gif" alt="Ten Push-T rollouts from a fixed starting state: the vanilla diffusion policy pushes the T in the same direction every time" width="75%" loading="lazy">
<br><i><b>Ten tries, one behavior.</b> A vanilla Diffusion Policy is sampled ten times from the same Push-T state, where rotating the T either clockwise or counterclockwise reaches the goal. Every sample picks the same direction.</i>
</p>

This post discusses work done with Yuxin Chen, Zhixuan Liang, Guojian Zhan, Chenran Li, Chenfeng Xu, Masayoshi Tomizuka and Yiheng Li.

## Why we want more than one way to act

Why should a robot keep alternatives it does not need right now? Because robot training data never covers every situation it will meet. An obstacle might block one pushing direction but leave the other open. A cluttered table might make one arm's reach infeasible while the other arm is free. A policy that keeps all of the behaviors it was shown can fall back to a viable one. A policy that has collapsed onto the now-infeasible behavior simply fails, even though it saw a working alternative during training.

Many existing methods do preserve multiple behaviors, but they usually pay for it: they need a latent variable, a discretized action space, optimization at inference time, or explicit knowledge of the modes<sup>[<a href="#idp-ref-1">1</a>, <a href="#idp-ref-2">2</a>, <a href="#idp-ref-3">3</a>, <a href="#idp-ref-4">4</a>, <a href="#idp-ref-5">5</a>, <a href="#idp-ref-10">10</a>]</sup>. These requirements are hard to meet when behaviors are continuous, numerous or unknown in advance. We wanted something that works with the diffusion policies people already use, without telling the model how many behaviors exist or what they are.

<details class="idp-details">
  <summary>Background: how prior work keeps multiple behaviors</summary>

  <p>Latent-variable policies such as Play-LMP<sup>[<a href="#idp-ref-1">1</a>]</sup> and ACT<sup>[<a href="#idp-ref-2">2</a>]</sup> condition actions on a learned latent plan, which requires a dedicated latent representation. Implicit Behavioral Cloning<sup>[<a href="#idp-ref-3">3</a>]</sup> represents alternatives as separate low-energy regions, at the cost of iterative optimization at inference time. Behavior Transformer<sup>[<a href="#idp-ref-4">4</a>]</sup> and VQ-BeT<sup>[<a href="#idp-ref-5">5</a>]</sup> capture modes through explicit action discretization. Diffusion Policy<sup>[<a href="#idp-ref-6">6</a>]</sup> and its point-cloud counterpart, 3D Diffusion Policy<sup>[<a href="#idp-ref-7">7</a>]</sup>, model multimodality by denoising Gaussian noise into action sequences. Consistency Policy<sup>[<a href="#idp-ref-8">8</a>]</sup> reports reduced Push-T multimodality after distillation, IMLE Policy<sup>[<a href="#idp-ref-9">9</a>]</sup> studies multimodal generation from few demonstrations, and Deep Diffusion Policy Gradient<sup>[<a href="#idp-ref-10">10</a>]</sup> explicitly discovers modes for mode-aware online training.</p>

  <p>On the generative-modeling side, coupling noise to data within a mini-batch is an established idea. Mini-batch optimal-transport couplings straighten flow-matching paths<sup>[<a href="#idp-ref-11">11</a>, <a href="#idp-ref-12">12</a>]</sup>, and Immiscible Diffusion<sup>[<a href="#idp-ref-13">13</a>, <a href="#idp-ref-14">14</a>]</sup> assigns image-noise pairs to reduce path mixing and speed up training. Those works target efficiency in high-dimensional, sparse image spaces. We use the same tool for a different goal: keeping demonstrated behaviors alive in low-dimensional robot action spaces.</p>
</details>

## Balanced data is not enough

Push-T is the cleanest place to see the problem. When the T-shaped block starts rotated 180° from its target, rotating it clockwise and counterclockwise are equally good solutions. We trained Diffusion Policy<sup>[<a href="#idp-ref-6">6</a>]</sup> on demonstrations that cover both directions in balanced proportions. To remove any doubt about data imbalance, we went further and **enforced exact symmetry inside every training batch**: every demonstration is paired with its mirror image in the same mini-batch.

It did not help. Across 10 independent training seeds, vanilla policies sent on average **97.6%** of their rollouts in a single direction, and 8 of the 10 policies produced only one direction across all 50 evaluation rollouts. Different seeds preferred different directions, so the collapse does not come from some geometric preference for one side. It comes from training.

Is this an unavoidable property of diffusion sampling? No. We built an *analytical* denoiser directly from the expert action chunks, following Karras et al.<sup>[<a href="#idp-ref-15">15</a>]</sup>, and ran it with the exact same finite-step sampler. It produced both directions at a roughly balanced ratio. Starting from the same 256 noise samples, its outputs landed near 174 distinct expert action chunks spread over both modalities, while the trained vanilla denoisers covered only 2.6 on average. The sampler can represent both behaviors. The *learned* denoiser loses one.

<details class="idp-details">
  <summary>The analytical denoiser</summary>

  <p>For a fixed observation, the expert data is a finite set of action chunks $\{a^{(k)}\}_{k=1}^{N}$. For such an empirical distribution, the denoiser that minimizes the squared-error training loss has a closed form<sup>[<a href="#idp-ref-15">15</a>]</sup>. Writing a noisy chunk as $x = a + \sigma n$ with $n \sim \mathcal{N}(0, I)$, it is a softmax-weighted average of the expert chunks:</p>

  <p style="text-align:center;">$$D^\star(x; \sigma) = \sum_{k=1}^{N} w_k(x, \sigma)\, a^{(k)}, \qquad w_k(x, \sigma) = \frac{\exp\!\big(-\lVert x - a^{(k)} \rVert_2^2 / 2\sigma^2\big)}{\sum_{j=1}^{N} \exp\!\big(-\lVert x - a^{(j)} \rVert_2^2 / 2\sigma^2\big)} .$$</p>

  <p>At high noise, the weights are spread over both behaviors and the prediction is close to their average. As $\sigma$ shrinks, the weights concentrate on the expert chunks nearest to $x$, so the same reverse process splits into one branch per behavior. This is the reference a learned denoiser is trying to approximate. It needs no training, so it isolates the sampler: if the analytical denoiser keeps both behaviors under the same finite-step sampler, the collapse must come from what the network learns.</p>
</details>

## What goes wrong: miscible diffusion paths

In standard diffusion training, every action chunk is paired with an independently drawn noise sample. Nothing links a particular region of noise to a particular kind of action. In image generation this is mostly harmless, because images live in a huge, sparse space. Robot actions are different. They are low-dimensional, and chunks from different behaviors sit close together. Once you add noise, a "clockwise" chunk and a "counterclockwise" chunk can look almost identical.

Under the standard squared-error loss, the optimal denoiser predicts a conditional expectation over every clean chunk consistent with the noisy input. Where noisy chunks from two behaviors overlap, that expectation is their **average**, which is neither behavior<sup>[<a href="#idp-ref-3">3</a>, <a href="#idp-ref-16">16</a>]</sup>. An ideal denoiser can still split that averaged response into two branches as the noise is removed, but a learned network has to discover that split from finite data with no help from the noise. Following the original Immiscible Diffusion work<sup>[<a href="#idp-ref-13">13</a>]</sup>, we call this mixing and crossing of diffusion paths *miscibility*: like two liquids stirred together, the paths toward different behaviors blend. If the split is learned too weakly, tiny asymmetries from stochastic optimization<sup>[<a href="#idp-ref-17">17</a>]</sup> tip the network toward one branch, the reverse process propagates that choice<sup>[<a href="#idp-ref-18">18</a>]</sup>, and closed-loop execution amplifies it.

We can measure this directly with a quantity we call the *modality-response range*: move the noisy input along the line connecting the two behaviors' centroids and record how much the predicted clean action changes. At the noise level where the two behaviors begin to separate, the analytical denoiser's prediction changes by **4.29**. The vanilla denoiser's prediction changes by only **0.24**, about **5.6%** of the analytical response. The learned policy has gone almost blind to exactly the noise variation that should decide which way to push.

## Immiscible Diffusion Policy

If the problem is that noise carries no information about which behavior it should become, the fix is to give it some. We adapt **Immiscible Diffusion**<sup>[<a href="#idp-ref-13">13</a>]</sup>, originally proposed to speed up image diffusion training, to robot policies. Within each mini-batch, instead of pairing action chunks with noise at random, we **assign** each chunk to a nearby noise sample.

<div class="idp-algorithm">
<p class="idp-algorithm-title">Immiscible Diffusion Policy: one training step</p>
<ol>
<li>Sample a mini-batch of $B$ observation and action-chunk pairs $(o_i, a_i)$, and draw $B$ Gaussian noise samples $\epsilon_j \sim \mathcal{N}(0, I)$, each shaped like an action chunk.</li>
<li>Flatten each action chunk and standardize it with the mini-batch statistics: $\tilde a_i = (a_i - \mu_B) / \sigma_B$.</li>
<li>Use the Hungarian algorithm to find the one-to-one pairing with the smallest total distance: $\pi^* = \arg\min_{\pi \in S_B} \sum_{i} \lVert \tilde a_i - \epsilon_{\pi(i)} \rVert_2$.</li>
<li>Noise each chunk with its assigned sample, $a_{t,i} = \sqrt{\bar\alpha_t}\, a_i + \sqrt{1 - \bar\alpha_t}\, \epsilon_{\pi^*(i)}$, and take a gradient step on the usual loss $\lVert \epsilon_{\pi^*(i)} - \epsilon_\theta(a_{t,i}, t, o_i) \rVert_2^2$.</li>
</ol>
</div>

That is the whole method. Hungarian matching only *permutes* noise that was already drawn, so the noise distribution the model sees is unchanged. The policy architecture, loss, noise schedule, sampler and number of denoising steps stay exactly the same, and there are no extra demonstrations, labels or gradient steps. At test time you sample noise and denoise just as before. In practice we start with a short vanilla warm-up and switch on assignment once the policy is reasonably competent but before collapse has set in.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/overview.png" alt="Schematic of diffusion paths from noise to two Push-T action modalities: under random pairing the paths cross and mix; under Hungarian assignment they stay separated. Below, ten vanilla rollouts all turn one way, while ten Immiscible rollouts split five and five." width="100%" loading="lazy">
<br><i><b>Assignment keeps diffusion paths apart.</b> Top: in a low-dimensional action space, random action-noise pairing makes paths from different behaviors overlap, while batch-wise Hungarian assignment organizes the noise by behavior. Bottom: from a fixed Push-T state, with the same seed and the same ten initial noises, the vanilla policy turns one way every time, while Immiscible Diffusion Policy produces a balanced 1:1 split.</i>
</p>

Why does this help? Chunks from the same behavior tend to be closer to each other than to chunks from another behavior. Minimizing the action-to-noise distance therefore sends similar actions to coherent regions of noise space, even though the algorithm never sees a behavior label. The initial noise now *means* something about which behavior to produce, so the denoiser no longer has to split one blended region into two.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/noise_space.png" alt="Two scatter plots of noise samples colored by the modality of their paired action. Under vanilla pairing the two colors overlap completely; under Immiscible assignment they form two shifted clusters." width="80%" loading="lazy">
<br><i><b>Noise that knows where it is going.</b> Training noise on Push-T, projected onto the axis separating the two behaviors and colored by the behavior of its paired action. With random pairing (left) the colors are fully mixed. With assignment (right) they separate. The vertical axis is only for visualization.</i>
</p>

The denoiser's sensitivity comes back as well. At the same noise level as before, its response along the modality direction rises from 0.24 to **1.93**, about 45% of the analytical denoiser, compared with 5.6% for vanilla training. Near the midpoint between the two behaviors, the response is about 8.3× stronger than vanilla, and this held for all 10 training seeds.

## Does it work?

We tested seven tasks: Push-T, four bimanual RoboTwin 2.0<sup>[<a href="#idp-ref-19">19</a>]</sup> tasks and two real-world tasks on a Unitree G1 humanoid, using both Diffusion Policy<sup>[<a href="#idp-ref-6">6</a>]</sup> and 3D Diffusion Policy<sup>[<a href="#idp-ref-7">7</a>]</sup> as base models. Each task has two or four equally valid behaviors. Vanilla and Immiscible policies share the same data, architecture and sampler; only the action-noise pairing differs.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/sim_two_behavior.gif" alt="Push-T, Stack Blocks and Place Bread: three vanilla rollouts that all repeat one behavior, next to three Immiscible rollouts that use both behaviors" width="100%" loading="lazy">
<br><i><b>Two valid behaviors.</b> Push-T (rotate the T either way), Stack Blocks (either arm picks up first) and Place Bread (either arm places first). Vanilla repeats the same behavior; Immiscible Diffusion Policy uses both.</i>
</p>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/sim_four_behavior.gif" alt="Place Shoe and Rotate QR Code, one rollout per behavior: the vanilla policy shows three behaviors and an empty slot, Immiscible Diffusion Policy shows all four" width="100%" loading="lazy">
<br><i><b>Four valid behaviors.</b> In Place Shoe and Rotate QR Code, either arm can turn the object either way. Vanilla never produces one of the four behaviors; Immiscible Diffusion Policy produces all of them.</i>
</p>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/humanoid_compare.gif" alt="Unitree G1 humanoid on Can-to-Bin and Fruit-to-Plate: the vanilla policy uses one arm only, Immiscible Diffusion Policy uses both left and right arms" width="100%" loading="lazy">
<br><i><b>On a real humanoid.</b> Can-to-Bin and Fruit-to-Plate on a Unitree G1, where either hand is a valid solution. Vanilla always uses the same hand; Immiscible Diffusion Policy uses each hand half the time.</i>
</p>

<table>
<thead>
<tr><th>Task</th><th>Demonstrations (%)</th><th>Policy</th><th>Behavior shares (%)</th><th>Success (%)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2">Push-T</td><td rowspan="2">43.1 / 56.9</td><td>Vanilla</td><td>97.6 / 2.4</td><td>95.2</td></tr>
<tr><td>Immiscible</td><td><b>65.0 / 35.0</b></td><td>95.4</td></tr>
<tr><td rowspan="2">Stack Blocks</td><td rowspan="2">50.0 / 50.0</td><td>Vanilla</td><td>96.7 / 3.3</td><td>96.7</td></tr>
<tr><td>Immiscible</td><td><b>80.0 / 20.0</b></td><td>96.7</td></tr>
<tr><td rowspan="2">Place Bread</td><td rowspan="2">51.0 / 49.0</td><td>Vanilla</td><td>95.6 / 4.4</td><td>100.0</td></tr>
<tr><td>Immiscible</td><td><b>66.7 / 33.3</b></td><td>97.8</td></tr>
<tr><td rowspan="2">Place Shoe</td><td rowspan="2">25.7 / 23.8 / 24.3 / 26.2</td><td>Vanilla</td><td>37.8 / 37.8 / 24.4 / 0.0</td><td>100.0</td></tr>
<tr><td>Immiscible</td><td><b>24.9 / 29.7 / 29.4 / 16.0</b></td><td>93.3</td></tr>
<tr><td rowspan="2">Rotate QR Code</td><td rowspan="2">23.3 / 24.8 / 26.7 / 25.2</td><td>Vanilla</td><td>57.8 / 35.6 / 6.7 / 0.0</td><td>86.7</td></tr>
<tr><td>Immiscible</td><td><b>44.4 / 17.8 / 26.7 / 11.1</b></td><td>73.3</td></tr>
<tr><td rowspan="2">G1 Fruit-to-Plate</td><td rowspan="2">50 / 50</td><td>Vanilla</td><td>100 / 0</td><td>75</td></tr>
<tr><td>Immiscible</td><td><b>50 / 50</b></td><td>60</td></tr>
<tr><td rowspan="2">G1 Can-to-Bin</td><td rowspan="2">50 / 50</td><td>Vanilla</td><td>100 / 0</td><td>100</td></tr>
<tr><td>Immiscible</td><td><b>50 / 50</b></td><td>90</td></tr>
</tbody>
</table>
<p style="text-align:center;"><i>Share of rollouts using each behavior, listed in order of how often the vanilla policy uses them, and task success.</i></p>

The less-used behavior becomes **6.0× to 14.6×** more common on the two-behavior simulated tasks, at essentially no cost in performance. Behaviors that vanilla lost entirely come back on both four-behavior tasks, and the humanoid goes from always using one hand to an even **50:50** split.

Tracking behavior frequencies over training shows where the collapse comes from. Under vanilla training, the dominant behavior's share climbs steadily toward 1, and on both four-behavior tasks one behavior's band narrows to zero. Collapse builds up gradually as the denoiser trains; it is not there from the start. Once assignment is switched on (dashed lines), the Immiscible curves stop drifting and all four bands stay open.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/modality_training.png" alt="Training curves: dominant-behavior share for three two-behavior tasks, and stacked four-behavior composition for Place Shoe and Rotate QR Code, for vanilla and Immiscible policies" width="100%" loading="lazy">
<br><i><b>Behavior frequencies over training epochs.</b> Top: share of rollouts using the dominant behavior on the two-behavior tasks (0.5 is perfectly balanced; shading is standard error). Bottom: share of each behavior on the four-behavior tasks. Dashed lines mark when assignment is switched on.</i>
</p>

## What it costs, and what remains

Bringing a behavior back is not the same as making it reliable. On the two-behavior simulated tasks, success is essentially unchanged. Where vanilla had dropped a behavior entirely, though, the recovered behavior is the weak spot: it succeeds 85.71% of the time on Place Shoe and only 40.00% on Rotate QR Code, while the behaviors both policies produce stay about as reliable as before. This is the main reason overall success falls from 100% to 93.33% on Place Shoe and from 86.67% to 73.33% on Rotate QR Code. On the humanoid, success moves from 75% to 60% on Fruit-to-Plate and from 100% to 90% on Can-to-Bin.

The recovered behaviors are ones the vanilla policy had already discarded, and at the evaluated checkpoint they are still being learned. We think the trade-off is reasonable: the cost buys back options that vanilla training silently removes, and a policy that still knows a second way to act has somewhere to go when the first one is blocked. Making recovered behaviors as reliable as the dominant ones is the main open problem we see.

## Takeaways

- **Diffusion policies can lose behaviors they were shown**, even with balanced data and exact within-batch symmetry. Low-dimensional, clustered action spaces make this much worse than in image generation.
- **The culprit is unstructured action-noise pairing**, which mixes the denoising paths of different behaviors and leaves the learned denoiser insensitive to the noise that should select among them.
- **Pairing actions with nearby noise fixes much of it.** Batch-wise Hungarian assignment is label-free, training-only and drop-in. Across seven simulated and real tasks, it preserves or restores behaviors that vanilla training suppresses.

More broadly, we think how data is coupled to noise is an underused design knob in diffusion-based robot learning. It is cheap to change, invisible at deployment, and it shapes which behaviors a policy keeps. The [code](https://github.com/immiscible-diffusion-policy/immiscible-diffusion-policy) works with both Diffusion Policy and 3D Diffusion Policy, so try it on your own tasks.

## References

<ol class="idp-refs">
<li id="idp-ref-1">Corey Lynch et al. <a href="https://arxiv.org/abs/1903.01973">Learning Latent Plans from Play</a>. Proc. CoRL, 2020.</li>
<li id="idp-ref-2">Tony Z. Zhao et al. <a href="https://arxiv.org/abs/2304.13705">Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware</a>. Proc. RSS, 2023.</li>
<li id="idp-ref-3">Pete Florence et al. <a href="https://arxiv.org/abs/2109.00137">Implicit Behavioral Cloning</a>. Proc. CoRL, 2022.</li>
<li id="idp-ref-4">Nur Muhammad Mahi Shafiullah et al. <a href="https://arxiv.org/abs/2206.11251">Behavior Transformers: Cloning k Modes with One Stone</a>. Proc. NeurIPS, 2022.</li>
<li id="idp-ref-5">Seungjae Lee et al. <a href="https://arxiv.org/abs/2403.03181">Behavior Generation with Latent Actions</a>. Proc. ICML, 2024.</li>
<li id="idp-ref-6">Cheng Chi et al. <a href="https://arxiv.org/abs/2303.04137">Diffusion Policy: Visuomotor Policy Learning via Action Diffusion</a>. Proc. RSS, 2023.</li>
<li id="idp-ref-7">Yanjie Ze et al. <a href="https://arxiv.org/abs/2403.03954">3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations</a>. Proc. RSS, 2024.</li>
<li id="idp-ref-8">Aaditya Prasad et al. <a href="https://arxiv.org/abs/2405.07503">Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation</a>. Proc. RSS, 2024.</li>
<li id="idp-ref-9">Krishan Rana et al. <a href="https://arxiv.org/abs/2502.12371">IMLE Policy: Fast and Sample Efficient Visuomotor Policy Learning via Implicit Maximum Likelihood Estimation</a>. Proc. RSS, 2025.</li>
<li id="idp-ref-10">Zechu Li et al. <a href="https://arxiv.org/abs/2406.00681">Learning Multimodal Behaviors from Scratch with Diffusion Policy Gradient</a>. Proc. NeurIPS, 2024.</li>
<li id="idp-ref-11">Alexander Tong et al. <a href="https://arxiv.org/abs/2302.00482">Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport</a>. TMLR, 2024.</li>
<li id="idp-ref-12">Aram-Alexandre Pooladian et al. <a href="https://arxiv.org/abs/2304.14772">Multisample Flow Matching: Straightening Flows with Minibatch Couplings</a>. Proc. ICML, 2023.</li>
<li id="idp-ref-13">Yiheng Li et al. <a href="https://arxiv.org/abs/2406.12303">Immiscible Diffusion: Accelerating Diffusion Training with Noise Assignment</a>. Proc. NeurIPS, 2024.</li>
<li id="idp-ref-14">Yiheng Li et al. <a href="https://arxiv.org/abs/2505.18521">Improved Immiscible Diffusion: Accelerate Diffusion Training by Reducing Its Miscibility</a>. Proc. ECCV, 2026.</li>
<li id="idp-ref-15">Tero Karras et al. <a href="https://arxiv.org/abs/2206.00364">Elucidating the Design Space of Diffusion-Based Generative Models</a>. Proc. NeurIPS, 2022.</li>
<li id="idp-ref-16">Sumukh K. Aithal et al. <a href="https://arxiv.org/abs/2406.09358">Understanding Hallucinations in Diffusion Models through Mode Interpolation</a>. Proc. NeurIPS, 2024.</li>
<li id="idp-ref-17">Cecilia Summers, Michael J. Dinneen. <a href="https://arxiv.org/abs/2103.04514">Nondeterminism and Instability in Neural Network Optimization</a>. Proc. ICML, 2021.</li>
<li id="idp-ref-18">Gabriel Raya, Luca Ambrogioni. <a href="https://arxiv.org/abs/2305.19693">Spontaneous Symmetry Breaking in Generative Diffusion Models</a>. Proc. NeurIPS, 2023.</li>
<li id="idp-ref-19">Tianxing Chen et al. <a href="https://arxiv.org/abs/2506.18088">RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation</a>. CoRR, 2025.</li>
</ol>

## Citation

```bibtex
@article{zhang2026immiscible,
  title={Immiscible Diffusion Policy: Preserving Multimodal Robot Actions
         through Label-Free Noise Assignment},
  author={Zhang, Xiao and Chen, Yuxin and Liang, Zhixuan and Zhan, Guojian
          and Li, Chenran and Xu, Chenfeng and Tomizuka, Masayoshi and Li, Yiheng},
  journal={arXiv preprint arXiv:2610.09369},
  year={2026}
}
```
