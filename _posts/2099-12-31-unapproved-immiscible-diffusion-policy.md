---
layout: post
slug: immiscible-diffusion-policy
permalink: /drafts/immiscible-diffusion-policy/
title: "Immiscible Diffusion Policy: Keeping Every Way to Act"
date: 2099-12-31 09:00:00 -0800
published: false
visible: true
display_date: "unpublished"
draft_label: "unpublished"
# Add approval_label: "approved" only after editorial approval.
author_short: "Xiao Zhang, Yuxin Chen, Zhixuan Liang, et al."
# TODO(authors): add verified profile links (<a href="...">Name</a>) for each author before submission.
author: 'Xiao Zhang<sup class="author-affiliation-mark">1,*</sup>, Yuxin Chen<sup class="author-affiliation-mark">1,*</sup>, Zhixuan Liang<sup class="author-affiliation-mark">2,*</sup>, Guojian Zhan<sup class="author-affiliation-mark">1</sup>, Chenran Li<sup class="author-affiliation-mark">1</sup>, Chenfeng Xu<sup class="author-affiliation-mark">3</sup>, Masayoshi Tomizuka<sup class="author-affiliation-mark">1</sup> and Yiheng Li<sup class="author-affiliation-mark">1</sup>'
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

A robot can usually finish a task in more than one way. It can push an object clockwise or counterclockwise, pick it up with its left hand or its right, or set it down in either of two valid orientations. Diffusion policies are widely believed to keep all of these options: every fresh sample of Gaussian noise should, in principle, be able to turn into a different behavior. We found that this belief often fails. Even when we train on perfectly balanced demonstrations, diffusion policies routinely **collapse onto a single behavior**. In this post, we explain why this happens and introduce [**Immiscible Diffusion Policy**]({{ page.based_on.url }}), a one-line change to how training pairs actions with noise that keeps every demonstrated behavior alive, with no modality labels and no change to the policy or its inference.

<!--more-->

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/pusht_vanilla_collapse.gif" alt="Ten Push-T rollouts from a fixed starting state: the vanilla diffusion policy pushes the T in the same direction every time" width="100%" loading="lazy">
<br><i><b>Ten tries, one behavior.</b> A vanilla Diffusion Policy is sampled ten times from the same Push-T state, where rotating the T either clockwise or counterclockwise reaches the goal. Every sample picks the same direction.</i>
</p>

This post discusses work done with Yuxin Chen, Zhixuan Liang (equal contribution), Guojian Zhan, Chenran Li, Chenfeng Xu, Masayoshi Tomizuka and Yiheng Li.

## Why we want more than one way to act

Why should a robot keep alternatives it does not need right now? Because robot training data never covers every situation it will meet. An obstacle might block one pushing direction but leave the other open. A cluttered table might make one arm's reach infeasible while the other arm is free. A policy that keeps all of the behaviors it was shown can fall back to a viable one. A policy that has collapsed onto the now-infeasible behavior simply fails, even though it saw a working alternative during training.

Many existing methods do preserve multiple behaviors, but they usually pay for it: they need mode labels, a predefined set of modes, a latent variable, a discretized action space, or a modified inference procedure. These requirements are hard to meet when behaviors are continuous, numerous or unknown in advance. We wanted something that works with the diffusion policies people already use, without telling the model how many behaviors exist or what they are.

## Balanced data is not enough

Push-T is the cleanest place to see the problem. When the T-shaped block starts rotated 180° from its target, rotating it clockwise and counterclockwise are equally good solutions. We trained Diffusion Policy on demonstrations that cover both directions in balanced proportions. To remove any doubt about data imbalance, we went further and **enforced exact symmetry inside every training batch**: every demonstration is paired with its mirror image in the same mini-batch.

It did not help. Across 10 independent training seeds, vanilla policies sent on average **97.6%** of their rollouts in a single direction, and 8 of the 10 policies produced only one direction across all 50 evaluation rollouts. Different seeds preferred different directions, so the collapse does not come from some geometric preference for one side. It comes from training.

Is this an unavoidable property of diffusion sampling? No. We built an *analytical* denoiser directly from the expert action chunks, following Karras et al., and ran it with the exact same finite-step sampler. It produced both directions at a roughly balanced ratio. Starting from the same 256 noise samples, its outputs landed near 174 distinct expert action chunks spread over both modalities, while the trained vanilla denoisers covered only 2.6 on average. The sampler can represent both behaviors. The *learned* denoiser loses one.

## What goes wrong: miscible diffusion paths

In standard diffusion training, every action chunk is paired with an independently drawn noise sample. Nothing links a particular region of noise to a particular kind of action. In image generation this is mostly harmless, because images live in a huge, sparse space. Robot actions are different. They are low-dimensional, and chunks from different behaviors sit close together. Once you add noise, a "clockwise" chunk and a "counterclockwise" chunk can look almost identical.

When similar noisy inputs come from conflicting targets, the loss-minimizing prediction is their **average**, which is neither behavior. An ideal denoiser can still split that averaged response into two branches as the noise is removed, but a learned network has to discover that split from finite data with no help from the noise. Following the original [Immiscible Diffusion](https://arxiv.org/abs/2406.12303) work, we call this mixing and crossing of diffusion paths *miscibility*: like two liquids stirred together, the paths toward different behaviors blend. If the split is learned too weakly, tiny asymmetries from optimization tip the network toward one branch, and closed-loop execution amplifies the bias.

We can measure this directly. Moving the noisy input along the line between the two modalities, at the noise level where they begin to separate, the analytical denoiser's prediction changes by **4.29**. The vanilla denoiser's prediction changes by only **0.24**, about **5.6%** of the analytical response. The learned policy has gone almost blind to exactly the noise variation that should decide which way to push.

## Immiscible Diffusion Policy

If the problem is that noise carries no information about which behavior it should become, the fix is to give it some. We adapt **Immiscible Diffusion**, originally proposed to speed up image diffusion training, to robot policies. Within each mini-batch, instead of pairing action chunks with noise at random, we **assign** each chunk to a nearby noise sample:

1. **Sample noise.** Draw one Gaussian noise sample per action chunk in the batch, exactly as usual.
2. **Match one to one.** Flatten each action chunk, standardize it with batch statistics, and use the Hungarian algorithm to find the one-to-one pairing that minimizes the total action-to-noise distance:

   $$\pi^* = \arg\min_{\pi \in S_B} \sum_{i=1}^{B} \big\| \tilde{a}_i - \epsilon_{\pi(i)} \big\|_2 .$$

3. **Train as usual.** Use the reassigned noise $\epsilon_{\pi^*(i)}$ in the ordinary diffusion loss.

That is the whole method. Hungarian matching only *permutes* noise that was already drawn, so the noise distribution the model sees is unchanged. The policy architecture, loss, noise schedule, sampler and number of denoising steps stay exactly the same, and there are no extra demonstrations, labels or gradient steps. At test time you sample noise and denoise just as before. In practice we start with a short vanilla warm-up and switch on assignment once the policy is reasonably competent but before collapse has set in. We return to this choice below.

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

We tested seven tasks: Push-T, four bimanual [RoboTwin 2.0](https://arxiv.org/abs/2506.18088) tasks (Stack Blocks, Place Bread, Place Shoe and Rotate QR Code), and two real-world tasks on a Unitree G1 humanoid (Fruit-to-Plate and Can-to-Bin). Observations range from low-dimensional state to RGB images and point clouds, and we used both Diffusion Policy and 3D Diffusion Policy as base models. Each task has two or four equally valid behaviors, defined by pushing direction, which arm acts, placement orientation or rotation direction. Vanilla and Immiscible policies use identical data, architectures, mini-batches and samplers. The only difference is how actions are paired with noise.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/simulation_tasks.png" alt="Five simulated tasks: Push-T, Stack Blocks, Place Bread, Place Shoe and Rotate QR Code" width="100%" loading="lazy">
<br><i><b>Simulated tasks.</b> From left to right: Push-T, Stack Blocks, Place Bread, Place Shoe and Rotate QR Code.</i>
</p>

**Collapse is everywhere.** Vanilla Diffusion Policy collapsed on all seven tasks. On the three simulated two-behavior tasks, the less-used behavior got only 2.40% (Push-T), 3.33% (Stack Blocks) and 4.44% (Place Bread) of rollouts. On the two four-behavior tasks, one demonstrated behavior **never appeared at all**. On both humanoid tasks, every rollout used the same hand.

**Immiscible Diffusion Policy brings the other behaviors back.** The less-used behavior rises to 35.00%, 20.00% and 33.33% on the three two-behavior tasks, a **6.0× to 14.6×** increase. On Place Shoe, the four-behavior distribution moves from (37.8, 37.8, 24.4, **0.0**)% to (24.9, 29.7, 29.4, **16.0**)%, and on Rotate QR Code from (57.8, 35.6, 6.7, **0.0**)% to (44.4, 17.8, 26.7, **11.1**)%. In both cases the behavior that vanilla lost entirely is recovered. On the humanoid, the split between hands goes from 100:0 to an even **50:50** on both tasks.

<table>
<thead>
<tr><th>Task</th><th>Policy</th><th>Less-used behavior (%)</th><th>Task metric (%)</th></tr>
</thead>
<tbody>
<tr><td rowspan="2">Push-T</td><td>Vanilla</td><td>2.40 ± 1.62</td><td>95.16 ± 0.30 (coverage)</td></tr>
<tr><td>Immiscible</td><td><b>35.00 ± 7.64</b></td><td>95.39 ± 0.10 (coverage)</td></tr>
<tr><td rowspan="2">Stack Blocks</td><td>Vanilla</td><td>3.33 ± 2.72</td><td>96.67 ± 2.72</td></tr>
<tr><td>Immiscible</td><td><b>20.00 ± 0.00</b></td><td>96.67 ± 2.72</td></tr>
<tr><td rowspan="2">Place Bread</td><td>Vanilla</td><td>4.44 ± 3.63</td><td>100.00 ± 0.00</td></tr>
<tr><td>Immiscible</td><td><b>33.33 ± 8.31</b></td><td>97.78 ± 1.81</td></tr>
<tr><td rowspan="2">G1 Fruit-to-Plate</td><td>Vanilla</td><td>0</td><td>75</td></tr>
<tr><td>Immiscible</td><td><b>50</b></td><td>60</td></tr>
<tr><td rowspan="2">G1 Can-to-Bin</td><td>Vanilla</td><td>0</td><td>100</td></tr>
<tr><td>Immiscible</td><td><b>50</b></td><td>90</td></tr>
</tbody>
</table>
<p style="text-align:center;"><i><b>Two-behavior tasks.</b> Share of rollouts using the less-frequent behavior (balanced = 50%) and task performance. Simulated results are mean ± standard error over 10 (Push-T) or 3 seeds. Humanoid results are from one seed. Push-T reports coverage; all other tasks report success rate.</i></p>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/fruit.gif" alt="Unitree G1 humanoid placing a banana on a plate" width="49%" loading="lazy">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/can.gif" alt="Unitree G1 humanoid dropping a soda can into a small trash bin" width="49%" loading="lazy">
<br><i><b>Both hands, on a real humanoid.</b> Fruit-to-Plate (left) and Can-to-Bin (right) on a Unitree G1. Either arm is a valid solution. The vanilla policy always uses the same one, while Immiscible Diffusion Policy uses each arm in half of its rollouts.</i>
</p>

**Watching collapse happen.** Tracking behavior frequencies during training makes the difference vivid. Vanilla policies drift steadily toward a single behavior, or a subset of behaviors, as training goes on. Once assignment is switched on, Immiscible policies stay balanced, and all four bands on the four-behavior tasks remain open.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/modality_training.png" alt="Training curves: dominant-behavior share for three two-behavior tasks, and stacked four-behavior composition for Place Shoe and Rotate QR Code, for vanilla and Immiscible policies" width="100%" loading="lazy">
<br><i><b>Behavior frequencies over training.</b> Top: share of rollouts using the dominant behavior (0.5 is perfectly balanced; shading is standard error). Bottom: share of each of the four behaviors. Dashed lines mark when assignment is switched on. Under vanilla training, one band shrinks to zero.</i>
</p>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/immiscible-diffusion-policy/shoe.gif" alt="Bimanual robot placing a shoe in simulation" width="70%" loading="lazy">
<br><i><b>Place Shoe.</b> One of the two four-behavior RoboTwin 2.0 tasks, where each arm can place the shoe in either of two valid orientations.</i>
</p>

## What it costs, and what remains

On the two-behavior simulated tasks, task performance is essentially unchanged: Push-T coverage goes from 95.16% to 95.39%, Stack Blocks stays at 96.67%, and Place Bread moves from 100.00% to 97.78%. The cost is clearer elsewhere. On the four-behavior tasks, overall success drops from 100.00% to 93.33% on Place Shoe and from 86.67% to 73.33% on Rotate QR Code. On the humanoid, it drops from 75% to 60% on Fruit-to-Plate and from 100% to 90% on Can-to-Bin.

Looking at success per behavior shows where the drop comes from. On the behaviors both policies produce, Immiscible's success is largely comparable to vanilla. The newly recovered behavior is the weak spot: 85.71% success on Place Shoe and only 40.00% on Rotate QR Code. These are behaviors the vanilla policy had already discarded, and at the evaluated checkpoint they are still being learned. Making recovered behaviors as reliable as the dominant ones is the main open problem we see.

Timing matters too. On Push-T, switching assignment on from the very first epoch gives similar balance but lowers coverage by 5.13 points under the same training budget, while waiting until epoch 100 raises the dominant-behavior share by 12.31 points. Our rule of thumb, used unchanged across all tasks, is to switch on assignment at the first checkpoint where the task metric reaches 60%, as long as every demonstrated behavior still appears in rollouts.

## Takeaways

- **Diffusion policies can lose behaviors they were shown**, even with balanced data and exact within-batch symmetry. Low-dimensional, clustered action spaces make this much worse than in image generation.
- **The culprit is unstructured action-noise pairing**, which mixes the denoising paths of different behaviors and leaves the learned denoiser insensitive to the noise that should select among them.
- **Pairing actions with nearby noise fixes much of it.** Batch-wise Hungarian assignment is label-free, training-only and drop-in. Across seven simulated and real tasks, it preserves or restores behaviors that vanilla training suppresses.

More broadly, we think how data is coupled to noise is an underused design knob in diffusion-based robot learning. It is cheap to change, invisible at deployment, and it shapes which behaviors a policy keeps. The [code](https://github.com/immiscible-diffusion-policy/immiscible-diffusion-policy) works with both Diffusion Policy and 3D Diffusion Policy, so try it on your own tasks.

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
