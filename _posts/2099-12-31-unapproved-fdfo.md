---
slug: fdfo
permalink: /2026/12/18/fdfo/
published: false
display_date: "unpublished"
draft_label: "unpublished"
approval_label: "approved"
layout:             post
title:              "Finite Difference Flow Optimization: RL Post-Training for Flow-Based Image Generators"
date:               2026-12-18  9:00:00
author_short:             <a href="https://mcallisterdavid.com/">David McAllister</a>, <a href="https://people.csail.mit.edu/miika/">Miika Aittala</a>, <a href="https://research.nvidia.com/person/tero-karras">Tero Karras</a>, <a href="https://research.nvidia.com/person/janne-hellsten">Janne Hellsten</a>, <a href="https://people.eecs.berkeley.edu/~kanazawa/">Angjoo Kanazawa</a>, <a href="https://users.aalto.fi/~ailat1/">Timo Aila</a> and <a href="https://users.aalto.fi/~laines9/">Samuli Laine</a>
author:             <a href="https://mcallisterdavid.com/">David McAllister</a><sup class="author-affiliation-mark">1</sup>, <a href="https://people.csail.mit.edu/miika/">Miika Aittala</a><sup class="author-affiliation-mark">2</sup>, <a href="https://research.nvidia.com/person/tero-karras">Tero Karras</a><sup class="author-affiliation-mark">2</sup>, <a href="https://research.nvidia.com/person/janne-hellsten">Janne Hellsten</a><sup class="author-affiliation-mark">2</sup>, <a href="https://people.eecs.berkeley.edu/~kanazawa/">Angjoo Kanazawa</a><sup class="author-affiliation-mark">1</sup>, <a href="https://users.aalto.fi/~ailat1/">Timo Aila</a><sup class="author-affiliation-mark">2</sup> and <a href="https://users.aalto.fi/~laines9/">Samuli Laine</a><sup class="author-affiliation-mark">2</sup>
affiliation_list:
  - id: "1"
    name: "UC Berkeley"
  - id: "2"
    name: "NVIDIA"
affiliation_source: https://arxiv.org/pdf/2603.12893v2
img:                https://bair.berkeley.edu/static/blog/fdfo/card.jpg
excerpt_separator:  <!--more-->
originally_at:
  name:             "David McAllister's blog"
  url:              "https://mcallisterdavid.com/fdfo-blog/"
links:
  - label: Paper
    url: "https://arxiv.org/abs/2603.12893"
  - label: Code
    url: "https://github.com/NVlabs/finite-difference-flow-optimization"
based_on:
  title:            "Finite Difference Flow Optimization for RL Post-Training of Text-to-Image Models"
  authors:          "David McAllister, Miika Aittala, Tero Karras, Janne Hellsten, Angjoo Kanazawa, Timo Aila and Samuli Laine"
  url:              "https://arxiv.org/abs/2603.12893"
visible:            True
show_comments:      False
---

<!-- twitter -->
<meta name="twitter:title" content="Finite Difference Flow Optimization: RL Post-Training for Flow-Based Image Generators">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/fdfo/card.jpg">

<meta name="keywords" content="reinforcement learning, flow matching, diffusion models, image generation, post-training, human preferences">
<meta name="description" content="FDFO is an online RL algorithm for post-training flow-based image generators. It samples paired trajectories and pulls the flow velocity toward the more favorable image.">
<meta name="author" content="David McAllister, Miika Aittala, Tero Karras, Janne Hellsten, Angjoo Kanazawa, Timo Aila, Samuli Laine">

<style>
/* Figures of this post. Captions use the blog's caption format. */
.fdfo-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 8px 0 0; }
.fdfo-pairs { display: grid; gap: 20px; margin: 18px 0 0; }
.fdfo-frame { position: relative; }
.fdfo-frame img, .fdfo-grid4 img { display: block; width: 100%; aspect-ratio: 1 / 1; object-fit: cover; margin: 0; }
.fdfo-grid4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0; margin: 20px 0 0; }
.fdfo-plot { display: block; width: 100%; height: auto; border: 0; aspect-ratio: 100 / 42; touch-action: manipulation; }
.fdfo-plot--square { aspect-ratio: 100 / 70; }
.fdfo-plot--pipeline { aspect-ratio: 100 / 20; }
.fdfo-cfg { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 20px 0 0; }
.fdfo-row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 4px; }
.fdfo-row3 img { display: block; width: 100%; border-radius: 4px; margin: 0; }
.fdfo-videos { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 24px 0 0; }
.fdfo-videos video { display: block; width: 100%; height: auto; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 10px; background: #000; }
.fdfo-label { margin-top: 6px; font-family: var(--bm-caption, serif); font-size: 13px; line-height: 1.35; text-align: center; color: #666; }
.fdfo-shot { float: right; width: 46%; margin: 6px 0 16px 24px; }
.fdfo-shot img { display: block; width: 100%; border-radius: 10px; margin: 0; }
.fdfo-algorithm { border: 2px solid #333; border-radius: 8px; padding: 16px 24px; margin: 24px auto; max-width: 600px; background: rgba(0,0,0,0.02); }
.fdfo-algorithm-title { margin: 0 0 12px; font-weight: bold; font-size: 20px; }
.fdfo-algorithm ol { margin: 0; padding-left: 20px; line-height: 1.7; }
.fdfo-details { border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; padding: 0 16px; margin: 24px 0; background: rgba(0,0,0,0.015); }
.fdfo-details summary { padding: 12px 0; cursor: pointer; font-size: 1.5rem; font-weight: 700; }
.fdfo-refs { font-size: 0.9em; }
@media (max-width: 640px) {
  .fdfo-plot { aspect-ratio: 100 / 70; }
  .fdfo-plot--square { aspect-ratio: 100 / 110; }
  .fdfo-plot--pipeline { aspect-ratio: 100 / 20; }
  .fdfo-grid4, .fdfo-videos { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fdfo-cfg { grid-template-columns: 1fr; }
  .fdfo-shot { float: none; width: 100%; margin: 16px 0; }
}
</style>

<div class="fdfo-pair">
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/cat_before.png" alt="Before training: Cat floating inside the international space station"><div class="fdfo-label">Epoch 0</div></div>
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/cat_after.png" alt="After training: Cat floating inside the international space station"><div class="fdfo-label">Epoch 50</div></div>
</div>
<p class="fdfo-fig-cap">Results from before and after our human preference RL post-training. No CFG is used in either image.</p>

We set out to find a simple, grounded RL post-training method for diffusion image generators. We made a few observations about the structure of diffusion flows that lead to Finite Difference Flow Optimization (FDFO), a new online RL algorithm that reduces variance in the model updates by sampling paired trajectories and pulling the flow velocity in the direction of the more favorable image. In our experiments, FDFO converges faster, reaches higher rewards, and produces fewer artifacts than current solutions.

<!--more-->

Diffusion models fit the distribution of their training data conservatively. This means they assign non-zero likelihood to images that are near the data manifold but not on it, resulting in a distribution that envelops the natural image manifold but produces many low-quality samples<sup>[<a href="#fdfo-ref-1">1</a>]</sup>. This sort of smoothing isn’t entirely bad, since it allows the model to generate unseen generalizations of training images, but it also produces the washed-out, artifacted outputs you get from a base model.

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--short" src="https://bair.berkeley.edu/static/blog/fdfo/plots/fdfo_distribution_comparison.html" title="Interactive plot: the true data distribution next to the distribution a diffusion model learns" loading="lazy" scrolling="no"></iframe>
</p>
<p class="fdfo-fig-cap">Left: the true data distribution (a fractal tree). Right: the conservatively fit distribution learned by a diffusion model, which assigns non-zero density to regions near but not on the data manifold.</p>

<div class="fdfo-grid4">
<img src="https://bair.berkeley.edu/static/blog/fdfo/nocfg_bird.png" alt="Base model sample without CFG: bird sitting in the rim of a tire">
<img src="https://bair.berkeley.edu/static/blog/fdfo/nocfg_coyote.png" alt="Base model sample without CFG: retired Wile E. Coyote having fun">
<img src="https://bair.berkeley.edu/static/blog/fdfo/nocfg_chick.png" alt="Base model sample without CFG: fluffy chick in an antique coffee cup">
<img src="https://bair.berkeley.edu/static/blog/fdfo/nocfg_giraffes.png" alt="Base model sample without CFG: group of giraffes standing around each other">
</div>
<p class="fdfo-fig-cap">Samples from Stable Diffusion 3.5 Medium without CFG or post-training.</p>

This motivates the use of methods to sharpen the distribution. The dominant approach is classifier-free guidance (CFG)<sup>[<a href="#fdfo-ref-2">2</a>]</sup> that concentrates mass toward higher-density modes at inference time. This gives you a knob to trade diversity for sample quality. But it’s a crude band-aid: you can adjust its strength but not the style or quality it imparts on the images, typically it results in an over-saturated look. RL-based post-training is an appealing alternative that produces the same useful tradeoff while steering the model toward reward-specified behavior.

## Why Apply RL to Image Generation?

In LLMs, RL post-training is a standard tool today. Pretraining produces a model with broad coverage but a loose, unfocused output distribution. Post-training techniques like RLHF<sup>[<a href="#fdfo-ref-3">3</a>]</sup> and RLVR<sup>[<a href="#fdfo-ref-4">4</a>]</sup> then tighten that distribution onto useful outputs, which has driven major wins in alignment and reasoning. In image generation, CFG analogously concentrates mass from a pretrained distribution into desirable regions. Because of CFG’s dominance, RL adoption in image generation has been slower than in language models. However, RL has recently been gaining popularity<sup>[<a href="#fdfo-ref-5">5</a>, <a href="#fdfo-ref-6">6</a>]</sup> since it can be steered with arbitrary rewards from learned models or human preferences.

It isn’t obvious how to apply RL to diffusion and flow models. Standard RL machinery was built for domains where model likelihoods are easily accessible, but these are notoriously difficult to estimate in continuous flows. Most existing approaches work around this by forcing the flow into a Markov decision process (MDP) framework with ungrounded proxy likelihoods. A natural question is whether we can ascend the reward gradient, the stated goal of policy gradient methods, in a more flow-native way.

Previously, I (David) worked on applying policy gradients to flow matching for continuous control with FPO<sup>[<a href="#fdfo-ref-7">7</a>]</sup>, and for this project I joined the NVIDIA Helsinki team, which has recently focused on analyzing and improving the pretraining recipe for diffusion image generators (EDM<sup>[<a href="#fdfo-ref-8">8</a>]</sup>, EDM2<sup>[<a href="#fdfo-ref-9">9</a>]</sup>). FDFO is a simple first step toward an improved recipe for RL post-training of image generators.

## Setup: Image Generator Post-Training

To introduce our method, let’s establish the pieces of our post-training loop. A flow matching<sup>[<a href="#fdfo-ref-10">10</a>]</sup> model generates images by starting from random noise and taking a sequence of denoising steps to arrive at a clean image. Suppose we have a reward model, say, a vision-language model (VLM) that we ask `Does this image match the caption [CAPTION]? Answer Yes or No.` We can then use the likelihood of the ‘Yes’ token as a scalar reward. Our goal is to update the flow model so that it produces images that score higher under this reward (i.e., match the caption). By optimizing this reward, we’re pushing the model’s output distribution to concentrate on images that match the prompt, which is exactly the kind of distribution sharpening we’re hoping to get from post-training. This is natural to formulate as an RL problem.

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--pipeline" src="https://bair.berkeley.edu/static/blog/fdfo/plots/fdfo_pipeline.html" title="Diagram of one post-training epoch" loading="lazy" scrolling="no"></iframe>
</p>
<p class="fdfo-fig-cap">A post-training epoch. Prompt and noise are sampled, the current flow model generates an image, a reward function scores it, and FDFO updates the model.</p>

<details class="fdfo-details" markdown="1">
<summary>Background: The Denoising MDP</summary>

Currently, the most popular algorithm for RL post-training image generators is the denoising Markov decision process (MDP). Introduced in DDPO<sup>[<a href="#fdfo-ref-11">11</a>]</sup> and adopted by Flow-GRPO<sup>[<a href="#fdfo-ref-12">12</a>]</sup> and DanceGRPO<sup>[<a href="#fdfo-ref-13">13</a>]</sup>, it casts the multi-step sampling process as an MDP, where each denoising step is a separate action. While sampling images (rollouts), stochastic noise is injected at each step. If the corresponding image scores well, the random perturbations along that trajectory are reinforced. This means pulling the flow toward the perturbations if the image received high reward and away if it received low reward.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/fdfo/mdp_vs_fdfo.png" alt="Comparison of Flow-GRPO (MDP approach) and FDFO (our method)" width="100%">
</p>
<p class="fdfo-fig-cap">Illustration of differences between denoising MDPs (DDPO, Flow-GRPO) and our method. Our method provides consistent reward-ascending updates across the sampling chain. See the paper for more details.</p>

Standard policy gradient methods like PPO<sup>[<a href="#fdfo-ref-14">14</a>]</sup> require likelihoods for each action. In a flow model, the velocity at each step is continuous, and computing its exact likelihood under the flow is infeasibly expensive. The denoising MDP recasts each step’s perturbation as a sample from a Gaussian, which provides a proxy likelihood for PPO. This is simple, but it doesn’t reflect how likelihoods actually evolve under the flow (e.g., how the flow expands and contracts volume locally).

Credit assignment is also challenging under this formulation. When a trajectory leads to high reward, each perturbation along it gets reinforced, even though most were irrelevant to increasing reward. Much of the update is noise that pushes the flow in reward-neutral directions.

We decided to build an algorithm outside the denoising MDP framework and started by just looking for the most direct way to push a flow model’s outputs toward higher reward.

</details>

## The Direct Approach

For now, let’s assume the reward is differentiable (we’ll relax this later). Then, we can backpropagate through the VLM to get a gradient in image space. This represents the direction to shift the output image to produce greater reward. Flow models generate images through multiple denoising steps, each with its own predicted velocity, so we need to translate our image-space gradient into update directions for every velocity prediction along the sampling chain. The obvious way to do this is to backpropagate through the chain itself.

It’s worth analyzing what the backpropagation is doing mechanically. Each step’s Jacobian transforms the gradient one step backward through the chain. Composing all of them brings the image-space gradient all the way up to the initial noise.

The plot below shows this for a 2D flow, where we can visualize how different gradient directions transform along the chain. We sample an initial noise $x_0$ and transport it to the data distribution (in this case, a fractal distribution) by integrating the flow step-by-step. A reward gradient (computed through a differentiable reward) is defined at the data sample and then carried up the sampling chain by multiplying by each step’s Jacobian.

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--square" src="https://bair.berkeley.edu/static/blog/fdfo/plots/jacobian_flow_soft.html" title="Interactive plot: a reward gradient carried up the sampling chain of a 2D flow" loading="lazy" scrolling="no"></iframe>
</p>

Existing methods<sup>[<a href="#fdfo-ref-15">15</a>, <a href="#fdfo-ref-16">16</a>, <a href="#fdfo-ref-17">17</a>]</sup> have explored and refined variants of this for finetuning flow models, but problems remain. The gradient has to traverse up each denoising step via the chain rule. Each step’s Jacobian stretches, squeezes and rotates the gradient in poorly controlled ways. By the time it reaches early steps, high frequencies are suppressed exponentially and some axes have exploded while others have vanished. Many of these effects cannot be seen in a 2D toy figure but make the optimization extremely difficult on real image generators. Also, this assumes access to a differentiable reward model, which is a subset of the general RL case. In practice, this rules out rewards extracted from the real world, including human feedback.

The chain of Jacobians is useful despite its flaws, since it gives us update directions for the velocity at every step, which we can train into the model. We propose a simple approximation that produces these per-step updates while avoiding the gradient problems, based on the following observations about the geometry of the optimization and underlying flow:

1. <b>An update doesn’t have to exactly match the gradient to be useful.</b> More precisely, a valid ascent direction is any direction at an angle of less than 90° from the true gradient, i.e., it lies in the same half-space. These ascent directions will still locally improve the reward, albeit less than the steepest direction. In fact, it’s a standard practice to update along directions that deviate from the true gradient even when it’s available. Adam rescales the gradient per-coordinate, while Muon rebalances its principal components. Both lead to better optimization properties than naive SGD.

2. <b>Flow matching models are tuned to produce flows with minimal curvature,</b> since those require fewer steps at inference time. This straightness property is useful for us. Intuitively, if the flow is straight, then a gradient computed on the final sample will be a valid ascent direction for intermediate steps along the trajectory. Mathematically, this corresponds to the Jacobian of the flow being positive semi-definite: it can stretch and scale, but it doesn’t rotate a gradient more than 90°. Optimal transport flows, the theoretical ideal, have exactly positive semi-definite Jacobians. While learned flows aren’t equivalent to optimal transport, it is still a reasonable approximate mental model.

## A Simple Alternative

This motivates a simple alternative: instead of backpropagating through the sampling chain, just copy the image-space gradient up to all earlier steps. The argument from the previous section suggests this is a valid direction at each step, as long as the flow isn’t too rotational. Here we show the backpropagated gradient next to a simple copy:

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--square" src="https://bair.berkeley.edu/static/blog/fdfo/plots/jacobian_flow_comparison.html" title="Interactive plot: the backpropagated gradient next to a copied gradient" loading="lazy" scrolling="no"></iframe>
</p>

Perhaps surprisingly, we find this works better than the exact backpropagated gradient. The copied gradient is biased, but it has dramatically better conditioning. It preserves the full frequency spectrum at every step, providing a clean image-aligned training signal, just like in pretraining. Our ablations confirm this. Using the true reward gradient applied uniformly to all steps (light brown in the figure below and row I in paper figure 8) performs comparably to our full method. However, backpropagating that gradient through the sampling trajectory (dark brown, row J figure 8) is significantly worse.

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--short" src="https://bair.berkeley.edu/static/blog/fdfo/plots/fdfo_ablation_gradient.html" title="Interactive plot: ablation of the gradient used for the update" loading="lazy" scrolling="no"></iframe>
</p>

## Extending to Non-Differentiable Rewards

Everything so far still requires a differentiable reward model to compute the image-space gradient. We want to make our method compatible with any scalar reward, including human feedback, external tools and black-box metrics, which is the general RL scenario.

So far, we’ve assumed that the reward is differentiable. To handle any scalar reward, we use a simple mechanism: generate a pair of images from the same starting noise but introduce stochasticity during sampling so that they diverge into two similar, counterfactual images.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/fdfo/image_pair.jpg" alt="Paired counterfactual images from shared noise" width="100%">
</p>
<p class="fdfo-fig-cap">A pair of counterfactual images generated from the same initial noise with slight stochasticity. The two images share overall composition but differ in their details. We can estimate a reward gradient direction by comparing them head-to-head.</p>

One image typically yields a higher reward than the other. The difference between the two images, weighted by their reward difference, gives us a direction that points from the worse image toward the better one. This is effectively a finite difference that tells us how reward varies along the direction the two images differ. We use this as our update direction and apply it uniformly across the flow, just as we did with the differentiable reward gradient. The paper analyzes this more rigorously, but the method itself is as simple as that.

<div class="fdfo-algorithm" id="fdfo-algorithm">
<p class="fdfo-algorithm-title">FDFO Algorithm</p>
<ol>
<li>Sample two images from the same initial noise with slight stochasticity.</li>
<li>Evaluate the reward for each image.</li>
<li>Multiply the image difference by the reward difference.</li>
<li>Update the model's velocity prediction toward this direction at each noise level.</li>
</ol>
</div>

## Highlighted Results

We tested FDFO by post-training Stable Diffusion 3.5<sup>[<a href="#fdfo-ref-18">18</a>]</sup> on three rewards: PickScore<sup>[<a href="#fdfo-ref-19">19</a>]</sup>, VLM alignment, and their combination. PickScore is the easiest to optimize and both methods do well. VLM alignment is a noticeably harder reward, however, and FDFO pulls ahead significantly. On VLM alignment and the combined reward, FDFO reaches reward levels that Flow-GRPO<sup>[<a href="#fdfo-ref-12">12</a>]</sup> is unable to attain.

<p style="text-align:center;">
<iframe class="fdfo-plot fdfo-plot--short" src="https://bair.berkeley.edu/static/blog/fdfo/plots/fdfo_convergence.html" title="Interactive plot: reward convergence of FDFO and Flow-GRPO" loading="lazy" scrolling="no"></iframe>
</p>
<p class="fdfo-fig-cap">Reward convergence curves (adapted from Fig. 2 in the paper). FDFO (blue) converges faster and to higher reward than Flow-GRPO (red) across all three reward types. Use the tabs to switch between Combined, PickScore-only, and VLM-only reward. Hover for exact values.</p>

The quality of training also differs. Flow-GRPO periodically produces grid-like artifacts during extended training which fade in and out but can be severe. We don’t observe these with our method, even after equally long training. Flow-GRPO also shows consistent style drift across prompts, which we attribute to its noisier updates causing random mutation in reward-irrelevant dimensions.

Before post-training, the base model’s output quality without CFG is poor. Enabling CFG dramatically improves alignment and quality, which is why it’s standard practice. After post-training with our method, the model produces high-quality, well-aligned images on its own, without CFG. Re-enabling CFG at that point mainly reduces diversity and introduces the characteristic high-contrast look, with debatable benefit. Interestingly, our method reaches similar reward levels regardless of CFG scale.

<div class="fdfo-cfg">
<div><div class="fdfo-row3"><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_a1.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_a2.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_a3.jpg" alt=""></div><div class="fdfo-label"><b>(a)</b> Original model, no CFG</div></div>
<div><div class="fdfo-row3"><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_b1.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_b2.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_b3.jpg" alt=""></div><div class="fdfo-label"><b>(b)</b> Original model, CFG enabled</div></div>
<div><div class="fdfo-row3"><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_c1.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_c2.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_c3.jpg" alt=""></div><div class="fdfo-label"><b>(c)</b> 80 epochs of post-training, no CFG</div></div>
<div><div class="fdfo-row3"><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_d1.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_d2.jpg" alt=""><img src="https://bair.berkeley.edu/static/blog/fdfo/cfg_d3.jpg" alt=""></div><div class="fdfo-label"><b>(d)</b> 80 epochs of post-training, CFG enabled</div></div>
</div>
<p class="fdfo-fig-cap">Prompt: <i>"A cat wearing ski goggles is exploring in the snow."</i> <b>(a)</b> Without CFG, the original model has high diversity but poor quality and alignment. <b>(b)</b> Enabling CFG flips those axes. <b>(c)</b> Our RL post-training achieves similar diversity and alignment with more detail. <b>(d)</b> Enabling CFG simplifies images and reduces diversity slightly.</p>

Independent metrics support these findings. OneIG-Bench<sup>[<a href="#fdfo-ref-20">20</a>]</sup> has its own prompt alignment metric, so it measures the same goal without being directly hackable by the RL. Here, the combined reward significantly outperforms PickScore alone, and FDFO outperforms Flow-GRPO under both. HPSv2<sup>[<a href="#fdfo-ref-21">21</a>]</sup> human preference scores tell a similar story, with the combined reward and FDFO coming out on top. Across all rewards, RL post-training consistently reduces output diversity, just as CFG does. Both are trading diversity for alignment and quality. The difference is that RL gives you full control over this tradeoff through reward design.

## Grad Student Reward Function

Everything so far has used VLM rewards, which tend to prefer a very “AI” look when you ask them to score images quality. We wanted to try something more interesting: human preferences, directly on-policy.

<div class="fdfo-shot">
<img src="https://bair.berkeley.edu/static/blog/fdfo/human_reward_interface.jpg" alt="Screenshot of the FDFO human feedback interface">
<p class="fdfo-fig-cap">Screenshot of the simple interface used to compare each pair of generated images for interactive RL.</p>
</div>

FDFO is well-suited to this. It doesn't require differentiable rewards, and humans aren't differentiable. It's on-policy and sample-efficient, so you can watch the model respond to your feedback in near real-time. And because the method already compares pairs of images, it maps naturally onto a simple UX: show the rater two images at a time, and let them pick the better one.

We built a simple web GUI that generates a batch of image pairs, lets the user select their preferred image from each pair (or indicate no preference), and then trains on the batch for about 30 seconds before serving the next round. Starting from Stable Diffusion 3.5 Medium with a LoRA<sup>[<a href="#fdfo-ref-22">22</a>]</sup> adapter and no CFG, we ran 50 epochs of this, which took about four hours for training and labeling on a single node. The images began as expected for a base model without CFG. That is, washed out and with poor structure. Over the epochs, they evolved into sharp, realistic images that adhered to the prompt. I tend to prefer a photorealistic style, and the model learned to match that. The videos below show seed-matched generations across the 50 training epochs.

<div style="clear: both;"></div>

<div class="fdfo-videos" id="fdfo-videos">
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_flowers.mp4" aria-label="A vase of flowers"></video><div class="fdfo-label">A vase of flowers</div></div>
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_little_prince.mp4" aria-label="The little prince and the fox"></video><div class="fdfo-label">The little prince and the fox</div></div>
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_owl_books.mp4" aria-label="Friendly owl on a pile of books"></video><div class="fdfo-label">Friendly owl on a pile of books</div></div>
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_cat_drawing.mp4" aria-label="Drawing of a smiling cat"></video><div class="fdfo-label">Drawing of a smiling cat</div></div>
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_baby_bird.mp4" aria-label="Baby bird"></video><div class="fdfo-label">Baby bird</div></div>
<div><video autoplay loop muted playsinline preload="auto" src="https://bair.berkeley.edu/static/blog/fdfo/video_dog_door.mp4" aria-label="Dog at an open door"></video><div class="fdfo-label">Dog at an open door</div></div>
</div>
<p class="fdfo-fig-cap">Each video fixes the initial sampling noise and shows how the resulting image changes over RL training time.</p>

One practical finding from this experiment: updating the model uniformly at all noise levels is important. It allows the RL to correct both low-frequency structure (composition, layout) and high-frequency detail (textures, sharpness) simultaneously. We observed this with VLM rewards too, but it showed up much more prominently with this higher quality reward signal. Here are some enlarged images where you can see details added during post-training:

<div class="fdfo-pairs">
<div class="fdfo-pair">
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/giraffe_before.png" alt="Before training: Tall giraffe"><div class="fdfo-label">Before</div></div>
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/giraffe_after.png" alt="After training: Tall giraffe"><div class="fdfo-label">After</div></div>
</div>
<div class="fdfo-pair">
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/owl_before.png" alt="Before training: Disheveled owl on a pine tree"><div class="fdfo-label">Before</div></div>
<div class="fdfo-frame"><img src="https://bair.berkeley.edu/static/blog/fdfo/owl_after.png" alt="After training: Disheveled owl on a pine tree"><div class="fdfo-label">After</div></div>
</div>
</div>
<p class="fdfo-fig-cap">Selected images generated from the same seed for the base model (left) and RL post-trained model (right).</p>

What made this work well in practice was the on-policy RL loop: at every step, I was looking at what the current model actually produces and nudging it in the direction I preferred. The model’s outputs improved visibly between rounds, which made the process feel manageable even over hundreds of decisions. This kind of iterative shaping of a model’s output distribution is one of the things RL is uniquely good at. In total, this required labeling just 3,200 pairs of images and imparted a visual style on the model that matched my preferences. It’s exciting to think about how this could be extended to shape a model’s aesthetic at scale, or even personalized to individual users.

<script>
// Keeps the six videos on the same frame, as on the authors' page.
document.addEventListener("DOMContentLoaded", function () {
  var gallery = document.getElementById("fdfo-videos");
  if (!gallery) return;
  var videos = Array.prototype.slice.call(gallery.querySelectorAll("video"));
  if (videos.length < 2) return;
  var lead = videos[0], busy = false, ready = 0;
  function play(v) { var p = v.play(); if (p && typeof p.catch === "function") p.catch(function () {}); }
  function sync() {
    if (busy || lead.readyState < 2) return;
    busy = true;
    var t = lead.currentTime;
    videos.slice(1).forEach(function (v) {
      if (v.readyState < 2) return;
      if (Math.abs(v.currentTime - t) > 0.08) v.currentTime = t;
      if (lead.paused) v.pause(); else if (v.paused) play(v);
    });
    busy = false;
  }
  function loaded() {
    ready += 1;
    if (ready === videos.length) videos.forEach(function (v) { v.currentTime = 0; play(v); });
  }
  videos.forEach(function (v) {
    if (v.readyState >= 2) loaded(); else v.addEventListener("loadeddata", loaded, { once: true });
  });
  ["play", "pause", "seeking", "timeupdate", "seeked"].forEach(function (e) { lead.addEventListener(e, sync); });
  window.setInterval(sync, 250);
});
</script>

## Takeaways

Our main takeaway from this project is that the structure of the generative process matters for how you do RL on it. We found that working with this structure rather than against it led to a simpler algorithm that performs better.

A specific instance of this: policy gradient methods rely on the gradient of the log-likelihood, not the likelihood itself. Likelihoods are notoriously hard to estimate in flow models, so we decided not to try. This opened up a more direct path to the reward gradient. We suspect there are more wins like this, where the properties of flows make certain things easier than the imported RL framework assumes.

There are still important open questions. Retaining diversity during RL optimization is difficult, and KL regularization isn’t a satisfying solution. Also, aspects of image quality not covered by the reward can quietly degenerate, so making rewards comprehensive enough to avoid early stopping is a challenge in its own right. We see FDFO as a clean starting point for working on these problems.

## References

<ol class="fdfo-refs">
<li id="fdfo-ref-1">Tero Karras et al. <a href="https://arxiv.org/abs/2406.02507">Guiding a Diffusion Model with a Bad Version of Itself</a>. 2024.</li>
<li id="fdfo-ref-2">Jonathan Ho, Tim Salimans. <a href="https://arxiv.org/abs/2207.12598">Classifier-Free Diffusion Guidance</a>. 2022.</li>
<li id="fdfo-ref-3">Long Ouyang et al. <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>. 2022.</li>
<li id="fdfo-ref-4">DeepSeek-AI et al. <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>. 2025.</li>
<li id="fdfo-ref-5">Chenfei Wu et al. <a href="https://arxiv.org/abs/2508.02324">Qwen-Image Technical Report</a>. 2025.</li>
<li id="fdfo-ref-6">Z-Image Team et al. <a href="https://arxiv.org/abs/2511.22699">Z-Image: An Efficient Image Generation Foundation Model with Single-Stream Diffusion Transformer</a>. 2025.</li>
<li id="fdfo-ref-7">David McAllister et al. Flow Matching Policy Gradients. CoRR, 2025.</li>
<li id="fdfo-ref-8">Tero Karras et al. Elucidating the Design Space of Diffusion-Based Generative Models. Proc. NeurIPS, 2022.</li>
<li id="fdfo-ref-9">Tero Karras et al. Analyzing and Improving the Training Dynamics of Diffusion Models. Proc. CVPR, 2024.</li>
<li id="fdfo-ref-10">Yaron Lipman et al. <a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>. 2023.</li>
<li id="fdfo-ref-11">Kevin Black et al. Training Diffusion Models with Reinforcement Learning. Proc. ICLR, 2024.</li>
<li id="fdfo-ref-12">Jie Liu et al. Flow-GRPO: Training Flow Matching Models via Online RL. Proc. NeurIPS, 2025.</li>
<li id="fdfo-ref-13">Zeyue Xue et al. DanceGRPO: Unleashing GRPO on Visual Generation. CoRR, 2025.</li>
<li id="fdfo-ref-14">John Schulman et al. <a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms</a>. 2017.</li>
<li id="fdfo-ref-15">Jiazheng Xu et al. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. Proc. NeurIPS, 2023.</li>
<li id="fdfo-ref-16">Kevin Clark et al. Directly Fine-Tuning Diffusion Models on Differentiable Rewards (DRaFT). Proc. ICLR, 2024.</li>
<li id="fdfo-ref-17">Xiaoshi Wu et al. Deep Reward Supervisions for Tuning Text-to-Image Diffusion Models. Proc. ECCV, 2024.</li>
<li id="fdfo-ref-18">Patrick Esser et al. Scaling rectified flow transformers for high-resolution image synthesis. Proc. ICML, 2024.</li>
<li id="fdfo-ref-19">Yuval Kirstain et al. Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation. Proc. NeurIPS, 2023.</li>
<li id="fdfo-ref-20">Jingjing Chang et al. OneIG-Bench: Omni-dimensional Nuanced Evaluation for Image Generation. Proc. NeurIPS, 2025.</li>
<li id="fdfo-ref-21">Xiaoshi Wu et al. Human Preference Score v2: A Solid Benchmark for Evaluating Human Preferences of Text-to-Image Synthesis. CoRR, 2023.</li>
<li id="fdfo-ref-22">Edward J. Hu et al. <a href="https://arxiv.org/abs/2106.09685">LoRA: Low-Rank Adaptation of Large Language Models</a>. 2021.</li>
</ol>

## Citation

```bibtex
@article{mcallister2026fdfo,
  title={Finite Difference Flow Optimization for RL Post-Training of Text-to-Image Models},
  author={David McAllister and Miika Aittala and Tero Karras and Janne Hellsten and Angjoo Kanazawa and Timo Aila and Samuli Laine},
  year={2026},
  eprint={2603.12893},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2603.12893}
}
```
