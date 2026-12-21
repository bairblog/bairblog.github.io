---
slug: hardening-intelligence
permalink: /2026/12/21/hardening-intelligence/
published: false
display_date: "unpublished"
draft_label: "unpublished"
approval_label: "approved"
layout:             post
title:              "Hardening Neural Networks for Space"
date:               2026-12-21  9:00:00
author_short:             <a href="https://peterma.ca/">Peter Ma</a> and <a href="https://joshbloom.org/">Joshua S. Bloom</a>
author:             <a href="https://peterma.ca/">Peter Ma</a><sup class="author-affiliation-mark">1</sup> and <a href="https://joshbloom.org/">Joshua S. Bloom</a><sup class="author-affiliation-mark">1</sup>
affiliation_list:
  - id: "1"
    name: "Department of Astronomy, UC Berkeley"
affiliation_source: https://arxiv.org/html/2610.27621v1
img:                https://bair.berkeley.edu/static/blog/hardening-intelligence/card.jpg
cover:              '<p style="text-align:center;"><img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image1.jpg" alt="ATLAS detector at CERN, a nuclear reactor core, and the James Webb Space Telescope" width="100%"><br><i><b>Where these failures show up.</b> High-radiation settings such as particle accelerators at CERN (left), a nuclear reactor core (center), and the James Webb Space Telescope (right). Instruments and flight software in these settings are already radiation-hardened. A deployed model usually is not. Image generated with Gemini.</i></p>'
excerpt_separator:  <!--more-->
links:
  - label: Paper
    url: "https://arxiv.org/abs/2610.27621"
based_on:
  title:            "A Radiation-Hardened, Fault-Aware Quantized Neural Network That Self-Heals"
  authors:          "Peter Xiangyuan Ma and Joshua S. Bloom"
  url:              "https://arxiv.org/abs/2610.27621"
disclosure:         "AI has been used to proof-edit this work, as well as in carrying out the experiment and the development of the work."
visible:            True
show_comments:      False
---

With recent [excitement](https://nvidianews.nvidia.com/news/nvidia-launches-vera-rubin-nvl72-space-computing-platform-in-partnership-with-spacex) on deploying new computing platforms to space, it is clear that future deep learning models will increasingly be run in extremely hostile environments—places where the hardware itself is hard to protect, like spacecraft, particle detectors, and reactors. A model's weights, stored in memory, remain susceptible to degradation from a high-energy particle that can flip bits and silently change the model's performance. We introduce [**Projection Healing**]({{ page.based_on.url }}), a runtime defense that detects this damage and repairs both the weights and activations at inference time, without keeping extra copies of the network. On commodity hardware, it gives roughly a 2× increase in survivability.

<!--more-->

<p class="post-origin">This post is based on the paper <a href="{{ page.based_on.url | escape }}">{{ page.based_on.title | escape }}</a>.</p>

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image1.jpg" alt="ATLAS detector at CERN, a nuclear reactor core, and the James Webb Space Telescope" width="100%">
<br><i><b>Where these failures show up.</b> High-radiation settings such as particle accelerators at CERN (left), a nuclear reactor core (center), and the James Webb Space Telescope (right). Instruments and flight software in these settings are already radiation-hardened. A deployed model usually is not. Image generated with Gemini.</i>
</p>

## Our problem: even a single particle can be catastrophic

Typical model weights are stored on a GPU's High Bandwidth Memory (HBM). The part that gives the HBM its "high bandwidth" comes from stacking multiple layers of DRAM dies to cram more lanes to connect the memory to the compute die. For reference, DRAM stacks on an H100 are 12 layers deep.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image2.png" alt="Stacked High Bandwidth Memory" width="80%">
<br><i><b>Stacked High Bandwidth Memory.</b> HBM reaches its bandwidth by stacking DRAM dies and connecting them with through-silicon vias. Source: Semiconductor Engineering.</i>
</p>

This is great news, until a high-energy particle strikes the silicon. Whether it's from nuclear reactions or cosmic rays in space, these particles interact with our chips and can leave a tracks of cascading charge that flips a stored bit as it dumps its kinetic energy into our equipment. Typically, modern memory includes error-correcting codes (ECC), but standard ECC is built for single-bit errors. In a stacked device, one particle can disturb cells both across a die and down through the stack. The result is an annoying cluster of corrupted cells—a multi-bit upset—which ECC struggles to correct. Left untreated, the model then runs on damaged weights, and when there is no label at inference time, performance fails silently.

## Our solution: Projection Healing

To deal with this, we introduce Projection Healing. This gives the network a chance to detect any damage and correct it on the forward pass. The core idea rests on the manifold hypothesis: that real data, and after successful training a model’s latent representations, lie on a low-dimensional surface embedded in a higher-dimensional ambient space. The simple exploit is that random perturbations like bit flips do not live on that surface, so a small (or big!) corruption tends to push a latent vector off the manifold the network expects.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image3.gif" alt="Off the manifold" width="100%">
<br><i><b>Off the manifold.</b> Clean data lives on a lower-dimensional surface. A bit flip pushes a representation into one of the many directions that are not on that surface.</i>
</p>

Designing an algorithm that is fault-tolerant to these bit flips then reduces to two questions: can we tell when a vector has left the manifold, and can we put it back?

### Detection

First, detection isolates a **syndrome**, the part of the vector we will remove. Take a weight row or activation $\mathbf{t}\in\mathbb{R}^{1\times N}$ and a fixed rank-$k$ basis $B$ (we use the DCT-II basis, which can be recomputed at runtime). The first pass rebuilds $\mathbf{t}$ in that subspace and scores each coordinate by how far it moved, normalized by the peak amplitude of the row:

$$
\mathbf{t}_{\mathrm{rec}} = \mathbf{t}BB^{\mathsf{T}}, \qquad
\mathbf{s} = \frac{(\mathbf{t}-\mathbf{t}_{\mathrm{rec}})^{2}}{\max(|\mathbf{t}|)^{2}+\epsilon}.
\tag{1}
$$

A vector that already lies in the subspace is unchanged by $BB^{\mathsf{T}}$, so the syndrome $\mathbf{s}$ in Equation (1) is zero and we leave it alone. A row is opened for repair only when that peak score is both large and concentrated in a few coordinates,

$$
f = \mathbf{1}\!\left(\max(\mathbf{s})>\tau_{\mathrm{flag}}\;\wedge\;\max(\mathbf{s})>2\,\mathrm{mean}(\mathbf{s})+\epsilon\right),
\tag{2}
$$

and each coordinate then gets a blend weight from a steep logistic, gated by the row flag $f$:

$$
\alpha_i = \sigma\!\left(S(s_i-T)\right)\,f.
\tag{3}
$$

If $f=0$, Equation (3) sets every $\alpha_i$ to zero. If the syndrome is large, $\alpha_i$ near one marks that coordinate as damaged.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image4.gif" alt="Detection" width="100%">
<br><i><b>Detection.</b> Project the vector and subtract, as in Equation (1). A difference of zero means the vector is left alone. A large difference is the syndrome, and Equation (3) marks those coordinates for repair.</i>
</p>

### Correction

The blend weights $\boldsymbol{\alpha}$ from Equation (3) tell us which coordinates to repair and which to keep. That matters because a particle strike, given a particular memory layout, corrupts some entries of a weight row or activation and not others. Masking the flagged coordinates removes the spike, but a "hole" is still not the same as a point on the manifold. We fill the hole by projecting only the surviving coordinates,

$$
\mathbf{t}_{\mathrm{clean}} = \mathbf{t}\odot(1-\boldsymbol{\alpha}), \qquad
\mathbf{t}_{\mathrm{rec2}} = \mathbf{t}_{\mathrm{clean}}BB^{\mathsf{T}}.
\tag{4}
$$

A single projection is not enough. The operator $BB^{\mathsf{T}}$ mixes coordinates, so applying it directly to the corrupted vector both sees the fault and keeps a piece of it, smearing the error across entries that were fine. Equation (4) avoids that by building the repair from $\mathbf{t}_{\mathrm{clean}}$. We then write the healed row as the healthy coordinates of the original plus the inpainted values only where the gate opened:

$$
\mathbf{t}'
= \underbrace{\mathbf{t}\odot(1-\boldsymbol{\alpha})}_{\text{healthy coordinates}}
+ \underbrace{\mathbf{t}_{\mathrm{rec2}}\odot\boldsymbol{\alpha}}_{\text{repaired coordinates}}.
\tag{5}
$$

Clean entries stay as they were. Damaged entries are replaced by values consistent with the subspace.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image5.gif" alt="Correction" width="100%">
<br><i><b>Correction.</b> Once damaged coordinates are flagged, only those entries are repaired, and the missing values are filled back in from the subspace.</i>
</p>

## Getting the projection

So far the outlined method requires us to know what projection matrix to use beforehand. In training we align the weights and activations to a computable projection basis (at inference time) of one's choosing. We show in our work that the choice of basis isn't important, but the choice of dimension matters more. This process of alignment in training is part of the growing paradigm of fault-aware training.

## What we found

Putting this all together, Projection Healing gives roughly a 2× increase in survivability relative to an unprotected network on commodity hardware. The method does not replace ECC, shielding, or redundant hardware. It is a check inside the model, and it can sit alongside those defenses.

There is still a lot to do. The scrub schedule, how often a repaired value is written back, and how the same idea behaves in larger models are all open. Our work highlights that fault tolerance does not have to stop at the memory controller; instead, it can be designed into the network weights themselves.

## Citation

```bibtex
@article{ma2026radiationhardened,
  title={A Radiation-Hardened, Fault-Aware Quantized Neural Network That Self-Heals},
  author={Peter Xiangyuan Ma and Joshua S. Bloom},
  year={2026},
  eprint={2610.27621},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2610.27621}
}
```
