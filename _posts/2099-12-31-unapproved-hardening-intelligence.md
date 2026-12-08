---
slug: hardening-intelligence
permalink: /2026/12/21/hardening-intelligence/
published: false
display_date: "unpublished"
draft_label: "unpublished"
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
cover:              '<p style="text-align:center;"><img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image1.jpg" alt="Three extreme environments for neural networks, side by side. The ATLAS detector at CERN, a nuclear reactor core and the James Webb Space Telescope" width="100%"><br><i><b>Extreme environments for fault-tolerant neural networks.</b> The ATLAS detector at CERN (left), a nuclear reactor core (center), and the James Webb Space Telescope (right).</i></p>'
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

<!-- twitter -->
<meta name="twitter:title" content="Hardening Neural Networks for Space">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="https://bair.berkeley.edu/static/blog/hardening-intelligence/card.jpg">

<meta name="keywords" content="radiation hardening, fault tolerance, neural networks, projection healing, high bandwidth memory">
<meta name="description" content="Projection Healing lets a neural network detect radiation-induced bit flips and repair its weights and activations at inference time.">
<meta name="author" content="Peter Ma, Joshua S. Bloom">

Radiation flips bits in memory, and a neural network whose weights have been silently corrupted produces incorrect outputs without warning. Researchers are nonetheless exploring the deployment of advanced AI models where radiation is most intense: in particle accelerators, in nuclear reactors, in orbit, and in deep space. We present *Projection Healing*, a mechanism that allows a neural network to detect such damage and to repair its own weights and activations at inference time.

<!--more-->

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image1.jpg" width="100%">
<br>
<i><b>Extreme environments for fault-tolerant neural networks.</b> The ATLAS detector at CERN (left), a nuclear reactor core (center), and the James Webb Space Telescope (right).</i>
</p>

Decades of work and hundreds of PhD theses have been devoted to hardening instruments, compute, and software to survive these environments. Neural networks, however, remain fundamentally brittle. This work addresses that gap.

The common denominator of these environments is radiation, and the vulnerable component is the High Bandwidth Memory (HBM) used to serve these models. HBM achieves its performance by vertically stacking memory dies, in some cases up to 12 layers high, to store a model’s weights.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image2.png" width="80%">
<br>
<i><b>Stacked High Bandwidth Memory.</b> HBM reaches its bandwidth by stacking DRAM dies and connecting them with through-silicon vias. Source: Semiconductor Engineering.</i>
</p>

When a high-energy particle strikes silicon, it ionizes a track through the chip and deposits charge that can flip a gate, silently corrupting a model’s weights. Modern memory usually includes Error Correcting Codes (ECC), but standard ECC is designed to correct isolated single-bit errors. This is insufficient for HBM, whose densely stacked 3D architecture allows a single particle to cut both laterally across a die and vertically through the stack. The result is a cluster of corrupted cells known as a Multi-Bit Upset (MBU), which standard ECC cannot correct.

## Our solution

Projection Healing detects damage to a network's weights and activations and repairs it at inference time. The full details are given in [our preprint][1].

A prevalent hypothesis for the effectiveness of neural networks is manifold learning: real data lies on a lower-dimensional surface embedded in a higher-dimensional ambient space, and during training a network learns to exploit this property. We use this assumption to design our fault-tolerance mechanism.

Consider a random bit flip, which can corrupt the arithmetic and produce meaningless outputs. The difficulty is recognizing such outputs at inference time, when no ground truth is available. If the data and a model’s intermediate representations lie on a low-dimensional manifold, a small perturbation will readily push a representation off that manifold, because far more directions lead away from the manifold than lie along it.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image3.gif" width="100%">
<br>
<i><b>Off the manifold.</b> Clean data lives on a lower-dimensional surface. A bit flip pushes a representation into one of the many directions that are not on that surface.</i>
</p>

Fault tolerance can therefore be restated as two questions: whether a departure from the manifold can be detected accurately, and whether the representation can then be projected back onto it. Our work shows that both are possible.

In our method the manifold is represented by a low-rank subspace, which is not learned after training. We fix a simple low-rank basis in advance, a discrete cosine transform, and add a penalty during training that concentrates 95% of the clean activation signal in it. Because the basis has a closed form, it is regenerated when required and is not stored with the model, so it cannot itself be corrupted by a bit flip. No replica of the weights is kept.

The first stage is detection. The goal is to isolate the “syndrome” vector that must be removed. We apply a projection matrix to a given row vector and subtract the projected vector from the original. The key property of a projection matrix is that vectors in the lower-dimensional subspace are left unchanged, while vectors outside it are mapped to a vector within it. Detecting a fault therefore reduces to measuring the change produced by the projection. If the difference is zero, the syndrome is zero and the gate remains closed. If the difference is large, the gate opens.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image4.gif" width="100%">
<br>
<i><b>Detection.</b> Project the vector and subtract. A difference of zero means the gate stays closed. A large difference is the syndrome, and the gate opens.</i>
</p>

The second stage is correction. The syndrome vector determines which coordinates are scaled down and which are left unchanged, acting as a mask that separates intact entries from damaged ones. This is necessary because, depending on the memory layout, only certain weights or vector entries are affected, and it allows the repair to be precise. The result is a temporary “clean” vector with a corresponding mask.

Masking a component neutralizes the immediate spike, but the missing value must still be inpainted, and the masked vector is not guaranteed to lie on the manifold. We therefore apply the projection to the masked vector to inpaint the missing values.

This introduces a further problem: the projection also alters the clean entries that required no repair. To prevent this, we multiply the original vector by the complement of the mask and add the inpainted values. The entries that were already nearly correct are preserved, and only the damaged entries are replaced.

<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/hardening-intelligence/image5.gif" width="100%">
<br>
<i><b>Correction.</b> Once the gate opens, only the damaged coordinates are repaired, and the missing values are inpainted back onto the manifold.</i>
</p>

The reason for the double projection is that a single projection would both detect the fault and retain part of it. Because the projection operator mixes values together, it would spread the fault across the vector instead of removing it. This was the key insight that made the method work.

At inference, the repair is applied to every row of weights before it is used, and to the hidden activations. The second projection uses only the coordinates that were not flagged, so the repair is constructed from the part of the vector that was not corrupted.

## Training for faults

Projection Healing requires a network that has been trained for it. We build on Fault-Aware Training, in which the network is exposed to simulated damage during training and learns to tolerate it. On each forward pass we mask a contiguous block of the inputs, and in each layer we either zero a contiguous block of columns or invert its sign. Contiguous blocks are used because a multi-bit upset appears in memory as a cluster, not as scattered single bits. The alignment penalty described above is included in the same loss.

After training, the weights are quantized to 8-bit integers, the form in which they are stored and in which they are struck.

## Evaluation

We evaluated the method on six regression problems drawn from the settings in which such models are expected to operate, including photometric redshifts from the Sloan Digital Sky Survey, jet momentum at CMS, critical heat flux in reactors, and the remaining useful life of jet engines. Each model is a small multilayer perceptron.

Faults are injected in software. Each simulated strike selects a random bit in the stored weights and flips a burst of adjacent bits. Most strikes flip a single bit, and approximately a third flip two or more. We then measure how the prediction error grows as an increasing fraction of the memory is corrupted.

## Results

Together with Fault-Aware Training, Projection Healing approximately doubles survivability compared with an unprotected network on commodity hardware.

In practical terms, memory in these environments must be scrubbed, that is, rewritten from a clean copy, before damage accumulates. With our method a network can operate approximately twice as long between scrubs for the same loss in accuracy (a median of 2.04× at a 5% increase in error). Standard ECC achieves 1.62× on the same measure. Enabling the runtime repair alone, with the trained network held fixed, reduces the excess error by approximately a further 23%.

The method has limitations. The network must be trained in this way from the outset, so the repair cannot be applied to an existing pretrained model. In addition, the faults are simulated: the memory is corrupted in a single step before the model is run, whereas a real environment delivers a stream of strikes during inference.

## Conclusion

We believe that these environments call for a model co-design approach, one that is orthogonal to the traditional hardware and software lines of defense.

As science moves into these environments, substantial work remains in developing the infrastructure needed to run neural networks reliably at scale.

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

[1]:https://arxiv.org/abs/2610.27621
