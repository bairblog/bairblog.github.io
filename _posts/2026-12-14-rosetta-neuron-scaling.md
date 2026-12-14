---
slug: rosetta-neuron-scaling
permalink: /2026/12/14/rosetta-neuron-scaling/
layout: post
title: "Scaling Laws for Rosetta Neurons: Universality, Superposition, and Specialization"
date: 2026-12-14 00:00:00 -0800
author_short: >-
  <a href="https://avdravid.github.io/">Amil Dravid</a>,
  <a href="https://sites.google.com/view/yasamanbahri/home/">Yasaman Bahri</a>,
  <a href="https://people.eecs.berkeley.edu/~efros/">Alexei A. Efros</a>, and
  <a href="https://yossigandelsman.github.io/">Yossi Gandelsman</a>
author: >-
  <a href="https://avdravid.github.io/">Amil Dravid</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://sites.google.com/view/yasamanbahri/home/">Yasaman Bahri</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://people.eecs.berkeley.edu/~efros/">Alexei A. Efros</a><sup class="author-affiliation-mark">1</sup>, and
  <a href="https://yossigandelsman.github.io/">Yossi Gandelsman</a><sup class="author-affiliation-mark">2</sup>
affiliation_list:
  - id: "1"
    name: "UC Berkeley"
  - id: "2"
    name: "OpenAI"
affiliation_source: https://avdravid.github.io/rosetta-neuron-scaling/
affiliation_note: "Yossi Gandelsman: OpenAI, per editor correction on December 8, 2026; supersedes the project page affiliation."
img: https://bair.berkeley.edu/static/blog/rosetta-neuron-scaling/thumbnail.png
card_img: https://bair.berkeley.edu/static/blog/rosetta-neuron-scaling/og-image.png
card_animation: rosetta
excerpt: >-
  Rosetta Neurons recur across independently trained models. Their number grows
  predictably with model size, but they occupy a shrinking fraction of the neuron
  population. We connect this scaling law to superposition and show how these
  shared neurons become more selective and specialized as models grow.
visible: true
published: true
figure_numbers: false
rosetta_figures: true
originally_at:
  name: Amil Dravid’s blog
  url: https://avdravid.github.io/rosetta-neuron-scaling-blog/
links:
  - label: Paper
    url: https://arxiv.org/abs/2606.03990
  - label: Project
    url: https://avdravid.github.io/rosetta-neuron-scaling/
  - label: Code
    url: https://github.com/avdravid/rosetta-neuron-scaling
---

<div id="figure-1" class="rv-figure l-page" data-component="hero-population" data-height="480" data-variant="connectome" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 1. A neuron-level scaling law.** We study how neuron populations scale using Rosetta Neurons ([Dravid\*, Gandelsman\* et al., 2023](https://arxiv.org/abs/2306.09346)): “universal” MLP neurons that recur across different models. We identify these neurons separately within language and vision models, and observe that their population follows a sublinear power law in model size (total number of MLP neurons). This means they grow in absolute count but occupy a shrinking fraction of the total neuron population. We further observe a *Neuron Polarization Effect*: Rosetta Neurons become more selective with scale, consistent with increasing monosemanticity, separating from a growing non-Rosetta population that remains polysemantic. We develop an analytical model tying these trends to superposition. *Each cloud represents the neurons in one model. Blue dots are Rosetta Neurons, each connected to its match in the other model. Hover or click on the blue dots to visualize some of them.*
</div>
</div>

## <span class="section-number">0</span> Overview {#overview}

In this post, I discuss our NeurIPS 2026 paper, [*Neuron Populations Exhibit Divergent Selectivity with Scale*](https://arxiv.org/abs/2606.03990), sharing the motivation, thought process, and lore behind the work. We study **Rosetta Neurons** ([Dravid\*, Gandelsman\* et al., 2023](https://arxiv.org/abs/2306.09346)): “universal” MLP neurons that exhibit similar activation patterns across independently trained models. We characterize how their number grows with model size, develop a theory explaining these trends, and investigate what they encode, connecting universality and specialization to questions of mono-/polysemanticity and superposition. Along the way, I argue for an approach to understanding deep learning that combines the “Physics of AI” — characterizing statistical regularities and developing predictive theories using mathematical heuristics — with the “Biology of AI” — studying the microscopic components inside of models that implement specific behaviors. Finally, I connect our findings to ongoing discussions of representational alignment (e.g., Platonic Representation Hypothesis; [Huh et al., 2024](https://arxiv.org/abs/2405.07987)) and the renewed interest in interpreting models directly in the neuron basis (e.g., Neural Networks Are Already Clean; [Cammarata, 2026](https://already-clean.goodfire.com/)).

## <span class="section-number">1</span> Introduction {#introduction}

One day in 1958, David Hubel and Torsten Wiesel had spent hours projecting spots of light and dark into a cat’s eye, trying to understand what excites a single neuron in its visual cortex. Nothing seemed to be working. Then, as they slid a piece of glass into the apparatus, the neuron suddenly fired vigorously. It took some time to figure out why the neuron was firing, until they realized that the glass’s edge casts a faint shadow, and the neuron responds when that edge is at a particular angle. An accidental stimulus had just revealed how a neuron can encode a meaningful feature of its input.[^nobel]

Neurons are the basic computational units of brains and artificial neural networks, and how they encode the world has long been a central question in both neuroscience and deep learning.[^neocognitron] Beyond the simple low-level features studied by Hubel and Wiesel, researchers discovered neurons encoding higher-level concepts, such as cats and dogs ([Freedman et al., 2001](https://doi.org/10.1126/science.291.5502.312)), and particular individuals, such as Jennifer Aniston ([Quiroga et al., 2005](https://doi.org/10.1038/nature03687)).[^localist] Similar findings emerged in artificial neural networks, with units encoding interpretable concepts, such as sentiment in language models ([Radford et al., 2017](https://arxiv.org/abs/1704.01444)) or object segments in vision models ([Bau et al., 2017](https://arxiv.org/abs/1704.05796)). This approach resembles a “Biology of AI” associated with mechanistic interpretability: studying the internal components of models, what they respond to, and how they interact to create circuits with interesting behaviors. However, much of this work has focused on particular neurons or circuits, leaving open whether broader statistical regularities govern how neurons encode information as models scale.

A complementary approach to understanding artificial neural networks — “Physics of AI” — seeks predictive laws, geometries, and universal structures that reveal common principles of learning and representation across models. A particularly salient example of this approach is the discovery of neural scaling laws, which describe how model performance changes predictably with model size, training data, and compute. These relationships are often well described by power laws ([Hestness et al., 2017](https://arxiv.org/abs/1712.00409); [Kaplan et al., 2020](https://arxiv.org/abs/2001.08361); [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)), suggesting a degree of universality in how models improve with scale. This observation has captured the curiosity of many people, and a number of works have sought to explain these laws from various perspectives ([Bordelon et al., 2020](https://arxiv.org/abs/2002.02561); [Michaud et al., 2023](https://arxiv.org/abs/2303.13506); [Cagnetta et al., 2026](https://arxiv.org/abs/2602.07488); [Bahri et al., 2024](https://arxiv.org/abs/2102.06701); [Liu et al., 2025](https://arxiv.org/abs/2505.10465)). However, this approach tends to focus on macroscopic, aggregate quantities like loss, which misses out on semantics and how the microscopic components of models behave with scale.

The main motivation behind our recent NeurIPS 2026 paper, [*Neuron Populations Exhibit Divergent Selectivity with Scale*](https://arxiv.org/abs/2606.03990), was to bring these two perspectives together[^analogies]: could we find predictable scaling behavior inside the model at the level of individual neurons for both language and vision? Building on our earlier work, [*Rosetta Neurons: Mining the Common Units in a Model Zoo*](https://arxiv.org/abs/2306.09346), we study neurons that exhibit similar activation patterns across independently trained models, characterize how their population and selectivity change with scale, and develop a theory to explain these trends. In this post, I summarize our findings, share the motivation and story behind the work, and offer my perspective on how it connects to ongoing discussions in the field.

<div class="post-roadmap" markdown="1">
<p class="post-roadmap-title">Roadmap</p>

- [**Mining for Rosetta Neurons**](#mining-for-rosetta-neurons) introduces what Rosetta Neurons are and why we study them.
- [**Scaling Laws for Rosetta Neurons**](#scaling-laws-for-rosetta-neurons) shows that Rosetta Neurons grow as a sublinear power law in model size. This means that they grow predictably with model size, but are actually becoming a shrinking fraction of the neuron pool.
- [**Why Do Rosetta Neurons Grow Sublinearly?**](#why-do-rosetta-neurons-grow-sublinearly) presents our theoretical model, connecting these trends to superposition and polysemanticity.
- [**Neuron Polarization and Specialization**](#neuron-polarization-and-specialization) tests our theory’s prediction that Rosetta Neurons become more selective with scale while the remaining neurons stay polysemantic. It further shows that larger models develop Rosetta Neurons that respond to more specialized text domains.
- [**Discussion**](#discussion) connects our findings to the broader discourse about whether neural networks are already interpretable in the neuron basis and whether models converge on shared representations.

</div>

A more formal discussion of related works can be found in the paper. Here, I weave it throughout the post as part of my thought process and the story behind the work.

## <span class="section-number">2</span> Mining for Rosetta Neurons {#mining-for-rosetta-neurons}

<div class="post-tldr" markdown="1">
<p class="post-tldr-label">TL;DR</p>

We find Rosetta Neurons by 1) comparing neurons’ activation patterns across models on a shared dataset using Pearson correlation and 2) identifying mutual nearest neighbors under this similarity score. We find Rosetta Neurons separately for language and vision models.

</div>

In this section, I first motivate studying neurons and then summarize how we find Rosetta Neurons. By “neuron” I mean one coordinate of a multilayer perceptron (MLP) block’s activation vector, right after the nonlinearity and before the output projection.

### <span class="section-number">2.1</span> Motivation for studying neurons {#motivation-for-studying-neurons}

Why does taking a look at individual neurons even make sense in the first place? After all, the interpretability community has largely turned towards Sparse Autoencoders ([Bricken et al., 2023b](https://transformer-circuits.pub/2023/monosemantic-features); [Cunningham et al., 2023](https://arxiv.org/abs/2309.08600)) to disentangle interpretable features that may be spread across many neurons or packed together in the residual stream.[^sparsecoding] However, MLP neurons are not just arbitrary directions in activation space. Unlike the residual stream, where a rotation can be absorbed into the surrounding weight matrices, MLP layers apply nonlinearities to each coordinate separately. This breaks this rotational symmetry and gives the neuron basis a special computational role, which is called a privileged basis ([Elhage et al., 2021](https://transformer-circuits.pub/2021/framework/index.html)). This does not rule out that multiple features can be packed in superposition in a single neuron, but it raises the question: when do features align with individual neurons, and how does this change as models scale?

### <span class="section-number">2.2</span> How should we discover interesting neurons? {#how-should-we-discover-interesting-neurons}

If we want to characterize some lawful behavior of neurons, we can’t naively enumerate all potential explanations for every single neuron — neurons may reflect quirks of a particular model, while others may not respond to anything we can easily recognize. A very natural thing to try is the approach of [Bau et al. (2017)](https://arxiv.org/abs/1704.05796). In their “Network Dissection” line of work, they compare where individual units activate in an image with labeled segmentation masks corresponding to concepts such as objects, colors, etc. We could try a similar approach for language by labeling particular tokens. This gives a systematic way to identify interpretable units, but limits the search to the concepts covered by those annotations. The real world is heavy-tailed, and we can’t possibly label every single concept. In fact, we may not even know what concepts to look for a priori.

Instead we are motivated by a theme that has been quite powerful in the natural sciences: *universality*. It’s based on the idea that some interesting properties can recur across different systems in the world despite differences in their particular details. Some examples of this include [convergent evolution](https://en.wikipedia.org/wiki/Convergent_evolution) in biology and [universality classes](https://en.wikipedia.org/wiki/Universality_class) in statistical mechanics. Different systems can independently arrive at similar behaviors because they face similar constraints or processes in our world. Universality suggests that this structure reflects something fundamental about the world rather than an idiosyncrasy of one system. So the question we ask is:

<p class="post-question">What neurons recur across independently trained neural networks?</p>

The intuition is that if similar neurons emerge across independently trained models, they may reflect stable structure in the data and the learning process, even across different datasets, architectures, or objectives. This motivated our paper [*Rosetta Neurons: Mining the Common Units in a Model Zoo*](https://arxiv.org/abs/2306.09346), which introduced “Rosetta Neurons”: units that respond to the same stimuli across independently trained vision models. We call them “Rosetta” because the [Rosetta Stone](https://en.wikipedia.org/wiki/Rosetta_Stone) is an ancient Egyptian artifact that records the same text in three different scripts. In the same spirit, these neurons express similar concepts across different models. Due to this universality prior, they tend to encode interpretable patterns without specifying what those patterns should be in advance (e.g., see [Figure 1](#figure-1)). Next, I will outline how we find these neurons and extend our original notion of Rosetta Neurons to language models.

### <span class="section-number">2.3</span> Rosetta Neuron matching procedure {#rosetta-neuron-matching-procedure}

**Measuring similarity.** We compare MLP neurons (i.e., post-nonlinearity, single-channel activations) between two models at a time.[^rsa] To begin, we need to make sure the inputs are aligned between two models. In vision models, activations are aligned to a common spatial grid, while in language models they are aligned to a shared sequence of text positions. [Our paper](https://arxiv.org/abs/2606.03990) gives details on this.

Next, we pass the aligned inputs into two models across an entire dataset. For a transformer layer $l$ with input $h_t$ at position $t$, that hidden layer is $m_t^{(l)} = \phi(W_\text{in} h_t + b_\text{in})$, and each neuron is a pair (layer, channel). For gated MLP blocks (e.g., SwiGLU), we collect the activation vector right before the down-projection. The similarity between neuron $u$ in model $A$ and neuron $v$ in model $B$ is the Pearson correlation of their activations over all $N$ aligned positions $t$ of all inputs $x_i$:

$$
\mathrm{sim}(u, v) = \frac{1}{N} \sum_{i,t} \frac{m^u_t(x_i) - \mu_u}{\sigma_u} \cdot \frac{m^v_t(x_i) - \mu_v}{\sigma_v},
$$

where $\mu$ and $\sigma$ are each neuron's mean and standard deviation over the same positions. [Figure 2](#figure-2) visualizes this procedure.

<div id="figure-2" class="rv-figure l-body-outset" data-component="neuron-pipeline" data-height="520" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 2. Identifying Rosetta Neurons.** We compare MLP neuron activations across independently trained models on the same inputs (either image patches or text tokens) and identify mutual nearest-neighbor neuron pairs under Pearson correlation.
</div>
</div>

**Filtering Neuron Correspondences.** After exhaustively comparing neuron pairs across two models, we end up with a big matrix of pairwise neuron scores.[^bigmatrix] How can we distill this down to reliable pairwise matches? We could set an arbitrary correlation threshold, but we instead drew inspiration from [Dekel et al. (2015)](https://openaccess.thecvf.com/content_cvpr_2015/html/Dekel_Best-Buddies_Similarity_for_2015_CVPR_paper.html), who match image patches represented as points in a feature space using mutual nearest neighbors. We apply this principle to neurons: two neurons match when each is the other’s most strongly correlated counterpart across models. A pair $(u, v)$ is a Rosetta match only if $v$ is $u$'s most correlated neuron in model $B$ *and* $u$ is $v$'s most correlated neuron in model $A$. The motivation behind this is that mutual nearest-neighbor[^prh] matching provides a simple way to retain robust correspondences while filtering asymmetric or noisy nearest-neighbor matches ([Dekel et al., 2015](https://openaccess.thecvf.com/content_cvpr_2015/html/Dekel_Best-Buddies_Similarity_for_2015_CVPR_paper.html)).

We write the set of matches as $\mathcal{R}(A, B)$. For the purposes of this post, I will focus on Rosetta Neurons defined by mutual top-$k$ matching with $k = 1$, since it’s natural to think of just 1-1 matches. But we can relax this constraint to larger values for $k$ and still see the same trends.

**Generalizing beyond two models.** To find neurons shared by more than two models, we pick one model $A$ as an “anchor” and match it separately against each other model $B_1, \dots, B_M$, giving the pairwise sets $\mathcal{R}(A, B_1), \dots, \mathcal{R}(A, B_M)$. A Rosetta Neuron of the whole set is an anchor neuron that has a match in every one of them:

$$
\mathcal{R}(A, B_1, \dots, B_M) = \{(u, v_1, \dots, v_M) : (u, v_j) \in \mathcal{R}(A, B_j) \text{ for all } j\}.
$$

In words, a Rosetta Neuron in this case is a tuple of an anchor neuron $u$ in model $A$ together with its mutual nearest neighbor $v_j$ in each other model $B_j$.

## <span class="section-number">3</span> Scaling Laws for Rosetta Neurons {#scaling-laws-for-rosetta-neurons}

<div class="post-tldr" markdown="1">
<p class="post-tldr-label">TL;DR</p>

Rosetta Neurons appear to encode interpretable concepts. They grow predictably with model scale, following a sublinear power law: larger models have more Rosetta Neurons, but they make up a shrinking fraction of the neuron population.

</div>

I start off this section by motivating why I was particularly interested in studying what happens to Rosetta Neurons as models scale. I then give the experimental set-up, visualize what Rosetta Neurons can look like, and what happens to their count as models get bigger.

### <span class="section-number">3.1</span> Motivation {#motivation}

I was excited to understand how Rosetta Neurons scale because they bring together two lines of research that have shaped my thinking: scaling laws and representational alignment.

**Scaling Laws.** Standard scaling laws ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361); [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) describe external quantities such as loss as a function of scale. These are macroscopic, aggregate quantities that average over many inputs and internal computations, which leaves open how the representations inside a model change as it grows. I had been reading up on a lot of theory-of-scaling literature (e.g., [Bordelon et al., 2020](https://arxiv.org/abs/2002.02561); [Cagnetta et al., 2026](https://arxiv.org/abs/2602.07488); [Bahri et al., 2024](https://arxiv.org/abs/2102.06701); [Sharma & Kaplan, 2020](https://arxiv.org/abs/2004.10802)),[^physicslineage] and given my more mechanistic interpretability background,[^biologylineage] I thought there must be some rich internal phenomenology going on here.

I was particularly inspired by the Quantization Model of Neural Scaling ([Michaud et al., 2023](https://arxiv.org/abs/2303.13506)),[^curriculum] which proposes that smooth scaling law curves can arise from models learning discrete pieces of knowledge and skills, or “quanta.” These quanta are assumed to follow a power-law decay in importance or frequency, and larger models are able to learn increasingly rare quanta. The paper explores interpretable candidates (e.g., predicting newlines as shown in their [Fig. 1](https://arxiv.org/pdf/2303.13506#page=2)), but as Michaud notes in his later retrospective ([Michaud, 2026](https://ericjmichaud.com/quanta/)), we still lack “a satisfying formal definition of the quanta.” When I take a look at Rosetta Neurons (e.g., [Figure 1](#figure-1)), they seem interpretable and very much quanta-like! So it felt natural for me to see what happens to them as models scale. I was also inspired by Superposition Yields Robust Neural Scaling ([Liu et al., 2025](https://arxiv.org/abs/2505.10465)), which connects scaling laws to the geometry of internal representations using Anthropic’s toy models of superposition ([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html)). This made me think of connecting Rosetta Neuron scaling to superposition and polysemanticity, which we’ll see in a later section.

**Representational alignment.** Our earlier Rosetta Neurons paper ([Dravid\*, Gandelsman\* et al., 2023](https://arxiv.org/abs/2306.09346)) found some evidence of convergence at the level of individual units across a range of vision models with different architectures, different tasks (generative and discriminative), and different types of supervision (class-supervised, text-supervised, self-supervised). This work was early neuron-level evidence for what later became a broader claim proposed by the Platonic Representation Hypothesis: independently trained models, even across modalities, converge toward shared representations of the world ([Huh et al., 2024](https://arxiv.org/abs/2405.07987)). They found that as vision and language models grow, they increasingly agree on which inputs are close together in representation space. I was inspired by their scaling study, and wanted to understand whether models increasingly align in the neuron basis within a modality.

I was also encouraged by Universal Neurons in GPT2 Language Models ([Gurnee et al., 2024](https://arxiv.org/abs/2401.12181)), which explored a similar idea to Rosetta Neurons in language models, identifying interpretable neurons that recur across GPT-2 models trained from different random seeds. Their findings made me curious about how these shared neurons change with scale, even across different model families.

### <span class="section-number">3.2</span> Experimental setup {#experimental-setup}

**Model families and data.** We matched pairs of models across several base model families: Pythia, GPT-2, OPT and Qwen-2.5 for language; DINOv2, Pixio, OpenCLIP and conditional diffusion transformers for vision. We go up to ~30B parameters for language and ~5B for vision. In the language setting, each pair of models used for matching was evaluated on a shared set of approximately 10 million tokens formed by sampling sequences i.i.d. from The Pile ([Gao et al., 2020](https://arxiv.org/abs/2101.00027)). For vision models, we follow the procedure from our original paper and match a generative model with a discriminative model. We sample 50,000 class-balanced images from a diffusion model by conditioning on ImageNet-1k labels and then pass these images through the discriminative model. Ablations on these choices are provided in [the paper](https://arxiv.org/pdf/2606.03990#page=48).

**Forming the scaling curves.** We form our scaling curves by taking two model families at approximately matched scale, finding the Rosetta Neurons, and repeating at increasingly larger model sizes from the same two families. This gives a scaling law for the Rosetta Neurons among that pair of models. We can collapse these curves into a single trajectory based on the more general notion of a Rosetta Neuron from [Section 2.3](#rosetta-neuron-matching-procedure): if two or more curves share a single model family, then we use that family as the anchor and retain only neurons that have a match in every other family. This produces a stricter notion of universality by keeping neurons shared across more than two model families.

We hypothesize that the number of Rosetta Neurons follows a power law as a function of model size — as do [many things in the world](https://www.youtube.com/watch?v=fCn8zs912OE)! So, we model the number of discovered Rosetta Neurons as a power law in model size, $\lvert\mathcal{R}\rvert = c\,x^{\alpha}$, where $\lvert\mathcal{R}\rvert$ denotes the number of discovered neuron correspondences. Since the matched models are at approximately the same scale, we use their average total neuron count $x$ to represent the scale of the matched models. Here, the exponent $\alpha$ is the most interesting quantity,[^exponent] since it tells us how quickly the number of Rosetta Neurons grows with scale. The constant $c$ depends more strongly on the particular model families and experimental setting.

### <span class="section-number">3.3</span> Visualizing Rosetta Neurons {#visualizing-rosetta-neurons}

In [Figure 3](#figure-3), we show what Rosetta Neurons can encode. While looking at top-activating examples does not reliably establish whether a neuron encodes a single concept or fully characterize its function, the examples appear semantically coherent. The matched neurons respond to similar patterns across models, which is consistent with the *universality* idea that they capture shared structure. Qualitatively, the language Rosetta Neurons appear to specialize with scale, which we will measure more objectively in a later section. For example, Rosetta Neurons in 12B-parameter models respond to physics concepts or specialized clinical terms. In vision, they capture patterns I would not have thought to label beforehand, such as bokeh — an aesthetic blur quality of an image.

<div id="figure-3" class="rv-figure l-body-outset" data-component="neuron-explorer" data-height="640" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 3. Example Rosetta Neuron Visualizations.** For language, we show top-activating contexts from the Pile validation set for each neuron (orange = high). For vision, we show the top activating images with activation map overlays (yellow = high). Tap or hover on an image to see it without the heatmap. Labels are LLM-based annotations. Neuron identities are reported using the format L{layer}/U{unit}.
</div>
</div>

### <span class="section-number">3.4</span> Rosetta Neurons follow power-law scaling {#rosetta-neurons-follow-power-law-scaling}

Across both language and vision model families we study, the number of Rosetta Neurons increases predictably with model size as shown in [Figure 4](#figure-4). The curves are well fit by power laws, with $R^2$ values around 0.99. We found that alternative functional forms (e.g., logarithmic and linear relationships) didn’t fit the trends as well as a power law. Notably, the fitted exponents lie in a consistently sublinear range, between around 0.5–0.7. This means that the number of Rosetta Neurons grows predictably with model size, but slower than the rate at which the models are scaling. The Rosetta Neurons are becoming a shrinking fraction of the total neuron population!

Before we interpret these trends, we first need to rule out trivial explanations. Could this scaling law arise just from the growing number of neurons or our matching procedure?[^hubness] Clicking on the **Untrained Networks** and **Shuffled Inputs** buttons in [Figure 4](#figure-4) shows what happens when we apply the same procedure to 1) untrained models and 2) activations with shuffled positions, breaking the alignment between models while preserving each neuron’s activation distribution. There doesn’t appear to be a scale-dependent shift, which suggests that the Rosetta scaling reflects learned structure shared across models.

<div id="figure-4" class="rv-figure l-body-outset" data-component="scaling-laws" data-height="560" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 4. Rosetta Neuron scaling laws.** We plot the number of discovered Rosetta Neurons as a function of model size for various families in both vision and language. Click on the dots to see model names/size. Across all family comparisons, the fitted exponents are sublinear, so the Rosetta Neurons are becoming a smaller fraction of the total neuron count. Null baselines (*click on* ***Untrained Networks*** *and* ***Shuffled Inputs***) don't show the same regularity.
</div>
</div>

## <span class="section-number">4</span> Why Do Rosetta Neurons Grow Sublinearly? {#why-do-rosetta-neurons-grow-sublinearly}

<div class="post-tldr" markdown="1">
<p class="post-tldr-label">TL;DR</p>

Our theory explains sublinear Rosetta Neuron growth through a trade-off between dedicating neurons to individual features and packing features into superposition. Monosemantic neurons are more likely to be shared across models, but the polysemantic population grows faster with scale. The theory also predicts a Neuron Polarization Effect: Rosetta Neurons become more selective as models grow, while the remaining neurons remain polysemantic.

</div>

To understand the Rosetta scaling law, we developed a *phenomenological model*, or an effective theory that provides a mathematical description of the phenomena without necessarily deriving them from first principles.[^phenom] This section walks through the intuition, with full derivations in [the paper](https://arxiv.org/abs/2606.03990).

### <span class="section-number">4.1</span> Features compete for neurons {#features-compete-for-neurons}

We adopt the assumption that modern large-scale models are in a superposition regime, where they must pack a lot more features into a small set of coordinates ([Liu et al., 2025](https://arxiv.org/abs/2505.10465); [Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html)).[^clean] Formally, a network with $N$ neuron coordinates represents $A(N) > N$ latent features with $A(N) = \Omega(N)$, meaning that the set of active features it’s representing grows at least linearly with model size in order to maintain the superposition regime that has been empirically observed. This setting could arise in several ways, which we don’t attempt to distinguish here. For instance, it could come from effectively infinite data relative to finite model size ([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html)), or from regularization pressures ([Liu et al., 2025](https://arxiv.org/abs/2505.10465); [Bricken et al., 2023a](https://proceedings.mlr.press/v202/bricken23a.html)).

The second main assumption is that feature importance follows a power law. This means that a few features are highly important, followed by a long tail of progressively less important ones as we move down the ranking. Formally, ranking features by importance $r = 1, 2, \dots$, we take $w_r = C\, r^{-\beta}$ with $\beta > 1$ to ensure finite total importance. This is motivated by prior scaling-law theories that describe learnable structure through ranked skills or spectral modes with power-law decays ([Michaud et al., 2023](https://arxiv.org/abs/2303.13506); [Bordelon et al., 2020](https://arxiv.org/abs/2002.02561); [Bahri et al., 2024](https://arxiv.org/abs/2102.06701)).[^zipf] We keep the notion of feature abstract for the purposes of our analytical model, since finding a good operational definition remains an open problem.[^featdef] You can think of “features” for our purposes as interpretable data patterns (e.g., periods at the ends of sentences would be common, while specialized clinical terms would lie in the tail).[^theoryfeat] Finally, you could think of *importance* intuitively as measuring a feature’s value for reducing loss, reflecting factors such as frequency, predictiveness, and task relevance.

### <span class="section-number">4.2</span> A neuron as a Gaussian channel {#a-neuron-as-a-gaussian-channel}

The key step toward the formal allocation problem in the next subsection is to treat a neuron as a [Gaussian channel](https://en.wikipedia.org/wiki/Additive_white_Gaussian_noise): a noisy readout of a latent feature $r$ in the input. We can think of a neuron’s activation as a signal from the feature $r$ it’s most aligned with, plus interference from other features packed into that neuron. This interference is modeled as noise with variance $1/s_r$. For the feature $r$ that the neuron is trying to read out, we call the ratio of its signal to this interference its isolation score, $s_r \ge 0$. From the model’s perspective, it wants the activation to tell it as much as possible about feature $r$. A Gaussian channel with signal-to-noise ratio $s_r$ carries $\tfrac{1}{2}\log(1 + s_r)$ of information, so reducing the noise variance, i.e., increasing isolation, helps, but with diminishing returns.[^shannon] A neuron that represents feature $r$ with large $s_r$ is isolated, or monosemantic: it represents one feature or concept. Assigning low $s_r$ instead packs features into polysemantic, or mixed, neurons.

To give a bit more intuition behind this modeling choice, monosemantic neurons are expected to activate sparsely, only when a specific feature is present ([Olah et al., 2020](https://distill.pub/2020/circuits/zoom-in/); [Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html); [Gurnee et al., 2023](https://arxiv.org/abs/2305.01610)). Consistent with this, neurons that are more likely to be monosemantic have high-kurtosis, high-skew activation distributions, while polysemantic neurons are approximately Gaussian ([Gurnee et al., 2024](https://arxiv.org/abs/2401.12181)). So, when a feature is heavy-tailed, the sum of many of them looks Gaussian, and the neuron sees its feature plus roughly Gaussian noise.[^clt] Interact with [Figure 5](#figure-5) below to visualize this.

<div id="figure-5" class="rv-figure l-body-outset" data-component="neuron-channel" data-height="320" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 5. From monosemantic to polysemantic.** This visualizes the intuition behind modeling a neuron as a Gaussian channel. A neuron’s activation is the sum of the features feeding its incoming weights. Here, each feature is continuous and heavy-tailed, which has been empirically observed.[^heavytail] The blue outline is the *Medical* feature, the one the neuron is most aligned with. The grey bars are the neuron’s total activation from the superposition of all the features packed in: *Medical* plus every other feature. As more features are packed in, their sum spreads into a Gaussian (dashed) around *Medical*. The neuron becomes more polysemantic and noisy (its isolation score $s_r$ approaches 0), and its top-activating examples mix unrelated concepts. The *Medical* signal is still there, but it’s buried in the noise. Both shapes are scaled to the same peak height. *Try dragging the slider from 1 to 100 features.*
</div>
</div>

### <span class="section-number">4.3</span> Optimal allocation explains sublinear growth {#optimal-allocation-explains-sublinear-growth}

Based on the feature-superposition setup and the Gaussian-channel modeling choice,[^ansatz] this leads to the following allocation problem:

$$
\max_{s \ge 0} \; \sum_{r} w_r \log(1 + s_r) \quad \text{subject to} \quad \sum_r s_r \le \kappa N.
$$

The network has to allocate isolation $s_r$ to features $r$. The network is restricted in its ability to cleanly represent features based on its limited set of neurons. So, the isolation budget scales linearly with the number of neurons $N$. The utility is an importance-weighted information gain, where $w_r = C\, r^{-\beta}$, $\beta > 1$. This captures two effects. First, more important features (larger $w_r$) are more valuable to make clean (larger $s_r$). But at the same time, the logarithm gives diminishing returns: making a noisy feature cleaner and more monosemantically represented is valuable, but further purifying an already-clean feature helps less. This ends up being a form of a well-known information theory problem called [water-filling](https://en.wikipedia.org/wiki/Water-filling_algorithm). Given $N$ neurons, the optimal isolation for feature $r$ is:[^continuum]

$$
s^*(r; N) = \left[ \left( \frac{r_0(N)}{r} \right)^{\beta} - 1 \right]_+ ,
$$

so the most important features receive the most isolation, and every feature past a cutoff $r_0(N)$ receives essentially no isolation: it’s still represented, but in strong superposition, so its readout is extremely noisy.

This leads to multiple regimes of features, as shown in [Figure 6](#figure-6): the top-ranked features up to $r_0(N)$ receive some isolation, the features between $r_0(N)$ and $A(N)$ are represented only in strong superposition, and features beyond $A(N)$ are not represented at all. Assuming independently trained models are trying to resolve the same feature importance spectrum, sufficiently isolated features should be reliably detectable across models as Rosetta Neurons. We can think of the matching algorithm as implicitly setting a detectability threshold $\tau$: features with isolation above this threshold are Rosetta-detectable and likely to match across models. This gives us the Rosetta frontier $r_\tau(N)$, the last rank whose features clear this threshold. The regimes move at different rates. Since $\beta > 1$, the Rosetta frontier and the set of features with positive isolation grow as sublinear power laws, while $A(N)$ grows at least linearly by our superposition assumption:

$$
r_\tau(N) = \Theta\!\left(N^{1/\beta}\right), \qquad r_0(N) = \Theta\!\left(N^{1/\beta}\right), \qquad A(N) = \Omega(N),
$$

The number of Rosetta-detectable features, which correspond to matched neurons, therefore grows as

$$
R_\tau(N) = \Theta\!\left(N^{1/\beta}\right).
$$

This gives us an intuition for the sublinear Rosetta Neuron scaling law we observed in [Section 3.4](#rosetta-neurons-follow-power-law-scaling): well-isolated, monosemantic neurons are the ones shared across models, but the polysemantic population grows faster. Intuitively, polysemantic neurons are unlikely to match because different models can pack features into superposition in different ways, and with so many possible packings, two models rarely land on the same one. Another way to think about it is in terms of the Gaussian-channel model. The interference swamps the signal, and because each model could mix in a different set of features, that interference would be uncorrelated across models.[^packing]

<div id="figure-6" class="rv-figure l-body-outset" data-component="paper-fig5" data-height="400" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 6. Feature-isolation frontiers.** Features are ordered by decreasing importance $w_r \propto r^{-\beta}$, $\beta > 1$. The optimal allocation splits the spectrum into Rosetta-detectable features with $s_r \ge \tau$, partially isolated features with $0 < s_r < \tau$, strongly superposed features with $s_r = 0$, and features beyond the represented set $A(N)$. The frontiers $r_\tau(N)$ and $r_0(N)$ scale as $\Theta(N^{1/\beta})$, yielding the sublinear Rosetta Neuron count $R_\tau(N) = \Theta(N^{1/\beta})$. *Hover over or tap a bar to see an example concept/feature. Switch* ***Model Scale*** *to see how the way features are represented changes with scale. Press* ***Replay*** *to replay the animation.*
</div>
</div>

### <span class="section-number">4.4</span> Prediction: the Neuron Polarization Effect {#prediction-the-neuron-polarization-effect}

Beyond explaining the sublinear scaling, our analytical model makes a further prediction. As the model size $N$ grows, the average isolation of the Rosetta-detectable features rises as $N^{(\beta-1)/\beta}$. But at the same time, because so many features are being packed into non-Rosetta neurons at a faster rate, the isolation available to each non-Rosetta neuron shrinks as $N^{(1-\beta)/\beta}$. So, we can interpret this as the Rosetta Neurons becoming increasingly clean and selective with scale, while the unresolved feature tail remains packed in a polysemantic background. We will test this in the next section.

## <span class="section-number">5</span> Neuron Polarization and Specialization {#neuron-polarization-and-specialization}

<div class="post-tldr" markdown="1">
<p class="post-tldr-label">TL;DR</p>

Based on proxy measures, Rosetta Neurons become more selective/monosemantic with scale, while the rest of the network is more polysemantic. Rosetta Neurons also shift toward more specialized text domains.

</div>

This section shows that the predicted Neuron Polarization Effect appears across modalities. I then examine evidence that Rosetta Neurons in language models become more specialized with scale. I focus on a small set of models here, and more extensive results across families are in [the paper](https://arxiv.org/abs/2606.03990).

### <span class="section-number">5.1</span> Rosetta Neurons become more selective with scale {#rosetta-neurons-become-more-selective-with-scale}

The Neuron Polarization Effect predicts that Rosetta Neurons become more isolated, responding more selectively to individual features. At the same time, the remaining neurons form a growing polysemantic pool, with individual neurons responding to mixtures of unrelated features.

In [Figure 7](#figure-7), we measure this prediction using different heuristics. The first proxy we use is *pre-activation kurtosis*, a metric that is common for both modalities. [Gurnee et al. (2024)](https://arxiv.org/abs/2401.12181) describe high pre-activation kurtosis as a property “we would expect of monosemantic neurons.” We provided an intuition in our motivation for the Gaussian channel in [Section 4.2](#a-neuron-as-a-gaussian-channel). Since our world is heavy-tailed and concepts often appear sparsely, a neuron that fires strongly very rarely would suggest it's selective for a particular feature, as measured by a large excess kurtosis. We also try more modality-specific proxies. For language, we can take a look at *vocabulary-space kurtosis*: does a neuron align strongly with a small set of particular unembedding directions in vocabulary space?[^logitlens] [Avrahamy et al. (2026)](https://arxiv.org/abs/2604.06005) state that vocabulary-space kurtosis “can serve as a proxy for directions with monosemantic attributes.” For vision, we try *VLM-as-a-Judge* by showing top-activating images along with activation heatmaps and asking whether they reflect a single coherent visual feature. In [Figure 8](#figure-8), we also show examples of Rosetta Neurons compared to their non-Rosetta counterparts, which tend to appear less interpretable.

All the proxies point to the same trend where Rosetta Neurons become more selective with scale, while non-Rosetta neurons remain less selective (and in some cases, become even more polysemantic). While these trends are consistent with increasing monosemanticity for Rosetta Neurons, they don't directly demonstrate that each one encodes a single feature. In fact, there is no agreed-upon way to operationalize monosemanticity. [Bricken et al. (2023b)](https://transformer-circuits.pub/2023/monosemantic-features) state that “at present, we do not have any metric we trust more than human judgment of interpretability,” and call measuring how well feature-based interpretations explain model behavior “an important open question.” One promising way to strengthen our evidence would be to simulate neurons’ activations from their explanations and test the effects on model behavior, as [Gao (2026)](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean) argues.

<div id="figure-7" class="rv-figure l-body-outset" data-component="polarization" data-height="420" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 7. The Neuron Polarization Effect.** We measure the selectivity of Rosetta Neurons (blue) and non-Rosetta neurons (red) as models grow using various proxy measures. On average, the Rosetta Neuron population tends to become more selective with scale, while the rest of the neuron population is less selective, or polysemantic. For Pythia, we define Rosetta Neurons using OPT–Pythia matches. For OpenCLIP, we use the Rosetta Neurons from the Diffusion–OpenCLIP matches.
</div>
</div>

<div id="figure-8" class="rv-figure l-body-outset" data-component="neuron-explorer" data-mode="contrast" data-height="520" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 8. Rosetta vs. non-Rosetta neurons.** Top-activating examples for a Rosetta Neuron and a non-Rosetta neuron from the same layer. For language, we show top-activating contexts for Pythia-6.9B neurons (orange = high). For vision, we show OpenCLIP ViT-L/14 neurons on their top-activating images with activation map overlays (yellow = high). *For vision, tap or hover on an image to see it without the heatmap.*
</div>
</div>

### <span class="section-number">5.2</span> Specialization: from broad patterns to code and math {#specialization-from-broad-patterns-to-code-and-math}

What types of concepts do Rosetta Neurons encode, and how does that change with scale? Based on our analytical model and [Figure 6](#figure-6), we would expect that with scale, Rosetta Neurons resolve rarer, more specialized patterns. We test this by taking a look at document-type firing. For each Rosetta Neuron, we take its 20 top-activating contexts and label each by the type of Pile document it came from: code, math, formal and scientific writing, general prose, or conversation. Different types of documents show up in the dataset with different frequencies. So, we first measure a category’s share of a neuron’s top contexts. Then, we normalize by the fraction of tokens in the dataset that belong to this category. A value of 1.0 would mean the neuron fires on that category exactly as often as that category shows up in the entire dataset.

[Figure 9](#figure-9) shows this document-type firing averaged across Rosetta Neurons. With scale, the Rosetta Neurons as a population become increasingly concentrated in specialized text domains. Code and math are increasingly overrepresented among top activations relative to their dataset frequency, while broader categories such as general prose and conversational text decline. We also report the mean and 95% CIs over three random samples of 1,000 non-Rosetta neurons and find that they don't show this specialization trend. In [our paper](https://arxiv.org/abs/2606.03990), we further show that the Rosetta Neurons are important to the internal computation of the model. Ablating them severely degrades language modeling performance relative to ablating random layer-wise matched neurons. We also provide a [case study](https://arxiv.org/html/2606.03990#S5.SS3) where a single Rosetta Neuron can be used to filter JavaScript code from a multi-language code dataset.[^sentiment]

<div id="figure-9" class="rv-figure l-body-outset" data-component="doctype-firing" data-height="500" markdown="1">
<div class="rv-caption" markdown="1">
**Figure 9. Rosetta Neuron document-type firing in Pythia.** For each model size, we plot how often top-activating Rosetta Neuron contexts fall into a category, normalized by how often that category occurs in the entire dataset. The dashed line marks the corpus baseline. With scale, Rosetta Neuron firing shifts toward specialized categories such as code and math. Non-Rosetta neurons (*click on* ***Non-Rosetta Neurons***) do not show a similar scale-dependent shift in firing. *Hover over or click on a category to see example documents.*
</div>
</div>

## <span class="section-number">6</span> Discussion {#discussion}

<div class="post-tldr" markdown="1">
<p class="post-tldr-label">TL;DR</p>

Our results suggest that neural nets are not already clean, and they won’t get cleaner with scale. Additionally, our scaling laws show that models are not aligning at the neuron level as they grow. Finally, I hope our work inspires future efforts connecting the statistical regularities of the “Physics of AI” with the internal mechanisms and semantics studied by the “Biology of AI.”

</div>

I end this blog post by connecting our paper to some ongoing discussions in the field. I conclude by making the case for an approach I hope this work encourages.

### <span class="section-number">6.1</span> Are networks already clean in the neuron basis? {#are-networks-already-clean-in-the-neuron-basis}

There is a long history of studying individual neurons (i.e., post-nonlinearity, single-channel activations) to understand deep networks. This includes (but is not limited to) the early CNN single-channel visualizations of [Zeiler and Fergus (2014)](https://arxiv.org/abs/1311.2901), object detectors in CNNs ([Bau et al., 2017](https://arxiv.org/abs/1704.05796)), sentiment neurons in language models ([Radford et al., 2017](https://arxiv.org/abs/1704.01444)), and multimodal concept neurons in CLIP ([Goh et al., 2021](https://distill.pub/2021/multimodal-neurons/)). In modern language models, researchers have studied MLP neurons through the concepts they promote in vocabulary space ([Geva et al., 2022](https://arxiv.org/abs/2203.14680)), uncovered interpretable neurons using sparse probes ([Gurnee et al., 2023](https://arxiv.org/abs/2305.01610)), and identified sparse circuits directly in the neuron basis ([Arora et al., 2026](https://arxiv.org/abs/2601.22594)). However, interpreting neurons has generally fallen out of favor in the interpretability community because neurons have been thought to be polysemantic, mixing too many unrelated features to admit a clear interpretation ([Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/index.html); [Bricken et al., 2023b](https://transformer-circuits.pub/2023/monosemantic-features)).

Recently, however, neurons have reentered the zeitgeist following the release of the viral blog post [*Neural Networks Are Already Clean*](https://already-clean.goodfire.com/) ([Cammarata, 2026](https://already-clean.goodfire.com/)). It argues that many neurons previously dismissed as polysemantic actually respond to coherent patterns that our previous tools failed to capture. This has prompted follow-up research ([Tigges et al., 2026](https://www.goodfire.com/research/neurons-as-an-interpretable-basis); [Shone & Dunlap, 2026](https://alignment.anthropic.com/2026/neuron-basis-theory/)) and enthusiastic community experiments, such as neuron-steering demonstrations that have been dubbed “[Evil Qwen](https://x.com/_lyraaaa_/status/2113833330429083662).” While I’m personally excited to see that people are appreciating neurons again, I think our work provides a somewhat sobering picture.

Our results suggest that, as models grow, more of their neurons may be mixing more features together. This aligns with a previous observation from [Bills et al. (2023)](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html), who found that larger models tended to have less interpretable neurons in their setup. [Tigges et al. (2026)](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) observe that many neurons have only a few semantic modes in their setup, often with one accounting for most of their causal effect. While this is encouraging, it doesn’t mean that we can easily understand *all* the functionality of each neuron.

### <span class="section-number">6.2</span> How much do representations converge? {#how-much-do-representations-converge}

Understanding the extent to which representations are shared across systems has been of interest in both deep learning ([Raghu et al., 2017](https://arxiv.org/abs/1706.05806); [Morcos et al., 2018](https://arxiv.org/abs/1806.05759); [Kornblith et al., 2019](https://arxiv.org/abs/1905.00414); [Bansal et al., 2021](https://arxiv.org/abs/2106.07682); [Lenc & Vedaldi, 2015](https://arxiv.org/abs/1411.5908); [Li et al., 2015](https://arxiv.org/abs/1511.07543)) and neuroscience ([Kriegeskorte et al., 2008](https://doi.org/10.3389/neuro.06.004.2008); [Haxby et al., 2011](https://doi.org/10.1016/j.neuron.2011.08.026); [Hasson et al., 2004](https://doi.org/10.1126/science.1089506); [Williams et al., 2021](https://arxiv.org/abs/2110.14739); [Canatar et al., 2023](https://arxiv.org/abs/2309.12821)). Recently, this question has gained renewed attention through the Platonic Representation Hypothesis ([Huh et al., 2024](https://arxiv.org/abs/2405.07987)), which proposes that models converge toward a shared representation of reality with scale, even when trained on different modalities. Recent work has questioned what is actually converging: shared neighborhoods rather than global geometry ([Gröger et al., 2026](https://arxiv.org/abs/2602.14486)), relational structure rather than metric distances ([You et al., 2026](https://arxiv.org/abs/2609.27252)), and coarse semantic overlap rather than fine-grained alignment ([Koepke et al., 2026](https://arxiv.org/abs/2604.18572)).

For future work in this area, I think we would benefit from being precise about what we mean by “representational convergence.” For example, [Doshi et al. (2026)](https://arxiv.org/abs/2610.07168) distinguish *similarity*, where representations organize inputs into similar neighborhoods, from *alignment*, where shared information is encoded along the same directions within a common representation space. Both capture meaningful overlap, but at different levels. Two representations can have similar structure without actually using the same coordinate system. Our results suggest that as models scale, they are not aligning at the most native coordinate system: the neuron basis.

### <span class="section-number">6.3</span> Bridging the “biology” and “physics” of AI {#bridging-the-biology-and-physics-of-ai}

One common approach in the “Physics of AI” is to study macroscopic trends that average over many tiny, individual components, which could potentially obscure the different roles they may play. On the other hand, a “Biology of AI” or mechanistic interpretability approach oftentimes focuses on case studies of particular neurons or circuits, their semantics, and how they contribute to model behavior, which may leave broader statistical regularities unexplored. I believe that combining these two approaches can be quite fruitful, which is the approach I tried to take in this work. The paper [*There Will Be a Scientific Theory of Deep Learning*](https://arxiv.org/abs/2604.21691) ([Simon et al., 2026](https://arxiv.org/abs/2604.21691)) says it quite nicely:

> *“…mechanistic interpretability remains largely a qualitative science, more reliant on human-judged empirics than on compact mathematical principles or simple governing laws. This is quite natural: semantically-meaningful functions resist mathematical characterization. On the other hand, a mechanics of learning would be quantitative by definition, but by the same token will be too low-level to answer important questions of semantic meaning on its own. These approaches … can (and should) work together for mutual gain.”*

An early Anthropic paper, [*Scaling Laws and Interpretability of Learning from Repeated Data*](https://arxiv.org/abs/2205.10487) ([Hernandez et al., 2022](https://arxiv.org/abs/2205.10487)), makes an argument similar in spirit:

> *“The results connecting memorization to the degradation of mechanistic interpretability structures [Olsson et al., 2022] are an example of a ‘bridge’ between microscopic phenomena inside the network and macroscopic trends in the loss. We view such connections as very fruitful tools for research, because they allow us to see the same thing through different lenses: the macroscopic behavior demonstrates the significance of the microscopic mechanisms, and the microscopic mechanisms help explain how and why the macroscopic phenomena occur. Switching back and forth between the two allows for a deeper understanding of both …”*

In conclusion, I hope this post not only explains our paper, but also offers a sense of my approach, intuitions, and thought process behind the work. If you have any questions, comments, or feedback, please reach out to me at [amil_dravid@berkeley.edu](mailto:amil_dravid@berkeley.edu).

## Acknowledgments

We thank members of Berkeley AI Research and the Redwood Center for Theoretical Neuroscience for helpful discussions. We are particularly grateful to Mason Kamb, Phillip Isola, David Bau, Yizhou Liu, Sophie Wang, Grace Luo, Stephanie Fu, Himanshu Gaurav Singh, Jasmine Shone, Tamar Rott Shaham, and Tyler Bonnen for their thoughtful feedback. YB, AE, and YG jointly advised this work. YB is a visiting scholar at UC Berkeley and member of the Simons Collaboration on the Physics of Learning & Neural Computation. AD is supported by the US Department of Energy Computational Science Graduate Fellowship. Additional support came from ONR MURI, NSF IIS-2403305, and the Google-BAIR Commons Program.

For this blog post, I’d like to thank my co-authors Yasaman Bahri, Alyosha Efros, and Yossi Gandelsman. I’m also thankful to Eric Michaud for feedback and discussions on theoretical models of monosemanticity. Finally, thanks to Surya Ganguli for letting me sit in on his class: *APPPHYS 229: Statistical Mechanics of Learning and Computation*. Concepts from the course helped shape my thinking about this work and about the “Physics of AI” more broadly.

---

<details class="post-refs" id="references" markdown="1">
<summary><span class="post-refs__label">References</span><span class="post-refs__count">67</span></summary>

1. Dravid\*, Gandelsman\* et al. (2023). [Rosetta Neurons: Mining the Common Units in a Model Zoo](https://arxiv.org/abs/2306.09346).
2. Huh et al. (2024). [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987).
3. Freedman et al. (2001). [Categorical Representation of Visual Stimuli in the Primate Prefrontal Cortex](https://doi.org/10.1126/science.291.5502.312).
4. Quiroga et al. (2005). [Invariant Visual Representation by Single Neurons in the Human Brain](https://doi.org/10.1038/nature03687).
5. Radford et al. (2017). [Learning to Generate Reviews and Discovering Sentiment](https://arxiv.org/abs/1704.01444).
6. Bau et al. (2017). [Network Dissection: Quantifying Interpretability of Deep Visual Representations](https://arxiv.org/abs/1704.05796).
7. Hestness et al. (2017). [Deep Learning Scaling is Predictable, Empirically](https://arxiv.org/abs/1712.00409).
8. Kaplan et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361).
9. Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556).
10. Bordelon et al. (2020). [Spectrum Dependent Learning Curves in Kernel Regression and Wide Neural Networks](https://arxiv.org/abs/2002.02561).
11. Michaud et al. (2023). [The Quantization Model of Neural Scaling](https://arxiv.org/abs/2303.13506).
12. Michaud (2026). [On Neural Scaling and the Quanta Hypothesis](https://ericjmichaud.com/quanta/).
13. Cagnetta et al. (2026). [Deriving Neural Scaling Laws from the Statistics of Natural Language](https://arxiv.org/abs/2602.07488).
14. Bahri et al. (2024). [Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701).
15. Liu et al. (2025). [Superposition Yields Robust Neural Scaling](https://arxiv.org/abs/2505.10465).
16. Bricken et al. (2023b). [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features).
17. Cunningham et al. (2023). [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600).
18. Olshausen & Field (1997). [Sparse Coding with an Overcomplete Basis Set: A Strategy Employed by V1?](https://www.sciencedirect.com/science/article/pii/S0042698997001697).
19. Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).
20. Sharma & Kaplan (2020). [A Neural Scaling Law from the Dimension of the Data Manifold](https://arxiv.org/abs/2004.10802).
21. Dravid et al. (2024). [Interpreting the Weight Space of Customized Diffusion Models](https://arxiv.org/abs/2406.09413).
22. Jiang\*, Dravid\* et al. (2025). [Vision Transformers Don’t Need Trained Registers](https://arxiv.org/abs/2506.08010).
23. Liu et al. (2026). [What Do Language Models Learn and When? The Implicit Curriculum Hypothesis](https://arxiv.org/abs/2604.08510).
24. Elhage et al. (2022). [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
25. Gurnee et al. (2024). [Universal Neurons in GPT2 Language Models](https://arxiv.org/abs/2401.12181).
26. Kriegeskorte et al. (2008). [Representational Similarity Analysis – Connecting the Branches of Systems Neuroscience](https://doi.org/10.3389/neuro.06.004.2008).
27. Dekel et al. (2015). [Best-Buddies Similarity for Robust Template Matching](https://openaccess.thecvf.com/content_cvpr_2015/html/Dekel_Best-Buddies_Similarity_for_2015_CVPR_paper.html).
28. Gao et al. (2020). [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027).
29. Radovanović et al. (2010). [Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data](https://jmlr.org/papers/v11/radovanovic10a.html).
30. Bricken et al. (2023a). [Emergence of Sparse Representations from Noise](https://proceedings.mlr.press/v202/bricken23a.html).
31. Cammarata (2026). [Neural Networks Are Already Clean](https://already-clean.goodfire.com/).
32. Jacot et al. (2018). [Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572).
33. Saxe et al. (2014). [Exact Solutions to the Nonlinear Dynamics of Learning in Deep Linear Neural Networks](https://arxiv.org/abs/1312.6120).
34. Saxe et al. (2019). [A Mathematical Theory of Semantic Development in Deep Neural Networks](https://doi.org/10.1073/pnas.1820226116).
35. Olah et al. (2020). [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/).
36. Gurnee et al. (2023). [Finding Neurons in a Haystack: Case Studies with Sparse Probing](https://arxiv.org/abs/2305.01610).
37. Field (1987). [Relations Between the Statistics of Natural Images and the Response Properties of Cortical Cells](https://doi.org/10.1364/JOSAA.4.002379).
38. Olshausen & Field (1996). [Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images](https://doi.org/10.1038/381607a0).
39. Bell & Sejnowski (1997). [The “Independent Components” of Natural Scenes Are Edge Filters](<https://doi.org/10.1016/S0042-6989(97)00121-1>).
40. Wainwright & Simoncelli (1999). [Scale Mixtures of Gaussians and the Statistics of Natural Images](https://papers.nips.cc/paper_files/paper/1999/hash/6a5dfac4be1502501489fc0f5a24b667-Abstract.html).
41. Prieto et al. (2026). [From Data Statistics to Feature Geometry: How Correlations Shape Superposition](https://arxiv.org/abs/2603.09972).
42. Avrahamy et al. (2026). [Disentangling MLP Neuron Weights in Vocabulary Space](https://arxiv.org/abs/2604.06005).
43. nostalgebraist (2020). [Interpreting GPT: The Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
44. Gao (2026). [Neural Networks Are Not Already Clean](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).
45. Zeiler & Fergus (2014). [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901).
46. Goh et al. (2021). [Multimodal Neurons in Artificial Neural Networks](https://distill.pub/2021/multimodal-neurons/).
47. Geva et al. (2022). [Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space](https://arxiv.org/abs/2203.14680).
48. Arora et al. (2026). [Language Model Circuits Are Sparse in the Neuron Basis](https://arxiv.org/abs/2601.22594).
49. Tigges et al. (2026). [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).
50. Shone & Dunlap (2026). [Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections](https://alignment.anthropic.com/2026/neuron-basis-theory/).
51. Bills et al. (2023). [Language Models Can Explain Neurons in Language Models](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html).
52. Raghu et al. (2017). [SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability](https://arxiv.org/abs/1706.05806).
53. Morcos et al. (2018). [Insights on Representational Similarity in Neural Networks with Canonical Correlation](https://arxiv.org/abs/1806.05759).
54. Kornblith et al. (2019). [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414).
55. Bansal et al. (2021). [Revisiting Model Stitching to Compare Neural Representations](https://arxiv.org/abs/2106.07682).
56. Lenc & Vedaldi (2015). [Understanding Image Representations by Measuring Their Equivariance and Equivalence](https://arxiv.org/abs/1411.5908).
57. Li et al. (2015). [Convergent Learning: Do Different Neural Networks Learn the Same Representations?](https://arxiv.org/abs/1511.07543).
58. Haxby et al. (2011). [A Common, High-Dimensional Model of the Representational Space in Human Ventral Temporal Cortex](https://doi.org/10.1016/j.neuron.2011.08.026).
59. Hasson et al. (2004). [Intersubject Synchronization of Cortical Activity During Natural Vision](https://doi.org/10.1126/science.1089506).
60. Williams et al. (2021). [Generalized Shape Metrics on Neural Representations](https://arxiv.org/abs/2110.14739).
61. Canatar et al. (2023). [A Spectral Theory of Neural Prediction and Alignment](https://arxiv.org/abs/2309.12821).
62. Gröger et al. (2026). [Revisiting the Platonic Representation Hypothesis: An Aristotelian View](https://arxiv.org/abs/2602.14486).
63. You et al. (2026). [What Converges in the Platonic Representation Hypothesis? Structure over Geometry](https://arxiv.org/abs/2609.27252).
64. Koepke et al. (2026). [Back into Plato’s Cave: Examining Cross-modal Representational Convergence at Scale](https://arxiv.org/abs/2604.18572).
65. Doshi et al. (2026). [A Theory of Platonic Representations in Language Models](https://arxiv.org/abs/2610.07168).
66. Simon et al. (2026). [There Will Be a Scientific Theory of Deep Learning](https://arxiv.org/abs/2604.21691).
67. Hernandez et al. (2022). [Scaling Laws and Interpretability of Learning from Repeated Data](https://arxiv.org/abs/2205.10487).

</details>

## Citation

This post accompanies the NeurIPS 2026 paper. To cite the work, please use:

```bibtex
@inproceedings{
dravid2026neuron,
title={Neuron Populations Exhibit Divergent Selectivity with Scale},
author={Amil Dravid and Yasaman Bahri and Alexei A Efros and Yossi Gandelsman},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=DSJ3gXMTGb}
}
```


[^nobel]: This discovery earned them the [1981 Nobel Prize in Physiology or Medicine](https://www.nobelprize.org/prizes/medicine/1981/summary/). Watch a video account of this at: [youtube.com/watch?v=IOHayh06LJ4](https://www.youtube.com/watch?v=IOHayh06LJ4).

[^neocognitron]: In fact, Hubel and Wiesel’s findings inspired one of the earliest neural networks: Fukushima’s Neocognitron (1980).

[^localist]: These findings relate to a longstanding debate in neuroscience regarding localist versus distributed accounts of neural representation.

[^analogies]: For more discussion on these analogies to scientific disciplines, check out:<br>
    [physicsoflearning.org](https://www.physicsoflearning.org/)<br>
    [transformer-circuits.pub/2025/attribution-graphs/biology.html](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)<br>
    [arxiv.org/pdf/2604.21691](https://arxiv.org/pdf/2604.21691)<br>
    [learningmechanics.pub/about](https://learningmechanics.pub/about/)

[^sparsecoding]: This approach draws on a much older tradition of sparse coding in neuroscience: e.g., [Olshausen & Field, 1997](https://www.sciencedirect.com/science/article/pii/S0042698997001697).

[^prh]: While our Rosetta Neurons work ([Dravid\*, Gandelsman\* et al., 2023](https://arxiv.org/abs/2306.09346)) used mutual nearest neighbors to match individual neurons across models, the Platonic Representation Hypothesis ([Huh et al., 2024](https://arxiv.org/abs/2405.07987)) also measures convergence between models with mutual nearest neighbors, applied to inputs rather than to neurons.

[^rsa]: This is similar in spirit to representational similarity analysis (RSA) ([Kriegeskorte et al., 2008](https://doi.org/10.3389/neuro.06.004.2008)) in neuroscience, which compares systems through their responses to the same stimuli.

[^bigmatrix]: We don’t actually need to materialize this big matrix. See Appendix B.5 in [our paper](https://arxiv.org/abs/2606.03990) or check out [the code](https://github.com/avdravid/rosetta-neuron-scaling).

[^physicslineage]: This is more of a “Physics of AI” lineage.

[^biologylineage]: E.g., [Dravid\*, Gandelsman\* et al., 2023](https://arxiv.org/abs/2306.09346); [Dravid et al., 2024](https://arxiv.org/abs/2406.09413); [Jiang\*, Dravid\* et al., 2025](https://arxiv.org/abs/2506.08010), which are more “Biology of AI.”

[^exponent]: It’s also what most people care about in understanding scaling laws (e.g., see [Bahri et al., 2024](https://arxiv.org/abs/2102.06701)).

[^hubness]: High-dimensional spaces can produce some surprising statistical regularities (e.g., the hubness phenomenon; [Radovanović et al., 2010](https://jmlr.org/papers/v11/radovanovic10a.html)).

[^clean]: Although this has recently come into question in [Neural Networks Are Already Clean](https://already-clean.goodfire.com/) ([Cammarata, 2026](https://already-clean.goodfire.com/)).

[^featdef]: See the discussion of what a feature is in [Elhage et al., 2022](https://transformer-circuits.pub/2022/toy_model/#motivation-features).

[^theoryfeat]: See discussion in [What is a feature](https://www.lesswrong.com/posts/yDQzMbbLdFaCTjCeJ/what-is-a-feature). In some theoretical works, analogous notions of “features” include eigenfunctions of the neural tangent kernel ([Jacot et al., 2018](https://arxiv.org/abs/1806.07572)) or singular modes of the input–output correlation matrix in deep linear networks ([Saxe et al., 2014](https://arxiv.org/abs/1312.6120); [Saxe et al., 2019](https://doi.org/10.1073/pnas.1820226116)), although they are not necessarily interpretable.

[^phenom]: A good example of this is the Quantization Model of Neural Scaling ([Michaud et al., 2023](https://arxiv.org/abs/2303.13506)).

[^shannon]: See the [Shannon–Hartley theorem](https://en.wikipedia.org/wiki/Shannon%E2%80%93Hartley_theorem).

[^ansatz]: Physicists would call this kind of modeling choice an *ansatz*: an educated guess about the form of a description.

[^continuum]: To solve this analytically, we treat feature rank as continuous, replacing sums over features with integrals, which is a standard [continuum approximation](https://en.wikipedia.org/wiki/Continuum_limit) in physics. This turns the allocation problem into a [variational problem](https://en.wikipedia.org/wiki/Calculus_of_variations) for the isolation profile $s(r)$.


[^packing]: There could be more complicated ways of packing features based on co-occurrence or other patterns ([Prieto et al., 2026](https://arxiv.org/abs/2603.09972)). For simplicity, we model the packing as uncorrelated.

[^clt]: This is a heuristic, central-limit argument.

[^heavytail]: Natural signals have been well described by sparse, heavy-tailed latent sources ([Field, 1987](https://doi.org/10.1364/JOSAA.4.002379); [Olshausen & Field, 1996](https://doi.org/10.1038/381607a0); [Bell & Sejnowski, 1997](<https://doi.org/10.1016/S0042-6989(97)00121-1>); [Wainwright & Simoncelli, 1999](https://papers.nips.cc/paper_files/paper/1999/hash/6a5dfac4be1502501489fc0f5a24b667-Abstract.html)).

[^sentiment]: This reminds me of the “sentiment neuron” from [Radford et al. (2017)](https://arxiv.org/abs/1704.01444) in a modern language model setting.

[^zipf]: In fact, word frequencies in text corpora follow a similar pattern known as [Zipf’s law](https://en.wikipedia.org/wiki/Zipf%27s_law), where a word’s frequency is approximately inversely proportional to its rank. This gives rise to a few very common words (e.g., “the”) and a long tail of rare ones (e.g., “flibbertigibbet”).

[^logitlens]: This is related to direct-effect, logit-lens-style analysis ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)).

[^curriculum]: Also see the more recent Implicit Curriculum Hypothesis ([Liu et al., 2026](https://arxiv.org/abs/2604.08510)).
