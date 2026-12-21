---
layout: post
slug: flex
permalink: /2026/12/15/flex/
published: false
tags: [unpublished]
display_date: "unpublished"
draft_label: "unpublished"
title: "Thanks for Failing: Better Test-Time Search from Wrong Attempts"
date: 2026-12-15 09:00:00
author_short: >-
  <a href="https://zwcolin.github.io/">Zirui Wang</a>,
  <a href="https://shishirpatil.github.io/">Shishir G. Patil</a>,
  <a href="https://zhhhhahahaha.github.io/">Han Zhang</a>,
  <a href="https://wen-ye-xwz.github.io/">Wen Ye</a>,
  <a href="https://billysx.github.io/">Shixing Yu</a>,
  <a href="https://yichuan-w.github.io/">Yichuan Wang</a>,
  <a href="https://joyemang33.github.io/">Qiuyang Mang</a>,
  <a href="https://aclanthology.org/people/tianyi-jin/">Tianyi Jin</a>,
  <a href="https://yujunwei04.github.io/">Junwei Yu</a>,
  <a href="https://gejiaxin.org/">Jiaxin Ge</a>,
  <a href="https://qiqi-helloworld.github.io/">Qi Qi</a>,
  <a href="https://scholar.google.com/citations?user=CXlp-fcAAAAJ">Vishrav Chaudhary</a>,
  <a href="https://people.eecs.berkeley.edu/~trevor/">Trevor Darrell</a>,
  <a href="https://people.eecs.berkeley.edu/~jegonzal/">Joseph E. Gonzalez</a> and
  <a href="https://www.linkedin.com/in/ankitramchandani/">Ankit Ramchandani</a>
author: >-
  <a href="https://zwcolin.github.io/">Zirui Wang</a><sup class="author-affiliation-mark">1,2</sup>,
  <a href="https://shishirpatil.github.io/">Shishir G. Patil</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://zhhhhahahaha.github.io/">Han Zhang</a><sup class="author-affiliation-mark">1,3</sup>,
  <a href="https://wen-ye-xwz.github.io/">Wen Ye</a><sup class="author-affiliation-mark">1,4</sup>,
  <a href="https://billysx.github.io/">Shixing Yu</a><sup class="author-affiliation-mark">1,5</sup>,
  <a href="https://yichuan-w.github.io/">Yichuan Wang</a><sup class="author-affiliation-mark">1,2</sup>,
  <a href="https://joyemang33.github.io/">Qiuyang Mang</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://aclanthology.org/people/tianyi-jin/">Tianyi Jin</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://yujunwei04.github.io/">Junwei Yu</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://gejiaxin.org/">Jiaxin Ge</a><sup class="author-affiliation-mark">1,2</sup>,
  <a href="https://qiqi-helloworld.github.io/">Qi Qi</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://scholar.google.com/citations?user=CXlp-fcAAAAJ">Vishrav Chaudhary</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://people.eecs.berkeley.edu/~trevor/">Trevor Darrell</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://people.eecs.berkeley.edu/~jegonzal/">Joseph E. Gonzalez</a><sup class="author-affiliation-mark">2</sup> and
  <a href="https://www.linkedin.com/in/ankitramchandani/">Ankit Ramchandani</a><sup class="author-affiliation-mark">1</sup>
affiliation_source: https://arxiv.org/html/2612.21487v1
affiliation_list:
  - id: "1"
    name: Meta Superintelligence Labs
  - id: "2"
    name: UC Berkeley
  - id: "3"
    name: UCLA
  - id: "4"
    name: University of Southern California
  - id: "5"
    name: Cornell University
# PRODUCTION (uncomment after uploading to /static/blog/flex/):
# img: https://bair.berkeley.edu/static/blog/flex/cover.png
# PREVIEW (github.io) - use until server static upload:
img: assets/flex/cover.png
description: >-
  FLEx turns a language model's own failed attempts into token-level guidance at decoding time, without training. A clean context and a failure-conditioned context decode in lockstep from the same weights, and contrasting their logits at every token steers the model away from answers it has already gotten wrong.
excerpt_separator: <!--more-->
visible: True
show_comments: False
---

Re-reading your own failed work is a poor way to find a new idea, and language models have the same
problem. Yet the failure is still a clue: it rules one answer out for good. We built **FLEx**, a way for
a language model to act on that clue at decoding time, inspired by contrastive decoding and
classifier-free guidance. It trains nothing and needs only the model, a verifier, and one extra
forward pass per token.

<!--more-->

<style>
.flex-fig { text-align: center; margin: 1.8em 0; }
.flex-fig a { display: block; cursor: zoom-in; }
.flex-fig img { display: block; width: 100%; height: auto; margin: 0 auto; }
.flex-fig figcaption { font-size: 0.9em; font-style: italic; line-height: 1.45; max-width: 94%; margin: 0.7em auto 0; }
.flex-fig table { margin: 0 auto; font-size: 0.9em; }
.flex-fig td, .flex-fig th { padding: 4px 10px; }
.flex-fig td:first-child { white-space: nowrap; }
.flex-table { overflow-x: auto; }
</style>

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/trap.png" alt="Eight attempts per method on one AIME 2025 problem"> -->
<a href="/assets/flex/trap.png" title="Open full-size figure"><img src="/assets/flex/trap.png" alt="Eight attempts per method on one AIME 2025 problem: independent sampling scatters across wrong answers, sequential revision returns 1274 eight times, and FLEx finds 588 on its second attempt"></a>
<figcaption>AIME 2025 problem 2, Qwen3 4B, reference answer <b>588</b>. After eight attempts, independent
sampling has produced seven distinct answers and no solution, sequential revision has returned 1274
eight times, and FLEx <b>solved it on its second attempt and stopped</b>.</figcaption>
</figure>

We gave Qwen3 4B a plane-geometry problem from AIME 2025 whose answer is 588, and told it after every
attempt that 1274 is incorrect. It re-derived 1274 seven more times.

That feedback carries real information: we have ruled out one specific value. Sequential revision
receives that information as text and cannot act on it. The failed derivation is sitting in the context
as the most fluent thing to continue from, and the model continues from it.

Independent sampling has the opposite problem. It draws each of its eight attempts fresh, so it spreads
across seven distinct wrong answers, and never learns that we rejected any of them. We measure that
difference at 8.2 points of solve@8 across eight models and six benchmarks.

## A failure is a direction

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/flex-animated.gif" alt="FLEx decoding animation"> -->
<a href="/assets/flex/flex-animated.gif" title="Open full-size figure"><img src="/assets/flex/flex-animated.gif" alt="A clean context and a failure-conditioned context decode together; their logits are contrasted at every token, and each failed attempt is appended to the failure context"></a>
<figcaption>Two contexts decode in lockstep from one set of weights. The clean context holds the
problem alone. The failure-conditioned context grows by one failed attempt and its feedback after
every try. At each token we contrast the two sets of logits and sample from the result.</figcaption>
</figure>

We start from one observation: conditioning on a failure moves the model's next-token distribution.
FLEx measures that movement and walks the other way.

We decode two copies of the context in lockstep. The **clean context** $$H_c$$ holds the problem and
nothing else; it never grows. The **failure-conditioned context** $$H_f$$ starts identical and
accumulates each failed attempt together with the verifier's feedback. At every decoding step both
produce logits, and we append the sampled token to both.

$$
z_{\text{flex}} \;=\; (1+\lambda)\,z_c \;-\; \lambda\,z_f
$$

$$
\mathcal{V} \;=\; \Big\{\, v \;:\; z_c(v) \;\ge\; \log\alpha + \max_{v'} z_c(v') \,\Big\}
$$

The first term starts from the clean prediction. The second subtracts whatever the accumulated failures
pulled toward, scaled by $$\lambda$$. We use the mask $$\mathcal{V}$$ to hold the whole operation to
tokens the clean model already finds plausible, which keeps the extrapolation from promoting something
no one wanted. At $$\lambda=0$$ the expression collapses to ordinary sampling from the clean context.

We train nothing. FLEx builds the contrast online, from one model's own history on one problem.

## What that looks like at one token

We recorded a real decoding step: Qwen3 8B, second attempt at the AIME 2025 problem
$$n + 2 \mid 3(n+3)(n^2+9)$$, with one failed attempt in the failure context. The model is writing a
section heading and has reached the word after "polynomial division or".

The clean stream wants `modular`. The failure context wants `modular` much more, because the previous
attempt went modular and botched it. That gap is exactly what we subtract.

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/logit.png" alt="Next-token probabilities at one decoding step"> -->
<a href="/assets/flex/logit.png" title="Open full-size figure"><img src="/assets/flex/logit.png" alt="Next-token probabilities under the clean context, the failure-conditioned context, and the FLEx combination"></a>
<figcaption>Qwen3 8B, AIME 2025, decoding step 251, at λ = 0.8 and α = 1e−3. For each candidate the
three bars are the clean context, the failure context, and the FLEx combination; the number on the
right is FLEx's probability. Both contexts lead with <b>modular</b>; the combination leads with
<b>substitution</b> at 28.8%, and the model sampled <b>substitution</b>. Bars are renormalized over the
candidates shown.</figcaption>
</figure>

At $$\lambda = 0$$ we recover the clean distribution exactly. As we raise $$\lambda$$, `modular` falls
and the tokens the failure context has no pull toward rise. At the paper's setting for Qwen3 on
mathematics, $$\lambda = 0.8$$ (shown above), the ordering flips and the model writes `substitution`.
Past $$\lambda = 1.2$$ the extrapolation overshoots onto a third candidate. The
[interactive version of this post](https://zwcolin.github.io/flex/) lets you drag $$\lambda$$ and
$$\alpha$$ yourself.

$$\alpha$$ sets the guard rail. We drop any token whose clean logit falls more than $$\log(1/\alpha)$$
below the clean maximum before the contrast, so no amount of $$\lambda$$ can elevate something the
clean model considered implausible. At the default of 1e−3 the guard rail rarely binds: across the
three decoding steps we recorded, it removes one candidate at one of them and none at the other two. At
$$\alpha =$$ 1e−1 the candidates it holds in reserve appear.

## Most of the stream is untouched

We counted 28 positions in the full 1,226-token attempt where the contrast changes which token leads,
2.3% of the stream. The other 97.7% decodes the way the clean model would have decoded it anyway,
because the two contexts agree there and the difference term is near zero.

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/walk.png" alt="A span of the generated attempt"> -->
<a href="/assets/flex/walk.png" title="Open full-size figure"><img src="/assets/flex/walk.png" alt="A span of the generated attempt with two highlighted tokens, substitution and consider, where the contrast changes the leading token"></a>
<figcaption>A span of the generated attempt around that step. <b>The highlighted tokens are the
positions where the contrast changes which token leads</b>; "substitution" is the step shown above.</figcaption>
</figure>

The redirects land on the words that choose a direction: which method to try, which object to name,
which step to take next. Guidance concentrates where the model is actually deciding something.

## Results

We evaluate eight models from 4B to 235B across three families and six benchmarks: AIME 2025,
AIME 2026, HMMT 2026 and IMO-AnswerBench in mathematics, LiveCodeBench v6 in code, and IFBench in
instruction following. We give every method the same budget of eight attempts and the same verifier.
Solve@8 is the fraction of problems solved by at least one of them.

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/scale.png" alt="Solve rate against attempt budget for eight models"> -->
<a href="/assets/flex/scale.png" title="Open full-size figure"><img src="/assets/flex/scale.png" alt="Cumulative solve rate against attempt budget for eight models, comparing independent sampling, sequential revision and FLEx"></a>
<figcaption>Cumulative solve rate against attempt budget <i>k</i>, averaged over the six benchmarks, for
all eight models. Every panel spans 30 percentage points, so a gap of the same height means the same
gap in solve rate anywhere in the grid; the starting value differs by model. The shaded band is FLEx's
gain over independent sampling. <b>FLEx ends on top in all eight panels.</b></figcaption>
</figure>

Averaged over all eight models and six benchmarks, FLEx reaches **46.15%** solve@8: **+3.34pp** over
independent sampling and **+11.52pp** over sequential revision.

At $$k = 1$$ no failure exists yet, so all three methods run the same procedure and the curves start
together. They separate as soon as there is something to contrast against: from $$k = 2$$ onward FLEx
is on top for every model, the curves touching once on Qwen3 8B. Sequential revision flattens as it
re-derives variations of its first answer, while independent sampling keeps accumulating coverage, and
the two baselines cross.

We also ran three designs that share the two-stream construction and differ in how we combine the
streams. **Interpolation** takes the midpoint, $$z=\tfrac12 z_c+\tfrac12 z_f$$. The two
**contrastive decoding** rows subtract once, $$z=z_c-z_f$$, drawing $$z_f$$ either from a fixed "you are
a careless student" instruction or from the same accumulating failure context FLEx uses.

Each one isolates a design choice. We measure interpolation at 39.08%, below independent sampling, so
the benefit comes from the extrapolation. We measure the fixed-prompt contrast at 42.89%, which
effectively ties independent sampling at 42.81%, so a generic negative instruction supplies none of the
signal: the failures have to be the real ones from this problem. We measure the contrast against real
failures at 44.52%, the closest competitor; we then push past the subtraction to
$$z_c+\lambda(z_c-z_f)$$, which adds the last 1.63pp and wins on seven of the eight models.

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/t1.png" alt="Difference in solve@8 against independent sampling"> -->
<a href="/assets/flex/t1.png" title="Open full-size figure"><img src="/assets/flex/t1.png" alt="Difference in average solve@8 against independent sampling, with 95% confidence intervals, for five methods on eight models"></a>
<figcaption>Solve@8 averaged over the six benchmarks, as the difference against independent sampling,
with a bootstrapped 95% confidence interval. The zero line is independent sampling itself; the number
at the right of each row is that method's absolute average. <b>FLEx clears zero on all eight models,
and its interval excludes zero on all eight.</b> Qwen3 code runs use the reverse orientation described
below. Per-benchmark columns are in the paper.</figcaption>
</figure>

### Answer diversity

Where FLEx wins, it wins by looking somewhere new. We measured the fraction of distinct final answers
across the eight attempts on the four mathematics benchmarks:

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/div.png" alt="Increase in unique-answer fraction"> -->
<a href="/assets/flex/div.png" title="Open full-size figure"><img src="/assets/flex/div.png" alt="Increase in unique-answer fraction for FLEx over independent sampling, per model"></a>
<figcaption>Unique-answer fraction, FLEx minus independent sampling, in percentage points.
<b>Averages: +5.9pp over all problems, +7.3pp restricted to problems that no method solves.</b>
The gap widens on the hard problems, where the extra exploration is still searching.</figcaption>
</figure>

## Scaling failures and attempts

We can increase two quantities: how many failures sit in the contrast, and how many attempts we allow.
The method keeps paying out on each.

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/nfail.png" alt="Solve rate for different numbers of retained failures"> -->
<a href="/assets/flex/nfail.png" title="Open full-size figure"><img src="/assets/flex/nfail.png" alt="Solve rate against attempt budget for different numbers of retained failures"></a>
<figcaption>Qwen3 4B, Avg@5 over AIME 2025, AIME 2026 and HMMT 2026, where we keep <i>n</i> failures in
the failure-conditioned context. <b>Solve@8 rises monotonically with retained failures: 35.5 → 40.0.</b>
With <i>n</i> = 0 the contrast has nothing to subtract and the curve lands at 35.5, within 0.7pp of the
pass@8 baseline of 34.8.</figcaption>
</figure>

This separates two things that look alike. More failed reasoning *inside* a context gives sequential
revision more to get stuck on. The same failures used *contrastively* sharpen the estimate of where the
model keeps going wrong, and the signal improves as they pile up.

We pushed the budget to 256 attempts, subsampling seven failures into the context to stay inside the
context window:

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/k256.png" alt="Cumulative solve rate from 1 to 256 attempts"> -->
<a href="/assets/flex/k256.png" title="Open full-size figure"><img src="/assets/flex/k256.png" alt="Cumulative solve rate from 1 to 256 attempts"></a>
<figcaption>Qwen3 4B, Avg@5 over AIME 2025 and HMMT 2026, log-scaled budget. <b>FLEx is above
independent sampling from k = 2 onward, peaking at +9.4pp around k = 125, and reaches the coverage of
256 independent attempts after about 104.</b> The shaded band is that gain. Sequential revision flattens
near 27%.</figcaption>
</figure>

## When the failure context is the better base

One setting breaks the pattern. On LiveCodeBench, Qwen3 sequential revision beats independent sampling
outright, because the verifier returns a failing input, the produced output, and the expected output.
With feedback that specific, the failure-conditioned stream is the stronger prediction, and the useful
contrast runs the other way: $$z = (1+\lambda) z_f - \lambda z_c$$, with the plausibility mask still
computed from $$z_c$$.

We replaced the execution report with a bare correctness bit, held everything else fixed, and the
effect disappeared:

<figure class="flex-fig">
<div class="flex-table"><table>
<thead><tr><th>model</th><th>pass@8</th><th>rev@8, execution report</th><th>rev@8, correctness bit</th><th>Δ execution</th><th>Δ bit</th></tr></thead>
<tbody>
<tr><td>Qwen3 4B</td><td>48.53</td><td><b>49.67</b></td><td>42.75</td><td>+1.14</td><td>−5.78</td></tr>
<tr><td>Qwen3 8B</td><td>54.60</td><td><b>54.69</b></td><td>52.99</td><td>+0.09</td><td>−1.61</td></tr>
<tr><td>Qwen3 14B</td><td>58.48</td><td><b>60.19</b></td><td>53.36</td><td>+1.71</td><td>−5.12</td></tr>
<tr><td>Qwen3 32B</td><td>62.75</td><td><b>64.55</b></td><td>55.17</td><td>+1.80</td><td>−7.58</td></tr>
<tr><td>Qwen3 30B-A3B</td><td>57.73</td><td><b>59.91</b></td><td>58.58</td><td>+2.18</td><td>+0.85</td></tr>
<tr><td>Qwen3 235B-A22B</td><td>68.63</td><td><b>70.90</b></td><td>62.94</td><td>+2.27</td><td>−5.69</td></tr>
<tr><td colspan="5">mean swing, execution report → correctness bit</td><td>−5.69</td></tr>
</tbody>
</table></div>
<figcaption>Sequential revision on LiveCodeBench v6 (<i>n</i> = 1055). Independent sampling never sees
feedback, so its column is a fixed reference for both conditions. <b>With the execution report, revision
wins on 6 of 6 models; with the bit, on 1 of 6, a mean swing of −5.7pp.</b></figcaption>
</figure>

We choose the orientation from how informative the feedback is, and we read that off a single number:
whether sequential revision outperforms independent sampling on that model and benchmark.

## Better rollouts make better training data

Test-time search also generates supervision. We collected 8 trajectories per problem over 20,000
OpenR1-Math problems with Qwen3 4B, kept the correct ones, and fine-tuned on them at a matched token
budget:

<figure class="flex-fig">
<!-- PRODUCTION: <img src="https://bair.berkeley.edu/static/blog/flex/t2.png" alt="Out-of-distribution pass@8 after fine-tuning"> -->
<a href="/assets/flex/t2.png" title="Open full-size figure"><img src="/assets/flex/t2.png" alt="Out-of-distribution pass@8 after fine-tuning on data collected by each search, across four training configurations"></a>
<figcaption>Downstream accuracy after rejection sampling and supervised fine-tuning on Qwen3 4B,
averaged over the four held-out mathematics benchmarks. The dashed line is the base model. All
evaluation uses independent sampling. <b>Under a matched token budget keeping all correct trajectories,
FLEx-collected data lifts average out-of-distribution pass@8 by 8.7pp over independently sampled
data</b>, which itself is flat against the base model.</figcaption>
</figure>

The gain survives at a matched token budget and with one trajectory per problem, which controls for
dataset size. The trajectories are better because the search that produced them reached problems the
other search did not.

## Using it

FLEx needs a model, a verifier, and two context slots. It adds one forward pass per decoded token and a
logits-processor hook. There is no reward model, no auxiliary network, and no training.

We implemented it on vLLM as a batch-level logits processor paired with a scheduler that keeps the two
streams at the same decode position. The longer failure context prefills more slowly, and the
combination is meaningful only when both halves are predicting the same index.

```bash
python scripts/core/run_eval.py --mode flex8 \
  --flex_lambda 0.8 --flex_alpha 0.001 \
  --model Qwen3-8B --eval aime25 --k 8 --temp 0.7
```

Two hyperparameters matter. $$\lambda$$ sets how hard to push away from the failures, and $$\alpha$$
sets how far outside the clean model's preferences we let the result land. We choose both once per
family and domain on a held-out set with solve@8, then freeze them together with the orientation. All
six Qwen3 sizes share one configuration per domain, so the scale curves above involve no per-size
tuning.

<figure class="flex-fig">
<div class="flex-table"><table>
<thead><tr><th>family</th><th>mathematics (4 evals)</th><th>instruction following</th><th>coding</th></tr></thead>
<tbody>
<tr><td>Qwen3, all six sizes</td><td>λ = 0.8, α = 1e−3</td><td>λ = 0.8, α = 1e−5</td><td>λ = 0.2, α = 1e−6, reverse</td></tr>
<tr><td>Granite 3.3 8B</td><td>λ = 0.2, α = 1e−4</td><td>λ = 0.8, α = 1e−5</td><td>λ = 0.1, α = 1e−4</td></tr>
<tr><td>Ministral 3 8B</td><td>λ = 0.2, α = 1e−8</td><td>λ = 0.2, α = 1e−2</td><td>λ = 0.2, α = 1e−4</td></tr>
</tbody>
</table></div>
<figcaption>Settings behind every reported number. Qwen3 coding is the one cell using the reverse
orientation.</figcaption>
</figure>

We release the code and reproduction instructions at
[facebookresearch/FLEx](https://github.com/facebookresearch/FLEx).

---

This post is based on the paper
[*Thanks for Failing: Better Test-Time Search from Wrong Attempts*](https://arxiv.org/abs/2612.21487).
The code is at [facebookresearch/FLEx](https://github.com/facebookresearch/FLEx), and an
[interactive version of this post](https://zwcolin.github.io/flex/), with the animations and the
$$\lambda$$/$$\alpha$$ slider, is on Zirui Wang's website. If you find this work useful, please cite:

```
@article{wang2026thanks,
  title   = {Thanks for Failing: Better Test-Time Search
             from Wrong Attempts},
  author  = {Wang, Zirui and Patil, Shishir G. and Zhang, Han and
             Ye, Wen and Yu, Shixing and Wang, Yichuan and
             Mang, Qiuyang and Jin, Tianyi and Yu, Junwei and
             Ge, Jiaxin and Qi, Qi and Chaudhary, Vishrav and
             Darrell, Trevor and Gonzalez, Joseph E. and
             Ramchandani, Ankit},
  journal = {arXiv preprint arXiv:2612.21487},
  year    = {2026}
}
```
