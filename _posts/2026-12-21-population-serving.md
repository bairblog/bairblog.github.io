---
slug: population-serving
permalink: /2026/12/21/population-serving/
layout: post
title: "Learning Continually from Inference Compute"
date: 2026-12-21 12:54:00 -0800
author_short: >-
  <a href="https://akshat57.github.io/">Akshat Gupta</a>,
  <a href="https://www.linkedin.com/in/marquita-ellis-97509439/">Marquita Ellis</a>,
  <a href="https://people.eecs.berkeley.edu/~gopala/">Gopala Anumanchipalli</a>, and
  <a href="https://ktilana.wixsite.com/leshem-choshen">Leshem Choshen</a>
author: >-
  <a href="https://akshat57.github.io/">Akshat Gupta</a><sup class="author-affiliation-mark">1</sup>,
  <a href="https://www.linkedin.com/in/marquita-ellis-97509439/">Marquita Ellis</a><sup class="author-affiliation-mark">2</sup>,
  <a href="https://people.eecs.berkeley.edu/~gopala/">Gopala Anumanchipalli</a><sup class="author-affiliation-mark">1</sup>, and
  <a href="https://ktilana.wixsite.com/leshem-choshen">Leshem Choshen</a><sup class="author-affiliation-mark">3</sup>
affiliation_source: https://akshat57.github.io/blog/population-serving/
affiliation_list:
  - id: "1"
    name: UC Berkeley
  - id: "2"
    name: IBM Research
  - id: "3"
    name: Weizmann Institute of Science
img: https://bair.berkeley.edu/static/blog/population-serving/card.png
card_img: https://bair.berkeley.edu/static/blog/population-serving/card.png
home_card: true
excerpt: >-
  Can deployed models learn from the inference compute they already use?
  Population serving answers requests using perturbed copies of a common model,
  scores them on their own traffic, and periodically merges them. We study
  learning under heterogeneous requests, imperfect verifiers, and forgetting.
visible: true
published: true
figure_numbers: false
population_serving: true
originally_at:
  name: Akshat Gupta’s blog
  url: https://akshat57.github.io/blog/population-serving/
---

<div class="population-serving">
<figure class="fig single wide" data-label="fig:population-serving" id="fig-population-serving">
<div class="panels">
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/population_serving_bots.svg" width="675" height="270" alt="Population serving. Today: the same model, theta with a lock, is served as identical copies, and its queries are not scored. Population serving: 1 perturb the source model theta_t, 2 serve and score: each perturbed copy theta_t plus sigma epsilon_i answers its own queries and collects a reward for each, 3 merge the copies into theta_t+1, which is served in the next serving window" fetchpriority="high"></div>
</div>
<figcaption><span class="fignum">Figure 1.</span> <strong>Population serving.</strong> <em>Left:</em> today, every user is served the exact same model, and the compute spent serving it is not reused. <em>Right:</em> we propose population serving, where <strong>(1)</strong> we add a small amount of Gaussian noise to a common source model \(\theta_t\) to create a population of \(N\) perturbations and serve users a population of models instead of a single model, <strong>(2)</strong> each perturbation serves its own users and is scored on the traffic it receives, and <strong>(3)</strong> the perturbations are periodically merged into a new source model <span class="nw">\(\theta_{t+1}\),</span> from which a fresh population is drawn and served in the next serving window.</figcaption>
</figure>

<section class="sec intro" id="sec-intro" data-label="sec:intro" data-num="">
<div class="takeaway"><div class="takeaway-title">TL;DR</div>
<div class="takeaway-body">
<p><strong>A deployed model can continually learn from the inference compute it already uses.</strong></p>
<p>We present a new inference paradigm called <strong>population serving</strong>: instead of serving every user the exact same weights, serve a population of \(N\) perturbations of a common model, score each perturbation on the real traffic it receives, and periodically merge the perturbations together to enable learning continually during inference, using only inference compute used to serve the model.</p>
</div></div>
<p>Deployed models interact with millions of users every day, generating vast amounts of data and consuming substantial inference compute. Currently, this experience is used to improve models indirectly, where the deployment data is used in the pre-training and post-training of subsequent generations of models, and training environments are created around situations encountered during use. The experience from deployment is reused, but the computation spent generating it is not. We therefore ask: <em>how can we use the ever-increasing amount of inference compute spent during deployment to improve models?</em></p>
<p>An obvious solution is to use the current backpropagation-based training stack during deployment. However, this introduces an immediate problem: backpropagation requires storing activations and computing gradients during inference, making inference more expensive. In the compute-bound world we live in right now, with an ever-increasing demand for AI and not enough compute to support it, learning during deployment cannot come at the cost of making inference more expensive. From a practical point of view, this makes one thing clear to us, <em>that models learning during deployment cannot be achieved through gradient-based learning algorithms at the moment.</em></p>
<p>We therefore turn to gradient-free optimization methods for a solution, and in particular to Evolution Strategies (ES), which has recently been shown to be effective for fine-tuning LLMs (<a class="cite" href="#ref-qiu2026es" data-key="qiu2026es">Qiu et al., 2026</a>). ES is attractive because it can learn just from the forward passes a model already performs to answer user requests. This makes learning from deployment compute possible with only a minor modification to how models are served: instead of serving every user the exact same model, we serve a population of perturbations of a common model. This requires a new paradigm for serving models for inference, which we call <strong>population serving</strong>. Each served perturbation is scored on the traffic it receives and the population is periodically merged to improve models on the fly. Population serving is not a replacement for pre-training or post-training. It is a stage that comes after them, a kind of <em>post-post-training</em>, where population serving keeps improving a model using the compute spent serving it.</p>
<p>ES has so far been shown to work when every perturbation is evaluated on the same data, decoded greedily, and scored by a perfect verifier. None of this holds during deployment, where each perturbation sees its own stream of requests, decodes with sampling, and is scored by rewards that can be wrong. The primary question we aim to answer in this blog is therefore&#8288;&mdash;<strong>can ES still learn effectively under the conditions encountered during deployment?</strong></p>
<p>And to our surprise, we find that it does!</p>
<p>Our main findings are as follows:</p>
<ul class="bullets">
<li><strong>Population serving enables parametric learning during inference.</strong> Under deployment conditions, serving populations of a common model followed by periodic merging can enable learning in single-turn, multi-turn agentic, and massively multi-task problem settings. Notably, this shows that ES can learn with a group size of 1, something group-based RL methods like GRPO cannot do.</li>
<li><strong>ES learns with imperfect verification.</strong> Even with large amounts of reward verdicts flipped at random, the model keeps most of the gain it makes with a perfect judge. More interestingly, fixing verifier errors midway during inference can recover most of the incurred loss in performance.</li>
<li><strong>Forgetting can be contained.</strong> General-benchmark scores drop in almost every run, by up to 29 points, but anchored weight decay (<a class="cite" href="#ref-schweighofer2026overcoming" data-key="schweighofer2026overcoming">Schweighofer et al., 2026</a>) removes most of the loss at no cost to learning.</li>
</ul>
</section>
<section class="sec" id="sec-population-serving" data-label="sec-population-serving" data-num="1">
<h2><span class="secnum">1</span>Population Serving: Turning Inference into a Training Environment</h2>
<p>Today, every user who sends a query to a deployed model is served the exact same set of weights. A model answers a billion questions in a day and is, at the end of that day, precisely the model it was at the start. Nothing it saw, nothing it got right, nothing it got wrong, leaves any trace on its parameters. We propose to change this with a single modification to how models are served through <em>population serving</em>, as shown in Figure <a class="xref figref" href="#fig-population-serving">1</a>. It goes as follows:</p>
<ol class="steps">
<li><span class="step-n">1</span><div><strong>Serve a population of perturbations.</strong> Instead of serving each user the exact same model, we serve different perturbations of a common source model. Each perturbation is the source model with a small amount of Gaussian noise added to its weights.</div></li>
<li><span class="step-n">2</span><div><strong>Score them on real traffic.</strong> Every perturbation accumulates rewards on the queries it encounters, and these rewards are aggregated into a single fitness score for that perturbation.</div></li>
<li><span class="step-n">3</span><div><strong>Merge, and serve again.</strong> Periodically, the perturbations are combined into a new source model through a reward-weighted update (defined below). The new model can be evaluated for reliability and safety, and a fresh population is drawn from it and served.</div></li>
</ol>
<p>The fundamental idea behind <em>population serving</em> is grounded in why zeroth-order gradient methods work in the first place. In zeroth-order learning, each perturbation casts a vote in the direction towards which a deployed model should move to optimize a reward function (<a class="cite" href="#ref-salimans2017es" data-key="salimans2017es">Salimans et al., 2017</a>). The merge step is a simple linear combination of perturbative noise, weighted by the z-scored rewards for each perturbation as shown below:</p>
<div class="eq key" id="eq-es-update"><div class="eq-body"><script type="math/tex; mode=display">\boxed{\theta_{t+1} = \theta_t + \frac{\alpha}{N} \sum_{i=1}^{N} Z_{t,i}\, \epsilon_{t,i}}</script></div><span class="eq-num">(1)</span></div>
<p>Here \(\theta_t\) is the current source model, \(\epsilon_{t,i} \sim \mathcal{N}(0, I)\) is the noise that defined the <span class="nw">\(i\)-th</span> served perturbation <span class="nw">(\(\theta_{t,i} = \theta_t + \sigma\epsilon_{t,i}\)),</span> \(Z_{t,i}\) is that perturbation's reward z-scored across the population of <span class="nw">\(N\),</span> and \(\alpha\) is the effective learning rate.</p>
<blockquote class="pull"><p>If a learning recipe as simple as above can improve models reliably, we believe it would be a complete waste to <span class="ul">not</span> do <em>population serving.</em></p></blockquote>
<p>In the coming sections, we show that models can be improved through ES under the population serving paradigm without perfect verifiers and with minimal forgetting.</p>
</section>
<section class="sec" id="sec-data-streams" data-label="sec:data-streams" data-num="2">
<h2><span class="secnum">2</span>Learning Under Deployment Conditions: Heterogeneous Data and Sampled Decoding</h2>
<figure class="fig single wide" data-label="fig:regimes" id="fig-regimes">
<div class="panels">
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/fig_regimes_bots.svg" width="675" height="393" alt="Three data regimes over three time steps, t = 1, 2, 3, with three perturbed copies of the model. Fixed: the same query Q1 goes to every copy at every step, N times T passes per query. Fresh: a new query at each step goes to every copy, N passes per query. Heterogeneous: each of the queries Q1 to Q9 goes to exactly one copy, 1 pass per query" loading="lazy"></div>
</div>
<figcaption><span class="fignum">Figure 2.</span> <strong>Three data regimes for ES.</strong> <em>Fixed</em> sends the same query to every served perturbation in every iteration, as in prior ES work; <em>Fresh</em> sends a new query in every iteration, but still to every served perturbation; <em>Heterogeneous</em> sends each new query to exactly one served perturbation. Only the last matches deployment, where a query is answered exactly once, rather than \(N \times T\) times (Fixed) or \(N\) times (Fresh), for \(N\) perturbations and \(T\) iterations.</figcaption>
</figure>
<p>ES is usually run under conditions that are very different from deployment. Figure <a class="xref figref" href="#fig-regimes">2</a> shows this through three data regimes: <em>fixed</em>, <em>fresh</em>, and <em>heterogeneous</em>. In the <em>fixed</em> regime, every perturbation is scored on the same queries, and those queries are reused in every iteration, as in the experiments of <a class="cite" href="#ref-qiu2026es" data-key="qiu2026es">Qiu et al. (2026)</a> and their follow-ups. In the <em>fresh</em> regime, queries are no longer reused across iterations, but every query is still sent to all perturbations. Using either regime to learn during deployment would mean sending every user query to all \(N\) perturbations, so each query would need multiple inference calls, which is impractical. To learn during deployment, each user query can be answered only once, by any one of the served perturbations. We call this the <em>heterogeneous</em> regime: no query is ever repeated, either across perturbations or across iterations. Additionally, responses during ES based fine-tuning are usually decoded greedily, which is also not something that happens during inference.</p>
<p>Heterogeneous data streams that will be encountered during inference, along with sampling-based decoding, add <em>data</em> and <em>sampling</em> luck terms to the ES update due to the chance associated with getting an easy or difficult stream of queries for one perturbation, as well as the variance associated with solving them correctly for one perturbation due to sampling while not for others. The update equation under this condition is shown below:</p>
<div class="eq" id="eq-heterogeneous-es-update"><div class="eq-body"><script type="math/tex; mode=display">\Delta\theta_t
\approx
\underbrace{
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\overline{\nabla f}_t
}_{\text{average-gradient signal}}
+
\underbrace{
\frac{\alpha}{Ns_t}
\sum_{i=1}^{N}
\delta_{t,i}
\left(\epsilon_{t,i}-\bar\epsilon_t\right)
}_{\text{data luck}}
+
\underbrace{
\frac{\alpha}{Ns_t}
\sum_{i=1}^{N}
\nu_{t,i}
\left(\epsilon_{t,i}-\bar\epsilon_t\right)
}_{\text{sampling luck}}
+
\zeta_t,</script></div><span class="eq-num">(2)</span></div>
<p>The above equation shows that the update \(\Delta \theta_t\) is approximately equal to the average gradient signal and some additional noise terms due to data and sampling luck. A detailed derivation and explanation of each of the terms in the above equation can be found in the appendix. This raises a direct empirical question&#8288;&mdash;<strong>can ES still learn effectively under heterogeneous data streams?</strong></p>
<p><span class="runin">Datasets:</span> To avoid confounding the effect of heterogeneous data streams with evaluator errors, we first focus on verifiable settings with perfect evaluators, leaving the effects of imperfect evaluation to the next section. Studying heterogeneous data streams requires a large number of distinct samples, since no sample can be shared across perturbations or repeated across iterations. We therefore use synthetic datasets, allowing us to scale to millions of data samples without introducing evaluator errors. We use two tasks: <em>Countdown</em> (<a class="cite" href="#ref-qiu2026es" data-key="qiu2026es">Qiu et al., 2026</a>), where the model is given a few numbers and a target, and must combine the numbers using basic arithmetic operations <span class="nw">(\(+\),</span> <span class="nw">\(-\),</span> <span class="nw">\(\times\),</span> <span class="nw">\(\div\))</span> into an expression that equals the target, and <em>Agentic Sudoku</em> (<a class="cite" href="#ref-zheng2026agentic" data-key="zheng2026agentic">Zheng et al., 2026</a>), where the model interacts with an environment over multiple turns to solve a Sudoku puzzle. These tasks allow us to study whether ES can learn under heterogeneous data streams in both single-response generation and multi-turn agentic settings.</p>
<figure class="fig grid-2 medium" data-label="fig:main-results" id="fig-main-results">
<div class="panels">
<div class="panel" data-sublabel="fig:main-countdown" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/countdown_llama31_8b.svg" width="461" height="310" alt="Countdown learning curves for Llama-3.1-8B-Instruct under the Fixed (ES), Fresh, Hetero and Deployment data streams" loading="lazy"><div class="sub">(a) Countdown, Llama-3.1-8B-Instruct</div></div>
<div class="panel" data-sublabel="fig:main-sudoku" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/sudoku_q35_9b.svg" width="461" height="310" alt="Agentic Sudoku learning curves for Qwen3.5-9B under the four data streams" loading="lazy"><div class="sub">(b) Agentic Sudoku, Qwen3.5-9B</div></div>
</div>
<figcaption><span class="fignum">Figure 3.</span> <strong>Population serving learns under deployment conditions.</strong> Held-out score over ES iterations on two tasks of increasing realism: Countdown (single-turn arithmetic) and Agentic Sudoku (a multi-turn environment with a binary reward for a fully solved grid). Each curve is one data regime: <em>Fixed</em> reuses the same batch every iteration, as in prior ES work; <em>Fresh</em> draws a new batch each iteration shared by all perturbations; <em>Hetero</em> gives every perturbation its own batch; and <em>Deployment</em> is the heterogeneous data stream with sampling based decoding&#8288;&mdash;the setting a deployed population actually runs in.</figcaption>
</figure>
<p><span class="runin">Results.</span> We follow the experimental setup of <a class="cite" href="#ref-qiu2026es" data-key="qiu2026es">Qiu et al. (2026)</a>, where every update creates 30 perturbations of the weights, and each perturbation is scored on 200 problems. The only thing we change is the source of data streams as described previously. The results can be seen in Figure <a class="xref figref" href="#fig-main-results">3</a>. <strong>We see that every model learns in every setting, including the heterogeneous data streams setting with sampling based decoding.</strong> For Countdown, under deployment settings (heterogeneous data streams with sampling), Llama-3.1 climbs from 0.10 to 0.58 on 2,000 held-out problems it never trains on. Giving each perturbation its own data barely hurts, although this changes from model to model (appendix). Therefore, data and sampling luck change the final scores by only a few points for most models (appendix), which is small compared to how much the models learn. It is also the same story with multi-turn agentic Sudoku tasks as shown in Figure <a class="xref figref" href="#fig-main-results">3b</a>.</p>
<h3 id="sec-bigbench" data-label="sec-bigbench" data-num="2.1"><span class="secnum">2.1</span>Massive Multi-Task Learning with 78 Tasks at Once</h3>
<figure class="fig single" data-label="fig:main-bigbench" id="fig-main-bigbench">
<div class="panels">
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/bigbench_olmo2_7b.svg" width="461" height="310" alt="BIG-Bench dev score for OLMo-2-7B-Instruct, Hetero versus Deployment" loading="lazy"></div>
</div>
<figcaption><span class="fignum">Figure 4.</span> <strong>Massive multi-task learning on BIG-Bench.</strong> Held-out score over ES iterations for OLMo-2-7B-Instruct, one model trained on 78 tasks at once, under the two heterogeneous data streams: <em>Hetero</em> gives every perturbation its own batch, and <em>Deployment</em> is the heterogeneous data stream with sampling based decoding.</figcaption>
</figure>
<p>Countdown and Sudoku are clean, verifiable and synthetic tasks. However, real traffic is messier. A deployed model fields requests about everything at once, and different requests call for different ways of judging an answer. So we push ES into a massively multitask setting built from BIG-Bench (<a class="cite" href="#ref-srivastava2022beyond" data-key="srivastava2022beyond">Srivastava et al., 2022</a>): a single model trained on 78 tasks simultaneously, spanning ten categories, from logic puzzles, arithmetic and code generation to multilingual question answering and social reasoning. The training pool holds 396,338 examples, and the tasks are far from uniform: the smallest has 205 training examples and the largest 43,735. They are scored in different ways too: 70 tasks by exact match, where an answer is simply right or wrong, and 8 open-ended generation tasks by chrF, which gives partial credit for how closely the output matches the reference. We keep the objective deliberately simple, a perturbation's reward is just the sum of its scores over its 200 examples, with no per-task weighting, so each task counts in proportion to how often it shows up. We specifically focus on the two heterogeneous data streams, with and without sampling, for this experiment.</p>
<p>The results can be seen in Figure <a class="xref figref" href="#fig-main-bigbench">4</a>. We find that ES learns in this massive and messy multi-task setting with non-uniform task distributions evaluated with widely different metrics. The task category-wise numbers for BIG-Bench can be found in the appendix.</p>
<div class="takeaway takeaway-plain"><div class="takeaway-body">
<p><strong>Unlike GRPO, ES learns with a group size of 1.</strong></p>
<p>In deployment, every query gets exactly one rollout. Even if we allow gradient-based learning during deployment, GRPO still cannot learn during deployment without parallel rollouts of the same prompt. Our results in this section are striking because they show that ES learns even with a group size of 1, despite the added data luck and sampling luck terms in every update.</p>
</div></div>
</section>
<section class="sec" id="sec-verifiers" data-label="sec-verifiers" data-num="3">
<h2><span class="secnum">3</span>Learning With Imperfect Verifiers</h2>
<p>We expect that learning during inference from deployment traffic will mean learning from rewards that come from reward models, LLM judges, unit tests or user feedback, and each of them can be wrong in different ways. This raises an important research question&#8288;&mdash;<em>how well ES learns with noisy evaluators</em>. Eventually, we also expect judge errors to get spotted, through audits or user complaints, and then patched, which brings an important and practical follow-up&#8288;&mdash;<em>whether the lost performance is recovered once a verifier error is spotted and fixed</em>. Answering both questions is important to assess the practicality of learning during inference. We simulate a few possible judge errors using the Countdown dataset with Qwen2.5-7B-Instruct under the heterogeneous data stream.</p>
<p><span class="runin">Modeling judge errors.</span> A Countdown answer earns one of three rewards: 0 if it cannot be read, 0.1 if it is well formatted but wrong, and 1.1 if it is correct (<a class="cite" href="#ref-qiu2026es" data-key="qiu2026es">Qiu et al., 2026</a>). We model three ways a judge can fail. First, we have a <em>random-error judge</em>, which gets each verdict wrong with probability <span class="nw">\(p\),</span> replacing the true reward with one of the other two at random. Second, a <em>reward-biased judge</em>, which is a stingy reward model which always returns a 0 reward regardless of the answer with probability <span class="nw">\(p\).</span> Third, an <em>input-biased judge</em>, that has a blind spot on every problem whose target lies between 60 and 80, about a fifth of all problems. It consistently swaps the rewards of right and wrong answers. These three errors span the basic ways any label or reward can be corrupted&#8288;&mdash;completely at random, in a direction that depends on the true reward, or an error tied to the data sample respectively.</p>
<figure class="fig grid-2 medium" data-label="fig:judge-errors" id="fig-judge-errors">
<div class="panels">
<div class="panel" data-sublabel="fig:judge-error-rate" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_error_rate.svg" width="461" height="310" alt="Final dev score against the corruption rate p for the random-error and reward-biased judges" loading="lazy"><div class="sub">(a) Random-Error and Reward-Biased Judges</div></div>
<div class="panel" data-sublabel="fig:judge-region" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_region.svg" width="461" height="310" alt="Final dev score with a clean versus input-biased judge, on targets 60 to 80 and on other targets" loading="lazy"><div class="sub">(b) Input-Biased Judge</div></div>
</div>
<figcaption><span class="fignum">Figure 5.</span> <strong>What judge errors cost.</strong> Qwen2.5-7B-Instruct on Countdown. (a) Final dev score for Random-Error and Reward-Biased Judges against the corruption rate \(p\) after training for 500 iterations. (b) Input-biased judge, scored on the corrupted targets (60&ndash;80) and on all others.</figcaption>
</figure>
<p><span class="runin">ES learns from noisy rewards, as long as there is a learning signal.</span> Figure <a class="xref figref" href="#fig-judge-errors">5</a>(a) presents the final scores after training Qwen2.5-7B-Instruct on Countdown with respective judge errors for 500 iterations. We see that ES tolerates a surprising amount of judge error (learning curves for every judge are shown in Figure&nbsp;<a class="xref figref" href="#fig-judge-curves">11</a> in appendix). With half of all verdicts wrong <span class="nw">(\(p = 0.5\))</span> for the random-error judge (note that completely random signals happen at <span class="nw">\(p = 2/3\)</span> for this setting), the model still climbs from 0.36 to 0.58, keeping 72% of the gain it makes with a perfect judge (0.665). The performance for the untrained model is shown by a dotted horizontal line. The reward-biased judge is even easier to live with: zeroing 80% of all rewards still leaves 80% of the gain (0.60). Figure <a class="xref figref" href="#fig-judge-errors">5</a>(b) shows the results for the input-biased judge. Even though this judge is wrong on only a fifth of the problems, we see that the performance drops on all problems: by 0.058 on the problems where the judge is wrong and by 0.065 on the rest. This shows that judge errors on one part of the data also hurt the other parts.</p>
<figure class="fig grid-3" data-label="fig:judge-fix" id="fig-judge-fix">
<div class="panels">
<div class="panel" data-sublabel="fig:judge-fix-random80" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_fix_random80.svg" width="461" height="310" alt="Dev score when an 80 percent random-error judge is fixed at iteration 150" loading="lazy"><div class="sub">(a) Random-Error, <span class="nw">\(p = 80\%\)</span></div></div>
<div class="panel" data-sublabel="fig:judge-fix-random50" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_fix_random50.svg" width="461" height="310" alt="Dev score when a 50 percent random-error judge is fixed at iteration 150" loading="lazy"><div class="sub">(b) Random-Error, <span class="nw">\(p = 50\%\)</span></div></div>
<div class="panel" data-sublabel="fig:judge-fix-valuebiased80" data-letter="c"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_fix_valuebiased80.svg" width="461" height="310" alt="Dev score when an 80 percent reward-biased judge is fixed at iteration 150" loading="lazy"><div class="sub">(c) Reward-Biased, <span class="nw">\(p = 80\%\)</span></div></div>
</div>
<figcaption><span class="fignum">Figure 6.</span> <strong>Recovering from judge errors.</strong> Fixing the judge at iteration 150 (solid), compared with keeping the noisy judge (dashed) and a clean judge throughout (gray). In (c), the dashed run is an independent draw of the same judge.</figcaption>
</figure>
<p><span class="runin">Fixing the judge recovers most of the loss.</span> In practice, we expect the judge errors to eventually get spotted and then patched. An important question for continually learning systems is if the loss of performance is recoverable once the judge errors are spotted. To find out, we train with a noisy judge for 150 iterations and then switch to the clean one, with no rollback to an earlier checkpoint (Figure&nbsp;<a class="xref figref" href="#fig-judge-fix">6</a>). The hardest case is the 80% random-error judge, which prefers wrong answers and has dragged the model from 0.36 down to 0.14 by the time it is fixed. Over the next 150 iterations the model climbs back to 0.58, close to the 0.65 of a run that had a clean judge all along, while a run that keeps the faulty judge ends at 0.05. The milder judges recover too, ending at 0.60 (50% random errors) and 0.62 (80% zeroed rewards), within about 0.04 and 0.02 of the clean run. <strong>This shows that ES does not need a perfect verifier, only one that leans the right way on average, and most of the harm from a bad verifier is undone once it is fixed.</strong></p>
</section>
<section class="sec" id="sec-forgetting" data-label="sec-forgetting" data-num="4">
<h2><span class="secnum">4</span>Forgetting and How to Prevent It</h2>
<p>Forgetting has been a longstanding question in continual learning literature. Learning from live traffic only helps if the model does not lose what it already knew along the way. To check, we run every trained model through a fixed battery of general benchmarks: GSM8K for math word problems, MMLU for broad knowledge (a 2,000-question subset) and IFEval for instruction following. We then compare the scores against the model we started from.</p>
<p><span class="runin">Forgetting is real.</span> Figure&nbsp;<a class="xref figref" href="#fig-forgetting-overview">7</a> shows the forgetting numbers for all model-task pairs presented in this work, where out of the 27 benchmark scores, we see forgetting in 26 of them. OLMo-2 and Qwen2.5-7B lose at most 4 points, Llama-3.1 and Gemma-3 lose up to 10 points on Countdown. Qwen3.5-4B, after 500 iterations of Sudoku, loses 19 points on GSM8K and 29 on IFEval. This phenomenon has also been observed in prior work (<a class="cite" href="#ref-abdi2026forgetting" data-key="abdi2026forgetting">Abdi et al., 2026</a>).</p>
<figure class="fig grid-2 medium" data-label="fig:forgetting-overview" id="fig-forgetting-overview">
<div class="panels">
<div class="panel" data-sublabel="fig:forgetting-bars" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/forgetting_bars.svg" width="461" height="475" alt="Change from the base model on GSM8K, MMLU and IFEval for every Deployment run, grouped by Countdown, Sudoku and BIG-Bench" loading="lazy"><div class="sub">(a) All Runs</div></div>
<div class="panel" data-sublabel="fig:forgetting-awd-summary" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/forgetting_awd_summary.svg" width="461" height="475" alt="Without versus with AWD after 300 iterations, one model per task: average change from the base model across GSM8K, MMLU and IFEval, and dev score" loading="lazy"><div class="sub">(b) Without vs. With AWD</div></div>
</div>
<figcaption><span class="fignum">Figure 7.</span> <strong>Forgetting and how to prevent it.</strong> (a) Forgetting across all heterogeneous data stream runs with sampling. (b) AWD on one model per task after 300 iterations: average change from the base model across GSM8K, MMLU and IFEval (top) and dev score (bottom).</figcaption>
</figure>
<p><span class="runin">Anchored weight decay to the rescue.</span> We use anchored weight decay (AWD) (<a class="cite" href="#ref-schweighofer2026overcoming" data-key="schweighofer2026overcoming">Schweighofer et al., 2026</a>) to mitigate forgetting during learning with ES. AWD keeps a copy of the starting weights and, after every ES update, pulls the current weights 0.5% of the way back toward them. The update itself is unchanged, and AWD needs no extra rollouts, data or reward calls. We test it on one model per task: Gemma-3-4B on Countdown, Qwen3.5-4B on Sudoku and Llama-3.1-8B on BIG-Bench. Each pair trains for 300 iterations on the same hardware, once with AWD and once without. <em>We see that AWD removes most of the forgetting</em>, as shown in Figure <a class="xref figref" href="#fig-forgetting-overview">7b</a> (and Figure&nbsp;<a class="xref figref" href="#fig-awd">12</a> in appendix).</p>
<p>After 300 iterations, the average loss across the three benchmarks shrinks from 6.5 to 1.1 points on Countdown, from 9.1 to 2.1 on Sudoku and from 10.7 to 2.5 on BIG-Bench, and no single benchmark ends more than 3.5 points below the base model. This does not come at the cost of learning, as shown in Figure&nbsp;<a class="xref figref" href="#fig-forgetting-overview">7b</a> for every task. The dev score is unchanged on Countdown (0.648 without AWD, 0.654 with it) and slightly lower on Sudoku (0.567 without AWD, 0.533 with it), and neither difference is statistically significant at iteration 300. On BIG-Bench, AWD is actually better: on the trained tasks (0.476 without AWD, 0.493 with it) and on 70 tasks the model never trains on (0.651 without AWD, 0.689 with it, at iteration 300). Therefore, we see that AWD mitigates forgetting to a large extent.</p>
</section>
<section class="sec" id="sec-conclusion" data-label="sec-conclusion" data-num="5">
<h2><span class="secnum">5</span>Conclusion</h2>
<p>We show that continually learning entirely from inference compute is a possibility even today, and this learning can happen potentially for free if we are able to modify our inference process only slightly: instead of serving the exact same model weights to all users, we serve a population of perturbations of a common model that eventually get merged using zeroth-order gradient methods. We call this paradigm <strong>population serving</strong>. When enabled, population serving will allow us to make use of the increasing amount of inference compute available in the world to improve our existing models. Moreover, this improvement happens in the real world, which is the ultimate environment in which a model can be trained. This way, every inference query also directly participates in improving the current version of the model. All this can happen without making inference more expensive, only if we are willing to serve a population of models instead of the exact same copy.</p>
</section>
<section class="sec" id="sec-limitations" data-label="sec-limitations" data-num="6">
<h2><span class="secnum">6</span>Limitations, Challenges and Future Work</h2>
<p>This blog presents a first proof-of-concept study for the paradigm of <strong>population serving</strong>, where we enable gradient-free learning during inference by serving perturbations of the same base model. However, a lot more needs to be done. Below, we list down some limitations of our work that may serve as inspiration for future work in this domain.</p>
<ul class="bullets">
<li>Population quality and behavior: Serving perturbations of the same model needs guarantees on these populations being similar in capability to a single post-trained model. Our early results show this to be true. Watch out for future work on this.</li>
<li>Learning under real use: While we try to tackle this problem with large synthetic and multi-task datasets, the population serving setting needs to be evaluated in real user queries with reward heuristics.</li>
<li>Modeling judge errors: Learning during inference would require learning from different reward heuristics, each of which would be fallible in their own unique ways. Future work should explore errors with reward-heuristics with focus on stabilizing learning during inference.</li>
<li>Maintaining safety and alignment: Continually learning models pose new kinds of safety and alignment challenges. Immediate directions include adding safety classifiers as part of the fitness score assignment for each perturbation as well as internal auditing of merged models before re-serving after every learning iteration.</li>
<li>Infrastructure challenges: Serving perturbations of the same model may add additional infrastructure challenges which need to be solved, including challenges around quantized serving, prefix caching and effective routing and reward attribution.</li>
</ul>
</section>

<details class="post-refs" id="references"><summary><span class="post-refs__label">References</span><span class="post-refs__count">6</span></summary>
<ol class="reflist">
<li id="ref-abdi2026forgetting"><span class="ref-au">Immanuel Abdi, Akshat Gupta, Micah Mok, Alex Lu, Nicholas Lee, and Gopala Anumanchipalli.</span> <span class="ref-ti">Evolutionary Strategies at Scale lead to Catastrophic Forgetting.</span> <em>Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pages 194–204, San Diego, California, United States. Association for Computational Linguistics</em>, 2026. <a class="ref-link" href="https://doi.org/10.18653/v1/2026.acl-short.18" target="_blank" rel="noopener">doi.org/10.18653/v1/2026.acl-short.18</a></li>
<li id="ref-qiu2026es"><span class="ref-au">Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, Yinggan Xu, Roberto Dailey, Elliot Meyerson, Babak Hodjat, and Risto Miikkulainen.</span> <span class="ref-ti">Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning.</span> <em>Proceedings of the 43rd International Conference on Machine Learning</em>, 2026. arXiv:2509.24372. <a class="ref-link" href="https://arxiv.org/abs/2509.24372" target="_blank" rel="noopener">arxiv.org/abs/2509.24372</a></li>
<li id="ref-salimans2017es"><span class="ref-au">Tim Salimans, Jonathan Ho, Xi Chen, Szymon Sidor, and Ilya Sutskever.</span> <span class="ref-ti">Evolution Strategies as a Scalable Alternative to Reinforcement Learning.</span> 2017. arXiv:1703.03864. <a class="ref-link" href="https://arxiv.org/abs/1703.03864" target="_blank" rel="noopener">arxiv.org/abs/1703.03864</a></li>
<li id="ref-schweighofer2026overcoming"><span class="ref-au">Kajetan Schweighofer, Conor F. Hayes, Roberto Dailey, Risto Miikkulainen, and Xin Qiu.</span> <span class="ref-ti">Overcoming Forgetting in LLM Fine-Tuning with Evolution Strategies.</span> arXiv preprint arXiv:2605.30148, 2026. <a class="ref-link" href="https://arxiv.org/abs/2605.30148" target="_blank" rel="noopener">arxiv.org/abs/2605.30148</a></li>
<li id="ref-srivastava2022beyond"><span class="ref-au">Aarohi Srivastava, Abhinav Rastogi, Abhishek Rao, Abu Awal Md Shoeb, Abubakar Abid, Adam Fisch, Adam R. Brown, Adam Santoro, Aditya Gupta, Adrià Garriga-Alonso, and others.</span> <span class="ref-ti">Beyond the imitation game: Quantifying and extrapolating the capabilities of language models.</span> arXiv preprint arXiv:2206.04615, 2022. <a class="ref-link" href="https://arxiv.org/abs/2206.04615" target="_blank" rel="noopener">arxiv.org/abs/2206.04615</a></li>
<li id="ref-zheng2026agentic"><span class="ref-au">Zhi Zheng, Rongsheng Chen, Yunpeng Ba, Zhenkun Wang, Yee Whye Teh, and Wee Sun Lee.</span> <span class="ref-ti">Agentic ESOpt: Fine-Tuning Long-Horizon LLM Agents with Minimal GPU Requirements.</span> arXiv preprint arXiv:2608.17310, 2026. <a class="ref-link" href="https://arxiv.org/abs/2608.17310" target="_blank" rel="noopener">arxiv.org/abs/2608.17310</a></li>
</ol>
</details>
<div class="appendix-divider" id="appendix"><span>Appendix</span></div>
<section class="sec appx" id="app-es-data-streams" data-label="app:es-data-streams" data-num="A">
<h2><span class="secnum">A</span>Detailed Derivation of ES under Data Streams</h2>
<p>In this appendix, we provide the full first-order derivations for the fixed, fresh, and heterogeneous data regimes introduced in the main text. Throughout, perturbations are sampled independently as \(\epsilon_{t,i}\sim\mathcal{N}(0,I)\) and resampled at every iteration. We retain terms up to first order in the perturbation scale <span class="nw">\(\sigma\),</span> writing higher-order terms as <span class="nw">\(\mathcal{O}(\sigma^2)\).</span></p>
<details class="appx-sub" id="app-fixed-data" data-label="app:fixed-data" data-num="A.1">
<summary><h3><span class="secnum">A.1</span>Fixed-Data Regime</h3></summary>
<p>In the fixed-data regime, every perturbation is evaluated on the same batch \(B\) at every iteration. Under greedy decoding, the reward of perturbation \(i\) at iteration \(t\) is</p>
<div class="eq" id="eq-3"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}
=
f_B(\theta_t+\sigma\epsilon_{t,i}).</script></div><span class="eq-num">(3)</span></div>
<p>Taking a first-order Taylor expansion around <span class="nw">\(\theta_t\),</span></p>
<div class="eq" id="eq-4"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}
=
f_B(\theta_t)
+
\sigma\epsilon_{t,i}^{\top}\nabla f_B(\theta_t)
+
\mathcal{O}(\sigma^2).</script></div><span class="eq-num">(4)</span></div>
<p>Averaging over the population gives</p>
<div class="eq" id="eq-5"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
\bar R_t
&=
\frac{1}{N}\sum_{i=1}^{N}R_{t,i} \\
&\approx
\frac{1}{N}\sum_{i=1}^{N}
\left[
f_B(\theta_t)
+
\sigma\epsilon_{t,i}^{\top}\nabla f_B(\theta_t)
\right] \\
&=
f_B(\theta_t)
+
\sigma
\left(
\frac{1}{N}\sum_{i=1}^{N}\epsilon_{t,i}
\right)^{\top}
\nabla f_B(\theta_t) \\
&=
f_B(\theta_t)
+
\sigma\bar\epsilon_t^{\top}\nabla f_B(\theta_t),
\end{aligned}</script></div><span class="eq-num">(5)</span></div>
<p>where</p>
<div class="eq" id="eq-6"><div class="eq-body"><script type="math/tex; mode=display">\bar\epsilon_t
\equiv
\frac{1}{N}\sum_{i=1}^{N}\epsilon_{t,i}.</script></div><span class="eq-num">(6)</span></div>
<p>Subtracting the population mean therefore gives</p>
<div class="eq" id="eq-7"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}-\bar R_t
\approx
\sigma
(\epsilon_{t,i}-\bar\epsilon_t)^{\top}
\nabla f_B(\theta_t).</script></div><span class="eq-num">(7)</span></div>
<p>Substituting this into the ES update gives</p>
<div class="eq" id="eq-8"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
\Delta\theta_t
&\equiv
\theta_{t+1}-\theta_t \\
&\approx
\frac{\alpha\sigma}{Ns_t}
\sum_{i=1}^{N}
\epsilon_{t,i}
(\epsilon_{t,i}-\bar\epsilon_t)^{\top}
\nabla f_B(\theta_t).
\end{aligned}</script></div><span class="eq-num">(8)</span></div>
<p>The sum can be rewritten as</p>
<div class="eq" id="eq-9"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
\sum_{i=1}^{N}
\epsilon_{t,i}
(\epsilon_{t,i}-\bar\epsilon_t)^\top
&=
\sum_{i=1}^{N}
\left[
(\epsilon_{t,i}-\bar\epsilon_t)+\bar\epsilon_t
\right]
(\epsilon_{t,i}-\bar\epsilon_t)^\top \\
&=
\sum_{i=1}^{N}
(\epsilon_{t,i}-\bar\epsilon_t)
(\epsilon_{t,i}-\bar\epsilon_t)^\top,
\end{aligned}</script></div><span class="eq-num">(9)</span></div>
<p>because <span class="nw">\(\sum_i(\epsilon_{t,i}-\bar\epsilon_t)=0\).</span> Defining the empirical perturbation covariance</p>
<div class="eq" id="eq-10"><div class="eq-body"><script type="math/tex; mode=display">\Sigma_{\epsilon,t}
\equiv
\frac{1}{N}
\sum_{i=1}^{N}
(\epsilon_{t,i}-\bar\epsilon_t)
(\epsilon_{t,i}-\bar\epsilon_t)^\top,</script></div><span class="eq-num">(10)</span></div>
<p>the one-step update becomes</p>
<div class="eq" id="eq-app-fixed-update"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\Delta\theta_t
\approx
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\nabla f_B(\theta_t).
}</script></div><span class="eq-num">(11)</span></div>
<p>For i.i.d. isotropic Gaussian perturbations,</p>
<div class="eq" id="eq-12"><div class="eq-body"><script type="math/tex; mode=display">\mathbb{E}[\Sigma_{\epsilon,t}]
=
\left(1-\frac{1}{N}\right)I,</script></div><span class="eq-num">(12)</span></div>
<p>and \(\Sigma_{\epsilon,t}\rightarrow I\) as the population size grows. For finite <span class="nw">\(N\),</span> however, the empirical covariance differs from the identity; in particular, when <span class="nw">\(N\ll d\),</span> it has rank at most <span class="nw">\(N-1\).</span> Thus, even in the fixed-data regime, an individual ES update is a finite-population estimate of the gradient direction.</p>
<p>Reward normalization also determines the magnitude of the update. Under the same first-order approximation,</p>
<div class="eq" id="eq-13"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
s_t^2
&=
\frac{1}{N}\sum_{i=1}^{N}
(R_{t,i}-\bar R_t)^2 \\
&\approx
\sigma^2
\nabla f_B(\theta_t)^\top
\Sigma_{\epsilon,t}
\nabla f_B(\theta_t).
\end{aligned}</script></div><span class="eq-num">(13)</span></div>
<p>Consequently,</p>
<div class="eq" id="eq-14"><div class="eq-body"><script type="math/tex; mode=display">\Delta\theta_t
\approx
\alpha
\frac{
\Sigma_{\epsilon,t}\nabla f_B(\theta_t)
}{
\sqrt{
\nabla f_B(\theta_t)^\top
\Sigma_{\epsilon,t}
\nabla f_B(\theta_t)
}
}.</script></div><span class="eq-num">(14)</span></div>
<p>As \(N\rightarrow\infty\) and <span class="nw">\(\Sigma_{\epsilon,t}\rightarrow I\),</span></p>
<div class="eq" id="eq-15"><div class="eq-body"><script type="math/tex; mode=display">\Delta\theta_t
\longrightarrow
\alpha
\frac{
\nabla f_B(\theta_t)
}{
\|\nabla f_B(\theta_t)\|
}.</script></div><span class="eq-num">(15)</span></div>
<p>Thus, under the first-order approximation, z-score-normalized fixed-data ES approaches normalized gradient ascent as the population grows.</p>
<p>Across \(T\) iterations, the cumulative parameter change is</p>
<div class="eq" id="eq-app-fixed-cumulative"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\theta_T-\theta_0
\approx
\sum_{t=0}^{T-1}
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\nabla f_B(\theta_t).
}</script></div><span class="eq-num">(16)</span></div>
<p>Although the same batch \(B\) is reused at every iteration, the gradient cannot be taken outside the summation because it is evaluated at the evolving parameters <span class="nw">\(\theta_t\).</span></p>
</details>
<details class="appx-sub" id="app-fresh-data" data-label="app:fresh-data" data-num="A.2">
<summary><h3><span class="secnum">A.2</span>Fresh-Data Regime</h3></summary>
<p>In the fresh-data regime, all perturbations share the same batch within an iteration, but a new batch is used at every iteration:</p>
<div class="eq" id="eq-17"><div class="eq-body"><script type="math/tex; mode=display">B_{t,i}=B_t
\qquad \forall i.</script></div><span class="eq-num">(17)</span></div>
<p>For greedy decoding, perturbation \(i\) receives reward</p>
<div class="eq" id="eq-18"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}
=
f_{B_t}(\theta_t+\sigma\epsilon_{t,i})
\approx
f_{B_t}(\theta_t)
+
\sigma\epsilon_{t,i}^{\top}
\nabla f_{B_t}(\theta_t)
+
\mathcal{O}(\sigma^2).</script></div><span class="eq-num">(18)</span></div>
<p>Because the same \(B_t\) is shared by all perturbations within iteration <span class="nw">\(t\),</span> the population mean has exactly the same structure as in the fixed regime,</p>
<div class="eq" id="eq-19"><div class="eq-body"><script type="math/tex; mode=display">\bar R_t
\approx
f_{B_t}(\theta_t)
+
\sigma\bar\epsilon_t^\top
\nabla f_{B_t}(\theta_t),</script></div><span class="eq-num">(19)</span></div>
<p>so that</p>
<div class="eq" id="eq-20"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}-\bar R_t
\approx
\sigma
(\epsilon_{t,i}-\bar\epsilon_t)^\top
\nabla f_{B_t}(\theta_t).</script></div><span class="eq-num">(20)</span></div>
<p>The one-step update is therefore</p>
<div class="eq" id="eq-app-fresh-update"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\Delta\theta_t
\approx
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\nabla f_{B_t}(\theta_t).
}</script></div><span class="eq-num">(21)</span></div>
<p>Thus, the fixed and fresh regimes are identical in form within a single iteration. The distinction appears across iterations: fixed-data ES repeatedly optimizes the same empirical reward function <span class="nw">\(f_B\),</span> whereas fresh-data ES follows the gradients of newly sampled batches.</p>
<p>Summing over \(T\) iterations,</p>
<div class="eq" id="eq-app-fresh-cumulative"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\theta_T-\theta_0
\approx
\sum_{t=0}^{T-1}
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\nabla f_{B_t}(\theta_t).
}</script></div><span class="eq-num">(22)</span></div>
<p>If \(B_t\) is independently sampled from a deployment distribution <span class="nw">\(\mathcal{D}\),</span> define</p>
<div class="eq" id="eq-23"><div class="eq-body"><script type="math/tex; mode=display">F(\theta)
\equiv
\mathbb{E}_{B\sim\mathcal{D}}
\left[f_B(\theta)\right].</script></div><span class="eq-num">(23)</span></div>
<p>Under the usual regularity conditions,</p>
<div class="eq" id="eq-24"><div class="eq-body"><script type="math/tex; mode=display">\mathbb{E}_{B_t}
\left[
\nabla f_{B_t}(\theta)
\right]
=
\nabla F(\theta).</script></div><span class="eq-num">(24)</span></div>
<p>Fresh-data ES is therefore analogous to minibatch stochastic gradient ascent: each iteration uses a fresh stochastic estimate of the population reward gradient, but the direction is estimated through ES perturbations rather than backpropagation and is additionally affected by reward normalization.</p>
<p>This distinction makes the fresh regime a useful control. Moving from fixed to fresh removes data reuse across iterations while preserving shared evaluation within each population. Moving from fresh to heterogeneous evaluation additionally removes shared data across perturbations.</p>
<p>If stochastic rather than greedy decoding is used in the fresh regime, sampling variation introduces an additional sampling-noise term, but there is still no data-luck term within an iteration because all perturbations share the same batch.</p>
</details>
<details class="appx-sub" id="app-heterogeneous-data" data-label="app:heterogeneous-data" data-num="A.3">
<summary><h3><span class="secnum">A.3</span>Heterogeneous-Data Regime</h3></summary>
<p>In the heterogeneous regime, each perturbation receives its own batch <span class="nw">\(B_{t,i}\).</span> We additionally allow stochastic decoding. Let \(f_{B_{t,i}}(\theta)\) denote the expected reward on batch <span class="nw">\(B_{t,i}\),</span> and let \(\eta_{t,i}\) denote the deviation of the realized reward from this expectation due to stochastic generation. By construction,</p>
<div class="eq" id="eq-25"><div class="eq-body"><script type="math/tex; mode=display">\mathbb{E}
\left[
\eta_{t,i}
\mid
B_{t,i},\epsilon_{t,i},\theta_t
\right]
=
0.</script></div><span class="eq-num">(25)</span></div>
<p>Setting <span class="nw">\(\eta_{t,i}=0\)</span> recovers the heterogeneous-data regime with greedy decoding.</p>
<p>The realized reward is</p>
<div class="eq" id="eq-26"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}
=
f_{B_{t,i}}(\theta_t+\sigma\epsilon_{t,i})
+
\eta_{t,i}.</script></div><span class="eq-num">(26)</span></div>
<p>A first-order Taylor expansion gives</p>
<div class="eq" id="eq-app-heterogeneous-reward"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}
\approx
f_{B_{t,i}}(\theta_t)
+
\eta_{t,i}
+
\sigma\epsilon_{t,i}^{\top}
\nabla f_{B_{t,i}}(\theta_t)
+
\mathcal{O}(\sigma^2).</script></div><span class="eq-num">(27)</span></div>
<p>The population mean is</p>
<div class="eq" id="eq-app-heterogeneous-mean"><div class="eq-body"><script type="math/tex; mode=display">\bar R_t
\approx
\frac{1}{N}\sum_{j=1}^{N}
f_{B_{t,j}}(\theta_t)
+
\bar\eta_t
+
\frac{\sigma}{N}
\sum_{j=1}^{N}
\epsilon_{t,j}^{\top}
\nabla f_{B_{t,j}}(\theta_t),</script></div><span class="eq-num">(28)</span></div>
<p>where</p>
<div class="eq" id="eq-29"><div class="eq-body"><script type="math/tex; mode=display">\bar\eta_t
\equiv
\frac{1}{N}\sum_{j=1}^{N}\eta_{t,j}.</script></div><span class="eq-num">(29)</span></div>
<p>Unlike in the fixed and fresh regimes, neither the unperturbed reward nor its gradient is shared across the entire population. Subtracting the population mean gives</p>
<div class="eq" id="eq-app-heterogeneous-centered"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
R_{t,i}-\bar R_t
\approx\;&
\underbrace{
f_{B_{t,i}}(\theta_t)
-
\frac{1}{N}\sum_{j=1}^{N}
f_{B_{t,j}}(\theta_t)
}_{\delta_{t,i}}
+
\underbrace{
\eta_{t,i}-\bar\eta_t
}_{\nu_{t,i}}
\\
&+
\sigma
\left[
\epsilon_{t,i}^{\top}
\nabla f_{B_{t,i}}(\theta_t)
-
\frac{1}{N}\sum_{j=1}^{N}
\epsilon_{t,j}^{\top}
\nabla f_{B_{t,j}}(\theta_t)
\right].
\end{aligned}</script></div><span class="eq-num">(30)</span></div>
<p>We define</p>
<div class="eq" id="eq-31"><div class="eq-body"><script type="math/tex; mode=display">\delta_{t,i}
\equiv
f_{B_{t,i}}(\theta_t)
-
\frac{1}{N}\sum_{j=1}^{N}
f_{B_{t,j}}(\theta_t)</script></div><span class="eq-num">(31)</span></div>
<p>as the <em>data luck</em> of perturbation <span class="nw">\(i\).</span> It captures whether that perturbation happens to receive a batch on which the current unperturbed model performs better or worse than on the batches received by the rest of the population.</p>
<p>Similarly,</p>
<div class="eq" id="eq-32"><div class="eq-body"><script type="math/tex; mode=display">\nu_{t,i}
\equiv
\eta_{t,i}-\bar\eta_t</script></div><span class="eq-num">(32)</span></div>
<p>is its <em>sampling luck</em>, capturing whether stochastic generation happens to produce a more or less favorable realized reward than the population average.</p>
<p>Both quantities are centered:</p>
<div class="eq" id="eq-33"><div class="eq-body"><script type="math/tex; mode=display">\sum_{i=1}^{N}\delta_{t,i}
=
\sum_{i=1}^{N}\nu_{t,i}
=
0.</script></div><span class="eq-num">(33)</span></div>
<p>This centering explains why the corresponding update depends on perturbation directions relative to the population mean. More generally, for any centered scalar weights \(w_{t,i}\) satisfying <span class="nw">\(\sum_i w_{t,i}=0\),</span></p>
<div class="eq" id="eq-34"><div class="eq-body"><script type="math/tex; mode=display">\sum_{i=1}^{N}
w_{t,i}\epsilon_{t,i}
=
\sum_{i=1}^{N}
w_{t,i}
(\epsilon_{t,i}-\bar\epsilon_t).</script></div><span class="eq-num">(34)</span></div>
<p>Thus, ES associates relative reward advantages with relative perturbation directions.</p>
<p>We next separate the perturbation-dependent reward term into an average-gradient signal and a residual. Define</p>
<div class="eq" id="eq-35"><div class="eq-body"><script type="math/tex; mode=display">\overline{\nabla f}_t
\equiv
\frac{1}{N}
\sum_{i=1}^{N}
\nabla f_{B_{t,i}}(\theta_t).</script></div><span class="eq-num">(35)</span></div>
<p>Each batch-specific gradient can then be decomposed as</p>
<div class="eq" id="eq-36"><div class="eq-body"><script type="math/tex; mode=display">\nabla f_{B_{t,i}}(\theta_t)
=
\overline{\nabla f}_t
+
\left[
\nabla f_{B_{t,i}}(\theta_t)
-
\overline{\nabla f}_t
\right].</script></div><span class="eq-num">(36)</span></div>
<p>Using this decomposition, the gradient-dependent portion of the ES update becomes</p>
<div class="eq" id="eq-37"><div class="eq-body"><script type="math/tex; mode=display">\begin{aligned}
&
\frac{\alpha\sigma}{Ns_t}
\sum_{i=1}^{N}
(\epsilon_{t,i}-\bar\epsilon_t)
\epsilon_{t,i}^{\top}
\nabla f_{B_{t,i}}(\theta_t)
\\
&=
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\overline{\nabla f}_t
+
\frac{\alpha\sigma}{Ns_t}
\sum_{i=1}^{N}
(\epsilon_{t,i}-\bar\epsilon_t)
\epsilon_{t,i}^{\top}
\left[
\nabla f_{B_{t,i}}(\theta_t)
-
\overline{\nabla f}_t
\right].
\end{aligned}</script></div><span class="eq-num">(37)</span></div>
<p>We denote the second term by</p>
<div class="eq" id="eq-app-zeta"><div class="eq-body"><script type="math/tex; mode=display">\zeta_t
\equiv
\frac{\alpha\sigma}{Ns_t}
\sum_{i=1}^{N}
(\epsilon_{t,i}-\bar\epsilon_t)
\epsilon_{t,i}^{\top}
\left[
\nabla f_{B_{t,i}}(\theta_t)
-
\overline{\nabla f}_t
\right].</script></div><span class="eq-num">(38)</span></div>
<p>This residual captures the finite-population effect of the fact that heterogeneous batches can have different local reward gradients.</p>
<p>Combining the terms gives the one-step heterogeneous update,</p>
<div class="eq" id="eq-app-heterogeneous-update"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\Delta\theta_t
\approx
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\overline{\nabla f}_t
+
\frac{\alpha}{Ns_t}
\sum_{i=1}^{N}
(\delta_{t,i}+\nu_{t,i})
(\epsilon_{t,i}-\bar\epsilon_t)
+
\zeta_t.
}</script></div><span class="eq-num">(39)</span></div>
<p>The first term is the useful average-gradient signal. The second captures accidental correlations between data or sampling luck and the perturbation directions sampled in a finite population. The final term captures variation in the local gradients of the heterogeneous batches.</p>
<p>Under independent assignment of batches to perturbations, the numerator of the data-luck term has zero expectation over the sampled perturbations. Because \(\eta_{t,i}\) is defined as a conditionally mean-zero sampling deviation, the numerator of the sampling-luck term is likewise zero in expectation. Conditional on the batches, the numerator of the residual in Eq.&nbsp;<a class="xref eqref" href="#eq-app-zeta">38</a> also has zero expectation over i.i.d. isotropic perturbations, since the batch-gradient deviations sum to zero.</p>
<p>These observations explain why heterogeneous evaluation need not introduce a systematic parameter-space direction: the additional terms arise from finite-population correlations between reward variation and random perturbation directions. However, Eq.&nbsp;<a class="xref eqref" href="#eq-app-heterogeneous-update">39</a> uses z-score-normalized rewards, and \(s_t\) is itself a random quantity computed from the same rewards. The zero-mean statements above therefore apply directly to the corresponding unnormalized numerators; exact unbiasedness of the fully normalized estimator does not follow without additional assumptions. When \(s_t\) is treated as a common scalar or concentrates around its population value, the same directional interpretation applies.</p>
<p>Heterogeneity can also affect the update through the reward normalization itself. Define</p>
<div class="eq" id="eq-40"><div class="eq-body"><script type="math/tex; mode=display">a_{t,i}
\equiv
\epsilon_{t,i}^{\top}
\nabla f_{B_{t,i}}(\theta_t),
\qquad
\bar a_t
\equiv
\frac{1}{N}\sum_{i=1}^{N}a_{t,i}.</script></div><span class="eq-num">(40)</span></div>
<p>From Eq.&nbsp;<a class="xref eqref" href="#eq-app-heterogeneous-centered">30</a>,</p>
<div class="eq" id="eq-41"><div class="eq-body"><script type="math/tex; mode=display">R_{t,i}-\bar R_t
\approx
\delta_{t,i}
+
\nu_{t,i}
+
\sigma(a_{t,i}-\bar a_t),</script></div><span class="eq-num">(41)</span></div>
<p>and hence</p>
<div class="eq" id="eq-app-heterogeneous-reward-variance"><div class="eq-body"><script type="math/tex; mode=display">s_t^2
\approx
\frac{1}{N}
\sum_{i=1}^{N}
\left[
\delta_{t,i}
+
\nu_{t,i}
+
\sigma(a_{t,i}-\bar a_t)
\right]^2.</script></div><span class="eq-num">(42)</span></div>
<p>Thus, data and sampling variation can affect heterogeneous ES in two ways. First, they can create accidental finite-population directions through Eq.&nbsp;<a class="xref eqref" href="#eq-app-heterogeneous-update">39</a>. Second, they contribute directly to the reward variation used for normalization. When these nuisance components are approximately uncorrelated with the useful perturbation-dependent signal, they increase the reward variance and therefore dilute the relative contribution of the gradient signal after normalization.</p>
<p>Finally, summing the one-step update over \(T\) iterations gives</p>
<div class="eq" id="eq-app-heterogeneous-cumulative"><div class="eq-body"><script type="math/tex; mode=display">\boxed{
\begin{aligned}
\theta_T-\theta_0
\approx\;&
\sum_{t=0}^{T-1}
\frac{\alpha\sigma}{s_t}
\Sigma_{\epsilon,t}
\overline{\nabla f}_t \\
&+
\sum_{t=0}^{T-1}
\frac{\alpha}{Ns_t}
\sum_{i=1}^{N}
(\delta_{t,i}+\nu_{t,i})
(\epsilon_{t,i}-\bar\epsilon_t) \\
&+
\sum_{t=0}^{T-1}\zeta_t.
\end{aligned}
}</script></div><span class="eq-num">(43)</span></div>
<p>The perturbations are independently resampled at each iteration. Consequently, even if a particular serving arm were systematically assigned easier or harder data, that arm would generally correspond to a different parameter-space direction at the next iteration. Persistent arm-level reward differences therefore do not by themselves imply a persistent directional bias; such a bias requires reward variation to become systematically correlated with perturbation direction.</p>
<p>The cumulative expressions make the distinction between the three regimes explicit. Fixed-data ES repeatedly follows the reward gradient of the same empirical batch; fresh-data ES follows a sequence of shared minibatch gradients; and heterogeneous-data ES retains an average-gradient signal while introducing additional finite-population variation from differences in the data and sampled generations encountered by individual perturbations. The experiments in the main text test whether this remaining signal is sufficiently strong for learning under the relatively small populations used in practice.</p>
</details>
</section>
<section class="sec appx" id="app-additional-results" data-label="app:additional-results" data-num="B">
<h2><span class="secnum">B</span>Additional Results</h2>
<details class="appx-sub" id="app-all-models" data-label="app:all-models" data-num="B.1">
<summary><h3><span class="secnum">B.1</span>All Models under the Four Data Regimes</h3></summary>
<p>Figures&nbsp;<a class="xref figref" href="#fig-countdown-arms">8</a> and&nbsp;<a class="xref figref" href="#fig-sudoku-arms">9</a> show the learning curves for every model we trained on Countdown and Agentic Sudoku under all four data regimes; the main text shows one model per task. Giving each perturbation its own data (Hetero) costs little relative to the shared-data regimes for every model, and on OLMo-2 it is the best of the four. Sampled decoding (Hetero+Sample) costs most on OLMo-2 on Countdown and about five points on both Sudoku models.</p>
<figure class="fig grid-2" data-label="fig:countdown-arms" id="fig-countdown-arms">
<div class="panels">
<div class="panel" data-sublabel="fig:countdown-qwen25-7b" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/countdown_qwen25_7b.svg" width="461" height="310" alt="Countdown learning curves for Qwen2.5-7B-Instruct under the four data streams" loading="lazy"><div class="sub">(a) Qwen2.5-7B-Instruct</div></div>
<div class="panel" data-sublabel="fig:countdown-llama31-8b" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/countdown_llama31_8b.svg" width="461" height="310" alt="Countdown learning curves for Llama-3.1-8B-Instruct under the Fixed (ES), Fresh, Hetero and Deployment data streams" loading="lazy"><div class="sub">(b) Llama-3.1-8B-Instruct</div></div>
<div class="panel" data-sublabel="fig:countdown-gemma3-4b" data-letter="c"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/countdown_gemma3_4b.svg" width="461" height="310" alt="Countdown learning curves for Gemma-3-4B-it under the four data streams" loading="lazy"><div class="sub">(c) Gemma-3-4B-it</div></div>
<div class="panel" data-sublabel="fig:countdown-olmo2-7b" data-letter="d"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/countdown_olmo2_7b.svg" width="461" height="310" alt="Countdown learning curves for OLMo-2-7B-Instruct under the four data streams" loading="lazy"><div class="sub">(d) OLMo-2-7B-Instruct</div></div>
</div>
<figcaption><span class="fignum">Figure 8.</span> Countdown under the four data regimes, all four models. Held-out (dev) score over 300 ES iterations with 30 perturbations and 200 problems per perturbation per iteration; numbers at the right edge are the final scores.</figcaption>
</figure>
<figure class="fig grid-2 medium" data-label="fig:sudoku-arms" id="fig-sudoku-arms">
<div class="panels">
<div class="panel" data-sublabel="fig:sudoku-q35-4b" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/sudoku_q35_4b.svg" width="461" height="310" alt="Agentic Sudoku learning curves for Qwen3.5-4B under the four data streams" loading="lazy"><div class="sub">(a) Qwen3.5-4B</div></div>
<div class="panel" data-sublabel="fig:sudoku-q35-9b" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/sudoku_q35_9b.svg" width="461" height="310" alt="Agentic Sudoku learning curves for Qwen3.5-9B under the four data streams" loading="lazy"><div class="sub">(b) Qwen3.5-9B</div></div>
</div>
<figcaption><span class="fignum">Figure 9.</span> Agentic Sudoku under the four data regimes, both models. The model fills the 15 blank cells of a \(9\times9\) grid, placing one digit per turn, and earns a reward of 1 only if the final grid is a valid solution with every given digit intact. Dev is the fraction of 1,000 held-out puzzles solved, over 500 ES iterations.</figcaption>
</figure>
</details>
<details class="appx-sub" id="app-bigbench" data-label="app:bigbench" data-num="B.2">
<summary><h3><span class="secnum">B.2</span>BIG-Bench: All Models and Per-Category Gains</h3></summary>
<p>Figure&nbsp;<a class="xref figref" href="#fig-bigbench-arms">10</a> shows the BIG-Bench learning curves for all three models under the two deployment-like regimes, and Table&nbsp;<a class="xref tabref" href="#tab-bigbench-categories">1</a> breaks the Hetero+Sample gains down by task category. The gains are broad rather than concentrated: every category improves for Llama-3.1 and Qwen2.5, and nine of ten for OLMo-2.</p>
<figure class="fig grid-3" data-label="fig:bigbench-arms" id="fig-bigbench-arms">
<div class="panels">
<div class="panel" data-sublabel="fig:bigbench-qwen25-7b" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/bigbench_qwen25_7b.svg" width="461" height="310" alt="BIG-Bench dev score for Qwen2.5-7B-Instruct, Hetero versus Deployment" loading="lazy"><div class="sub">(a) Qwen2.5-7B-Instruct</div></div>
<div class="panel" data-sublabel="fig:bigbench-llama31-8b" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/bigbench_llama31_8b.svg" width="461" height="310" alt="BIG-Bench dev score for Llama-3.1-8B-Instruct, Hetero versus Deployment" loading="lazy"><div class="sub">(b) Llama-3.1-8B-Instruct</div></div>
<div class="panel" data-sublabel="fig:bigbench-olmo2-7b" data-letter="c"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/bigbench_olmo2_7b.svg" width="461" height="310" alt="BIG-Bench dev score for OLMo-2-7B-Instruct, Hetero versus Deployment" loading="lazy"><div class="sub">(c) OLMo-2-7B-Instruct</div></div>
</div>
<figcaption><span class="fignum">Figure 10.</span> BIG-Bench: a single model trained on 78 BIG-Bench tasks at once. Dev is the mean reward (exact match or chrF, depending on the task) with greedy decoding on 7,261 held-out examples from the same 78 tasks, over 500 ES iterations. Llama-3.1 uses a step size of <span class="nw">\(2\times10^{-4}\),</span> the other two models <span class="nw">\(5\times10^{-4}\).</span> Numbers at the right edge are the mean of each run's last six evaluations.</figcaption>
</figure>
<figure class="fig tbl" data-label="tab:bigbench-categories" id="tab-bigbench-categories">
<div class="tbl-wrap"><table>
<thead><tr><th class="left">Category</th><th class="center">Tasks</th><th class="right">Qwen2.5-7B</th><th class="right">Llama-3.1-8B</th><th class="right">OLMo-2-7B</th></tr></thead>
<tbody>
<tr><td class="left">Logic</td><td class="center">18</td><td class="right">+0.9</td><td class="right">+3.8</td><td class="right">+5.3</td></tr>
<tr><td class="left">Social</td><td class="center">11</td><td class="right">+1.4</td><td class="right">+2.1</td><td class="right">+5.6</td></tr>
<tr><td class="left">Multilingual</td><td class="center">11</td><td class="right">+0.6</td><td class="right">+5.5</td><td class="right">+1.0</td></tr>
<tr><td class="left">Linguistics</td><td class="center">9</td><td class="right">+5.5</td><td class="right">+9.6</td><td class="right">+7.9</td></tr>
<tr><td class="left">Math</td><td class="center">8</td><td class="right">+7.0</td><td class="right">+6.1</td><td class="right">+5.1</td></tr>
<tr><td class="left">Commonsense</td><td class="center">6</td><td class="right">+2.7</td><td class="right">+5.5</td><td class="right">+10.0</td></tr>
<tr><td class="left">Code</td><td class="center">6</td><td class="right">+2.1</td><td class="right">+11.9</td><td class="right">+4.9</td></tr>
<tr><td class="left">Factual</td><td class="center">4</td><td class="right">+5.4</td><td class="right">+5.0</td><td class="right">+25.6</td></tr>
<tr><td class="left">Other</td><td class="center">3</td><td class="right">+4.4</td><td class="right">+4.5</td><td class="right">+20.1</td></tr>
<tr><td class="left">Reading</td><td class="center">2</td><td class="right">+0.5</td><td class="right">+18.6</td><td class="right">−1.4</td></tr>
<tr class="rule"><td class="left">All</td><td class="center">78</td><td class="right">+2.7</td><td class="right">+5.9</td><td class="right">+6.9</td></tr>
<tr class="sub"><td class="left">&emsp; Start → end</td><td class="center"></td><td class="right">0.505 → 0.532</td><td class="right">0.446 → 0.505</td><td class="right">0.316 → 0.385</td></tr>
</tbody>
</table></div>
<figcaption><span class="fignum">Table 1.</span> Improvement on the 78 trained BIG-Bench tasks by category under Hetero+Sample: change in dev score (points) from the first evaluation to the mean of the last six evaluations, over 500 ES iterations. Dev is the mean reward (exact match or chrF, depending on the task) on held-out examples of the trained tasks.</figcaption>
</figure>
</details>
<details class="appx-sub" id="app-judge-curves" data-label="app:judge-curves" data-num="B.3">
<summary><h3><span class="secnum">B.3</span>Learning Curves for Every Judge</h3></summary>
<p>Figure&nbsp;<a class="xref figref" href="#fig-judge-curves">11</a> shows the full learning curves behind the final scores reported in the main text for the random-error, reward-biased, and input-biased judges.</p>
<figure class="fig grid-2" data-label="fig:judge-curves" id="fig-judge-curves">
<div class="panels">
<div class="panel" data-sublabel="fig:judge-error-rate-curves" data-letter="a"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_error_rate_curves.svg" width="619" height="403" alt="Learning curves for the clean judge and every random-error and reward-biased judge" loading="lazy"><div class="sub">(a) Random-Error and Reward-Biased Judges</div></div>
<div class="panel" data-sublabel="fig:judge-region-curves" data-letter="b"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/judge_region_curves.svg" width="619" height="403" alt="Learning curves for the clean and input-biased judges, on targets 60 to 80 and on other targets" loading="lazy"><div class="sub">(b) Input-Biased Judge</div></div>
</div>
<figcaption><span class="fignum">Figure 11.</span> Learning curves behind Figure&nbsp;<a class="xref figref" href="#fig-judge-errors">5</a>: (a) every random-error and reward-biased judge; (b) the input-biased judge on targets 60&ndash;80 (solid) and on all other targets (dashed).</figcaption>
</figure>
</details>
<details class="appx-sub" id="app-awd" data-label="app:awd" data-num="B.4">
<summary><h3><span class="secnum">B.4</span>Anchored Weight Decay: Full Curves</h3></summary>
<p>Figure&nbsp;<a class="xref figref" href="#fig-awd">12</a> shows, for each of the three model&ndash;task pairs, the dev score, the average change from the base model on the general benchmarks, and the weight drift, with and without AWD.</p>
<figure class="fig grid-3 rows" data-label="fig:awd" id="fig-awd">
<div class="panels">
<div class="rowlabel" data-sublabel="fig:awd-countdown" data-letter="a">(a) Countdown, Gemma-3-4B</div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_countdown_learning.svg" width="461" height="310" alt="Countdown dev score with and without AWD, Gemma-3-4B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_countdown_forgetting.svg" width="461" height="310" alt="Countdown average change from the base model with and without AWD, Gemma-3-4B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_countdown_drift.svg" width="461" height="310" alt="Countdown weight drift with and without AWD, Gemma-3-4B" loading="lazy"></div>
<div class="rowlabel" data-sublabel="fig:awd-sudoku" data-letter="b">(b) Sudoku, Qwen3.5-4B</div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_sudoku_learning.svg" width="461" height="310" alt="Sudoku dev score with and without AWD, Qwen3.5-4B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_sudoku_forgetting.svg" width="461" height="310" alt="Sudoku average change from the base model with and without AWD, Qwen3.5-4B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_sudoku_drift.svg" width="461" height="310" alt="Sudoku weight drift with and without AWD, Qwen3.5-4B" loading="lazy"></div>
<div class="rowlabel" data-sublabel="fig:awd-bigbench" data-letter="c">(c) BIG-Bench, Llama-3.1-8B</div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_bigbench_learning.svg" width="461" height="310" alt="BIG-Bench dev score with and without AWD, Llama-3.1-8B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_bigbench_forgetting.svg" width="461" height="310" alt="BIG-Bench average change from the base model with and without AWD, Llama-3.1-8B" loading="lazy"></div>
<div class="panel"><img src="https://bair.berkeley.edu/static/blog/population-serving/figures/awd_bigbench_drift.svg" width="461" height="310" alt="BIG-Bench weight drift with and without AWD, Llama-3.1-8B" loading="lazy"></div>
</div>
<figcaption><span class="fignum">Figure 12.</span> Learning with and without AWD. Left to right: dev score; average change from the base model across GSM8K, MMLU and IFEval, measured every 50 iterations; and weight drift <span class="nw">\(\|\theta-\theta_0\|/\|\theta_0\|\).</span></figcaption>
</figure>
</details>
</section>

<section class="sec citation">
<h2 id="citation">Citation</h2>
<p>Please cite this post as:</p>
<p class="cite-text">Akshat Gupta, Marquita Ellis, Gopala Anumanchipalli and Leshem Choshen. &ldquo;Learning Continually from Inference Compute.&rdquo; Blog post, November 2026. https://akshat57.github.io/blog/population-serving/</p>
<div class="bibtex"><pre><code>@misc{gupta2026population,
  title        = {Learning Continually from Inference Compute},
  author       = {Gupta, Akshat and Ellis, Marquita and
                  Anumanchipalli, Gopala and Choshen, Leshem},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://akshat57.github.io/blog/population-serving/}},
  note         = {Blog post}
}</code></pre></div>
</section>
</div>
