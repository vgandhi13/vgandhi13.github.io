---
title: Information Theory for LLMs
description: A guide to entropy, cross-entropy, forward and reverse KL divergence, and their connection to SFT and KL-regularized RL.
date: 2026-09-12
updated: 2026-12-07
bibliography:
  - id: chiang2023
    authors: Ted Chiang
    title: "ChatGPT Is a Blurry JPEG of the Web"
    source: The New Yorker
    year: 2023
    url: https://www.newyorker.com/tech/annals-of-technology/chatgpt-is-a-blurry-jpeg-of-the-web
  - id: blier2018
    authors: Léonard Blier and Yann Ollivier
    title: The Description Length of Deep Learning Models
    source: arXiv preprint
    year: 2018
    url: https://arxiv.org/abs/1802.07044
  - id: wolfe2026
    authors: Cameron R. Wolfe
    title: SFT and RL Training Objectives as Forward and Reverse KL Divergence
    source: X
    year: 2026
    url: https://x.com/cwolferesearch/status/2012551263099949143?lang=en
  - id: chen2025
    authors: Howard Chen, Noam Razin, Karthik Narasimhan, and Danqi Chen
    title: "Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting"
    source: "arXiv preprint arXiv:2510.18874"
    year: 2025
    url: https://arxiv.org/abs/2510.18874
---

Information is essentially mathematically quantified surprise.

Throughout this note, let $z$ be an outcome, such as a class, token, or complete sequence, and let $p$ and $q$ be probability distributions over the same outcomes.

## Perplexity

Perplexity measures the uncertainty in a language model's predictions. In simple terms, it indicates how surprised a model is by the actual outcomes. The lower the perplexity, the better the model is at predicting the next word in a sequence, reflecting higher confidence in its predictions.

For a sequence of $N$ tokens $x_1, \dots, x_N$, perplexity is

$$
\mathrm{PPL}(x)=\exp\!\left(-\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(x_i \mid x_{<i})\right).
$$

- $p_\theta(x_i \mid x_{<i})$: the probability the model assigns to the actual token $x_i$, given the tokens before it
- $\frac{1}{N}\sum_{i=1}^{N}$: averages over all $N$ tokens
- $\exp$: undoes the natural logarithm. The result can be read as the number of equally likely choices the model is effectively picking between at each step

<style>
  .ppl-demo {
    --ppl-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --ppl-step: 380ms;
    margin: 1.75rem auto;
  }
  .ppl-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1rem 1.1rem;
  }
  .ppl-title {
    margin: 0 0 0.9rem;
    font-size: 0.78rem;
    letter-spacing: 0.02em;
    color: var(--text-muted);
    text-align: center;
  }
  .ppl-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.6rem 0.65rem;
  }
  .ppl-labels,
  .ppl-cell {
    display: grid;
    min-width: 2.6rem;
    grid-template-rows: repeat(3, auto);
    row-gap: 0.2rem;
    font-family: var(--ppl-mono);
    font-size: 0.85rem;
    text-align: center;
  }
  .ppl-labels {
    text-align: right;
    font-family: inherit;
    font-size: 0.74rem;
    color: var(--text-muted);
    padding-right: 0.2rem;
  }
  .ppl-labels span { line-height: 1.55rem; }
  .ppl-word {
    padding: 0.1rem 0.3rem;
    border-radius: 4px;
    color: var(--heading);
    line-height: 1.35rem;
  }
  .ppl-p { color: var(--link); }
  .ppl-nll { color: var(--text-muted); }
  .ppl-p,
  .ppl-nll { line-height: 1.55rem; }
  .ppl-math {
    margin: 1.1rem 0 0;
    text-align: center;
    font-family: var(--ppl-mono);
    font-size: 0.88rem;
    color: var(--text);
    line-height: 1.7;
  }
  .ppl-math strong { color: var(--heading); }
  .ppl-result { font-size: 1.05rem; }
  .ppl-gloss {
    margin: 0.4rem 0 0;
    text-align: center;
    font-size: 0.82rem;
    color: var(--text-muted);
  }
  .ppl-controls {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    margin-top: 0.9rem;
  }
  .ppl-controls[hidden] { display: none; }
  .ppl-btn {
    padding: 0.28rem 0.9rem;
    background: none;
    border: 1px solid var(--border);
    border-radius: 999px;
    font: inherit;
    font-size: 0.82rem;
    color: var(--text-muted);
    cursor: pointer;
  }
  .ppl-btn:hover,
  .ppl-btn:focus-visible {
    color: var(--link);
    border-color: var(--link);
  }
  /* Base state is the finished diagram, so readers without JS (which never
     adds .is-playing) still see every number. */
  @keyframes ppl-in {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: none; }
  }
  @keyframes ppl-highlight {
    0% { background: transparent; box-shadow: none; }
    10%, 60% { background: var(--diagram-blue); box-shadow: inset 0 0 0 1px var(--diagram-blue-border); }
    100% { background: transparent; box-shadow: none; }
  }
  .ppl-demo.is-playing .ppl-cell .ppl-p,
  .ppl-demo.is-playing .ppl-cell .ppl-nll,
  .ppl-demo.is-playing .ppl-reveal {
    opacity: 0;
    animation: ppl-in 0.45s ease forwards;
  }
  .ppl-demo.is-playing .ppl-cell .ppl-p { animation-delay: calc(var(--i) * var(--ppl-step)); }
  .ppl-demo.is-playing .ppl-cell .ppl-nll { animation-delay: calc(var(--i) * var(--ppl-step) + 150ms); }
  .ppl-demo.is-playing .ppl-cell .ppl-word {
    animation: ppl-highlight 1.1s ease both;
    animation-delay: calc(var(--i) * var(--ppl-step));
  }
  .ppl-demo.is-playing .ppl-reveal { animation-delay: calc(var(--i) * var(--ppl-step) + 400ms); }
  .ppl-demo.is-paused * { animation-play-state: paused !important; }
  @media (prefers-reduced-motion: reduce) {
    .ppl-demo.is-playing .ppl-cell .ppl-p,
    .ppl-demo.is-playing .ppl-cell .ppl-nll,
    .ppl-demo.is-playing .ppl-cell .ppl-word,
    .ppl-demo.is-playing .ppl-reveal {
      opacity: 1;
      animation: none;
    }
    .ppl-pause { display: none; }
  }
  @media (max-width: 640px) {
    .ppl-math { font-size: 0.8rem; }
  }
</style>

<figure class="ppl-demo" id="ppl-demo">
  <div class="ppl-panel" role="img" aria-label="Worked example. For the sentence 'How surprised the model is, on average, by the correct next words.', the model assigns each correct next word a probability: 0.3, 0.4, 0.6, 0.7, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.4. Taking minus the log of each and averaging gives 0.779. Perplexity is e to the 0.779, about 2.18.">
    <p class="ppl-title">Scoring each correct next word, one token at a time</p>
    <div class="ppl-row">
    <div class="ppl-labels" aria-hidden="true"><span>token</span><span>p</span><span>−ln p</span></div>
    <div class="ppl-cell" style="--i:0"><span class="ppl-word">How</span><span class="ppl-p">0.3</span><span class="ppl-nll">1.20</span></div>
    <div class="ppl-cell" style="--i:1"><span class="ppl-word">surprised</span><span class="ppl-p">0.4</span><span class="ppl-nll">0.92</span></div>
    <div class="ppl-cell" style="--i:2"><span class="ppl-word">the</span><span class="ppl-p">0.6</span><span class="ppl-nll">0.51</span></div>
    <div class="ppl-cell" style="--i:3"><span class="ppl-word">model</span><span class="ppl-p">0.7</span><span class="ppl-nll">0.36</span></div>
    <div class="ppl-cell" style="--i:4"><span class="ppl-word">is,</span><span class="ppl-p">0.3</span><span class="ppl-nll">1.20</span></div>
    <div class="ppl-cell" style="--i:5"><span class="ppl-word">on</span><span class="ppl-p">0.4</span><span class="ppl-nll">0.92</span></div>
    <div class="ppl-cell" style="--i:6"><span class="ppl-word">average,</span><span class="ppl-p">0.5</span><span class="ppl-nll">0.69</span></div>
    <div class="ppl-cell" style="--i:7"><span class="ppl-word">by</span><span class="ppl-p">0.6</span><span class="ppl-nll">0.51</span></div>
    <div class="ppl-cell" style="--i:8"><span class="ppl-word">the</span><span class="ppl-p">0.4</span><span class="ppl-nll">0.92</span></div>
    <div class="ppl-cell" style="--i:9"><span class="ppl-word">correct</span><span class="ppl-p">0.5</span><span class="ppl-nll">0.69</span></div>
    <div class="ppl-cell" style="--i:10"><span class="ppl-word">next</span><span class="ppl-p">0.6</span><span class="ppl-nll">0.51</span></div>
    <div class="ppl-cell" style="--i:11"><span class="ppl-word">words.</span><span class="ppl-p">0.4</span><span class="ppl-nll">0.92</span></div>
    </div>
    <p class="ppl-math ppl-reveal" style="--i:12">average −ln p = 9.35 / 12 = <strong>0.779</strong></p>
    <p class="ppl-math ppl-result ppl-reveal" style="--i:14">PPL = e<sup>0.779</sup> ≈ <strong>2.18</strong></p>
    <p class="ppl-gloss ppl-reveal" style="--i:15">On average, the model is about as unsure as if it were choosing between ~2 equally likely words.</p>
  </div>
  <div class="ppl-controls" hidden>
    <button type="button" class="ppl-btn ppl-pause" aria-pressed="false">❚❚ pause</button>
    <button type="button" class="ppl-btn ppl-replay">↺ replay</button>
  </div>
  <figcaption>Perplexity, built up word by word. Example adapted from an <a href="https://www.youtube.com/watch?v=h_aA1-R70E8&t=520s">a16z video</a>.</figcaption>
</figure>

<script>
  (() => {
    const demo = document.getElementById('ppl-demo');
    if (!demo) return;
    const controls = demo.querySelector('.ppl-controls');
    const pauseBtn = demo.querySelector('.ppl-pause');
    const setPaused = (paused) => {
      demo.classList.toggle('is-paused', paused);
      pauseBtn.setAttribute('aria-pressed', String(paused));
      pauseBtn.textContent = paused ? '▶ play' : '❚❚ pause';
    };
    const play = () => {
      setPaused(false);
      demo.classList.remove('is-playing');
      void demo.offsetWidth; // force reflow so the animations restart
      demo.classList.add('is-playing');
    };
    controls.hidden = false;
    demo.querySelector('.ppl-replay').addEventListener('click', play);
    pauseBtn.addEventListener('click', () => setPaused(!demo.classList.contains('is-paused')));
    // Start when the reader scrolls to it, not on page load.
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          play();
          io.disconnect();
        }
      }, { threshold: 0.4 });
      io.observe(demo);
    } else {
      play();
    }
  })();
</script>

## Negative Log-Likelihood

Suppose an observed outcome is $z$ and a model assigns it probability $q(z)$. Its likelihood is $q(z)$, so its **negative log-likelihood (NLL)** is

$$
\mathcal{L}_{\mathrm{NLL}}(z;q)
=
-\log q(z).
$$

A likely outcome has a small NLL, while an outcome assigned near-zero probability has a very large NLL. For a dataset of $N$ observed outcomes $z_1,\ldots,z_N$, the average loss is

$$
\mathcal{L}_{\mathrm{NLL}}(q)
=
-\frac{1}{N}\sum_{n=1}^{N}\log q(z_n).
$$

When the observations are drawn from a distribution $p$, the expected NLL under $p$ is the cross-entropy $H(p,q)$ defined below.

## Entropy

In information theory, entropy ($H$) measures the average uncertainty, surprise, or information content in a distribution of messages or data. The concept was introduced by Claude Shannon.

For a distribution $p$, entropy is

$$
H(p)=-\sum_z p(z)\log p(z).
$$

For example:

- A concentrated distribution such as $(0.99,0.01)$ has low entropy.
- A flat distribution such as $(0.5,0.5)$ has high entropy.

Equivalently, entropy is the expected surprise when outcomes come from $p$ and are evaluated using $p$ itself:

$$
H(p)=\mathbb{E}_{z\sim p}\!\left[-\log p(z)\right].
$$

## Cross-Entropy

Cross-entropy measures how well a distribution $q$ predicts outcomes distributed according to a target distribution $p$:

$$
H(p,q)=-\sum_z p(z)\log q(z).
$$

This form comes from expected negative log-likelihood. For one outcome $z$, the loss under $q$ is $-\log q(z)$. Because $p$ produces that outcome with probability $p(z)$, averaging the loss over outcomes from $p$ gives

$$
\mathbb{E}_{z\sim p}\!\left[-\log q(z)\right]
=\sum_z p(z)\left[-\log q(z)\right]
=H(p,q).
$$

Here, $p(z)$ determines how much weight the target distribution gives outcome $z$, while $-\log q(z)$ measures how poorly $q$ predicts it.

## Language Modeling and Shannon

A language model assigns probabilities to strings:

$$
p_\theta(x)=\prod_i p_\theta(x_i \mid x_{<i}).
$$

A language model is, at its core, a text compressor. [[1]](#ref-chiang2023) A model that assigns high probability to data can encode that data efficiently. A model's quality (its perplexity, or equivalently its cross-entropy) corresponds directly to its effectiveness as a compressor. The number of bits needed to encode a string $x$ under a model $\theta$ is its negative log-likelihood:

$$
\mathrm{bits}_\theta(x)=-\sum_i \log_2 p_\theta(x_i \mid x_{<i}).
$$

| Symbol | Meaning |
| --- | --- |
| $\theta$ | The language model's parameters |
| $x$ | The text being encoded |
| $x_i$ | The current token |
| $x_{<i}$ | All preceding tokens |
| $p_\theta$ | Probability assigned by the model |
| $-\log_2$ | Converts probability into bits |
| $\sum_i$ | Adds up the information across all tokens |

Essentially, you go through the entire dataset, token by token, asking the model how surprised it is by each token, and add up those values.

Here, bits measure how much information a piece of text contains relative to what the model already knows. We define it this way because, instead of measuring the actual file size of some text, we are measuring how efficiently a language model could compress it. The more predictable an outcome is, the fewer bits of information it contains.[^bits-intuition]

Given some fixed-size training dataset, we can directly convert loss to bits learned by $\theta$. [[2]](#ref-blier2018) As a model's loss drops, the amount it stores about the training data rises, and we can measure this exactly in bits.

<figure class="narrow">
  <img src="/images/notes/loss-to-bits-training-curve.png" width="544" alt="Training curve over about 4,000 steps on a log scale. Training loss falls from about 5 bits per token to near 0, while storage in bits rises from 0 to about 6.7 KB, approaching the dashed dataset-size line." style="background: white;" />
  <figcaption>Training loss and stored bits over one training run. Stored bits approach the dataset's size (dashed line) as loss falls. Source: <a href="https://engram.com/blog/lora-size">Engram, Figure 1</a>.</figcaption>
</figure>

## KL Divergence

KL divergence measures how one probability distribution differs from another. For discrete distributions, it is[^kl-discrete-example]

$$
D_{\mathrm{KL}}(p\parallel q)
=
\sum_z p(z)\log\frac{p(z)}{q(z)}.
$$

For continuous distributions with densities $p(z)$ and $q(z)$, the sum becomes an integral:

$$
D_{\mathrm{KL}}(p\parallel q)
=
\int p(z)\log\frac{p(z)}{q(z)}\,dz.
$$

KL divergence can also be written as an expectation. When $p$ is the target distribution and $q$ is the approximation, the direction from $p$ to $q$ is called **forward KL**:

$$
\begin{aligned}
D_{\mathrm{KL}}(p\parallel q)
&=
\mathbb{E}_{z\sim p}
\!\left[\log\frac{p(z)}{q(z)}\right] \\
&=
\mathbb{E}_{z\sim p}
\!\left[\log p(z)-\log q(z)\right].
\end{aligned}
$$

Swapping the arguments gives the **reverse KL**:

$$
\begin{aligned}
D_{\mathrm{KL}}(q\parallel p)
&=
\mathbb{E}_{z\sim q}
\!\left[\log\frac{q(z)}{p(z)}\right] \\
&=
\mathbb{E}_{z\sim q}
\!\left[\log q(z)-\log p(z)\right].
\end{aligned}
$$

The direction changes the distribution used to weight the expectation: forward KL samples from $p$, while reverse KL samples from $q$. KL divergence is not symmetric, so the order of the arguments matters:

$$
D_{\mathrm{KL}}(p\parallel q)
\neq
D_{\mathrm{KL}}(q\parallel p).
$$

By Gibbs' inequality, both directions are nonnegative. The individual log-ratio terms inside the expectation can still be negative.[^kl-negative-terms]

## Cross-Entropy and Forward KL

Cross-entropy decomposes into the entropy of the target distribution and the forward KL divergence:

$$
\begin{aligned}
H(p,q)
&=H(p)+D_{\mathrm{KL}}(p\parallel q) \\
&=-\sum_z p(z)\log p(z)
+\sum_z p(z)\log\frac{p(z)}{q(z)}.
\end{aligned}
$$

When $p$ is fixed, $H(p)$ is constant. A learned distribution $q$ can therefore minimize cross-entropy only by minimizing forward KL:

$$
\arg\min_q H(p,q)
=
\arg\min_q D_{\mathrm{KL}}(p\parallel q).
$$

Both objectives consequently have the same optimum.[^cross-entropy-kl] This is why a cross-entropy objective against a fixed teacher or data distribution can be interpreted as forward-KL minimization.

## SFT and RL Through the KL Lens

*Adapted from Cameron R. Wolfe's explanation of SFT and RL through KL divergence.[[3]](#ref-wolfe2026)*

The same KL perspective clarifies an important difference between supervised fine-tuning (SFT) and KL-regularized reinforcement learning. For a fixed prompt $s$, let $u$ denote a complete output sequence. To keep the equations uncluttered, all distributions below are implicitly conditioned on $s$.

The key distinction is the distribution from which completions are sampled. SFT averages its loss over a fixed dataset distribution, so its training signal is **offline**. RL averages reward over completions sampled from the current model, so its training signal is **online**, or **on-policy**.

### SFT as Forward KL

Let $p_{\mathrm{data}}$ be the distribution represented by the SFT dataset and $q_\theta$ the model being trained. The SFT negative log-likelihood is

$$
\begin{aligned}
\mathcal{L}_{\mathrm{SFT}}(\theta)
&= \mathbb{E}_{u\sim p_{\mathrm{data}}}
\!\left[-\log q_\theta(u)\right] \\
&= H(p_{\mathrm{data}},q_\theta) \\
&= H(p_{\mathrm{data}})
+ D_{\mathrm{KL}}(p_{\mathrm{data}}\parallel q_\theta).
\end{aligned}
$$

Because $H(p_{\mathrm{data}})$ does not depend on the model parameters, minimizing the SFT loss is equivalent to minimizing the forward KL divergence:

$$
\arg\min_\theta \mathcal{L}_{\mathrm{SFT}}(\theta)
=
\arg\min_\theta
D_{\mathrm{KL}}(p_{\mathrm{data}}\parallel q_\theta).
$$

The data distribution appears first in the KL and therefore supplies the samples in the expectation.

### KL-Regularized RL as Reverse KL

For KL-regularized RL, let $q_\theta$ be the current policy, $q_{\mathrm{ref}}$ a fixed reference policy, $r(u)$ the reward, and $\beta>0$ the strength of the KL penalty. The idealized objective is

$$
J_{\mathrm{RL}}(\theta)
=
\mathbb{E}_{u\sim q_\theta}[r(u)]
-
\beta D_{\mathrm{KL}}(q_\theta\parallel q_{\mathrm{ref}}).
$$

Define the reward-induced target distribution

$$
p_R^*(u)
=
\frac{1}{Z}\,
q_{\mathrm{ref}}(u)
\exp\!\left(\frac{r(u)}{\beta}\right),
\qquad
Z
=
\sum_{u\in\mathcal{U}}
q_{\mathrm{ref}}(u)
\exp\!\left(\frac{r(u)}{\beta}\right).
$$

This target reweights the reference policy toward higher-reward completions. Substituting its log-probability into the reverse KL gives

$$
\begin{aligned}
D_{\mathrm{KL}}(q_\theta\parallel p_R^*)
&=
D_{\mathrm{KL}}(q_\theta\parallel q_{\mathrm{ref}})
-
\frac{1}{\beta}
\mathbb{E}_{u\sim q_\theta}[r(u)]
+
\log Z \\
&=
-\frac{1}{\beta}J_{\mathrm{RL}}(\theta)+\log Z.
\end{aligned}
$$

Because $Z$ does not depend on $\theta$, maximizing this KL-regularized RL objective is equivalent to minimizing $D_{\mathrm{KL}}(q_\theta\parallel p_R^*)$. This is a **reverse KL** because the learned policy appears first and the fixed reward-induced target appears second.

The explicit term $D_{\mathrm{KL}}(q_\theta\parallel q_{\mathrm{ref}})$ inside $J_{\mathrm{RL}}$ is the regularizer that keeps the policy near the reference. The reverse-KL interpretation comes from rewriting the complete reward-plus-regularization objective.

### Mode Covering Versus Mode Seeking

These two KL directions help explain the different tendencies of SFT and RL:

- **SFT is mode-covering.** Forward KL averages over $u\sim p_{\mathrm{data}}$. If the data assigns positive probability to a completion while the model assigns it near-zero probability, its contribution $-p_{\mathrm{data}}(u)\log q_\theta(u)$ grows without bound. The model is therefore encouraged to assign probability across all modes represented in the data.
- **KL-regularized RL is mode-seeking.** Reverse KL averages over $u\sim q_\theta$. Completions to which the current policy assigns very little probability are rarely sampled and receive little direct weight. The policy can therefore concentrate on a subset of high-reward modes instead of covering every mode of $p_R^*$.

<figure class="narrow">
  <img src="/images/notes/forward-reverse-kl-forgetting-dynamics.jpg" alt="A toy mixture model compares forgetting under forward-KL supervised fine-tuning and reverse-KL reinforcement learning. Forward KL stretches the new mode and draws probability mass away from the old mode, while reverse KL shifts the new mode toward the target with little change to the old mode." />
  <figcaption>A toy mixture model of forgetting dynamics: forward-KL SFT moves probability mass from the old mode to cover the target, while reverse-KL RL shifts the new mode toward the target and largely preserves the old mode. Source: Chen et al., <a href="#ref-chen2025">“Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting” [4]</a>, Figure 1.</figcaption>
</figure>

Mode covering and mode seeking describe tendencies, not guarantees. The practical behavior also depends on model capacity, optimization, reward quality, sampling, and the strength $\beta$ of the reference-policy constraint.

## TODO

- [Nathan Lambert: Regularization in RL, KL Penalty and Generalization (Video)](https://www.youtube.com/watch?v=IwpYxANrpUs)

- Jensen–Shannon divergence
- Mode seeking
- Mode covering

[^bits-intuition]: Imagine I flip a fair coin and ask you to predict the outcome. There are two equally likely possibilities, heads or tails, so I need exactly one bit to tell you the result.

    If I roll a four-sided die, I need two bits. If I roll an eight-sided die, I need three bits.

    | Equally likely outcomes | Bits needed |
    | --- | --- |
    | 2 | 1 |
    | 4 | 2 |
    | 8 | 3 |
    | 256 | 8 |
    | 1,024 | 10 |

    But what happens when the outcomes aren't equally likely? That is where Shannon's information theory comes in:

    $$
    \text{Information}=-\log_2(p)
    $$

    **Applying this to language models.** Imagine the model is given the sentence "The capital of France is \_\_\_" and predicts these illustrative next-token probabilities:

    | Next token | Probability | Information |
    | --- | --- | --- |
    | Paris | 95% | 0.07 bits |
    | London | 3% | 5.06 bits |
    | Berlin | 1.5% | 6.06 bits |
    | Tokyo | 0.5% | 7.64 bits |

    If the answer is Paris, you've barely told the model anything it didn't already expect. It costs only about 0.07 bits to encode.

    If the answer is Tokyo, that's extremely surprising to the model. It costs 7.64 bits to encode.

[^kl-discrete-example]: Take two distributions over three outcomes:

    | $z$ | $p(z)$ | $q(z)$ | $\frac{p(z)}{q(z)}$ | $\log \frac{p(z)}{q(z)}$ | $p(z)\log \frac{p(z)}{q(z)}$ |
    | --- | --- | --- | --- | --- | --- |
    | A | 0.50 | 0.25 | $2.0$ | $0.693$ | $0.3465$ |
    | B | 0.30 | 0.25 | $1.2$ | $0.182$ | $0.0546$ |
    | C | 0.20 | 0.50 | $0.4$ | $-0.916$ | $-0.1832$ |

    Summing the final column gives

    $$
    D_{\mathrm{KL}}(p\parallel q)
    =0.3465+0.0546-0.1832
    =0.2179\approx0.218.
    $$

[^kl-negative-terms]: For outcome C in the [worked example](#user-content-fn-kl-discrete-example), $\log\frac{p(\mathrm{C})}{q(\mathrm{C})}=-0.916$. This is one term inside the weighted sum, not the complete KL divergence. Other terms compensate for it, and the total KL remains nonnegative.

[^cross-entropy-kl]: For a numerical check, suppose $p=(0.8,0.2)$ and $q=(0.6,0.4)$. Using natural logarithms:

    | Quantity | Calculation |
    | --- | --- |
    | Cross-entropy | $H(p,q)=-[0.8\log(0.6)+0.2\log(0.4)]=0.592$ |
    | Target entropy | $H(p)=-[0.8\log(0.8)+0.2\log(0.2)]=0.500$ |
    | KL divergence | $D_{\mathrm{KL}}(p\parallel q)=0.8\log\frac{0.8}{0.6}+0.2\log\frac{0.2}{0.4}=0.092$ |

    The displayed values satisfy $H(p,q)=H(p)+D_{\mathrm{KL}}(p\parallel q)=0.500+0.092=0.592$. If $q$ improves until $q=p=(0.8,0.2)$, then $D_{\mathrm{KL}}(p\parallel q)=0$ and $H(p,q)=H(p)=0.500$. The minimum cross-entropy occurs when $q$ matches $p$, but it does not generally become zero because the fixed target entropy remains.
