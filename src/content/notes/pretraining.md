---
title: LLM Pre-training
description: "How language models learn next-token prediction: the chain rule, why we optimize log-likelihood instead of raw probability, the resulting cross-entropy loss, and perplexity."
date: 2026-07-11
updated: 2026-12-04
---

Pretraining teaches the model what the world and language look like.

Suppose the training text is "The capital of France is Paris." This gets preprocessed into training examples:

1. Input: "The" → Target: "capital"
2. Input: "The capital" → Target: "of"
3. Input: "The capital of" → Target: "France"

The loss is

$$
L = -\sum_t \log p_\theta(x_t \mid x_{<t})
$$

To see where this comes from, suppose the training text is "The cat sat." The model sees:

```text
"The"     → predict "cat"
"The cat" → predict "sat"
```

At each position, the model outputs a probability distribution over all possible next tokens. For example:

| Context | True next token | Model probability |
|---|---|---|
| "The" | cat | 0.9 |
| "The cat" | sat | 0.8 |

The probability the model assigns to the entire sequence is

$$
p_\theta(x_1, x_2, \dots, x_T) = \prod_{t=1}^T p_\theta(x_t \mid x_{<t})
$$

Using the chain rule,

$$
p(\text{"The cat sat"}) = p(\text{cat} \mid \text{The}) \times p(\text{sat} \mid \text{The cat}) = 0.9 \times 0.8 = 0.72
$$

Pretraining tries to make the training text as probable as possible: maximize $p_\theta(\text{training data})$.

## Why we take logs

Since the probability of an entire sequence is a product,

$$
p = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots
$$

this is inconvenient: derivatives are messy, and probabilities become tiny very quickly. Instead we take the logarithm. Since $\log(ab) = \log a + \log b$,

$$
\log p(\text{sequence}) = \sum_t \log p(x_t \mid x_{<t})
$$

and we optimize a sum instead of a product. This helps for two reasons:

- **Numerical stability**: products of many probabilities quickly underflow to zero in floating-point arithmetic, while sums of logs remain well-behaved.
- **Optimization**: gradients of the log likelihood are much cleaner.

Taking the log doesn't change the objective, because the logarithm is monotonically increasing: if $a > b$ then $\log a > \log b$, so the sequence with the highest probability also has the highest log probability.

## From log-likelihood to loss

Maximizing $f$ is mathematically identical to minimizing $-f$, and frameworks like PyTorch, TensorFlow, and JAX expect you to provide a scalar loss and then compute its gradient to minimize it. So instead of "maximize log likelihood" we say "minimize negative log likelihood"; they are the same optimization problem. So instead of

$$
\max_\theta \sum_t \log p_\theta(x_t \mid x_{<t})
$$

we define

$$
L = -\sum_t \log p_\theta(x_t \mid x_{<t})
$$

Suppose the true next token is "cat":

- **Good prediction**: the model says cat: 0.99. Loss contribution: $-\log(0.99) \approx 0.01$, a tiny penalty.
- **Decent prediction**: the model says cat: 0.6. Loss: $-\log(0.6) \approx 0.51$, a bigger penalty.

## Perplexity

Perplexity measures how well a language model predicts the next token. Starting from the summed loss above, divide by the number of predicted tokens $T$ to get the average cross-entropy loss:

$$
\bar{L} = \frac{L}{T} = -\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t \mid x_{<t})
$$

With natural logarithms, perplexity is

$$
\operatorname{PPL} = \exp(\bar{L}), \qquad \log \operatorname{PPL} = \bar{L}.
$$

Lower perplexity means the model assigns higher probability to the observed tokens. If it assigns probability $1/k$ to every correct next token, its perplexity is $k$. Perfect predictions give perplexity $1$, the minimum possible value. Log perplexity can be below $1$, since it is the loss before exponentiation.

During pretraining, we typically track this metric on held-out text to measure generalization. Comparisons need the same evaluation data, tokenizer, and context protocol. Perplexity can also be measured after SFT or RL, so it does not identify the training stage by itself.

<figure>
  <img src="/images/notes/foundation-model-log-perplexity.jpg" alt="Chart titled Log Perplexity of Foundation Models, showing a claimed historical decline and optimistic and pessimistic forecasts tied to increasingly ambitious capabilities." width="800" loading="lazy">
  <figcaption>Source: <a href="https://lnkd.in/p/eCuY9MyU">Chenyang Zhao's LinkedIn post</a>. The chart plots log perplexity, not perplexity. Its capability thresholds and forecasts are speculative; the post does not specify the evaluation dataset, tokenizer, or measurement protocol.</figcaption>
</figure>

The chart illustrates a narrative about falling loss, rather than an established mapping from loss to capabilities. A particular log perplexity does not by itself establish that a model can prove a theorem or make a scientific discovery.

Ravid Shwartz-Ziv made a related point sarcastically in a [LinkedIn post](https://lnkd.in/p/e7pHYGzx). After OpenAI, Anthropic also released its perplexity history, and he celebrated that two curves, on different scales and measured on different data, both go down. Without a shared evaluation set, tokenizer, and protocol, perplexity curves from two labs cannot be compared with each other.

## TODO

1. ["GPT Pretraining Explained: From Raw Text to Next-Token Prediction"](https://www.tensortonic.com/llm-internals/gpt-pretraining), TensorTonic
2. [MiMo: Unlocking the Reasoning Potential of Language Model, From Pretraining to Posttraining](https://arxiv.org/pdf/2505.07608)
3. Scaling laws: [CS336 Lecture 9](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf) (PDF).
4. [CS336 Assignment 3: Scaling](https://github.com/stanford-cs336/assignment3-scaling). Understand the function of each component of the Transformer, and query a training API to fit a scaling law that projects how a model scales.
5. [CS336 Assignment 4: Data](https://github.com/stanford-cs336/assignment4-data). Convert raw Common Crawl dumps into usable pretraining data, filtering and deduplicating it to improve model performance.
6. [Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/). A practical account of MAI-Base-2 pretraining, covering scaling laws, hyperparameter selection, MoE infrastructure, Muon, activation gradient clipping, and data pipelines.
7. [Aleksa Gordić: model announcement (LinkedIn)](https://www.linkedin.com/posts/aleksagordic_very-excited-to-announce-our-new-models-share-7516517658532417537-E0Ts/).
