---
title: LLM Post-training
description: Reading on LLM post-training, including Cascade RL and Mix-RL.
date: 2026-11-22
updated: 2026-12-07
bibliography:
  - id: deepseek-r1
    authors: Daya Guo et al.
    title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
    source: arXiv preprint arXiv:2501.12948
    year: 2025
    url: https://arxiv.org/abs/2501.12948
  - id: qwen3
    authors: An Yang et al.
    title: Qwen3 Technical Report
    source: arXiv preprint arXiv:2505.09388
    year: 2025
    url: https://arxiv.org/abs/2505.09388
  - id: nemotron-cascade
    authors: Boxin Wang et al.
    title: "Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models"
    source: arXiv preprint arXiv:2512.13607
    year: 2025
    url: https://arxiv.org/abs/2512.13607
---

Post-training is a more complete set of techniques and best practices to make base, next-token language models more useful for downstream tasks with three optimization methods: Supervised Finetuning (SFT), preference finetuning/human feedback/RLHF, and Reinforcement Learning with Verifiable Rewards (RLVR). It requires many iterative processes where the current model you are training is used to update it to the next version. The term originated at OpenAI and was first used publicly in a prominent way with the release of GPT-4 in 2023.

The shape of a post-training recipe has changed more in the last year (as of December 2026) than in the prior three.

- **2022–2023 (InstructGPT):** three stages, SFT → reward model → RL.
- **2024 (Llama 3, Tülu 3, etc.):** the InstructGPT recipe matures, adding more stages and RLVR.
- **2025 (DeepSeek-R1):** reasoning makes large-scale RL the centerpiece.
- **2026 (MiMo-V2-Flash):** recipes fragment into many specialist models that are merged back into one.

About every two years, we have gotten major new post-training techniques:

- **2022–2023:** core RLHF techniques and Direct Preference Optimization (DPO).
- **2024–2025:** RL on verifiable rewards and tool use.
- **2026–2027:** on-policy distillation (MOPD, self-distillation, etc.).

Post-training (RL) now takes most of frontier labs' compute.

<figure class="narrow">
<img src="/images/notes/frontier-lab-compute-by-workload.jpg" alt="Stacked bar chart of Anthropic and OpenAI's combined compute by workload, 1Q24 to 4Q26 (estimated). Pre-training falls from 67% to 7%, post-training and RL rises from 5% to 55%, and inference stays between 29% and 39%." loading="lazy">
<figcaption>Estimated share of Anthropic and OpenAI's combined compute by workload. Neither lab publishes these splits, so the numbers are modelled estimates. Source: <a href="https://officechai.com/ai/while-share-of-inference-has-held-steady-over-the-last-2-years-pre-training-compute-has-moved-to-post-training-semi-analysis/">SemiAnalysis, via OfficeChai</a>.</figcaption>
</figure>

Most companies and researchers now start from a finished reasoning model rather than a base (pretrained only) model. Post-training builds the core reasoning behavior of a base model. Doing that well is very expensive, so today mostly AI labs do it. Meanwhile, post-post-training is emerging: adapting an already post-trained model to specific domains, efficiency targets, capabilities, harnesses, and so on.

## Why SFT before RL

On-policy RL can only directly reinforce behavior the model produces during rollouts. RL reduces incorrect reasoning trajectories while SFT increases correct ones. When we apply RL from a base model, we dramatically reduce the diversity of wrong paths. SFT, on the other hand, teaches new correct solution strategies but keeps incorrect paths around.

<figure class="narrow">
<svg viewBox="0 0 610 660" role="img" aria-label="A base model branching two ways. Base model: two correct paths and five wrong ones. An SFT arrow leads to After SFT: five correct paths, including three new strategies, while all five wrong paths remain. An RL arrow leads to After RL from base: the same two correct paths, now much more likely, and only one wrong path left." font-family="inherit">
<g transform="translate(0,170)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">Base model</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="55" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="59" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="79" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="83" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="199" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="203" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="271" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="275" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">2 correct paths,</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">many different wrong ones</text>
  </g>
<path d="M272,330 C306,330 306,160 332,160" fill="none" stroke="var(--text-muted)" stroke-width="2"/><path d="M330,154 L338,160 L330,166 Z" fill="var(--text-muted)"/><text x="312" y="148" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">SFT</text>
<path d="M272,330 C306,330 306,500 332,500" fill="none" stroke="var(--text-muted)" stroke-width="2"/><path d="M330,494 L338,500 L330,506 Z" fill="var(--text-muted)"/><text x="312" y="522" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">RL</text>
<g transform="translate(340,0)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">After SFT</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="55" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="59" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="79" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="83" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,103 228,103" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="103" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="107" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,175 228,175" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="175" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="179" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="199" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="203" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,247 228,247" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="247" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="251" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="271" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="275" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">3 new correct strategies;</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">wrong paths still there</text>
  </g>
<g transform="translate(340,340)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">After RL (from base)</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">Same 2 correct paths, more likely;</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">most wrong paths pruned</text>
  </g>
</svg>
<figcaption>Each line is one reasoning path the model might sample for prompt Q; ✓ reaches a correct answer and ✗ a wrong one. Thicker lines are more likely, and dashed lines are paths RL has pruned. SFT adds new correct strategies but leaves the wrong ones in place. RL makes the model more reliable on paths it already had, but finds no new ones.</figcaption>
</figure>

Supervised fine-tuning (SFT) gives the model demonstrations of the desired behavior, so it has a better chance of producing that behavior when RL begins. In the two-stage SFT → RL pipeline, SFT first expands the set of correct paths (improving Pass@k), then RL prunes the incorrect ones (improving Pass@1).

<figure>
<svg viewBox="0 0 900 320" role="img" aria-label="Three panels showing the SFT then RL pipeline. Base model: two correct paths and five wrong ones. After SFT: five correct paths, but all five wrong paths remain. After SFT then RL: the five correct paths become much more likely and only one wrong path is left." font-family="inherit">
<g transform="translate(0,0)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">Base model</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="55" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="59" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="79" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="83" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="199" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="203" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="271" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="275" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">2 correct paths,</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">many wrong ones</text>
  </g>
<text x="292.5" y="150" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">SFT</text><path d="M276,165 L307,165" stroke="var(--text-muted)" stroke-width="2"/><path d="M303,159 L311,165 L303,171 Z" fill="var(--text-muted)"/>
<g transform="translate(315,0)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">After SFT</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="55" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="59" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="79" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="83" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,103 228,103" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="103" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="107" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,175 228,175" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="175" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="179" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="199" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="203" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,247 228,247" fill="none" stroke="var(--diagram-green-border)" stroke-width="2"/>
  <circle cx="240" cy="247" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="251" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="271" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="275" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">Pass@k ↑: 3 new correct paths,</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">wrong paths still there</text>
  </g>
<text x="607.5" y="150" text-anchor="middle" font-size="13" font-weight="600" fill="currentColor">RL</text><path d="M591,165 L622,165" stroke="var(--text-muted)" stroke-width="2"/><path d="M618,159 L626,165 L618,171 Z" fill="var(--text-muted)"/>
<g transform="translate(630,0)">
  <rect x="1" y="1" width="268" height="318" rx="8" fill="var(--surface)" stroke="var(--border)"/>
  <text x="135.0" y="28" text-anchor="middle" font-size="15" font-weight="600" fill="currentColor">After SFT → RL</text>
  <path d="M40,165 C120,165 150,55 228,55" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,79 228,79" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,103 228,103" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="103" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="107" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,127 228,127" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="127" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="131" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,151 228,151" fill="none" stroke="var(--diagram-orange-border)" stroke-width="2"/>
  <circle cx="240" cy="151" r="9" fill="var(--diagram-orange)" stroke="var(--diagram-orange-border)" stroke-width="1.5"/><text x="240" y="155" text-anchor="middle" font-size="11" fill="currentColor">✗</text>
  <path d="M40,165 C120,165 150,175 228,175" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="175" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="179" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,199 228,199" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <path d="M40,165 C120,165 150,223 228,223" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="223" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="227" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,247 228,247" fill="none" stroke="var(--diagram-green-border)" stroke-width="5"/>
  <circle cx="240" cy="247" r="9" fill="var(--diagram-green)" stroke="var(--diagram-green-border)" stroke-width="1.5"/><text x="240" y="251" text-anchor="middle" font-size="11" fill="currentColor">✓</text>
  <path d="M40,165 C120,165 150,271 228,271" fill="none" stroke="var(--diagram-orange-border)" stroke-width="1.5" stroke-dasharray="3 4" opacity="0.4"/>
  <circle cx="40" cy="165" r="12" fill="var(--diagram-blue)" stroke="var(--diagram-blue-border)" stroke-width="1.5"/><text x="40" y="169" text-anchor="middle" font-size="11" fill="currentColor">Q</text>
  <text x="135.0" y="294" text-anchor="middle" font-size="13" fill="var(--text-muted)">Pass@1 ↑: 5 correct paths, more</text>
  <text x="135.0" y="310" text-anchor="middle" font-size="13" fill="var(--text-muted)">likely; wrong paths pruned</text>
  </g>
</svg>
<figcaption>The same prompt Q through the two-stage pipeline. SFT widens the set of correct paths the model can sample, so a correct answer shows up more often in k tries (Pass@k). RL then concentrates probability on those correct paths and prunes the wrong ones, so the first try is more often right (Pass@1). Thicker lines are more likely; dashed lines are paths RL has pruned.</figcaption>
</figure>

Compare this with the first figure. RL on the base model could only sharpen the two correct paths the base model already had. RL after SFT starts from five, so the final model samples correct answers from more distinct strategies. It is just as reliable on the first try (high Pass@1), but it also keeps a wider set of correct paths (higher Pass@k), so it is less likely to fail on a problem where one strategy breaks down. RL cannot reinforce a correct path the model never samples, so SFT's job is to put those paths within reach first.

DeepSeek-R1 is the flagship model in the DeepSeek-R1 series, achieving the strongest overall performance. Its key distinction from DeepSeek-R1-Zero lies in its training methodology. While R1-Zero relies exclusively on reinforcement learning, DeepSeek-R1 adopts a more comprehensive, multi-stage training approach that combines supervised fine-tuning (SFT), reinforcement learning with verifiable rewards (RLVR), and reinforcement learning from human feedback (RLHF). The paper demonstrated clearly that supervised fine-tuning followed by reinforcement learning outperforms RL alone [[1]](#ref-deepseek-r1).

## Qwen3 (Mixed Multi-Domain Reinforcement Learning)

**Mixed-domain RL (Mix-RL)** blends prompts from different reasoning domains into one training set and trains on them jointly. DeepSeek-R1 (Guo et al., 2025) [[1]](#ref-deepseek-r1) and Qwen3 (Yang et al., 2025) [[2]](#ref-qwen3) use this approach.

## Nemotron-Cascade (Cascade RL)

The Nemotron-Cascade paper proposes a post-training recipe called **cascaded reinforcement learning (Cascade RL)**, which trains models sequentially across domains, finishing one domain's RL stage before moving to the next [[3]](#ref-nemotron-cascade). This differs from mixed-domain RL (Mix-RL), used in DeepSeek-R1 (Guo et al., 2025) [[1]](#ref-deepseek-r1) and Qwen3 (Yang et al., 2025) [[2]](#ref-qwen3), which blend prompts from different reasoning domains for joint RL training.[^mix-vs-cascade]

<figure>
  <img src="/images/notes/cascade-rl-training-pipeline.png" alt="Cascade RL pipeline: Base Model, Multi-Stage SFT, RLHF, Instruction-Following RL, Math RL, Code RL, SWE RL, and Nemotron-Cascade." />
  <figcaption>Figure 2: Cascade RL applies sequential, domain-wise reinforcement learning after SFT, leading to substantial improvements across the corresponding domains. Source: <a href="https://arxiv.org/pdf/2512.13607#page=5">Wang et al., 2025</a>.</figcaption>
</figure>

They scale Cascade RL across human-feedback alignment, strict instruction following, mathematical reasoning, competitive programming, and software engineering.

The authors say Cascade RL for LLMs is resistant to [catastrophic forgetting](/notes/catastrophic-forgetting/) for two reasons. First, they minimize prompt overlap as much as possible across domains and stages, which reduces cross-domain interference. Second, they order the domains so that more general ones (RLHF, instruction following) come before more specialized ones (math, code, SWE). This keeps generic behaviors from overwriting specialized capabilities. The authors report that later domain-specific RL stages rarely reduce benchmark performance in earlier domains and can even improve it.

The first stage of the pipeline is SFT, which equips the model with foundational skills and capabilities that Cascade RL then enhances in later stages. The SFT curriculum has two stages. Stage 1 uses general-domain data plus math, science, and code reasoning data, with a maximum sequence length of 16k tokens. Stage 2 further strengthens reasoning with longer responses of up to 32k tokens, and adds tool use and software engineering skills.

Cascade RL then starts with general-domain RLHF on the SFT model, followed by domain-wise RLVR (using GRPO). The authors apply RLHF first because they find it substantially improves response quality by reducing verbosity and repetition, which in turn improves reasoning performance. They also keep the SFT and RL datasets strictly disjoint in prompts, so the model cannot rely on answers memorized from SFT during RL training.

## Reading

- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388)
- [Nathan Lambert: Cornell post-training talk (slide 41)](https://natolambert.com/slides/2026/cornell-post-training/talk#41)
- [Stripe: Fine-tuning LLMs for risk assessment](https://stripe.dev/blog/training-llms-for-risk-assessment)
- [LinkedIn post](https://lnkd.in/p/es8KZyNW)
- [Sergio Paniego: Train the Agent (slides)](https://huggingface.co/spaces/sergiopaniego/train-the-agent-slides)
- [Bespoke Labs: Teaching NVIDIA’s Nemotron 3.5 Super-VL ML Engineering](https://bespokelabs.ai/blog/teaching-nvidias-nemotron-ml-engineering)
- [Perplexity](https://www.perplexity.ai/hub/blog/learning-from-real-world-experience)
- [MiMo technical report (PDF)](https://arxiv.org/pdf/2505.07608)
- [Aleksa Gordić: model announcement (LinkedIn)](https://www.linkedin.com/posts/aleksagordic_very-excited-to-announce-our-new-models-share-7516517658532417537-E0Ts/)

[^mix-vs-cascade]: **Mix-RL: domains alternate throughout training.**

    ```text
    Batch 1: Math, Math, Math, Math
    Batch 2: Code, Code, Code, Code
    Batch 3: Logic, Logic, Logic, Logic
    Batch 4: Math, Math, Math, Math
    Batch 5: Code, Code, Code, Code
    Batch 6: Logic, Logic, Logic, Logic
    ...
    ```

    The model repeatedly revisits every domain during the same RL training run.

    **Cascade RL: complete one domain before moving to the next.**

    ```text
    Math RL stage:
      Batch 1: Math, Math, Math, Math
      Batch 2: Math, Math, Math, Math
      ...
      Batch 1000: Math, Math, Math, Math

    Code RL stage:
      Batch 1001: Code, Code, Code, Code
      Batch 1002: Code, Code, Code, Code
      ...
      Batch 2000: Code, Code, Code, Code

    Logic RL stage:
      Batch 2001: Logic, Logic, Logic, Logic
      ...
    ```

    Once the math RL stage finishes, the model moves to coding RL. It does not routinely return to math training batches during the coding stage.

    So the distinction is interleaving domains versus completing domain-specific training stages sequentially, not whether an individual batch contains mixed prompts.
