---
title: Deep Learning
description: "Core ideas behind training deep neural networks."
date: 2026-12-17
---

## Activation Functions

### Why do we need them

Suppose we build an MLP with just linear transformations:

$$
\begin{aligned}
h &= W_1 x \\
y &= W_2 h = W_2 W_1 x
\end{aligned}
$$

Regardless of how many layers we stack, the entire network can be reduced to a single linear transformation.[^linear] We need nonlinearity to learn complex functions.

<figure style="max-width: min(40rem, 100%); margin-inline: auto;">
  <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 1rem 2.5rem;">
    <svg viewBox="0 0 300 206" role="img" aria-label="With only linear layers, the best fit to a wavy curve is a straight line." style="flex: 1 1 260px; max-width: 300px; font-size: 14px;">
      <text x="150" y="18" text-anchor="middle" style="fill: currentColor; font-weight: 600;">Linear layers only</text>
      <rect x="6.0" y="30.0" width="288.0" height="170.0" style="fill: none; stroke: var(--border);"/>
      <line x1="6.0" y1="115.0" x2="294.0" y2="115.0" style="stroke: var(--border);"/>
      <polyline points="6.0,54.5 10.8,54.4 15.6,55.9 20.4,58.9 25.2,63.3 30.0,69.1 34.8,76.0 39.6,83.9 44.4,92.6 49.2,101.8 54.0,111.5 58.8,121.2 63.6,130.7 68.4,139.8 73.2,148.4 78.0,156.0 82.8,162.6 87.6,168.0 92.4,172.0 97.2,174.6 102.0,175.7 106.8,175.2 111.6,173.2 116.4,169.6 121.2,164.7 126.0,158.6 130.8,151.3 135.6,143.0 140.4,134.1 145.2,124.7 150.0,115.0 154.8,105.3 159.6,95.9 164.4,87.0 169.2,78.7 174.0,71.4 178.8,65.3 183.6,60.4 188.4,56.8 193.2,54.8 198.0,54.3 202.8,55.4 207.6,58.0 212.4,62.0 217.2,67.4 222.0,74.0 226.8,81.6 231.6,90.2 236.4,99.3 241.2,108.8 246.0,118.5 250.8,128.2 255.6,137.4 260.4,146.1 265.2,154.0 270.0,160.9 274.8,166.7 279.6,171.1 284.4,174.1 289.2,175.6 294.0,175.5" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/>
      <polyline points="6.0,103.3 294.0,126.7" style="fill: none; stroke: var(--link); stroke-width: 2.5;"/>
    </svg>
    <svg viewBox="0 0 300 206" role="img" aria-label="With ReLU activations between layers, the fit is a chain of straight segments that follows the wavy curve." style="flex: 1 1 260px; max-width: 300px; font-size: 14px;">
      <text x="150" y="18" text-anchor="middle" style="fill: currentColor; font-weight: 600;">With ReLU between layers</text>
      <rect x="6.0" y="30.0" width="288.0" height="170.0" style="fill: none; stroke: var(--border);"/>
      <line x1="6.0" y1="115.0" x2="294.0" y2="115.0" style="stroke: var(--border);"/>
      <polyline points="6.0,54.5 10.8,54.4 15.6,55.9 20.4,58.9 25.2,63.3 30.0,69.1 34.8,76.0 39.6,83.9 44.4,92.6 49.2,101.8 54.0,111.5 58.8,121.2 63.6,130.7 68.4,139.8 73.2,148.4 78.0,156.0 82.8,162.6 87.6,168.0 92.4,172.0 97.2,174.6 102.0,175.7 106.8,175.2 111.6,173.2 116.4,169.6 121.2,164.7 126.0,158.6 130.8,151.3 135.6,143.0 140.4,134.1 145.2,124.7 150.0,115.0 154.8,105.3 159.6,95.9 164.4,87.0 169.2,78.7 174.0,71.4 178.8,65.3 183.6,60.4 188.4,56.8 193.2,54.8 198.0,54.3 202.8,55.4 207.6,58.0 212.4,62.0 217.2,67.4 222.0,74.0 226.8,81.6 231.6,90.2 236.4,99.3 241.2,108.8 246.0,118.5 250.8,128.2 255.6,137.4 260.4,146.1 265.2,154.0 270.0,160.9 274.8,166.7 279.6,171.1 284.4,174.1 289.2,175.6 294.0,175.5" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/>
      <polyline points="6.0,54.5 42.0,88.1 78.0,156.0 114.0,171.6 150.0,115.0 186.0,58.4 222.0,74.0 258.0,141.9 294.0,175.5" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round;"/>
      <circle cx="42.0" cy="88.1" r="3.5" style="fill: var(--venue);"/>
      <circle cx="78.0" cy="156.0" r="3.5" style="fill: var(--venue);"/>
      <circle cx="114.0" cy="171.6" r="3.5" style="fill: var(--venue);"/>
      <circle cx="150.0" cy="115.0" r="3.5" style="fill: var(--venue);"/>
      <circle cx="186.0" cy="58.4" r="3.5" style="fill: var(--venue);"/>
      <circle cx="222.0" cy="74.0" r="3.5" style="fill: var(--venue);"/>
      <circle cx="258.0" cy="141.9" r="3.5" style="fill: var(--venue);"/>
    </svg>
  </div>
  <p style="display: flex; flex-wrap: wrap; justify-content: center; gap: 0.25rem 1.5rem; margin: 0.75rem 0 0; font-size: 0.85rem; color: var(--text-muted);"><span><svg viewBox="0 0 26 10" aria-hidden="true" style="display: inline-block; width: 26px; height: 10px; vertical-align: middle; margin-right: 0.35rem;"><line x1="0" y1="5" x2="26" y2="5" style="stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/></svg>target function</span><span><svg viewBox="0 0 26 10" aria-hidden="true" style="display: inline-block; width: 26px; height: 10px; vertical-align: middle; margin-right: 0.35rem;"><line x1="0" y1="5" x2="26" y2="5" style="stroke: var(--link); stroke-width: 2.5;"/></svg>network output</span><span><svg viewBox="0 0 26 10" aria-hidden="true" style="display: inline-block; width: 26px; height: 10px; vertical-align: middle; margin-right: 0.35rem;"><circle cx="13" cy="5" r="3.5" style="fill: var(--venue);"/></svg>bend</span></p>
  <figcaption>Fitting the same curve. Without activations, any stack of linear layers is one linear map, so the best it can do is a straight line. With a ReLU between the layers, each hidden unit can add a bend, and the network builds the curve out of straight pieces.</figcaption>
</figure>

<style>
.relu-fit-demo { max-width: min(34rem, 100%); margin-inline: auto; }
.relu-fit-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.75rem; margin-top: 0.75rem; font-size: 0.9rem; color: var(--text-muted); }
.relu-fit-controls[hidden] { display: none; }
.relu-fit-controls input { flex: 1 1 10rem; accent-color: var(--link); }
.relu-fit-readout { flex-basis: 100%; font-variant-numeric: tabular-nums; }
</style>

<figure class="relu-fit-demo">
  <svg viewBox="0 0 440 240" role="img" aria-label="A ReLU network built from evenly spaced hinges fitting a wavy curve with a chain of straight segments." style="font-size: 13px;">
    <line x1="36.0" y1="183.1" x2="430.0" y2="183.1" style="stroke: var(--border);"/>
    <text x="30" y="187.1" text-anchor="end" style="fill: var(--text-muted);">−1</text>
    <line x1="36.0" y1="111.0" x2="430.0" y2="111.0" style="stroke: var(--border);"/>
    <text x="30" y="115.0" text-anchor="end" style="fill: var(--text-muted);">0</text>
    <line x1="36.0" y1="38.9" x2="430.0" y2="38.9" style="stroke: var(--border);"/>
    <text x="30" y="42.9" text-anchor="end" style="fill: var(--text-muted);">1</text>
    <text x="36.0" y="232" text-anchor="middle" style="fill: var(--text-muted);">−3</text>
    <text x="101.7" y="232" text-anchor="middle" style="fill: var(--text-muted);">−2</text>
    <text x="167.3" y="232" text-anchor="middle" style="fill: var(--text-muted);">−1</text>
    <text x="233.0" y="232" text-anchor="middle" style="fill: var(--text-muted);">0</text>
    <text x="298.7" y="232" text-anchor="middle" style="fill: var(--text-muted);">1</text>
    <text x="364.3" y="232" text-anchor="middle" style="fill: var(--text-muted);">2</text>
    <text x="430.0" y="232" text-anchor="middle" style="fill: var(--text-muted);">3</text>
    <polyline points="36.0,39.1 39.9,38.9 43.9,39.2 47.8,40.3 51.8,42.0 55.7,44.3 59.6,47.3 63.6,50.8 67.5,54.9 71.5,59.5 75.4,64.6 79.3,70.1 83.3,76.0 87.2,82.2 91.2,88.7 95.1,95.4 99.0,102.2 103.0,109.1 106.9,116.0 110.9,122.9 114.8,129.7 118.7,136.3 122.7,142.6 126.6,148.7 130.6,154.4 134.5,159.7 138.4,164.6 142.4,169.0 146.3,172.8 150.3,176.1 154.2,178.8 158.1,180.8 162.1,182.3 166.0,183.0 170.0,183.1 173.9,182.5 177.8,181.3 181.8,179.4 185.7,176.9 189.7,173.8 193.6,170.1 197.5,165.9 201.5,161.1 205.4,155.9 209.4,150.3 213.3,144.3 217.2,138.0 221.2,131.5 225.1,124.8 229.1,117.9 233.0,111.0 236.9,104.1 240.9,97.2 244.8,90.5 248.8,84.0 252.7,77.7 256.6,71.7 260.6,66.1 264.5,60.9 268.5,56.1 272.4,51.9 276.3,48.2 280.3,45.1 284.2,42.6 288.2,40.7 292.1,39.5 296.0,38.9 300.0,39.0 303.9,39.7 307.9,41.2 311.8,43.2 315.7,45.9 319.7,49.2 323.6,53.0 327.6,57.4 331.5,62.3 335.4,67.6 339.4,73.3 343.3,79.4 347.3,85.7 351.2,92.3 355.1,99.1 359.1,106.0 363.0,112.9 367.0,119.8 370.9,126.6 374.8,133.3 378.8,139.8 382.7,146.0 386.7,151.9 390.6,157.4 394.5,162.5 398.5,167.1 402.4,171.2 406.4,174.7 410.3,177.7 414.2,180.0 418.2,181.7 422.1,182.8 426.1,183.1 430.0,182.9" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/>
    <polyline class="relu-fit-line" points="36.0,39.1 85.2,79.1 134.5,159.7 183.8,178.2 233.0,111.0 282.2,43.8 331.5,62.3 380.8,142.9 430.0,182.9" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round;"/>
    <g class="relu-fit-bends"><circle cx="85.2" cy="79.1" r="4" style="fill: var(--venue);"/><circle cx="134.5" cy="159.7" r="4" style="fill: var(--venue);"/><circle cx="183.8" cy="178.2" r="4" style="fill: var(--venue);"/><circle cx="233.0" cy="111.0" r="4" style="fill: var(--venue);"/><circle cx="282.2" cy="43.8" r="4" style="fill: var(--venue);"/><circle cx="331.5" cy="62.3" r="4" style="fill: var(--venue);"/><circle cx="380.8" cy="142.9" r="4" style="fill: var(--venue);"/></g>
  </svg>
  <div class="relu-fit-controls" hidden>
    <label for="relu-fit-units">Hidden ReLU units</label>
    <input id="relu-fit-units" type="range" min="1" max="12" step="1" value="8">
    <output class="relu-fit-readout" for="relu-fit-units" aria-live="polite">8 units, 7 bends, average error 0.07</output>
  </div>
  <figcaption>How the ReLU network builds the curve. Each hidden unit is a hinge, ReLU(x − t): flat until x reaches t, then a straight ramp. Adding one changes the slope of the output from t onward, which creates a bend (amber dots). The first unit switches on at the left edge, so on its own it gives a single straight line; every extra unit adds one more bend, and the fit closes in on the curve. Here the hinges are spaced evenly and their weights are set so the output passes through the curve at each bend; training would learn both.</figcaption>
</figure>

<script>
(() => {
  const fig = document.querySelector('.relu-fit-demo');
  if (!fig) return;
  const W = 440, H = 240, L = 36, R = 10, T = 10, B = 28;
  const X0 = -3, X1 = 3, Y0 = -1.4, Y1 = 1.4;
  const f = (x) => Math.sin(1.6 * x);
  const sx = (x) => L + ((x - X0) / (X1 - X0)) * (W - L - R);
  const sy = (y) => T + ((Y1 - y) / (Y1 - Y0)) * (H - T - B);
  const line = fig.querySelector('.relu-fit-line');
  const bends = fig.querySelector('.relu-fit-bends');
  const controls = fig.querySelector('.relu-fit-controls');
  const input = fig.querySelector('input');
  const out = fig.querySelector('output');
  const NS = 'http://www.w3.org/2000/svg';
  function render(k) {
    const knots = Array.from({ length: k + 1 }, (_, i) => X0 + (i * (X1 - X0)) / k);
    line.setAttribute('points', knots.map((x) => `${sx(x).toFixed(1)},${sy(f(x)).toFixed(1)}`).join(' '));
    bends.replaceChildren(...knots.slice(1, -1).map((x) => {
      const c = document.createElementNS(NS, 'circle');
      c.setAttribute('cx', sx(x).toFixed(1));
      c.setAttribute('cy', sy(f(x)).toFixed(1));
      c.setAttribute('r', '4');
      c.setAttribute('style', 'fill: var(--venue);');
      return c;
    }));
    let err = 0;
    for (let i = 0; i <= 300; i++) {
      const x = X0 + (i * (X1 - X0)) / 300;
      const j = Math.min(k - 1, Math.floor(((x - X0) / (X1 - X0)) * k));
      const a = knots[j], b = knots[j + 1];
      err += Math.abs(f(x) - (f(a) + ((f(b) - f(a)) * (x - a)) / (b - a)));
    }
    const n = k - 1;
    out.textContent = `${k} unit${k === 1 ? '' : 's'}, ${n} bend${n === 1 ? '' : 's'}, average error ${(err / 301).toFixed(2)}`;
  }
  controls.hidden = false;
  input.addEventListener('input', () => render(Number(input.value)));
  render(Number(input.value));
})();
</script>

<style>
.nn-demo { margin: 1.75rem 0; }
.nn-demo-grid { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 1rem 1.5rem; align-items: start; }
.nn-demo-grid svg { font-size: 13px; touch-action: manipulation; }
.nn-demo-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.75rem; margin-top: 0.75rem; font-size: 0.9rem; color: var(--text-muted); }
.nn-demo-controls[hidden] { display: none; }
.nn-demo-controls button { font: inherit; font-size: 0.85rem; color: var(--text); background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 0.2rem 0.65rem; cursor: pointer; }
.nn-demo-controls button:hover { border-color: var(--text-muted); }
.nn-demo-controls button[aria-pressed="true"] { color: var(--link); border-color: var(--link); }
.nn-demo-units { display: inline-flex; align-items: center; gap: 0.35rem; }
.nn-demo-readout { margin-left: auto; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) { .nn-demo-grid { grid-template-columns: minmax(0, 1fr); } .nn-demo-readout { margin-left: 0; flex-basis: 100%; } }
</style>

<figure class="nn-demo">
  <div class="nn-demo-grid">
    <svg class="nn-demo-net" viewBox="0 0 300 330" role="img" aria-label="Diagram of the network: one input x, a column of hidden ReLU units, each drawn as a small box containing its own hinge-shaped graph, and one output y. Lines connect the input to every unit and every unit to the output; their thickness shows the size of each weight."><text x="36" y="18" text-anchor="middle" style="fill: var(--text-muted);">input</text><text x="150" y="18" text-anchor="middle" style="fill: var(--text-muted);">hidden ReLU units</text><text x="264" y="18" text-anchor="middle" style="fill: var(--text-muted);">output</text><line x1="52" y1="180" x2="125" y2="61.0" style="stroke: var(--link); stroke-width: 2.0; opacity: 0.85;"/><line x1="175" y1="61.0" x2="248" y2="180" style="stroke: var(--diagram-purple-border); stroke-width: 3.9; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="95.0" style="stroke: var(--diagram-purple-border); stroke-width: 3.0; opacity: 0.85;"/><line x1="175" y1="95.0" x2="248" y2="180" style="stroke: var(--link); stroke-width: 3.4; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="129.0" style="stroke: var(--link); stroke-width: 4.0; opacity: 0.85;"/><line x1="175" y1="129.0" x2="248" y2="180" style="stroke: var(--diagram-purple-border); stroke-width: 3.6; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="163.0" style="stroke: var(--link); stroke-width: 3.5; opacity: 0.85;"/><line x1="175" y1="163.0" x2="248" y2="180" style="stroke: var(--diagram-purple-border); stroke-width: 2.6; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="197.0" style="stroke: var(--diagram-purple-border); stroke-width: 2.1; opacity: 0.85;"/><line x1="175" y1="197.0" x2="248" y2="180" style="stroke: var(--link); stroke-width: 0.6; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="231.0" style="stroke: var(--link); stroke-width: 4.0; opacity: 0.85;"/><line x1="175" y1="231.0" x2="248" y2="180" style="stroke: var(--link); stroke-width: 4.0; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="265.0" style="stroke: var(--diagram-purple-border); stroke-width: 2.8; opacity: 0.85;"/><line x1="175" y1="265.0" x2="248" y2="180" style="stroke: var(--diagram-purple-border); stroke-width: 2.4; opacity: 0.85;"/><line x1="52" y1="180" x2="125" y2="299.0" style="stroke: var(--diagram-purple-border); stroke-width: 2.7; opacity: 0.85;"/><line x1="175" y1="299.0" x2="248" y2="180" style="stroke: var(--link); stroke-width: 2.0; opacity: 0.85;"/><circle cx="36" cy="180" r="16" style="fill: var(--diagram-blue); stroke: var(--diagram-blue-border); stroke-width: 1.5;"/><text x="36" y="185" text-anchor="middle" style="fill: currentColor; font-style: italic;">x</text><circle cx="264" cy="180" r="16" style="fill: var(--diagram-blue); stroke: var(--diagram-blue-border); stroke-width: 1.5;"/><text x="264" y="185" text-anchor="middle" style="fill: currentColor; font-style: italic;">y</text><g data-unit="0" style="cursor: default; opacity: 1;"><rect x="125" y="47.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,72.0 133.2,72.0 171.0,50.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="1" style="cursor: default; opacity: 1;"><rect x="125" y="81.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,84.0 140.2,106.0 171.0,106.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="2" style="cursor: default; opacity: 1;"><rect x="125" y="115.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,140.0 158.1,140.0 171.0,118.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="3" style="cursor: default; opacity: 1;"><rect x="125" y="149.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,174.0 153.7,174.0 171.0,152.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="4" style="cursor: default; opacity: 1;"><rect x="125" y="183.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,186.0 159.1,208.0 171.0,208.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="5" style="cursor: default; opacity: 1;"><rect x="125" y="217.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,242.0 143.9,242.0 171.0,220.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="6" style="cursor: default; opacity: 1;"><rect x="125" y="251.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,254.0 155.3,276.0 171.0,276.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g><g data-unit="7" style="cursor: default; opacity: 1;"><rect x="125" y="285.0" width="50" height="28.0" rx="4" style="fill: var(--surface); stroke: var(--border); stroke-width: 1;"/><polyline points="129.0,288.0 147.5,310.0 171.0,310.0" style="fill: none; stroke: var(--venue); stroke-width: 1.75;"/></g></svg>
    <svg class="nn-demo-fit" viewBox="0 0 440 330" role="img" aria-label="The network's output, a chain of straight segments, closely following a dashed wavy target curve. Amber dots mark where each hidden unit's hinge sits."><defs><clipPath id="nn-fit-clip"><rect x="34" y="12" width="398" height="290"/></clipPath></defs><line x1="34" y1="253.7" x2="432" y2="253.7" style="stroke: var(--border);"/><text x="28" y="257.7" text-anchor="end" style="fill: var(--text-muted);">−1</text><line x1="34" y1="157.0" x2="432" y2="157.0" style="stroke: var(--border);"/><text x="28" y="161.0" text-anchor="end" style="fill: var(--text-muted);">0</text><line x1="34" y1="60.3" x2="432" y2="60.3" style="stroke: var(--border);"/><text x="28" y="64.3" text-anchor="end" style="fill: var(--text-muted);">1</text><text x="34.0" y="322" text-anchor="middle" style="fill: var(--text-muted);">−3</text><text x="100.3" y="322" text-anchor="middle" style="fill: var(--text-muted);">−2</text><text x="166.7" y="322" text-anchor="middle" style="fill: var(--text-muted);">−1</text><text x="233.0" y="322" text-anchor="middle" style="fill: var(--text-muted);">0</text><text x="299.3" y="322" text-anchor="middle" style="fill: var(--text-muted);">1</text><text x="365.7" y="322" text-anchor="middle" style="fill: var(--text-muted);">2</text><text x="432.0" y="322" text-anchor="middle" style="fill: var(--text-muted);">3</text><polyline points="34.0,60.7 39.0,60.4 43.9,61.5 48.9,63.9 53.9,67.7 58.9,72.7 63.9,79.0 68.8,86.4 73.8,94.8 78.8,104.2 83.8,114.2 88.7,124.9 93.7,136.1 98.7,147.5 103.7,159.1 108.6,170.6 113.6,182.0 118.6,193.0 123.5,203.5 128.5,213.3 133.5,222.3 138.5,230.4 143.4,237.4 148.4,243.2 153.4,247.8 158.4,251.1 163.3,253.1 168.3,253.7 173.3,252.8 178.3,250.6 183.3,247.1 188.2,242.3 193.2,236.2 198.2,229.0 203.2,220.7 208.1,211.6 213.1,201.6 218.1,191.1 223.1,180.0 228.0,168.6 233.0,157.0 238.0,145.4 243.0,134.0 247.9,122.9 252.9,112.4 257.9,102.4 262.9,93.3 267.8,85.0 272.8,77.8 277.8,71.7 282.8,66.9 287.7,63.4 292.7,61.2 297.7,60.3 302.6,60.9 307.6,62.9 312.6,66.2 317.6,70.8 322.6,76.6 327.5,83.6 332.5,91.7 337.5,100.7 342.4,110.5 347.4,121.0 352.4,132.0 357.4,143.4 362.4,154.9 367.3,166.5 372.3,177.9 377.3,189.1 382.3,199.8 387.2,209.8 392.2,219.2 397.2,227.6 402.1,235.0 407.1,241.3 412.1,246.3 417.1,250.1 422.1,252.5 427.0,253.6 432.0,253.3" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/><polyline clip-path="url(#nn-fit-clip)" points="34.0,49.0 35.7,50.9 37.3,52.9 39.0,54.9 40.6,56.8 42.3,58.8 43.9,60.8 45.6,62.7 47.3,64.7 48.9,66.7 50.6,68.6 52.2,70.6 53.9,72.6 55.6,74.5 57.2,76.5 58.9,78.5 60.5,80.4 62.2,82.4 63.9,84.4 65.5,86.3 67.2,88.3 68.8,90.3 70.5,92.3 72.1,94.2 73.8,96.2 75.5,99.7 77.1,103.1 78.8,106.6 80.4,110.0 82.1,113.5 83.8,117.0 85.4,120.4 87.1,123.9 88.7,127.4 90.4,130.8 92.0,134.3 93.7,137.7 95.4,141.2 97.0,144.7 98.7,148.1 100.3,151.6 102.0,155.1 103.7,158.5 105.3,162.0 107.0,165.4 108.6,168.9 110.3,172.4 111.9,175.8 113.6,179.3 115.3,182.8 116.9,186.2 118.6,189.7 120.2,193.1 121.9,196.6 123.5,200.1 125.2,203.5 126.9,207.0 128.5,210.5 130.2,213.9 131.8,217.4 133.5,220.8 135.2,224.3 136.8,227.8 138.5,231.2 140.1,234.7 141.8,236.2 143.4,237.4 145.1,238.6 146.8,239.9 148.4,241.1 150.1,242.4 151.7,243.6 153.4,244.8 155.1,246.1 156.7,247.3 158.4,248.6 160.0,249.8 161.7,251.0 163.3,252.3 165.0,253.5 166.7,254.8 168.3,256.0 170.0,257.2 171.6,258.5 173.3,259.7 175.0,261.0 176.6,259.8 178.3,257.2 179.9,254.7 181.6,252.1 183.3,249.5 184.9,246.9 186.6,244.3 188.2,241.7 189.9,239.1 191.5,236.5 193.2,233.9 194.9,231.4 196.5,228.8 198.2,226.2 199.8,223.6 201.5,221.0 203.2,218.4 204.8,215.8 206.5,213.2 208.1,210.7 209.8,207.7 211.4,204.1 213.1,200.5 214.8,196.9 216.4,193.3 218.1,189.7 219.7,186.1 221.4,182.5 223.1,178.9 224.7,175.3 226.4,171.7 228.0,168.2 229.7,164.6 231.3,161.0 233.0,157.4 234.7,153.8 236.3,150.2 238.0,146.6 239.6,143.0 241.3,139.4 243.0,135.8 244.6,132.2 246.3,128.7 247.9,125.1 249.6,121.5 251.2,117.9 252.9,114.3 254.6,110.7 256.2,107.1 257.9,103.5 259.5,99.9 261.2,96.3 262.9,92.7 264.5,89.2 266.2,85.6 267.8,82.0 269.5,79.9 271.1,78.2 272.8,76.5 274.5,74.8 276.1,73.1 277.8,71.4 279.4,69.7 281.1,68.0 282.8,66.3 284.4,65.5 286.1,65.0 287.7,64.6 289.4,64.2 291.0,63.7 292.7,63.3 294.4,62.8 296.0,62.4 297.7,61.9 299.3,61.5 301.0,61.1 302.6,60.6 304.3,60.2 306.0,59.7 307.6,59.3 309.3,58.8 310.9,60.6 312.6,63.6 314.3,66.6 315.9,69.6 317.6,72.6 319.2,75.5 320.9,78.5 322.6,81.5 324.2,84.5 325.9,87.4 327.5,90.4 329.2,93.4 330.8,96.4 332.5,99.3 334.2,102.3 335.8,105.3 337.5,108.3 339.1,111.3 340.8,114.2 342.4,117.2 344.1,120.2 345.8,123.2 347.4,126.1 349.1,129.1 350.7,132.1 352.4,135.1 354.1,138.0 355.7,141.0 357.4,144.0 359.0,147.0 360.7,149.9 362.4,152.9 364.0,155.9 365.7,158.9 367.3,161.8 369.0,164.8 370.6,167.8 372.3,170.8 374.0,173.8 375.6,176.7 377.3,179.7 378.9,182.7 380.6,185.7 382.3,188.6 383.9,191.6 385.6,194.6 387.2,197.6 388.9,200.5 390.5,203.5 392.2,206.5 393.9,209.5 395.5,212.4 397.2,215.4 398.8,218.4 400.5,221.4 402.1,224.3 403.8,227.3 405.5,230.3 407.1,233.3 408.8,236.3 410.4,239.2 412.1,242.2 413.8,245.2 415.4,248.2 417.1,251.1 418.7,254.1 420.4,257.1 422.1,260.1 423.7,263.0 425.4,266.0 427.0,269.0 428.7,272.0 430.3,274.9 432.0,277.9" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round;"/><circle data-unit="0" cx="73.8" cy="96.2" r="4" style="fill: var(--venue);"/><circle data-unit="1" cx="140.3" cy="235.1" r="4" style="fill: var(--venue);"/><circle data-unit="2" cx="309.9" cy="58.7" r="4" style="fill: var(--venue);"/><circle data-unit="3" cx="268.1" cy="81.3" r="4" style="fill: var(--venue);"/><circle data-unit="4" cx="319.2" cy="75.5" r="4" style="fill: var(--venue);"/><circle data-unit="5" cx="175.6" cy="261.4" r="4" style="fill: var(--venue);"/><circle data-unit="6" cx="283.2" cy="65.8" r="4" style="fill: var(--venue);"/><circle data-unit="7" cx="209.1" cy="209.1" r="4" style="fill: var(--venue);"/></svg>
  </div>
  <div class="nn-demo-controls" hidden>
    <button type="button" class="nn-demo-play">Train</button>
    <button type="button" class="nn-demo-reset">New start</button>
    <span class="nn-demo-units">Hidden units: <button type="button" data-units="4" aria-pressed="false">4</button><button type="button" data-units="8" aria-pressed="true">8</button><button type="button" data-units="12" aria-pressed="false">12</button></span>
    <span class="nn-demo-readout" aria-live="off"></span>
  </div>
  <figcaption>A small ReLU network trained by gradient descent, live in your browser. Left: the network. Each box in the middle is one hidden unit, and the small graph inside it is that unit's own output, ReLU(w·x + b): flat, then a straight ramp, a hinge. Line thickness shows the size of each weight (blue positive, purple negative). Right: the network's output (solid) learning the target (dashed). The output is the sum of all the hinges, each scaled by its output weight, so it bends once at each hinge (amber dots). Hover over a unit or a dot to see that unit's contribution. A unit whose hinge leaves the data range stops receiving gradient and is marked dead; this is the dying ReLU problem described below.</figcaption>
</figure>

<script>
(() => {
  const X0 = -3, X1 = 3, Y0 = -1.5, Y1 = 1.5, f = (x) => Math.sin(1.6 * x);
  const N = 61, XS = Array.from({ length: N }, (_, i) => X0 + (i * (X1 - X0)) / (N - 1)), YS = XS.map(f);
  const LR = 0.003, STEPS_PER_FRAME = 1, MAX_STEPS = 3000;
  const rng = (a) => () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  function makeNet(k, seed) {
    const r = rng(seed), w = [], b = [], v = [];
    for (let i = 0; i < k; i++) {
      const s = r() < 0.5 ? -1 : 1, m = 0.5 + r(), t = X0 + 0.3 + r() * (X1 - X0 - 0.6);
      w.push(s * m); b.push(-s * m * t); v.push((r() - 0.5) * 0.4);
    }
    const P = [w, b, v, [0]];
    return { k, w, b, v, c: P[3], P, M: P.map((a) => a.map(() => 0)), V: P.map((a) => a.map(() => 0)), t: 0, loss: NaN };
  }
  const unitOut = (n, i, x) => Math.max(0, n.w[i] * x + n.b[i]);
  const forward = (n, x) => { let y = n.c[0]; for (let i = 0; i < n.k; i++) y += n.v[i] * unitOut(n, i, x); return y; };
  const isDead = (n, i) => XS.every((x) => n.w[i] * x + n.b[i] <= 0);
  function lossOf(n) { let l = 0; for (let j = 0; j < N; j++) { const e = forward(n, XS[j]) - YS[j]; l += e * e; } return l / N; }
  function step(n) {
    const G = [n.w.map(() => 0), n.b.map(() => 0), n.v.map(() => 0), [0]];
    let loss = 0;
    for (let j = 0; j < N; j++) {
      const x = XS[j], e = forward(n, x) - YS[j], g = (2 * e) / N;
      loss += e * e; G[3][0] += g;
      for (let i = 0; i < n.k; i++) { const z = n.w[i] * x + n.b[i]; if (z > 0) { G[2][i] += g * z; G[0][i] += g * n.v[i] * x; G[1][i] += g * n.v[i]; } }
    }
    n.loss = loss / N; n.t++;
    const c1 = 1 - 0.9 ** n.t, c2 = 1 - 0.999 ** n.t;
    n.P.forEach((p, j) => p.forEach((_, i) => {
      const g = G[j][i];
      n.M[j][i] = 0.9 * n.M[j][i] + 0.1 * g;
      n.V[j][i] = 0.999 * n.V[j][i] + 0.001 * g * g;
      p[i] -= (LR * n.M[j][i] / c1) / (Math.sqrt(n.V[j][i] / c2) + 1e-8);
    }));
  }
  const fx = (v) => v.toFixed(1);
  const pos = 'var(--link)', neg = 'var(--diagram-purple-border)', amber = 'var(--venue)', muted = 'var(--text-muted)';
  function drawNet(n, hover) {
    const W = 300, H = 330, top = 44, bot = H - 14, k = n.k, gap = (bot - top) / k;
    const bh = Math.min(28, gap - 5), bw = 50, hx = 150, ix = 36, ox = 264, cy = (top + bot) / 2;
    const ys = Array.from({ length: k }, (_, i) => top + gap * (i + 0.5));
    const maxW = Math.max(...n.w.map(Math.abs), 1e-6), maxV = Math.max(...n.v.map(Math.abs), 1e-6);
    let s = `<text x="${ix}" y="18" text-anchor="middle" style="fill: ${muted};">input</text>`
      + `<text x="${hx}" y="18" text-anchor="middle" style="fill: ${muted};">hidden ReLU units</text>`
      + `<text x="${ox}" y="18" text-anchor="middle" style="fill: ${muted};">output</text>`;
    for (let i = 0; i < k; i++) {
      const dead = isDead(n, i), op = dead ? 0.25 : hover === i ? 1 : hover == null ? 0.85 : 0.3;
      const ww = 0.6 + 3.4 * Math.abs(n.w[i]) / maxW, vw = 0.6 + 3.4 * Math.abs(n.v[i]) / maxV;
      s += `<line x1="${ix + 16}" y1="${cy}" x2="${hx - bw / 2}" y2="${fx(ys[i])}" style="stroke: ${n.w[i] >= 0 ? pos : neg}; stroke-width: ${fx(ww)}; opacity: ${op};"/>`;
      s += `<line x1="${hx + bw / 2}" y1="${fx(ys[i])}" x2="${ox - 16}" y2="${cy}" style="stroke: ${n.v[i] >= 0 ? pos : neg}; stroke-width: ${fx(vw)}; opacity: ${op};"/>`;
    }
    s += `<circle cx="${ix}" cy="${cy}" r="16" style="fill: var(--diagram-blue); stroke: var(--diagram-blue-border); stroke-width: 1.5;"/><text x="${ix}" y="${cy + 5}" text-anchor="middle" style="fill: currentColor; font-style: italic;">x</text>`;
    s += `<circle cx="${ox}" cy="${cy}" r="16" style="fill: var(--diagram-blue); stroke: var(--diagram-blue-border); stroke-width: 1.5;"/><text x="${ox}" y="${cy + 5}" text-anchor="middle" style="fill: currentColor; font-style: italic;">y</text>`;
    for (let i = 0; i < k; i++) {
      const dead = isDead(n, i), x0 = hx - bw / 2, y0 = ys[i] - bh / 2, hot = hover === i;
      s += `<g data-unit="${i}" style="cursor: default; opacity: ${dead ? 0.45 : 1};">`;
      s += `<rect x="${x0}" y="${fx(y0)}" width="${bw}" height="${fx(bh)}" rx="4" style="fill: var(--surface); stroke: ${hot ? amber : 'var(--border)'}; stroke-width: ${hot ? 2 : 1};${dead ? ' stroke-dasharray: 3 2;' : ''}"/>`;
      const vals = [X0, X1, -n.b[i] / n.w[i]].filter((x) => x >= X0 && x <= X1).sort((a, b) => a - b);
      const peak = Math.max(...vals.map((x) => unitOut(n, i, x)), 1e-6);
      const pts = vals.map((x) => `${fx(x0 + 4 + ((x - X0) / (X1 - X0)) * (bw - 8))},${fx(y0 + bh - 3 - (unitOut(n, i, x) / peak) * (bh - 6))}`).join(' ');
      s += `<polyline points="${pts}" style="fill: none; stroke: ${dead ? muted : amber}; stroke-width: 1.75;"/>`;
      if (dead) s += `<text x="${x0 + bw + 6}" y="${fx(ys[i] + 4)}" style="fill: ${muted}; font-size: 10px;">dead</text>`;
      s += `</g>`;
    }
    return s;
  }
  function drawFit(n, hover) {
    const W = 440, H = 330, L = 34, R = 8, T = 12, B = 28;
    const sx = (x) => L + ((x - X0) / (X1 - X0)) * (W - L - R), sy = (y) => T + ((Y1 - y) / (Y1 - Y0)) * (H - T - B);
    const xs = Array.from({ length: 241 }, (_, i) => X0 + (i * (X1 - X0)) / 240);
    let s = `<defs><clipPath id="nn-fit-clip"><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/></clipPath></defs>`;
    for (const yt of [-1, 0, 1]) s += `<line x1="${L}" y1="${fx(sy(yt))}" x2="${W - R}" y2="${fx(sy(yt))}" style="stroke: var(--border);"/><text x="${L - 6}" y="${fx(sy(yt) + 4)}" text-anchor="end" style="fill: ${muted};">${String(yt).replace('-', '−')}</text>`;
    for (let xt = -3; xt <= 3; xt++) s += `<text x="${fx(sx(xt))}" y="${H - 8}" text-anchor="middle" style="fill: ${muted};">${String(xt).replace('-', '−')}</text>`;
    s += `<polyline points="${xs.filter((_, i) => i % 3 === 0).map((x) => `${fx(sx(x))},${fx(sy(f(x)))}`).join(' ')}" style="fill: none; stroke: ${muted}; stroke-width: 2; stroke-dasharray: 5 4;"/>`;
    if (hover != null) {
      const pts = xs.map((x) => `${fx(sx(x))},${fx(sy(n.v[hover] * unitOut(n, hover, x)))}`).join(' ');
      s += `<polyline clip-path="url(#nn-fit-clip)" points="${pts}" style="fill: none; stroke: ${amber}; stroke-width: 2;"/>`;
    }
    s += `<polyline clip-path="url(#nn-fit-clip)" points="${xs.map((x) => `${fx(sx(x))},${fx(sy(forward(n, x)))}`).join(' ')}" style="fill: none; stroke: ${pos}; stroke-width: 2.5; stroke-linejoin: round;"/>`;
    for (let i = 0; i < n.k; i++) {
      const t = -n.b[i] / n.w[i];
      if (isDead(n, i) || !(t > X0 && t < X1)) continue;
      const y = forward(n, t);
      if (y < Y0 || y > Y1) continue;
      s += `<circle data-unit="${i}" cx="${fx(sx(t))}" cy="${fx(sy(y))}" r="${hover === i ? 6 : 4}" style="fill: ${amber};${hover != null && hover !== i ? ' opacity: 0.35;' : ''}"/>`;
    }
    return s;
  }
  const api = { makeNet, step, drawNet, drawFit, lossOf, isDead, MAX_STEPS };
  if (typeof document === 'undefined') { module.exports = api; return; }
  const fig = document.querySelector('.nn-demo');
  if (!fig) return;
  const netSvg = fig.querySelector('.nn-demo-net'), fitSvg = fig.querySelector('.nn-demo-fit');
  const controls = fig.querySelector('.nn-demo-controls'), playBtn = fig.querySelector('.nn-demo-play');
  const resetBtn = fig.querySelector('.nn-demo-reset'), unitBtns = [...fig.querySelectorAll('[data-units]')];
  const out = fig.querySelector('.nn-demo-readout');
  let k = 8, seed = 4, net = makeNet(k, seed), playing = false, visible = false, hover = null, raf = 0, started = false;
  const render = () => {
    netSvg.innerHTML = drawNet(net, hover);
    fitSvg.innerHTML = drawFit(net, hover);
    const dead = net.w.filter((_, i) => isDead(net, i)).length;
    out.textContent = `Step ${net.t.toLocaleString()} · loss ${lossOf(net).toFixed(3)}${dead ? ` · ${dead} dead unit${dead > 1 ? 's' : ''}` : ''}`;
    playBtn.textContent = playing ? 'Pause' : net.t >= MAX_STEPS ? 'Replay' : net.t ? 'Resume' : 'Train';
  };
  const loop = () => {
    raf = 0;
    if (!playing || !visible) return;
    for (let s = 0; s < STEPS_PER_FRAME && net.t < MAX_STEPS; s++) step(net);
    if (net.t >= MAX_STEPS) playing = false;
    render();
    if (playing) raf = requestAnimationFrame(loop);
  };
  const play = () => { if (net.t >= MAX_STEPS) net = makeNet(k, ++seed); playing = true; render(); if (!raf) raf = requestAnimationFrame(loop); };
  const pause = () => { playing = false; render(); };
  const restart = (autoplay) => { net = makeNet(k, ++seed); hover = null; playing = false; render(); if (autoplay) play(); };
  playBtn.addEventListener('click', () => (playing ? pause() : play()));
  resetBtn.addEventListener('click', () => restart(true));
  unitBtns.forEach((b) => b.addEventListener('click', () => {
    k = Number(b.dataset.units);
    unitBtns.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    restart(true);
  }));
  const setHover = (e) => {
    const el = e.target.closest && e.target.closest('[data-unit]');
    const h = el ? Number(el.dataset.unit) : null;
    if (h !== hover) { hover = h; render(); }
  };
  [netSvg, fitSvg].forEach((svg) => { svg.addEventListener('pointerover', setHover); svg.addEventListener('pointerleave', () => { hover = null; render(); }); });
  controls.hidden = false;
  render();
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    if (visible && !started && !reduce) { started = true; play(); }
    else if (visible && playing && !raf) raf = requestAnimationFrame(loop);
  }, { threshold: 0.4 }).observe(fig);
})();
</script>

### Vanishing gradient

<style>
.act-pair-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.5rem 2.5rem; }
.act-pair-col > .katex-display, .act-pair-col > .math-display { margin: 0 0 0.75rem; }
.act-pair-col svg { max-width: 22rem; margin-inline: auto; }
@media (max-width: 700px) { .act-pair-grid { grid-template-columns: minmax(0, 1fr); gap: 1.5rem; } }
</style>

<figure class="act-pair">
<div class="act-pair-grid">
<div class="act-pair-col">

$$
\begin{aligned}
\sigma(x) &= \frac{1}{1 + e^{-x}} \\
\sigma'(x) &= \sigma(x)\,\bigl(1 - \sigma(x)\bigr)
\end{aligned}
$$

<svg viewBox="0 0 300 210" role="img" aria-label="Sigmoid rises from 0 to 1 in an S shape. Its derivative is a bump with a peak of 0.25 at zero and is close to zero for inputs beyond about 3 in either direction." style="font-size: 13px;">
  <rect x="34.0" y="12.0" width="66.3" height="168.0" style="fill: var(--text-muted); fill-opacity: 0.09;"/>
  <rect x="223.7" y="12.0" width="66.3" height="168.0" style="fill: var(--text-muted); fill-opacity: 0.09;"/>
  <text x="67.2" y="26.0" text-anchor="middle" style="fill: var(--text-muted); font-size: 11px;">flat</text>
  <text x="256.8" y="26.0" text-anchor="middle" style="fill: var(--text-muted); font-size: 11px;">flat</text>
  <line x1="34.0" y1="160.6" x2="290.0" y2="160.6" style="stroke: var(--border);"/>
  <text x="28" y="164.6" text-anchor="end" style="fill: var(--text-muted);">0</text>
  <line x1="34.0" y1="96.0" x2="290.0" y2="96.0" style="stroke: var(--border);"/>
  <text x="28" y="100.0" text-anchor="end" style="fill: var(--text-muted);">0.5</text>
  <line x1="34.0" y1="31.4" x2="290.0" y2="31.4" style="stroke: var(--border);"/>
  <text x="28" y="35.4" text-anchor="end" style="fill: var(--text-muted);">1</text>
  <text x="34.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">−6</text>
  <text x="98.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">−3</text>
  <text x="162.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">0</text>
  <text x="226.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">3</text>
  <text x="290.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">6</text>
  <line x1="162.0" y1="12.0" x2="162.0" y2="180.0" style="stroke: var(--border);"/>
  <polyline points="34.0,160.3 35.1,160.3 36.1,160.3 37.2,160.2 38.3,160.2 39.3,160.2 40.4,160.2 41.5,160.2 42.5,160.1 43.6,160.1 44.7,160.1 45.7,160.1 46.8,160.0 47.9,160.0 48.9,160.0 50.0,159.9 51.1,159.9 52.1,159.9 53.2,159.8 54.3,159.8 55.3,159.8 56.4,159.7 57.5,159.7 58.5,159.6 59.6,159.6 60.7,159.5 61.7,159.5 62.8,159.4 63.9,159.3 64.9,159.3 66.0,159.2 67.1,159.1 68.1,159.1 69.2,159.0 70.3,158.9 71.3,158.8 72.4,158.7 73.5,158.6 74.5,158.5 75.6,158.4 76.7,158.3 77.7,158.2 78.8,158.1 79.9,158.0 80.9,157.8 82.0,157.7 83.1,157.6 84.1,157.4 85.2,157.3 86.3,157.1 87.3,156.9 88.4,156.8 89.5,156.6 90.5,156.4 91.6,156.2 92.7,156.0 93.7,155.8 94.8,155.5 95.9,155.3 96.9,155.0 98.0,154.8 99.1,154.5 100.1,154.2 101.2,153.9 102.3,153.6 103.3,153.3 104.4,153.0 105.5,152.7 106.5,152.3 107.6,151.9 108.7,151.6 109.7,151.2 110.8,150.8 111.9,150.3 112.9,149.9 114.0,149.5 115.1,149.0 116.1,148.5 117.2,148.1 118.3,147.6 119.3,147.0 120.4,146.5 121.5,146.0 122.5,145.4 123.6,144.9 124.7,144.3 125.7,143.7 126.8,143.1 127.9,142.6 128.9,142.0 130.0,141.3 131.1,140.7 132.1,140.1 133.2,139.5 134.3,138.9 135.3,138.2 136.4,137.6 137.5,137.0 138.5,136.4 139.6,135.8 140.7,135.2 141.7,134.6 142.8,134.1 143.9,133.5 144.9,133.0 146.0,132.5 147.1,132.0 148.1,131.5 149.2,131.0 150.3,130.6 151.3,130.2 152.4,129.9 153.5,129.6 154.5,129.3 155.6,129.0 156.7,128.8 157.7,128.6 158.8,128.5 159.9,128.4 160.9,128.3 162.0,128.3 163.1,128.3 164.1,128.4 165.2,128.5 166.3,128.6 167.3,128.8 168.4,129.0 169.5,129.3 170.5,129.6 171.6,129.9 172.7,130.2 173.7,130.6 174.8,131.0 175.9,131.5 176.9,132.0 178.0,132.5 179.1,133.0 180.1,133.5 181.2,134.1 182.3,134.6 183.3,135.2 184.4,135.8 185.5,136.4 186.5,137.0 187.6,137.6 188.7,138.2 189.7,138.9 190.8,139.5 191.9,140.1 192.9,140.7 194.0,141.3 195.1,142.0 196.1,142.6 197.2,143.1 198.3,143.7 199.3,144.3 200.4,144.9 201.5,145.4 202.5,146.0 203.6,146.5 204.7,147.0 205.7,147.6 206.8,148.1 207.9,148.5 208.9,149.0 210.0,149.5 211.1,149.9 212.1,150.3 213.2,150.8 214.3,151.2 215.3,151.6 216.4,151.9 217.5,152.3 218.5,152.7 219.6,153.0 220.7,153.3 221.7,153.6 222.8,153.9 223.9,154.2 224.9,154.5 226.0,154.8 227.1,155.0 228.1,155.3 229.2,155.5 230.3,155.8 231.3,156.0 232.4,156.2 233.5,156.4 234.5,156.6 235.6,156.8 236.7,156.9 237.7,157.1 238.8,157.3 239.9,157.4 240.9,157.6 242.0,157.7 243.1,157.8 244.1,158.0 245.2,158.1 246.3,158.2 247.3,158.3 248.4,158.4 249.5,158.5 250.5,158.6 251.6,158.7 252.7,158.8 253.7,158.9 254.8,159.0 255.9,159.1 256.9,159.1 258.0,159.2 259.1,159.3 260.1,159.3 261.2,159.4 262.3,159.5 263.3,159.5 264.4,159.6 265.5,159.6 266.5,159.7 267.6,159.7 268.7,159.8 269.7,159.8 270.8,159.8 271.9,159.9 272.9,159.9 274.0,159.9 275.1,160.0 276.1,160.0 277.2,160.0 278.3,160.1 279.3,160.1 280.4,160.1 281.5,160.1 282.5,160.2 283.6,160.2 284.7,160.2 285.7,160.2 286.8,160.2 287.9,160.3 288.9,160.3 290.0,160.3" style="fill: none; stroke: var(--venue); stroke-width: 2.25; stroke-dasharray: 6 4;"/>
  <polyline points="34.0,160.3 35.1,160.3 36.1,160.3 37.2,160.2 38.3,160.2 39.3,160.2 40.4,160.2 41.5,160.2 42.5,160.1 43.6,160.1 44.7,160.1 45.7,160.1 46.8,160.0 47.9,160.0 48.9,160.0 50.0,159.9 51.1,159.9 52.1,159.9 53.2,159.8 54.3,159.8 55.3,159.8 56.4,159.7 57.5,159.7 58.5,159.6 59.6,159.6 60.7,159.5 61.7,159.5 62.8,159.4 63.9,159.3 64.9,159.3 66.0,159.2 67.1,159.1 68.1,159.0 69.2,159.0 70.3,158.9 71.3,158.8 72.4,158.7 73.5,158.6 74.5,158.5 75.6,158.4 76.7,158.3 77.7,158.2 78.8,158.1 79.9,157.9 80.9,157.8 82.0,157.6 83.1,157.5 84.1,157.3 85.2,157.2 86.3,157.0 87.3,156.8 88.4,156.6 89.5,156.4 90.5,156.2 91.6,156.0 92.7,155.8 93.7,155.6 94.8,155.3 95.9,155.0 96.9,154.8 98.0,154.5 99.1,154.2 100.1,153.9 101.2,153.5 102.3,153.2 103.3,152.9 104.4,152.5 105.5,152.1 106.5,151.7 107.6,151.3 108.7,150.8 109.7,150.3 110.8,149.9 111.9,149.4 112.9,148.8 114.0,148.3 115.1,147.7 116.1,147.1 117.2,146.5 118.3,145.9 119.3,145.2 120.4,144.5 121.5,143.8 122.5,143.1 123.6,142.3 124.7,141.5 125.7,140.7 126.8,139.8 127.9,138.9 128.9,138.0 130.0,137.0 131.1,136.1 132.1,135.1 133.2,134.0 134.3,132.9 135.3,131.8 136.4,130.7 137.5,129.5 138.5,128.3 139.6,127.1 140.7,125.9 141.7,124.6 142.8,123.3 143.9,121.9 144.9,120.6 146.0,119.2 147.1,117.7 148.1,116.3 149.2,114.8 150.3,113.3 151.3,111.8 152.4,110.3 153.5,108.8 154.5,107.2 155.6,105.6 156.7,104.0 157.7,102.4 158.8,100.8 159.9,99.2 160.9,97.6 162.0,96.0 163.1,94.4 164.1,92.8 165.2,91.2 166.3,89.6 167.3,88.0 168.4,86.4 169.5,84.8 170.5,83.2 171.6,81.7 172.7,80.2 173.7,78.7 174.8,77.2 175.9,75.7 176.9,74.3 178.0,72.8 179.1,71.4 180.1,70.1 181.2,68.7 182.3,67.4 183.3,66.1 184.4,64.9 185.5,63.7 186.5,62.5 187.6,61.3 188.7,60.2 189.7,59.1 190.8,58.0 191.9,56.9 192.9,55.9 194.0,55.0 195.1,54.0 196.1,53.1 197.2,52.2 198.3,51.3 199.3,50.5 200.4,49.7 201.5,48.9 202.5,48.2 203.6,47.5 204.7,46.8 205.7,46.1 206.8,45.5 207.9,44.9 208.9,44.3 210.0,43.7 211.1,43.2 212.1,42.6 213.2,42.1 214.3,41.7 215.3,41.2 216.4,40.7 217.5,40.3 218.5,39.9 219.6,39.5 220.7,39.1 221.7,38.8 222.8,38.5 223.9,38.1 224.9,37.8 226.0,37.5 227.1,37.2 228.1,37.0 229.2,36.7 230.3,36.4 231.3,36.2 232.4,36.0 233.5,35.8 234.5,35.6 235.6,35.4 236.7,35.2 237.7,35.0 238.8,34.8 239.9,34.7 240.9,34.5 242.0,34.4 243.1,34.2 244.1,34.1 245.2,33.9 246.3,33.8 247.3,33.7 248.4,33.6 249.5,33.5 250.5,33.4 251.6,33.3 252.7,33.2 253.7,33.1 254.8,33.0 255.9,33.0 256.9,32.9 258.0,32.8 259.1,32.7 260.1,32.7 261.2,32.6 262.3,32.5 263.3,32.5 264.4,32.4 265.5,32.4 266.5,32.3 267.6,32.3 268.7,32.2 269.7,32.2 270.8,32.2 271.9,32.1 272.9,32.1 274.0,32.1 275.1,32.0 276.1,32.0 277.2,32.0 278.3,31.9 279.3,31.9 280.4,31.9 281.5,31.9 282.5,31.8 283.6,31.8 284.7,31.8 285.7,31.8 286.8,31.8 287.9,31.7 288.9,31.7 290.0,31.7" style="fill: none; stroke: var(--link); stroke-width: 2.5;"/>
  <text x="191.9" y="72.7" style="fill: var(--link); font-weight: 600;">σ(x)</text>
  <text x="185.5" y="125.7" style="fill: var(--venue); font-weight: 600;">σ′(x)</text>
</svg>
</div>
<div class="act-pair-col">

$$
\begin{aligned}
\tanh(x) &= \frac{e^{x} - e^{-x}}{e^{x} + e^{-x}} \\
\tanh'(x) &= 1 - \tanh^2(x)
\end{aligned}
$$

<svg viewBox="0 0 300 210" role="img" aria-label="Tanh rises from minus 1 to 1 in an S shape. Its derivative is a bump with a peak of 1 at zero and is close to zero for inputs beyond about 2 in either direction." style="font-size: 13px;">
  <rect x="34.0" y="12.0" width="81.5" height="168.0" style="fill: var(--text-muted); fill-opacity: 0.09;"/>
  <rect x="208.5" y="12.0" width="81.5" height="168.0" style="fill: var(--text-muted); fill-opacity: 0.09;"/>
  <text x="74.7" y="26.0" text-anchor="middle" style="fill: var(--text-muted); font-size: 11px;">flat</text>
  <text x="249.3" y="26.0" text-anchor="middle" style="fill: var(--text-muted); font-size: 11px;">flat</text>
  <line x1="34.0" y1="163.2" x2="290.0" y2="163.2" style="stroke: var(--border);"/>
  <text x="28" y="167.2" text-anchor="end" style="fill: var(--text-muted);">−1</text>
  <line x1="34.0" y1="96.0" x2="290.0" y2="96.0" style="stroke: var(--border);"/>
  <text x="28" y="100.0" text-anchor="end" style="fill: var(--text-muted);">0</text>
  <line x1="34.0" y1="28.8" x2="290.0" y2="28.8" style="stroke: var(--border);"/>
  <text x="28" y="32.8" text-anchor="end" style="fill: var(--text-muted);">1</text>
  <text x="34.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">−6</text>
  <text x="98.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">−3</text>
  <text x="162.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">0</text>
  <text x="226.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">3</text>
  <text x="290.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">6</text>
  <line x1="162.0" y1="12.0" x2="162.0" y2="180.0" style="stroke: var(--border);"/>
  <polyline points="34.0,96.0 35.1,96.0 36.1,96.0 37.2,96.0 38.3,96.0 39.3,96.0 40.4,96.0 41.5,96.0 42.5,96.0 43.6,96.0 44.7,96.0 45.7,96.0 46.8,96.0 47.9,96.0 48.9,96.0 50.0,96.0 51.1,96.0 52.1,96.0 53.2,96.0 54.3,96.0 55.3,96.0 56.4,96.0 57.5,96.0 58.5,96.0 59.6,96.0 60.7,96.0 61.7,96.0 62.8,96.0 63.9,96.0 64.9,96.0 66.0,96.0 67.1,96.0 68.1,96.0 69.2,96.0 70.3,96.0 71.3,95.9 72.4,95.9 73.5,95.9 74.5,95.9 75.6,95.9 76.7,95.9 77.7,95.9 78.8,95.9 79.9,95.9 80.9,95.9 82.0,95.9 83.1,95.8 84.1,95.8 85.2,95.8 86.3,95.8 87.3,95.8 88.4,95.7 89.5,95.7 90.5,95.7 91.6,95.6 92.7,95.6 93.7,95.6 94.8,95.5 95.9,95.5 96.9,95.4 98.0,95.3 99.1,95.3 100.1,95.2 101.2,95.1 102.3,95.0 103.3,94.9 104.4,94.8 105.5,94.7 106.5,94.5 107.6,94.4 108.7,94.2 109.7,94.0 110.8,93.8 111.9,93.6 112.9,93.4 114.0,93.1 115.1,92.8 116.1,92.4 117.2,92.1 118.3,91.7 119.3,91.3 120.4,90.8 121.5,90.2 122.5,89.7 123.6,89.0 124.7,88.4 125.7,87.6 126.8,86.8 127.9,85.9 128.9,84.9 130.0,83.9 131.1,82.7 132.1,81.5 133.2,80.1 134.3,78.7 135.3,77.2 136.4,75.5 137.5,73.7 138.5,71.9 139.6,69.9 140.7,67.8 141.7,65.6 142.8,63.3 143.9,60.9 144.9,58.4 146.0,55.9 147.1,53.3 148.1,50.8 149.2,48.2 150.3,45.6 151.3,43.2 152.4,40.8 153.5,38.5 154.5,36.4 155.6,34.5 156.7,32.8 157.7,31.4 158.8,30.3 159.9,29.5 160.9,29.0 162.0,28.8 163.1,29.0 164.1,29.5 165.2,30.3 166.3,31.4 167.3,32.8 168.4,34.5 169.5,36.4 170.5,38.5 171.6,40.8 172.7,43.2 173.7,45.6 174.8,48.2 175.9,50.8 176.9,53.3 178.0,55.9 179.1,58.4 180.1,60.9 181.2,63.3 182.3,65.6 183.3,67.8 184.4,69.9 185.5,71.9 186.5,73.7 187.6,75.5 188.7,77.2 189.7,78.7 190.8,80.1 191.9,81.5 192.9,82.7 194.0,83.9 195.1,84.9 196.1,85.9 197.2,86.8 198.3,87.6 199.3,88.4 200.4,89.0 201.5,89.7 202.5,90.2 203.6,90.8 204.7,91.3 205.7,91.7 206.8,92.1 207.9,92.4 208.9,92.8 210.0,93.1 211.1,93.4 212.1,93.6 213.2,93.8 214.3,94.0 215.3,94.2 216.4,94.4 217.5,94.5 218.5,94.7 219.6,94.8 220.7,94.9 221.7,95.0 222.8,95.1 223.9,95.2 224.9,95.3 226.0,95.3 227.1,95.4 228.1,95.5 229.2,95.5 230.3,95.6 231.3,95.6 232.4,95.6 233.5,95.7 234.5,95.7 235.6,95.7 236.7,95.8 237.7,95.8 238.8,95.8 239.9,95.8 240.9,95.8 242.0,95.9 243.1,95.9 244.1,95.9 245.2,95.9 246.3,95.9 247.3,95.9 248.4,95.9 249.5,95.9 250.5,95.9 251.6,95.9 252.7,95.9 253.7,96.0 254.8,96.0 255.9,96.0 256.9,96.0 258.0,96.0 259.1,96.0 260.1,96.0 261.2,96.0 262.3,96.0 263.3,96.0 264.4,96.0 265.5,96.0 266.5,96.0 267.6,96.0 268.7,96.0 269.7,96.0 270.8,96.0 271.9,96.0 272.9,96.0 274.0,96.0 275.1,96.0 276.1,96.0 277.2,96.0 278.3,96.0 279.3,96.0 280.4,96.0 281.5,96.0 282.5,96.0 283.6,96.0 284.7,96.0 285.7,96.0 286.8,96.0 287.9,96.0 288.9,96.0 290.0,96.0" style="fill: none; stroke: var(--venue); stroke-width: 2.25; stroke-dasharray: 6 4;"/>
  <polyline points="34.0,163.2 35.1,163.2 36.1,163.2 37.2,163.2 38.3,163.2 39.3,163.2 40.4,163.2 41.5,163.2 42.5,163.2 43.6,163.2 44.7,163.2 45.7,163.2 46.8,163.2 47.9,163.2 48.9,163.2 50.0,163.2 51.1,163.2 52.1,163.2 53.2,163.2 54.3,163.2 55.3,163.2 56.4,163.2 57.5,163.2 58.5,163.2 59.6,163.2 60.7,163.2 61.7,163.2 62.8,163.2 63.9,163.2 64.9,163.2 66.0,163.2 67.1,163.2 68.1,163.2 69.2,163.2 70.3,163.2 71.3,163.2 72.4,163.2 73.5,163.2 74.5,163.2 75.6,163.2 76.7,163.2 77.7,163.2 78.8,163.1 79.9,163.1 80.9,163.1 82.0,163.1 83.1,163.1 84.1,163.1 85.2,163.1 86.3,163.1 87.3,163.1 88.4,163.1 89.5,163.1 90.5,163.0 91.6,163.0 92.7,163.0 93.7,163.0 94.8,163.0 95.9,162.9 96.9,162.9 98.0,162.9 99.1,162.8 100.1,162.8 101.2,162.8 102.3,162.7 103.3,162.7 104.4,162.6 105.5,162.5 106.5,162.5 107.6,162.4 108.7,162.3 109.7,162.2 110.8,162.1 111.9,162.0 112.9,161.9 114.0,161.7 115.1,161.6 116.1,161.4 117.2,161.2 118.3,161.0 119.3,160.8 120.4,160.5 121.5,160.3 122.5,160.0 123.6,159.6 124.7,159.3 125.7,158.9 126.8,158.4 127.9,157.9 128.9,157.4 130.0,156.8 131.1,156.2 132.1,155.5 133.2,154.7 134.3,153.9 135.3,153.0 136.4,152.0 137.5,151.0 138.5,149.8 139.6,148.5 140.7,147.2 141.7,145.7 142.8,144.1 143.9,142.4 144.9,140.6 146.0,138.7 147.1,136.6 148.1,134.4 149.2,132.1 150.3,129.6 151.3,127.1 152.4,124.4 153.5,121.5 154.5,118.6 155.6,115.6 156.7,112.5 157.7,109.3 158.8,106.0 159.9,102.7 160.9,99.4 162.0,96.0 163.1,92.6 164.1,89.3 165.2,86.0 166.3,82.7 167.3,79.5 168.4,76.4 169.5,73.4 170.5,70.5 171.6,67.6 172.7,64.9 173.7,62.4 174.8,59.9 175.9,57.6 176.9,55.4 178.0,53.3 179.1,51.4 180.1,49.6 181.2,47.9 182.3,46.3 183.3,44.8 184.4,43.5 185.5,42.2 186.5,41.0 187.6,40.0 188.7,39.0 189.7,38.1 190.8,37.3 191.9,36.5 192.9,35.8 194.0,35.2 195.1,34.6 196.1,34.1 197.2,33.6 198.3,33.1 199.3,32.7 200.4,32.4 201.5,32.0 202.5,31.7 203.6,31.5 204.7,31.2 205.7,31.0 206.8,30.8 207.9,30.6 208.9,30.4 210.0,30.3 211.1,30.1 212.1,30.0 213.2,29.9 214.3,29.8 215.3,29.7 216.4,29.6 217.5,29.5 218.5,29.5 219.6,29.4 220.7,29.3 221.7,29.3 222.8,29.2 223.9,29.2 224.9,29.2 226.0,29.1 227.1,29.1 228.1,29.1 229.2,29.0 230.3,29.0 231.3,29.0 232.4,29.0 233.5,29.0 234.5,28.9 235.6,28.9 236.7,28.9 237.7,28.9 238.8,28.9 239.9,28.9 240.9,28.9 242.0,28.9 243.1,28.9 244.1,28.9 245.2,28.9 246.3,28.8 247.3,28.8 248.4,28.8 249.5,28.8 250.5,28.8 251.6,28.8 252.7,28.8 253.7,28.8 254.8,28.8 255.9,28.8 256.9,28.8 258.0,28.8 259.1,28.8 260.1,28.8 261.2,28.8 262.3,28.8 263.3,28.8 264.4,28.8 265.5,28.8 266.5,28.8 267.6,28.8 268.7,28.8 269.7,28.8 270.8,28.8 271.9,28.8 272.9,28.8 274.0,28.8 275.1,28.8 276.1,28.8 277.2,28.8 278.3,28.8 279.3,28.8 280.4,28.8 281.5,28.8 282.5,28.8 283.6,28.8 284.7,28.8 285.7,28.8 286.8,28.8 287.9,28.8 288.9,28.8 290.0,28.8" style="fill: none; stroke: var(--link); stroke-width: 2.5;"/>
  <text x="172.7" y="133.0" style="fill: var(--link); font-weight: 600;">tanh(x)</text>
  <text x="89.5" y="59.0" style="fill: var(--venue); font-weight: 600;">tanh′(x)</text>
</svg>
</div>
</div>
<figcaption>Sigmoid (left) and tanh (right), each with its derivative as a dashed line. In the shaded regions the curve has flattened out and its derivative is below 0.05. Even at its peak, the sigmoid's derivative is only 0.25.</figcaption>
</figure>

When the inputs to tanh and sigmoid become very large or very small, their outputs flatten out. When they flatten out, their derivatives approach zero. Consequently, very small gradients get passed backward through the network, which makes training slow because the weights receive very small updates. This is called the vanishing gradient problem.

### ReLU

The Rectified Linear Unit (ReLU) computes the function $f(x) = \max(0, x)$, so the activation is thresholded at zero. This means:

- If $x$ is positive, ReLU outputs $x$.
- If $x$ is negative, ReLU outputs $0$.

<figure style="max-width: min(22rem, 100%); margin-inline: auto;">
  <svg viewBox="0 0 300 210" role="img" aria-label="ReLU is zero for negative inputs and equals x for positive inputs. Its derivative is 0 for negative inputs and 1 for positive inputs." style="font-size: 13px;">
    <rect x="34.0" y="12.0" width="128.0" height="168.0" style="fill: var(--text-muted); fill-opacity: 0.09;"/>
    <text x="98.0" y="26.0" text-anchor="middle" style="fill: var(--text-muted); font-size: 11px;">zero gradient</text>
    <line x1="34.0" y1="161.3" x2="290.0" y2="161.3" style="stroke: var(--border);"/>
    <text x="28" y="165.3" text-anchor="end" style="fill: var(--text-muted);">0</text>
    <line x1="34.0" y1="114.7" x2="290.0" y2="114.7" style="stroke: var(--border);"/>
    <text x="28" y="118.7" text-anchor="end" style="fill: var(--text-muted);">1</text>
    <line x1="34.0" y1="68.0" x2="290.0" y2="68.0" style="stroke: var(--border);"/>
    <text x="28" y="72.0" text-anchor="end" style="fill: var(--text-muted);">2</text>
    <line x1="34.0" y1="21.3" x2="290.0" y2="21.3" style="stroke: var(--border);"/>
    <text x="28" y="25.3" text-anchor="end" style="fill: var(--text-muted);">3</text>
    <text x="34.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">−3</text>
    <text x="76.7" y="198" text-anchor="middle" style="fill: var(--text-muted);">−2</text>
    <text x="119.3" y="198" text-anchor="middle" style="fill: var(--text-muted);">−1</text>
    <text x="162.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">0</text>
    <text x="204.7" y="198" text-anchor="middle" style="fill: var(--text-muted);">1</text>
    <text x="247.3" y="198" text-anchor="middle" style="fill: var(--text-muted);">2</text>
    <text x="290.0" y="198" text-anchor="middle" style="fill: var(--text-muted);">3</text>
    <line x1="162.0" y1="12.0" x2="162.0" y2="180.0" style="stroke: var(--border);"/>
    <polyline points="34.0,161.3 162.0,161.3" style="fill: none; stroke: var(--venue); stroke-width: 2.25; stroke-dasharray: 6 4;"/>
    <polyline points="162.0,114.7 290.0,114.7" style="fill: none; stroke: var(--venue); stroke-width: 2.25; stroke-dasharray: 6 4;"/>
    <circle cx="162.0" cy="114.7" r="3" style="fill: var(--bg); stroke: var(--venue); stroke-width: 1.5;"/>
    <polyline points="34.0,161.3 162.0,161.3 290.0,21.3" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round;"/>
    <text x="174.8" y="54.0" style="fill: var(--link); font-weight: 600;">ReLU(x)</text>
    <text x="226.0" y="135.7" style="fill: var(--venue); font-weight: 600;">ReLU′(x)</text>
  </svg>
  <figcaption>ReLU (solid) and its derivative (dashed). For positive inputs the derivative is exactly 1, so gradients pass through unchanged. For negative inputs both the output and the derivative are 0 (the two lines overlap), so no gradient flows back; a unit stuck there is a dead ReLU. At x = 0 the derivative is undefined, and in practice it is usually set to 0.</figcaption>
</figure>

**Pros**

1. It accelerates the convergence of stochastic gradient descent compared to sigmoid and tanh. It is argued that this is due to its linear, non-saturating form: its mathematical behaviour makes it easier for gradients to flow backward during training.
2. ReLU does not suffer from the same vanishing gradient problem. For positive inputs, its derivative is always 1, so it does not progressively shrink the gradient the way sigmoid or tanh can.
3. Tanh and sigmoid require an expensive exponential operation. ReLU, on the other hand, just compares the input with zero. Computing an exponential takes much more work than comparing two numbers.

**Cons**

1. ReLU units can be fragile during training and can die. For example, a large gradient flowing through a ReLU neuron can update its weights in such a way that the neuron never activates on any data point again. If this happens, the gradient flowing through the unit will be zero forever from that point on. Hence, ReLU units can irreversibly die during training, since they can get knocked off the data manifold.
2. ReLU has zero gradient for negative inputs, which can also cause the dying ReLU problem.

[^linear]: This can seem to clash with polynomial regression, where a "linear model" fits curves. The word "linear" means two different things. A linear regression model is linear in its weights, not necessarily in its input. Polynomial regression first turns $x$ into hand-picked features such as $x$, $x^2$, and $x^3$, then fits $y = w_1 x + w_2 x^2 + w_3 x^3 + b$. The curve comes from those features, which are chosen before training. The fit itself is still a weighted sum of them, so it counts as a linear model.

    A stack of linear layers has no such step. It only ever sees $x$ and multiplies it by matrices, so nothing squares or cubes the input. An MLP's hidden layer plays the role of those features, except the network learns them from data, and the activation is what lets them bend. The figure shows both: the same weighted sum, built from hand-picked features on top and from ReLU features below.

    <figure style="max-width: min(34rem, 100%); margin-inline: auto;">
      <svg viewBox="0 0 468 310" role="img" aria-labelledby="dl-features-title" style="font-size: 14px;">
        <title id="dl-features-title">Two rows. Top: polynomial regression combines the hand-picked features x, x squared, and x cubed with weights w₁ = −3, w₂ = 1, and w₃ = 1 and bias b = 0, and the weighted sum matches the target cubic exactly. Bottom: a ReLU network combines three hinge-shaped features with weights w₁ = 1, w₂ = −3, and w₃ = 9 and bias b = 2, and the weighted sum is a three-piece straight-line approximation of the same cubic.</title>
        <defs><marker id="dl-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill: var(--text-muted);"/></marker></defs>
        <text x="0" y="16" style="fill: currentColor; font-weight: 600;">Polynomial regression: features picked by hand</text>
        <text x="42" y="56" text-anchor="middle" style="fill: currentColor;">x</text>
        <rect x="0" y="62" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="0" y1="91.0" x2="84" y2="91.0" style="stroke: var(--border);"/>
        <polyline points="0.0,117.4 0.4,117.1 0.8,116.8 1.3,116.6 1.7,116.3 2.1,116.0 2.5,115.8 2.9,115.5 3.4,115.3 3.8,115.0 4.2,114.7 4.6,114.5 5.0,114.2 5.5,113.9 5.9,113.7 6.3,113.4 6.7,113.1 7.1,112.9 7.6,112.6 8.0,112.4 8.4,112.1 8.8,111.8 9.2,111.6 9.7,111.3 10.1,111.0 10.5,110.8 10.9,110.5 11.3,110.2 11.8,110.0 12.2,109.7 12.6,109.5 13.0,109.2 13.4,108.9 13.9,108.7 14.3,108.4 14.7,108.1 15.1,107.9 15.5,107.6 16.0,107.3 16.4,107.1 16.8,106.8 17.2,106.6 17.6,106.3 18.1,106.0 18.5,105.8 18.9,105.5 19.3,105.2 19.7,105.0 20.2,104.7 20.6,104.4 21.0,104.2 21.4,103.9 21.8,103.7 22.3,103.4 22.7,103.1 23.1,102.9 23.5,102.6 23.9,102.3 24.4,102.1 24.8,101.8 25.2,101.5 25.6,101.3 26.0,101.0 26.5,100.8 26.9,100.5 27.3,100.2 27.7,100.0 28.1,99.7 28.6,99.4 29.0,99.2 29.4,98.9 29.8,98.6 30.2,98.4 30.7,98.1 31.1,97.9 31.5,97.6 31.9,97.3 32.3,97.1 32.8,96.8 33.2,96.5 33.6,96.3 34.0,96.0 34.4,95.7 34.9,95.5 35.3,95.2 35.7,95.0 36.1,94.7 36.5,94.4 37.0,94.2 37.4,93.9 37.8,93.6 38.2,93.4 38.6,93.1 39.1,92.8 39.5,92.6 39.9,92.3 40.3,92.1 40.7,91.8 41.2,91.5 41.6,91.3 42.0,91.0 42.4,90.7 42.8,90.5 43.3,90.2 43.7,89.9 44.1,89.7 44.5,89.4 44.9,89.2 45.4,88.9 45.8,88.6 46.2,88.4 46.6,88.1 47.0,87.8 47.5,87.6 47.9,87.3 48.3,87.0 48.7,86.8 49.1,86.5 49.6,86.3 50.0,86.0 50.4,85.7 50.8,85.5 51.2,85.2 51.7,84.9 52.1,84.7 52.5,84.4 52.9,84.1 53.3,83.9 53.8,83.6 54.2,83.4 54.6,83.1 55.0,82.8 55.4,82.6 55.9,82.3 56.3,82.0 56.7,81.8 57.1,81.5 57.5,81.2 58.0,81.0 58.4,80.7 58.8,80.5 59.2,80.2 59.6,79.9 60.1,79.7 60.5,79.4 60.9,79.1 61.3,78.9 61.7,78.6 62.2,78.3 62.6,78.1 63.0,77.8 63.4,77.6 63.8,77.3 64.3,77.0 64.7,76.8 65.1,76.5 65.5,76.2 65.9,76.0 66.4,75.7 66.8,75.4 67.2,75.2 67.6,74.9 68.0,74.7 68.5,74.4 68.9,74.1 69.3,73.9 69.7,73.6 70.1,73.3 70.6,73.1 71.0,72.8 71.4,72.5 71.8,72.3 72.2,72.0 72.7,71.8 73.1,71.5 73.5,71.2 73.9,71.0 74.3,70.7 74.8,70.4 75.2,70.2 75.6,69.9 76.0,69.6 76.4,69.4 76.9,69.1 77.3,68.9 77.7,68.6 78.1,68.3 78.5,68.1 79.0,67.8 79.4,67.5 79.8,67.3 80.2,67.0 80.6,66.7 81.1,66.5 81.5,66.2 81.9,66.0 82.3,65.7 82.7,65.4 83.2,65.2 83.6,64.9 84.0,64.6" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="42" y="136" text-anchor="middle" style="fill: var(--text-muted);">w₁ = −3</text>
        <text x="138" y="56" text-anchor="middle" style="fill: currentColor;">x²</text>
        <rect x="96" y="62" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="96" y1="115.2" x2="180" y2="115.2" style="stroke: var(--border);"/>
        <polyline points="96.0,66.8 96.4,67.8 96.8,68.7 97.3,69.7 97.7,70.6 98.1,71.5 98.5,72.5 98.9,73.4 99.4,74.3 99.8,75.1 100.2,76.0 100.6,76.9 101.0,77.7 101.5,78.6 101.9,79.4 102.3,80.2 102.7,81.1 103.1,81.9 103.6,82.7 104.0,83.5 104.4,84.2 104.8,85.0 105.2,85.8 105.7,86.5 106.1,87.2 106.5,88.0 106.9,88.7 107.3,89.4 107.8,90.1 108.2,90.8 108.6,91.5 109.0,92.2 109.4,92.8 109.9,93.5 110.3,94.1 110.7,94.7 111.1,95.4 111.5,96.0 112.0,96.6 112.4,97.2 112.8,97.8 113.2,98.3 113.6,98.9 114.1,99.5 114.5,100.0 114.9,100.5 115.3,101.1 115.7,101.6 116.2,102.1 116.6,102.6 117.0,103.1 117.4,103.6 117.8,104.0 118.3,104.5 118.7,104.9 119.1,105.4 119.5,105.8 119.9,106.2 120.4,106.6 120.8,107.0 121.2,107.4 121.6,107.8 122.0,108.2 122.5,108.5 122.9,108.9 123.3,109.2 123.7,109.6 124.1,109.9 124.6,110.2 125.0,110.5 125.4,110.8 125.8,111.1 126.2,111.4 126.7,111.6 127.1,111.9 127.5,112.1 127.9,112.4 128.3,112.6 128.8,112.8 129.2,113.0 129.6,113.2 130.0,113.4 130.4,113.6 130.9,113.8 131.3,113.9 131.7,114.1 132.1,114.2 132.5,114.3 133.0,114.5 133.4,114.6 133.8,114.7 134.2,114.8 134.6,114.9 135.1,114.9 135.5,115.0 135.9,115.0 136.3,115.1 136.7,115.1 137.2,115.1 137.6,115.2 138.0,115.2 138.4,115.2 138.8,115.1 139.3,115.1 139.7,115.1 140.1,115.0 140.5,115.0 140.9,114.9 141.4,114.9 141.8,114.8 142.2,114.7 142.6,114.6 143.0,114.5 143.5,114.3 143.9,114.2 144.3,114.1 144.7,113.9 145.1,113.8 145.6,113.6 146.0,113.4 146.4,113.2 146.8,113.0 147.2,112.8 147.7,112.6 148.1,112.4 148.5,112.1 148.9,111.9 149.3,111.6 149.8,111.4 150.2,111.1 150.6,110.8 151.0,110.5 151.4,110.2 151.9,109.9 152.3,109.6 152.7,109.2 153.1,108.9 153.5,108.5 154.0,108.2 154.4,107.8 154.8,107.4 155.2,107.0 155.6,106.6 156.1,106.2 156.5,105.8 156.9,105.4 157.3,104.9 157.7,104.5 158.2,104.0 158.6,103.6 159.0,103.1 159.4,102.6 159.8,102.1 160.3,101.6 160.7,101.1 161.1,100.5 161.5,100.0 161.9,99.5 162.4,98.9 162.8,98.3 163.2,97.8 163.6,97.2 164.0,96.6 164.5,96.0 164.9,95.4 165.3,94.7 165.7,94.1 166.1,93.5 166.6,92.8 167.0,92.2 167.4,91.5 167.8,90.8 168.2,90.1 168.7,89.4 169.1,88.7 169.5,88.0 169.9,87.2 170.3,86.5 170.8,85.8 171.2,85.0 171.6,84.2 172.0,83.5 172.4,82.7 172.9,81.9 173.3,81.1 173.7,80.2 174.1,79.4 174.5,78.6 175.0,77.7 175.4,76.9 175.8,76.0 176.2,75.1 176.6,74.3 177.1,73.4 177.5,72.5 177.9,71.5 178.3,70.6 178.7,69.7 179.2,68.7 179.6,67.8 180.0,66.8" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="138" y="136" text-anchor="middle" style="fill: var(--text-muted);">w₂ = 1</text>
        <text x="234" y="56" text-anchor="middle" style="fill: currentColor;">x³</text>
        <rect x="192" y="62" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="192" y1="91.0" x2="276" y2="91.0" style="stroke: var(--border);"/>
        <polyline points="192.0,117.4 192.4,116.6 192.8,115.8 193.3,115.1 193.7,114.3 194.1,113.6 194.5,112.9 194.9,112.2 195.4,111.5 195.8,110.9 196.2,110.2 196.6,109.6 197.0,109.0 197.5,108.4 197.9,107.8 198.3,107.2 198.7,106.6 199.1,106.1 199.6,105.5 200.0,105.0 200.4,104.5 200.8,104.0 201.2,103.5 201.7,103.0 202.1,102.6 202.5,102.1 202.9,101.7 203.3,101.3 203.8,100.8 204.2,100.4 204.6,100.0 205.0,99.7 205.4,99.3 205.9,98.9 206.3,98.6 206.7,98.2 207.1,97.9 207.5,97.6 208.0,97.3 208.4,97.0 208.8,96.7 209.2,96.4 209.6,96.1 210.1,95.9 210.5,95.6 210.9,95.4 211.3,95.2 211.7,94.9 212.2,94.7 212.6,94.5 213.0,94.3 213.4,94.1 213.8,93.9 214.3,93.7 214.7,93.6 215.1,93.4 215.5,93.2 215.9,93.1 216.4,93.0 216.8,92.8 217.2,92.7 217.6,92.6 218.0,92.4 218.5,92.3 218.9,92.2 219.3,92.1 219.7,92.0 220.1,91.9 220.6,91.9 221.0,91.8 221.4,91.7 221.8,91.6 222.2,91.6 222.7,91.5 223.1,91.5 223.5,91.4 223.9,91.4 224.3,91.3 224.8,91.3 225.2,91.2 225.6,91.2 226.0,91.2 226.4,91.2 226.9,91.1 227.3,91.1 227.7,91.1 228.1,91.1 228.5,91.1 229.0,91.0 229.4,91.0 229.8,91.0 230.2,91.0 230.6,91.0 231.1,91.0 231.5,91.0 231.9,91.0 232.3,91.0 232.7,91.0 233.2,91.0 233.6,91.0 234.0,91.0 234.4,91.0 234.8,91.0 235.3,91.0 235.7,91.0 236.1,91.0 236.5,91.0 236.9,91.0 237.4,91.0 237.8,91.0 238.2,91.0 238.6,91.0 239.0,91.0 239.5,90.9 239.9,90.9 240.3,90.9 240.7,90.9 241.1,90.9 241.6,90.8 242.0,90.8 242.4,90.8 242.8,90.8 243.2,90.7 243.7,90.7 244.1,90.6 244.5,90.6 244.9,90.5 245.3,90.5 245.8,90.4 246.2,90.4 246.6,90.3 247.0,90.2 247.4,90.1 247.9,90.1 248.3,90.0 248.7,89.9 249.1,89.8 249.5,89.7 250.0,89.6 250.4,89.4 250.8,89.3 251.2,89.2 251.6,89.0 252.1,88.9 252.5,88.8 252.9,88.6 253.3,88.4 253.7,88.3 254.2,88.1 254.6,87.9 255.0,87.7 255.4,87.5 255.8,87.3 256.3,87.1 256.7,86.8 257.1,86.6 257.5,86.4 257.9,86.1 258.4,85.9 258.8,85.6 259.2,85.3 259.6,85.0 260.0,84.7 260.5,84.4 260.9,84.1 261.3,83.8 261.7,83.4 262.1,83.1 262.6,82.7 263.0,82.3 263.4,82.0 263.8,81.6 264.2,81.2 264.7,80.7 265.1,80.3 265.5,79.9 265.9,79.4 266.3,79.0 266.8,78.5 267.2,78.0 267.6,77.5 268.0,77.0 268.4,76.5 268.9,75.9 269.3,75.4 269.7,74.8 270.1,74.2 270.5,73.6 271.0,73.0 271.4,72.4 271.8,71.8 272.2,71.1 272.6,70.5 273.1,69.8 273.5,69.1 273.9,68.4 274.3,67.7 274.7,66.9 275.2,66.2 275.6,65.4 276.0,64.6" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="234" y="136" text-anchor="middle" style="fill: var(--text-muted);">w₃ = 1</text>
        <line x1="288" y1="91.0" x2="326" y2="91.0" style="stroke: var(--text-muted); stroke-width: 1.5;" marker-end="url(#dl-arrow)"/>
        <text x="307" y="83.0" text-anchor="middle" style="fill: var(--text-muted);">b = 0</text>
        <text x="400" y="37.0" text-anchor="middle" style="fill: currentColor;">weighted sum</text>
        <rect x="336" y="43.0" width="128" height="96" style="fill: none; stroke: var(--border);"/>
        <line x1="336" y1="116.4" x2="464" y2="116.4" style="stroke: var(--border);"/>
        <polyline points="336.0,93.8 336.6,92.7 337.3,91.7 337.9,90.6 338.6,89.7 339.2,88.7 339.8,87.8 340.5,87.0 341.1,86.2 341.8,85.4 342.4,84.7 343.0,84.0 343.7,83.4 344.3,82.8 345.0,82.2 345.6,81.7 346.2,81.2 346.9,80.7 347.5,80.3 348.2,79.9 348.8,79.5 349.4,79.2 350.1,78.9 350.7,78.7 351.4,78.5 352.0,78.3 352.6,78.1 353.3,78.0 353.9,77.9 354.6,77.9 355.2,77.8 355.8,77.8 356.5,77.9 357.1,77.9 357.8,78.0 358.4,78.1 359.0,78.2 359.7,78.4 360.3,78.6 361.0,78.8 361.6,79.0 362.2,79.3 362.9,79.5 363.5,79.8 364.2,80.2 364.8,80.5 365.4,80.9 366.1,81.3 366.7,81.7 367.4,82.1 368.0,82.5 368.6,83.0 369.3,83.5 369.9,84.0 370.6,84.5 371.2,85.0 371.8,85.5 372.5,86.1 373.1,86.7 373.8,87.3 374.4,87.9 375.0,88.5 375.7,89.1 376.3,89.7 377.0,90.4 377.6,91.0 378.2,91.7 378.9,92.4 379.5,93.1 380.2,93.8 380.8,94.5 381.4,95.2 382.1,95.9 382.7,96.6 383.4,97.3 384.0,98.1 384.6,98.8 385.3,99.5 385.9,100.3 386.6,101.0 387.2,101.8 387.8,102.5 388.5,103.3 389.1,104.0 389.8,104.8 390.4,105.5 391.0,106.3 391.7,107.0 392.3,107.8 393.0,108.5 393.6,109.3 394.2,110.0 394.9,110.7 395.5,111.5 396.2,112.2 396.8,112.9 397.4,113.6 398.1,114.3 398.7,115.0 399.4,115.7 400.0,116.4 400.6,117.1 401.3,117.7 401.9,118.4 402.6,119.0 403.2,119.7 403.8,120.3 404.5,120.9 405.1,121.5 405.8,122.1 406.4,122.6 407.0,123.2 407.7,123.7 408.3,124.3 409.0,124.8 409.6,125.3 410.2,125.7 410.9,126.2 411.5,126.6 412.2,127.0 412.8,127.4 413.4,127.8 414.1,128.2 414.7,128.5 415.4,128.8 416.0,129.1 416.6,129.4 417.3,129.6 417.9,129.9 418.6,130.1 419.2,130.2 419.8,130.4 420.5,130.5 421.1,130.6 421.8,130.7 422.4,130.7 423.0,130.7 423.7,130.7 424.3,130.7 425.0,130.6 425.6,130.5 426.2,130.4 426.9,130.2 427.5,130.0 428.2,129.8 428.8,129.5 429.4,129.2 430.1,128.9 430.7,128.5 431.4,128.1 432.0,127.7 432.6,127.2 433.3,126.7 433.9,126.2 434.6,125.6 435.2,125.0 435.8,124.3 436.5,123.6 437.1,122.9 437.8,122.1 438.4,121.3 439.0,120.4 439.7,119.5 440.3,118.6 441.0,117.6 441.6,116.6 442.2,115.5 442.9,114.4 443.5,113.2 444.2,112.0 444.8,110.7 445.4,109.4 446.1,108.1 446.7,106.7 447.4,105.2 448.0,103.7 448.6,102.2 449.3,100.6 449.9,98.9 450.6,97.2 451.2,95.4 451.8,93.6 452.5,91.8 453.1,89.9 453.8,87.9 454.4,85.9 455.0,83.8 455.7,81.7 456.3,79.5 457.0,77.2 457.6,74.9 458.2,72.6 458.9,70.2 459.5,67.7 460.2,65.1 460.8,62.6 461.4,59.9 462.1,57.2 462.7,54.4 463.4,51.6 464.0,48.6" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/>
        <polyline points="336.0,93.8 336.6,92.7 337.3,91.7 337.9,90.6 338.6,89.7 339.2,88.7 339.8,87.8 340.5,87.0 341.1,86.2 341.8,85.4 342.4,84.7 343.0,84.0 343.7,83.4 344.3,82.8 345.0,82.2 345.6,81.7 346.2,81.2 346.9,80.7 347.5,80.3 348.2,79.9 348.8,79.5 349.4,79.2 350.1,78.9 350.7,78.7 351.4,78.5 352.0,78.3 352.6,78.1 353.3,78.0 353.9,77.9 354.6,77.9 355.2,77.8 355.8,77.8 356.5,77.9 357.1,77.9 357.8,78.0 358.4,78.1 359.0,78.2 359.7,78.4 360.3,78.6 361.0,78.8 361.6,79.0 362.2,79.3 362.9,79.5 363.5,79.8 364.2,80.2 364.8,80.5 365.4,80.9 366.1,81.3 366.7,81.7 367.4,82.1 368.0,82.5 368.6,83.0 369.3,83.5 369.9,84.0 370.6,84.5 371.2,85.0 371.8,85.5 372.5,86.1 373.1,86.7 373.8,87.3 374.4,87.9 375.0,88.5 375.7,89.1 376.3,89.7 377.0,90.4 377.6,91.0 378.2,91.7 378.9,92.4 379.5,93.1 380.2,93.8 380.8,94.5 381.4,95.2 382.1,95.9 382.7,96.6 383.4,97.3 384.0,98.1 384.6,98.8 385.3,99.5 385.9,100.3 386.6,101.0 387.2,101.8 387.8,102.5 388.5,103.3 389.1,104.0 389.8,104.8 390.4,105.5 391.0,106.3 391.7,107.0 392.3,107.8 393.0,108.5 393.6,109.3 394.2,110.0 394.9,110.7 395.5,111.5 396.2,112.2 396.8,112.9 397.4,113.6 398.1,114.3 398.7,115.0 399.4,115.7 400.0,116.4 400.6,117.1 401.3,117.7 401.9,118.4 402.6,119.0 403.2,119.7 403.8,120.3 404.5,120.9 405.1,121.5 405.8,122.1 406.4,122.6 407.0,123.2 407.7,123.7 408.3,124.3 409.0,124.8 409.6,125.3 410.2,125.7 410.9,126.2 411.5,126.6 412.2,127.0 412.8,127.4 413.4,127.8 414.1,128.2 414.7,128.5 415.4,128.8 416.0,129.1 416.6,129.4 417.3,129.6 417.9,129.9 418.6,130.1 419.2,130.2 419.8,130.4 420.5,130.5 421.1,130.6 421.8,130.7 422.4,130.7 423.0,130.7 423.7,130.7 424.3,130.7 425.0,130.6 425.6,130.5 426.2,130.4 426.9,130.2 427.5,130.0 428.2,129.8 428.8,129.5 429.4,129.2 430.1,128.9 430.7,128.5 431.4,128.1 432.0,127.7 432.6,127.2 433.3,126.7 433.9,126.2 434.6,125.6 435.2,125.0 435.8,124.3 436.5,123.6 437.1,122.9 437.8,122.1 438.4,121.3 439.0,120.4 439.7,119.5 440.3,118.6 441.0,117.6 441.6,116.6 442.2,115.5 442.9,114.4 443.5,113.2 444.2,112.0 444.8,110.7 445.4,109.4 446.1,108.1 446.7,106.7 447.4,105.2 448.0,103.7 448.6,102.2 449.3,100.6 449.9,98.9 450.6,97.2 451.2,95.4 451.8,93.6 452.5,91.8 453.1,89.9 453.8,87.9 454.4,85.9 455.0,83.8 455.7,81.7 456.3,79.5 457.0,77.2 457.6,74.9 458.2,72.6 458.9,70.2 459.5,67.7 460.2,65.1 460.8,62.6 461.4,59.9 462.1,57.2 462.7,54.4 463.4,51.6 464.0,48.6" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round; stroke-opacity: 0.85;"/>
        <text x="0" y="182" style="fill: currentColor; font-weight: 600;">ReLU network: each hidden unit is a feature</text>
        <text x="42" y="222" text-anchor="middle" style="fill: currentColor;">ReLU(x+2)</text>
        <rect x="0" y="228" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="0" y1="281.2" x2="84" y2="281.2" style="stroke: var(--border);"/>
        <polyline points="0.0,281.2 0.4,280.9 0.8,280.7 1.3,280.4 1.7,280.2 2.1,280.0 2.5,279.7 2.9,279.5 3.4,279.2 3.8,279.0 4.2,278.8 4.6,278.5 5.0,278.3 5.5,278.0 5.9,277.8 6.3,277.5 6.7,277.3 7.1,277.1 7.6,276.8 8.0,276.6 8.4,276.3 8.8,276.1 9.2,275.9 9.7,275.6 10.1,275.4 10.5,275.1 10.9,274.9 11.3,274.6 11.8,274.4 12.2,274.2 12.6,273.9 13.0,273.7 13.4,273.4 13.9,273.2 14.3,272.9 14.7,272.7 15.1,272.5 15.5,272.2 16.0,272.0 16.4,271.7 16.8,271.5 17.2,271.3 17.6,271.0 18.1,270.8 18.5,270.5 18.9,270.3 19.3,270.1 19.7,269.8 20.2,269.6 20.6,269.3 21.0,269.1 21.4,268.8 21.8,268.6 22.3,268.4 22.7,268.1 23.1,267.9 23.5,267.6 23.9,267.4 24.4,267.1 24.8,266.9 25.2,266.7 25.6,266.4 26.0,266.2 26.5,265.9 26.9,265.7 27.3,265.5 27.7,265.2 28.1,265.0 28.6,264.7 29.0,264.5 29.4,264.2 29.8,264.0 30.2,263.8 30.7,263.5 31.1,263.3 31.5,263.0 31.9,262.8 32.3,262.6 32.8,262.3 33.2,262.1 33.6,261.8 34.0,261.6 34.4,261.4 34.9,261.1 35.3,260.9 35.7,260.6 36.1,260.4 36.5,260.1 37.0,259.9 37.4,259.7 37.8,259.4 38.2,259.2 38.6,258.9 39.1,258.7 39.5,258.4 39.9,258.2 40.3,258.0 40.7,257.7 41.2,257.5 41.6,257.2 42.0,257.0 42.4,256.8 42.8,256.5 43.3,256.3 43.7,256.0 44.1,255.8 44.5,255.6 44.9,255.3 45.4,255.1 45.8,254.8 46.2,254.6 46.6,254.3 47.0,254.1 47.5,253.9 47.9,253.6 48.3,253.4 48.7,253.1 49.1,252.9 49.6,252.7 50.0,252.4 50.4,252.2 50.8,251.9 51.2,251.7 51.7,251.4 52.1,251.2 52.5,251.0 52.9,250.7 53.3,250.5 53.8,250.2 54.2,250.0 54.6,249.8 55.0,249.5 55.4,249.3 55.9,249.0 56.3,248.8 56.7,248.5 57.1,248.3 57.5,248.1 58.0,247.8 58.4,247.6 58.8,247.3 59.2,247.1 59.6,246.8 60.1,246.6 60.5,246.4 60.9,246.1 61.3,245.9 61.7,245.6 62.2,245.4 62.6,245.2 63.0,244.9 63.4,244.7 63.8,244.4 64.3,244.2 64.7,243.9 65.1,243.7 65.5,243.5 65.9,243.2 66.4,243.0 66.8,242.7 67.2,242.5 67.6,242.3 68.0,242.0 68.5,241.8 68.9,241.5 69.3,241.3 69.7,241.1 70.1,240.8 70.6,240.6 71.0,240.3 71.4,240.1 71.8,239.8 72.2,239.6 72.7,239.4 73.1,239.1 73.5,238.9 73.9,238.6 74.3,238.4 74.8,238.2 75.2,237.9 75.6,237.7 76.0,237.4 76.4,237.2 76.9,236.9 77.3,236.7 77.7,236.5 78.1,236.2 78.5,236.0 79.0,235.7 79.4,235.5 79.8,235.2 80.2,235.0 80.6,234.8 81.1,234.5 81.5,234.3 81.9,234.0 82.3,233.8 82.7,233.6 83.2,233.3 83.6,233.1 84.0,232.8" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="42" y="302" text-anchor="middle" style="fill: var(--text-muted);">w₁ = 1</text>
        <text x="138" y="222" text-anchor="middle" style="fill: currentColor;">ReLU(x+1)</text>
        <rect x="96" y="228" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="96" y1="281.2" x2="180" y2="281.2" style="stroke: var(--border);"/>
        <polyline points="96.0,281.2 96.4,281.2 96.8,281.2 97.3,281.2 97.7,281.2 98.1,281.2 98.5,281.2 98.9,281.2 99.4,281.2 99.8,281.2 100.2,281.2 100.6,281.2 101.0,281.2 101.5,281.2 101.9,281.2 102.3,281.2 102.7,281.2 103.1,281.2 103.6,281.2 104.0,281.2 104.4,281.2 104.8,281.2 105.2,281.2 105.7,281.2 106.1,281.2 106.5,281.2 106.9,281.2 107.3,281.2 107.8,281.2 108.2,281.2 108.6,281.2 109.0,281.2 109.4,281.2 109.9,281.2 110.3,281.2 110.7,281.2 111.1,281.2 111.5,281.2 112.0,281.2 112.4,281.2 112.8,281.2 113.2,281.2 113.6,281.2 114.1,281.2 114.5,281.2 114.9,281.2 115.3,281.2 115.7,281.2 116.2,281.2 116.6,281.2 117.0,281.2 117.4,280.8 117.8,280.5 118.3,280.2 118.7,279.9 119.1,279.6 119.5,279.2 119.9,278.9 120.4,278.6 120.8,278.3 121.2,277.9 121.6,277.6 122.0,277.3 122.5,277.0 122.9,276.7 123.3,276.3 123.7,276.0 124.1,275.7 124.6,275.4 125.0,275.0 125.4,274.7 125.8,274.4 126.2,274.1 126.7,273.8 127.1,273.4 127.5,273.1 127.9,272.8 128.3,272.5 128.8,272.1 129.2,271.8 129.6,271.5 130.0,271.2 130.4,270.9 130.9,270.5 131.3,270.2 131.7,269.9 132.1,269.6 132.5,269.2 133.0,268.9 133.4,268.6 133.8,268.3 134.2,268.0 134.6,267.6 135.1,267.3 135.5,267.0 135.9,266.7 136.3,266.3 136.7,266.0 137.2,265.7 137.6,265.4 138.0,265.1 138.4,264.7 138.8,264.4 139.3,264.1 139.7,263.8 140.1,263.4 140.5,263.1 140.9,262.8 141.4,262.5 141.8,262.2 142.2,261.8 142.6,261.5 143.0,261.2 143.5,260.9 143.9,260.5 144.3,260.2 144.7,259.9 145.1,259.6 145.6,259.3 146.0,258.9 146.4,258.6 146.8,258.3 147.2,258.0 147.7,257.6 148.1,257.3 148.5,257.0 148.9,256.7 149.3,256.4 149.8,256.0 150.2,255.7 150.6,255.4 151.0,255.1 151.4,254.7 151.9,254.4 152.3,254.1 152.7,253.8 153.1,253.5 153.5,253.1 154.0,252.8 154.4,252.5 154.8,252.2 155.2,251.8 155.6,251.5 156.1,251.2 156.5,250.9 156.9,250.6 157.3,250.2 157.7,249.9 158.2,249.6 158.6,249.3 159.0,248.9 159.4,248.6 159.8,248.3 160.3,248.0 160.7,247.7 161.1,247.3 161.5,247.0 161.9,246.7 162.4,246.4 162.8,246.0 163.2,245.7 163.6,245.4 164.0,245.1 164.5,244.8 164.9,244.4 165.3,244.1 165.7,243.8 166.1,243.5 166.6,243.1 167.0,242.8 167.4,242.5 167.8,242.2 168.2,241.9 168.7,241.5 169.1,241.2 169.5,240.9 169.9,240.6 170.3,240.2 170.8,239.9 171.2,239.6 171.6,239.3 172.0,239.0 172.4,238.6 172.9,238.3 173.3,238.0 173.7,237.7 174.1,237.3 174.5,237.0 175.0,236.7 175.4,236.4 175.8,236.1 176.2,235.7 176.6,235.4 177.1,235.1 177.5,234.8 177.9,234.4 178.3,234.1 178.7,233.8 179.2,233.5 179.6,233.2 180.0,232.8" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="138" y="302" text-anchor="middle" style="fill: var(--text-muted);">w₂ = −3</text>
        <text x="234" y="222" text-anchor="middle" style="fill: currentColor;">ReLU(x−1)</text>
        <rect x="192" y="228" width="84" height="58" style="fill: none; stroke: var(--border);"/>
        <line x1="192" y1="281.2" x2="276" y2="281.2" style="stroke: var(--border);"/>
        <polyline points="192.0,281.2 192.4,281.2 192.8,281.2 193.3,281.2 193.7,281.2 194.1,281.2 194.5,281.2 194.9,281.2 195.4,281.2 195.8,281.2 196.2,281.2 196.6,281.2 197.0,281.2 197.5,281.2 197.9,281.2 198.3,281.2 198.7,281.2 199.1,281.2 199.6,281.2 200.0,281.2 200.4,281.2 200.8,281.2 201.2,281.2 201.7,281.2 202.1,281.2 202.5,281.2 202.9,281.2 203.3,281.2 203.8,281.2 204.2,281.2 204.6,281.2 205.0,281.2 205.4,281.2 205.9,281.2 206.3,281.2 206.7,281.2 207.1,281.2 207.5,281.2 208.0,281.2 208.4,281.2 208.8,281.2 209.2,281.2 209.6,281.2 210.1,281.2 210.5,281.2 210.9,281.2 211.3,281.2 211.7,281.2 212.2,281.2 212.6,281.2 213.0,281.2 213.4,281.2 213.8,281.2 214.3,281.2 214.7,281.2 215.1,281.2 215.5,281.2 215.9,281.2 216.4,281.2 216.8,281.2 217.2,281.2 217.6,281.2 218.0,281.2 218.5,281.2 218.9,281.2 219.3,281.2 219.7,281.2 220.1,281.2 220.6,281.2 221.0,281.2 221.4,281.2 221.8,281.2 222.2,281.2 222.7,281.2 223.1,281.2 223.5,281.2 223.9,281.2 224.3,281.2 224.8,281.2 225.2,281.2 225.6,281.2 226.0,281.2 226.4,281.2 226.9,281.2 227.3,281.2 227.7,281.2 228.1,281.2 228.5,281.2 229.0,281.2 229.4,281.2 229.8,281.2 230.2,281.2 230.6,281.2 231.1,281.2 231.5,281.2 231.9,281.2 232.3,281.2 232.7,281.2 233.2,281.2 233.6,281.2 234.0,281.2 234.4,281.2 234.8,281.2 235.3,281.2 235.7,281.2 236.1,281.2 236.5,281.2 236.9,281.2 237.4,281.2 237.8,281.2 238.2,281.2 238.6,281.2 239.0,281.2 239.5,281.2 239.9,281.2 240.3,281.2 240.7,281.2 241.1,281.2 241.6,281.2 242.0,281.2 242.4,281.2 242.8,281.2 243.2,281.2 243.7,281.2 244.1,281.2 244.5,281.2 244.9,281.2 245.3,281.2 245.8,281.2 246.2,281.2 246.6,281.2 247.0,281.2 247.4,281.2 247.9,281.2 248.3,281.2 248.7,281.2 249.1,281.2 249.5,281.2 250.0,281.2 250.4,281.2 250.8,281.2 251.2,281.2 251.6,281.2 252.1,281.2 252.5,281.2 252.9,281.2 253.3,281.2 253.7,281.2 254.2,281.2 254.6,281.2 255.0,281.2 255.4,280.2 255.8,279.2 256.3,278.3 256.7,277.3 257.1,276.3 257.5,275.4 257.9,274.4 258.4,273.4 258.8,272.5 259.2,271.5 259.6,270.5 260.0,269.6 260.5,268.6 260.9,267.6 261.3,266.7 261.7,265.7 262.1,264.7 262.6,263.8 263.0,262.8 263.4,261.8 263.8,260.9 264.2,259.9 264.7,258.9 265.1,258.0 265.5,257.0 265.9,256.0 266.3,255.1 266.8,254.1 267.2,253.1 267.6,252.2 268.0,251.2 268.4,250.2 268.9,249.3 269.3,248.3 269.7,247.3 270.1,246.4 270.5,245.4 271.0,244.4 271.4,243.5 271.8,242.5 272.2,241.5 272.6,240.6 273.1,239.6 273.5,238.6 273.9,237.7 274.3,236.7 274.7,235.7 275.2,234.8 275.6,233.8 276.0,232.8" style="fill: none; stroke: var(--venue); stroke-width: 2; stroke-linejoin: round;"/>
        <text x="234" y="302" text-anchor="middle" style="fill: var(--text-muted);">w₃ = 9</text>
        <line x1="288" y1="257.0" x2="326" y2="257.0" style="stroke: var(--text-muted); stroke-width: 1.5;" marker-end="url(#dl-arrow)"/>
        <text x="307" y="249.0" text-anchor="middle" style="fill: var(--text-muted);">b = 2</text>
        <text x="400" y="203.0" text-anchor="middle" style="fill: currentColor;">weighted sum</text>
        <rect x="336" y="209.0" width="128" height="96" style="fill: none; stroke: var(--border);"/>
        <line x1="336" y1="282.4" x2="464" y2="282.4" style="stroke: var(--border);"/>
        <polyline points="336.0,259.8 336.6,258.7 337.3,257.7 337.9,256.6 338.6,255.7 339.2,254.7 339.8,253.8 340.5,253.0 341.1,252.2 341.8,251.4 342.4,250.7 343.0,250.0 343.7,249.4 344.3,248.8 345.0,248.2 345.6,247.7 346.2,247.2 346.9,246.7 347.5,246.3 348.2,245.9 348.8,245.5 349.4,245.2 350.1,244.9 350.7,244.7 351.4,244.5 352.0,244.3 352.6,244.1 353.3,244.0 353.9,243.9 354.6,243.9 355.2,243.8 355.8,243.8 356.5,243.9 357.1,243.9 357.8,244.0 358.4,244.1 359.0,244.2 359.7,244.4 360.3,244.6 361.0,244.8 361.6,245.0 362.2,245.3 362.9,245.5 363.5,245.8 364.2,246.2 364.8,246.5 365.4,246.9 366.1,247.3 366.7,247.7 367.4,248.1 368.0,248.5 368.6,249.0 369.3,249.5 369.9,250.0 370.6,250.5 371.2,251.0 371.8,251.5 372.5,252.1 373.1,252.7 373.8,253.3 374.4,253.9 375.0,254.5 375.7,255.1 376.3,255.7 377.0,256.4 377.6,257.0 378.2,257.7 378.9,258.4 379.5,259.1 380.2,259.8 380.8,260.5 381.4,261.2 382.1,261.9 382.7,262.6 383.4,263.3 384.0,264.1 384.6,264.8 385.3,265.5 385.9,266.3 386.6,267.0 387.2,267.8 387.8,268.5 388.5,269.3 389.1,270.0 389.8,270.8 390.4,271.5 391.0,272.3 391.7,273.0 392.3,273.8 393.0,274.5 393.6,275.3 394.2,276.0 394.9,276.7 395.5,277.5 396.2,278.2 396.8,278.9 397.4,279.6 398.1,280.3 398.7,281.0 399.4,281.7 400.0,282.4 400.6,283.1 401.3,283.7 401.9,284.4 402.6,285.0 403.2,285.7 403.8,286.3 404.5,286.9 405.1,287.5 405.8,288.1 406.4,288.6 407.0,289.2 407.7,289.7 408.3,290.3 409.0,290.8 409.6,291.3 410.2,291.7 410.9,292.2 411.5,292.6 412.2,293.0 412.8,293.4 413.4,293.8 414.1,294.2 414.7,294.5 415.4,294.8 416.0,295.1 416.6,295.4 417.3,295.6 417.9,295.9 418.6,296.1 419.2,296.2 419.8,296.4 420.5,296.5 421.1,296.6 421.8,296.7 422.4,296.7 423.0,296.7 423.7,296.7 424.3,296.7 425.0,296.6 425.6,296.5 426.2,296.4 426.9,296.2 427.5,296.0 428.2,295.8 428.8,295.5 429.4,295.2 430.1,294.9 430.7,294.5 431.4,294.1 432.0,293.7 432.6,293.2 433.3,292.7 433.9,292.2 434.6,291.6 435.2,291.0 435.8,290.3 436.5,289.6 437.1,288.9 437.8,288.1 438.4,287.3 439.0,286.4 439.7,285.5 440.3,284.6 441.0,283.6 441.6,282.6 442.2,281.5 442.9,280.4 443.5,279.2 444.2,278.0 444.8,276.7 445.4,275.4 446.1,274.1 446.7,272.7 447.4,271.2 448.0,269.7 448.6,268.2 449.3,266.6 449.9,264.9 450.6,263.2 451.2,261.4 451.8,259.6 452.5,257.8 453.1,255.9 453.8,253.9 454.4,251.9 455.0,249.8 455.7,247.7 456.3,245.5 457.0,243.2 457.6,240.9 458.2,238.6 458.9,236.2 459.5,233.7 460.2,231.1 460.8,228.6 461.4,225.9 462.1,223.2 462.7,220.4 463.4,217.6 464.0,214.6" style="fill: none; stroke: var(--text-muted); stroke-width: 2; stroke-dasharray: 5 4;"/>
        <polyline points="336.0,259.8 336.6,259.6 337.3,259.4 337.9,259.1 338.6,258.9 339.2,258.7 339.8,258.5 340.5,258.2 341.1,258.0 341.8,257.8 342.4,257.6 343.0,257.3 343.7,257.1 344.3,256.9 345.0,256.7 345.6,256.4 346.2,256.2 346.9,256.0 347.5,255.8 348.2,255.5 348.8,255.3 349.4,255.1 350.1,254.9 350.7,254.6 351.4,254.4 352.0,254.2 352.6,254.0 353.3,253.7 353.9,253.5 354.6,253.3 355.2,253.0 355.8,252.8 356.5,252.6 357.1,252.4 357.8,252.1 358.4,251.9 359.0,251.7 359.7,251.5 360.3,251.2 361.0,251.0 361.6,250.8 362.2,250.6 362.9,250.3 363.5,250.1 364.2,249.9 364.8,249.7 365.4,249.4 366.1,249.2 366.7,249.0 367.4,248.8 368.0,248.5 368.6,249.0 369.3,249.4 369.9,249.9 370.6,250.3 371.2,250.8 371.8,251.2 372.5,251.7 373.1,252.1 373.8,252.6 374.4,253.0 375.0,253.5 375.7,254.0 376.3,254.4 377.0,254.9 377.6,255.3 378.2,255.8 378.9,256.2 379.5,256.7 380.2,257.1 380.8,257.6 381.4,258.0 382.1,258.5 382.7,258.9 383.4,259.4 384.0,259.8 384.6,260.3 385.3,260.7 385.9,261.2 386.6,261.6 387.2,262.1 387.8,262.5 388.5,263.0 389.1,263.4 389.8,263.9 390.4,264.3 391.0,264.8 391.7,265.2 392.3,265.7 393.0,266.1 393.6,266.6 394.2,267.1 394.9,267.5 395.5,268.0 396.2,268.4 396.8,268.9 397.4,269.3 398.1,269.8 398.7,270.2 399.4,270.7 400.0,271.1 400.6,271.6 401.3,272.0 401.9,272.5 402.6,272.9 403.2,273.4 403.8,273.8 404.5,274.3 405.1,274.7 405.8,275.2 406.4,275.6 407.0,276.1 407.7,276.5 408.3,277.0 409.0,277.4 409.6,277.9 410.2,278.3 410.9,278.8 411.5,279.2 412.2,279.7 412.8,280.2 413.4,280.6 414.1,281.1 414.7,281.5 415.4,282.0 416.0,282.4 416.6,282.9 417.3,283.3 417.9,283.8 418.6,284.2 419.2,284.7 419.8,285.1 420.5,285.6 421.1,286.0 421.8,286.5 422.4,286.9 423.0,287.4 423.7,287.8 424.3,288.3 425.0,288.7 425.6,289.2 426.2,289.6 426.9,290.1 427.5,290.5 428.2,291.0 428.8,291.4 429.4,291.9 430.1,292.4 430.7,292.8 431.4,293.3 432.0,293.7 432.6,292.1 433.3,290.5 433.9,289.0 434.6,287.4 435.2,285.8 435.8,284.2 436.5,282.6 437.1,281.1 437.8,279.5 438.4,277.9 439.0,276.3 439.7,274.7 440.3,273.2 441.0,271.6 441.6,270.0 442.2,268.4 442.9,266.8 443.5,265.2 444.2,263.7 444.8,262.1 445.4,260.5 446.1,258.9 446.7,257.3 447.4,255.8 448.0,254.2 448.6,252.6 449.3,251.0 449.9,249.4 450.6,247.9 451.2,246.3 451.8,244.7 452.5,243.1 453.1,241.5 453.8,239.9 454.4,238.4 455.0,236.8 455.7,235.2 456.3,233.6 457.0,232.0 457.6,230.5 458.2,228.9 458.9,227.3 459.5,225.7 460.2,224.1 460.8,222.6 461.4,221.0 462.1,219.4 462.7,217.8 463.4,216.2 464.0,214.6" style="fill: none; stroke: var(--link); stroke-width: 2.5; stroke-linejoin: round;"/>
      </svg>
      <figcaption>Both rows build the dashed target, y = x³ + x² − 3x, as a weighted sum of three features: each feature is multiplied by the weight w under it, the results are added, and the bias b on the arrow is added at the end. Top: polynomial regression uses the hand-picked features x, x², and x³ and matches it exactly. Bottom: each ReLU unit is a hinge that bends at one point; training learns where the hinges sit and how much each counts. Three units give a rough fit, and more units give a closer one. The weights and biases shown were chosen by hand for illustration.</figcaption>
    </figure>
