# The Value of Repeated Prompt Labels under DPO Misspecification

**Peiwei Wu and Qian Peng** · December 28, 2026  
Corresponding author — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Current manuscript source](main.tex) · [First-release PDF](main.pdf) · [Finite checks](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/adaptive-prompt-labels-dpo-misspecification)

**Edition note.** The PDF is the original paper preserved in the [first-release archive](https://doi.org/10.5281/zenodo.25747906). The current source extends the depth result to partial access, treats unequal groups, gives a quantitative Poisson approximation and adds the growing-order theorem. The theorem references below follow the source. The local checksum list covers the files in this directory, including the original PDF.

## Why repeat a comparison?

Three equally likely prompts have win probabilities $1/4,5/8,5/8$. Half the comparisons favor action 1 in expectation. Yet the product of the three odds is $25/27$, so the mean reward gap favors action 0. Unweighted direct preference optimization (DPO) pools wins. Maximizing KL-regularized reward with one shared policy requires the mean log odds. A run of $k$ wins on a single random prompt measures the $k$th moment of its win probability.

The model has a deterministic table of $N$ prompts, two actions, a known unit Bradley–Terry scale, probabilities in $[a,1-a]$, a uniform reference and penalty weight $\beta>0$. The log records $n$ independent uniform draws with replacement, their identities and one label each. The learner can request at most $B$ fresh comparison labels on every history. The loss is expected regret to the best policy in the specified class. These are statistical bounds on labels. They do not bound optimization costs or predict neural training behavior.

## Sparse logs

Fix $0<a<1/2$, $\beta>0$, $c>0$ and integer $r\ge2$. For $n\le cN^{1-1/r}$ the following orders hold uniformly in the budgets. If at most $F$ distinct new prompts may be queried, let $D$ count distinct logged prompts, $m=\min(N,D+F)$ and $V_F=\mathbb E[(N-m)/(N(m+1))]$.

| Access and policy class | Minimax regret up to constant factors |
| --- | --- |
| Any prompt, one shared probability | $1/(1+B)$ |
| Up to $F$ new prompts, one shared probability | $1/(1+B)+V_F$ |
| Logged prompts only, one shared probability, $N\ge2$ | $1/(1+B)+1/(1+n)$ |
| Any prompt, identical win probabilities, one shared probability | $1/(1+n+B)$ |
| Any prompt, one free probability per group of proportion $\pi_i$ | $\min\sum_i\pi_i/(1+x_i)$ over $x_i\ge0$ with $\sum_i x_i\le B$ |

When $n=\lfloor\sqrt N\rfloor$ and $B=N$, logged-only access gives order $N^{-1/2}$ and full access gives order $N^{-1}$. Theorem 2 sets $K=\min(B,\lfloor1/V_F\rfloor)$, using $K=B$ when $V_F=0$. As $K$ grows, the optimal maximum additional depth at one prompt for rate-optimal regret has order $\log(1+K)+K/N$. A schedule based only on identities and private randomness suffices.

Theorem 3 gives the rate for a known upper bound on the range of prompt probabilities with unknown center. Theorem 4 gives an upper bound $O(d/(d+B))$ for compact convex policy classes of affine dimension at most $d\ge1$. Groups of nearly equal size attain this order.

At $n=\lfloor cN^{1-1/r}\rfloor$, Theorem 5 approximates both access extremes by a common Poisson decision problem with additive error $O(N^{-1/(2r)}\sqrt{\log N})$ uniformly in $B$. Relative accuracy follows for $B=o(N^{1/(2r)}/\sqrt{\log N})$ and can fail for larger budgets. In particular, if $k$ is the largest odd integer below $r$, then for any fixed $b>0$ and $B\ge bN^{1-k/r}$ the ratio of the finite risk to the Poisson value can be arbitrarily large across fixed choices of the probability interval.

## Growing collision orders

Section 8 gives a consistency criterion for arbitrary log sizes, access budgets and per-prompt caps. With no additional depth cap, for $n\ge1$ and $1+B<N$ let $t>n/N$ solve $t\log(tN/n)=\log(N/(1+B))$. If both $t$ and $\log(tN/n)$ diverge, Theorem 6 gives, uniformly in $F$,

$$
R_{N,F}(B)=(1+B)^{-1}\chi^{2t+o(t)},\qquad
\chi=\frac{\sqrt{1-a}-\sqrt a}{\sqrt{1-a}+\sqrt a}.
$$

This determines the leading logarithmic exponent. The theorem gives an explicit bound on the remainder.

## Reproduce the finite checks

Run from this directory using Python 3.8 or later with the standard library.

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -I -S -B verify.py
```

The program checks policy identities, information bounds, schedules, collision estimates, group allocations, adaptive continuations and cosine moments using integer and rational arithmetic. Its decision trees optimize total variation for specified hypotheses. The paper proves the general regret bounds and limiting statements analytically.

## Building from source

The source includes the bibliography. With Tectonic installed, build into a separate directory to preserve the archived PDF and its checksum.

```sh
mkdir -p build
tectonic --outdir build main.tex
```

With the TeX resources already cached, add `--only-cached` for an offline build.

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, formulated the theoretical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
