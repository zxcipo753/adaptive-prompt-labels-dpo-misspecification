# The Value of Repeated Prompt Labels under DPO Misspecification

**Peiwei Wu and Qian Peng** · December 28, 2026  
Corresponding author — [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [GitHub repository](https://github.com/zxcipo753/adaptive-prompt-labels-dpo-misspecification)

## What can a repeated comparison tell us?

Three equally likely prompts have win probabilities $1/4, 5/8, 5/8$. The mean win probability is $1/2$, but the mean log odds are $\log(25/27)/3<0$. Unweighted direct preference optimization (DPO) fits the first quantity. Maximizing KL-regularized reward with a single shared policy requires the second. Repeating comparisons on one prompt lets us estimate powers of its win probability, which in turn recover the log odds.

The paper studies a deterministic table of $N$ prompts with two actions, a known Bradley–Terry scale, probabilities in $[a,1-a]$ for fixed $0<a<1/2$, a uniform reference and fixed regularization weight $\beta>0$. The log contains $n\le cN^{1-1/r}$ independent uniform prompt draws with replacement, for fixed $c>0$ and integer $r\ge2$. Each follow-up costs one of $B$ labels and produces a fresh independent comparison at the chosen prompt. The loss is expected regret relative to the best policy in the specified class.

| Query access and policy class | Minimax regret up to constant factors |
| --- | --- |
| Any prompt, one shared probability | $1/(1+B)$ |
| Logged prompts only, one shared probability, $N\ge2$ | $1/(1+B)+1/(1+n)$ |
| Any prompt, identical win probabilities | $1/(1+n+B)$ |
| Any prompt, one probability per balanced group, $d$ groups | $d/(d+B)$ |

When $n=\lfloor\sqrt N\rfloor$ and $B=N$, logged-only access gives order $N^{-1/2}$ and full access gives order $N^{-1}$. Under full access a randomized schedule fixed before seeing any labels attains the optimal rate. The maximum number of follow-ups required at one prompt has order $\log(1+B)+B/N$. Reacting to outcomes can still improve finite discrimination, as Section 4.2 illustrates.

Theorem 3 gives the rate for a known upper bound on the range of prompt probabilities with unknown center. Theorem 4 proves an upper bound for arbitrary compact convex probability classes and a matching lower bound for balanced groups. Theorem 5 identifies the common limit for the two access rules at **fixed** $B$ and $n=\lfloor cN^{1-1/r}\rfloor$ through a Poisson decision problem.

## Reproduce the finite checks

Run these commands in the repository root with Python 3.8 or later. The verifier uses the standard library, integer and rational arithmetic, and deterministic enumeration.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -S -B verify.py
```

A successful run exits with status zero. It checks the following finite cases.

- 156 exponentiated policy regret identities, including both pure policies, and all 64 ordered labeled logs in the five-table example.
- 81 mixture calculations, 435 posterior histories and 24,926 adaptive testing states across 14 runs. A separate one-revisit check gives total variation $1/32$ for a fixed revisit and $19/512$ for an outcome-dependent choice.
- **1,875 schedules over 125 budgets through $10^{12}$, three probability bounds and frame sizes 1, 2, 3, 7 and 23.** The budgets are 0 through 120, 211, 4,095, $10^6$ and $10^{12}$. The lower bounds on win probabilities are $7/16$, $9/25$ and $19/100$. Five risk bounds use all permutations of a three-slot frame.
- 120 access settings, 35 posterior variance identities, 1,296 ordered labeled logs for three collision statistics and 200 width-dependent allocations.
- 480 factorial-moment inversions and 28 continuation identities.

The decision trees optimize total variation for two specified hypotheses. The paper proves the regret inequalities, the dimension bound, the consistency criterion and the limiting experiment analytically.

## Build the paper

With Tectonic installed, compile into a separate directory to preserve the distributed PDF and its checksum.

```sh
mkdir -p build
tectonic --outdir build main.tex
```

The source includes the bibliography. With the TeX resources already cached, add `--only-cached` for an offline build.

## Author contributions and use of AI

Peiwei Wu and Qian Peng conceived the research program, formulated the theoretical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
