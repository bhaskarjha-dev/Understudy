# Statistical Power, Sample Size for a 5-Point Difference, and Sequential Testing

## 1. How Many Episodes Separate a 5-Point Difference?

For two independent binary evaluation runs with baseline success probability $p_1$ and target $p_2 = p_1 + \Delta$ ($\Delta = 0.05$, two-sided $\alpha = 0.05$, statistical power $1 - \beta = 0.80$, $z_{1-\alpha/2} = 1.960$, $z_{1-\beta} = 0.842$), the required episode count per policy arm is:

$$n = \left\lceil \frac{\left(z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_1(1-p_1) + p_2(1-p_2)}\right)^2}{\Delta^2} \right\rceil, \quad \bar{p} = \frac{p_1 + p_2}{2}.$$

Calibrated values computed by `scripts/spikes/s4_power_cal.py` (`understudy.eval.stats.sample_size_two_proportion`):

| Baseline Success Rate ($p_1$) | Target ($p_2 = p_1 + 0.05$) | Unpaired $n$ per Arm | Paired $n$ ($\rho = 0.30$) |
|---:|---:|---:|---:|
| `0.20` | `0.25` | `1,094` | `766` |
| `0.35` | `0.40` | `1,471` | `1,030` |
| `0.475` (worst case) | `0.525` | `1,569` | `1,098` |
| `0.50` | `0.55` | `1,565` | `1,096` |
| `0.65` | `0.70` | `1,377` | `964` |
| `0.80` | `0.85` | `906` | `634` |
| `0.90` | `0.95` | `435` | `305` |

### Why 200 to 500 Episodes Alone Cannot Reliably Detect 5 Points Near 50%

Inverting the power equation at $p_1 = 0.50$ ($\alpha = 0.05$, $1 - \beta = 0.80$) shows the exact minimum detectable effect (MDE) achievable at fixed evaluation budgets:
- At **`n = 200` episodes/arm:** achievable MDE is **`13.83` percentage points** (`0.1383`).
- At **`n = 500` episodes/arm:** achievable MDE is **`8.81` percentage points** (`0.0881`).

Only when baseline success approaches `0.90+` (low binomial variance) or paired seed correlation reduces discordant variance ($\rho \ge 0.30$) does a `305`-to-`435` episode budget achieve 80% power for a `5`-point gap. Across mid-range success rates (`0.35` to `0.65`), separating a `5`-point difference reliably requires **`1,377` to `1,569` episodes per policy arm** (or `~964` to `1,098` paired episodes).

## 2. Sequential Probability Ratio Test (Wald SPRT)

To support early stopping when comparing two policies paired on identical simulation seeds `(task_id, seed)`, Understudy executes a conditional Wald SPRT over discordant outcomes ($A_i \ne B_i$):

- Null hypothesis $H_0$: $P(A=1, B=0 \mid A \ne B) = p_0 = 0.50$
- Alternative hypothesis $H_1$: $P(A=1, B=0 \mid A \ne B) = p_1 = 0.65$
- Type I / II bounds ($\alpha = 0.05$, $\beta = 0.20$):
  - Upper stopping boundary (`accept_h1`): $B = \ln((1 - \beta)/\alpha) = 2.7726$
  - Lower stopping boundary (`accept_h0`): $A = \ln(\beta/(1 - \alpha)) = -1.5581$

### Monte Carlo Calibration (Spike S4)

Across `1,000` synthetic streams (`horizon = 500` trials each):
- Empirical Type I error under $p_0 = 0.50$: `0.058`
- Empirical Type II error under $p_1 = 0.65$: `0.185`

## 3. Headline Evaluation SPRT Run

On the `SUITE=headline` paired evaluation (`SmolVLA` vs. `ACT` at `50` demonstrations, seed `0`, paired across identical `(task_id, seed)` streams starting at `1000` with `p0 = 0.50`, `p1 = 0.65`, `alpha = 0.05`, `beta = 0.20`):

- **Stopping bounds:** upper `B = 2.77259`, lower `A = -1.55814`
- **Observed stopping trial (`n_stop`):** **`73` discordant pairs** (of `251` total discordant pairs across `500` episodes: `123` SmolVLA-only wins vs. `128` ACT-only wins)
- **Final log-likelihood ratio (`llr_final`):** **`-1.62385`**
- **Sequential decision:** **`accept_h0`**

Sequential monitoring crossed the lower futility boundary after `73` discordant pairs (`-1.62385 <= -1.55814`), rejecting a `15`-point conditional advantage (`p1 = 0.65`) for `SmolVLA` over `ACT` in simulation and aligning with the full `500`-episode outcome difference (`-1.0` percentage points, McNemar exact `p = 0.800733`). See [report.md](report.md) for the complete paired results.
