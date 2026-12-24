# Full rerun, 23 December 2026

The published code, all 16 combinations of init, noise, regularisation and activation, seeds 0 to 9, on a CPU (torch 2.9.1), with one line changed in `models.py`.

Why the line was changed: `SAE.__init__` sets `encoder.weight.data = decoder.weight.data.t()`, which shares memory. On a CPU the two stay tied through training. Moving the module to a GPU copies each parameter separately, so there they are untied (this is inferred from how PyTorch moves parameters, no GPU run was done). With them tied, baseline Interference is 4.79 and the SAE reconstructs badly. Untied, the rerun lands close to the published table, so the published numbers most likely came from a GPU.

Untied, mean over 10 seeds (± is np.std). Configs 1 to 8 are the original ones (`logs/c1.log` to `c8.log`), n1 to n8 were not run before.

| | Init | Noise | Reg | Act | MACS | Interference | Published Interference | Train MSE |
|---|---|---|---|---|---|---|---|---|
| 1 | Random | Bipolar | L1 | ReLU | 0.294 | 8.62 ± 2.3 | 8.70 | 0.0127 |
| 2 | Orthogonal | Bipolar | L1 | ReLU | 0.284 | 8.14 ± 1.8 | 8.11 | 0.0044 |
| 3 | Random | PosKurt | L1 | ReLU | 0.295 | 8.64 ± 1.3 | 9.11 | 0.0133 |
| 4 | Random | Bipolar | L2 | GELU | 0.255 | 6.57 ± 1.2 | 7.14 | 0.0025 |
| 5 | Orthogonal | Bipolar | L2 | GELU | 0.262 | 7.02 ± 1.5 | 6.49 | 0.0020 |
| 6 | Orthogonal | PosKurt | L1 | ReLU | 0.299 | 8.78 ± 1.8 | 8.30 | 0.0045 |
| 7 | Random | PosKurt | L2 | ReLU | 0.291 | 8.65 ± 2.6 | 8.35 | 0.0033 |
| 8 | Orthogonal | PosKurt | L2 | GELU | 0.251 | 6.58 ± 1.2 | 6.37 | 0.0021 |
| n1 | Random | Bipolar | L1 | GELU | 0.271 | 7.36 ± 1.2 | | 0.0126 |
| n2 | Random | Bipolar | L2 | ReLU | 0.270 | 7.47 ± 1.5 | | 0.0036 |
| n3 | Random | PosKurt | L1 | GELU | 0.283 | 8.02 ± 1.3 | | 0.0133 |
| n4 | Random | PosKurt | L2 | GELU | 0.262 | 7.33 ± 1.5 | | 0.0024 |
| n5 | Orthogonal | Bipolar | L1 | GELU | 0.266 | 7.32 ± 1.6 | | 0.0033 |
| n6 | Orthogonal | Bipolar | L2 | ReLU | 0.263 | 6.90 ± 0.97 | | 0.0027 |
| n7 | Orthogonal | PosKurt | L1 | GELU | 0.258 | 6.75 ± 1.5 | | 0.0032 |
| n8 | Orthogonal | PosKurt | L2 | ReLU | 0.266 | 7.28 ± 2.0 | | 0.0026 |

Effect of changing one factor with everything else held fixed, averaged over the 8 pairs of configurations. Paired by seed (seed s gives the same data everywhere), so t has 9 degrees of freedom. "Pairs" is how many of the 8 went down on average, "seeds" how many of the 10 went in the direction of the mean.

| Change | Interference | t | Pairs | Seeds | MACS | t | Pairs |
|---|---|---|---|---|---|---|---|
| ReLU to GELU | -0.94 (-11.7%) | -5.8 | 7/8 | 10/10 | -6.8% | -6.5 | 8/8 |
| L1 to L2 | -0.73 (-9.2%) | -2.7 | 7/8 | 7/10 | -5.8% | -3.0 | 8/8 |
| Random to orthogonal | -0.49 (-6.2%) | -1.5 | 6/8 | 7/10 | -3.2% | -1.2 | 6/8 |
| Bipolar to positive kurtosis | +0.33 (+4.4%) | 0.75 | 2/8 | 6/10 | +1.7% | 0.6 | 2/8 |

Split by the other factor: L1 to L2 is -0.97 with ReLU (t -1.8) and -0.49 with GELU (t -1.7). ReLU to GELU is -1.18 with L1 (t -3.4) and -0.70 with L2 (t -1.8).

What this supports: GELU has the largest and most consistent effect. L2 also lowers both measures but it is smaller, varies across seeds, and wouldn't clearly survive correcting for the 8 tests in the table. Nothing can be said for init or noise. The penalties still use the same coefficient with no attempt to match their strength. The problems with the measures are unchanged by this.
