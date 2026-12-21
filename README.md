# PC-234 Partial Result: Sufficient Classical-Dequantization Regime and Obstructions for Approximately Sparse Guided Ground-State Problems

**Problem:** PC-000234 — *Exponential quantum advantage for molecular ground-state energies*

**Status:** `partial_result` (PC-234 remains open)

## Summary

This package establishes a **sufficient** classical-dequantization regime (with finite input, minimal iteration budgets, and polynomial bit-complexity control) and **specific obstructions** for the approximately sparse guided ground-state regime targeted by Sample-based Krylov Quantum Diagonalization (SKQD, Yu et al. 2025, `arXiv:2501.09702`) and discussed in PC-234's cited literature (Lee et al. 2023, Kirby et al. 2026 `arXiv:2603.03496`, Chandra–Wang–Zhang 2026 `arXiv:2610.05627`). It credits **Ahn** (`arXiv:2612.05710v1`, Theorem A.2 and Eqs. A2–A3) for the normalized-projection inequality and compares all contributions with the contemporaneous **Rajakumar et al.** (`arXiv:2612.31330v1`, Theorems 3, 7–8, Lemma 9, Theorem 12, Theorem 15, and Lemma 24 / Corollary 25).

- **Theorems 1a–1b & Proposition 1.4 (Peetre $K$-functional TPM & corrected finite-precision bit complexity):** Replaces the $\ell_1$-norm parameter $\chi_\Omega = \max_{u \in \Omega, \|u\|_2=1} \|u\|_1^2$ of Chandra–Wang–Zhang (2026) with $\rho_\Omega(k) = \max_{u \in \Omega, \|u\|_2=1} K(u, \sqrt{k}; \ell_1, \ell_2)/\sqrt{k} \le \inf_s (\sqrt{s/k} + \sigma_{\Omega, s})$, with an explicit finite input model (shared-exponent dyadic-rational Pauli coefficients with encoding length $L_H$, sparse guiding state with length $L_{\mathrm{in}}$, scalar bounds $b_{\mathrm{par}}$), prescribed minimal iteration budgets $L_{\min}$, and corrected unrescaled fixed-point binary error control (explicit $b_{\mathrm{int}}, p, p_H, p_{\mathrm{sqrt}}$ retaining the absolute energy scale $1/\varepsilon$ and $1/\Delta_-$, input reading/preparation costs $L_H + L_{\mathrm{in}} + b_{\mathrm{par}}$, and both exact known shift $\epsilon_{\mathrm{shift}} = 0$ and recomputed shift $\epsilon_{\mathrm{shift}} \le \epsilon_H$ with $2\epsilon_H$ matvec error and $\epsilon_H$ final shift-back error). Verified by rank-one rounding checks (`[2b]`, nonqubit dims $9000, 600$, $\alpha = 1$ from operator norm) and genuine full-model $n$-qubit dyadic Pauli-list checks (`[2c]`, incl. $H = -2^{-n^2}\sum_j Z_j$ showing $p^{(a)} = \Theta(n^2)$). (Contemporaneous Rajakumar et al. `arXiv:2612.31330v1`, Theorem 8, achieve a strictly stronger squared-tail $\varepsilon$-dependence in the gap-independent setting.)
- **Corollary 2.1 (Weak-$\ell_p$ separation between sufficient truncation widths):** Dimension-free **sufficient** truncation width $k = O((C/\rho_*)^{2p/(2-p)})$ for $p \in (1, 2)$ and $\widetilde{O}(C^2/\rho_*^2)$ for $p = 1$, giving exponential separation between sufficient widths against $k_{\ell_1}(\rho_*)$ and Chandra–Wang–Zhang Theorem 2.1's $k_{\mathrm{est}}$ (at $n=128, p=3/2, \rho_*=10^{-2}$: $k_{\ell_1}/k_{\mathrm{w}\ell_{3/2}} \ge 9.7674\times 10^{13}$, $k_{\mathrm{est}}/k_{\mathrm{w}\ell_{3/2}} \ge 2.4418\times 10^{13}$; not a lower bound on TPM's minimum required width on that state).
- **Corollary 2.2 (Extensive weakly correlated product states):** Super-polynomial separation between **sufficient** truncation-width bounds on $|\Psi_m\rangle = (\sqrt{1-c/m}|0\rangle + \sqrt{c/m}|1\rangle)^{\otimes m}$ ($c=1, m=10^6, \rho_*=1/(64m)$: $\log_{10}(\|\Psi_m\|_1^2) \ge 867.72$ vs. $\log_{10}(k_{\mathrm{eff}}) \le 118.88$; $H_m$ is 1-local and classically solvable in $O(m)$ time).
- **Corollary 2.3 (Normalized-projection bound after Ahn 2026 & partial SKQD dequantization):** Credits **Ahn (`arXiv:2612.05710v1`, Theorem A.2 and Eqs. A2–A3)** for $0 \le \langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0 \le (\lambda_{\max}(H) - E_0)(1 - \alpha_S)$ (independently recovered and generalized to $\varepsilon_K > 0$ by Rajakumar et al. Lemma 24 / Corollary 25); adds the explicit comparison to Yu et al. (2025, `lem:conc-error-bound`) via $2\|H\|(1 - \alpha_S)$, the shifted rank-2 equality witness, and deterministic finite-precision dequantization of SKQD when $\tau \le \sqrt{\delta_-}\,\varepsilon / (32\alpha)$ (exact) or $\tau \le \sqrt{\delta_-}\,\varepsilon / (128\alpha)$ (finite precision, with corrected $L_H + L_{\mathrm{in}} + b_{\mathrm{par}}$, $b_{\mathrm{int}} + p$, and shift-error accounting).
- **Theorem 3a (Single-step TPM failure threshold):** Closed-form $\tau_{\mathrm{crit}}(\delta, \Delta, \lambda) < \sqrt{\delta}\,\lambda/(\lambda-\Delta)$ beyond which single-step TPM annihilates ground-state overlap exactly and stalls at $E_1 = \Delta$ (verified in exact `Fraction`/`flint.arb` arithmetic at $\dim = 7$; non-local $H$, dense $v_{\mathrm{in}}$, fixed $\lambda, \Delta$).
- **Theorem 3b (Odd-semiprime factoring-hardness obstruction for the general SKQD regime):** Input-check-free biased-clock 5-local reduction from worst-case factoring of odd semiprimes with distinct odd primes ($N = pq$, $p < q$), assuming $\mathsf{OddSemiprimeFactoring} \notin \mathsf{FBPP}$ (equivalently $\mathrm{bit}_k(p) \notin \mathsf{BPP}$), with uniform $b_{\mathrm{clk}} = O(\log n)$-bit dyadic rounding and Weyl/Davis–Kahan perturbation budget preserving all six required properties (unique ground state, spectral gap, guiding overlap, concentration/SKQD error promise, Pauli 1-norm, and bit-energy separation), corrected complex arbitrary-vector terminal-amplitude bounds ($q = \langle T | \pi_w^\perp \rangle$, $|q| \le s_T$), and a complete **computable** SKQD comparison ($\Delta t = \pi/\alpha_{\mathrm{ub}}$, explicit odd $d$, dyadic rounding tolerance, and simulation precision $\gamma_{\mathrm{sim}} = \delta_-/(8d^2)$). Theorems 3a–3b rule out dropping $\sqrt{\delta_\Omega}$ in full generality under that assumption, while leaving the accuracy dependence unmatched (and are narrower in complexity scope than Rajakumar et al. Theorem 3, which proves $\mathsf{RBQP}$- and $(\mathsf{FNP}\cap\mathsf{FBQP})$-completeness).
- **Section 5 (Ab initio STO-3G linear $\mathrm{H}_L$, $L = 2, 4, 6, 8$):** Exact RHF, Jordan–Wigner Pauli 1-norm, FCI, $\|\Psi_0\|_0$, $\|\Psi_0\|_1^2$, exact $K$-functional $\rho(k)$ (up to $6.42\times$ tighter than $\|\Psi_0\|_1/\sqrt{k}$ at $\mathrm{H}_8, R=4.0\text{ Bohr}$, though far above $\mathrm{thr}_{1a} = 1.36\times 10^{-6}$), tested-grid TPM widths with actual step counts $t_{\mathrm{hit}}$, and `flint.arb`-certified $\mathrm{H}_2$ ($R=1.4\text{ Bohr}$) values. All conclusions are restricted strictly to the observed $L=2,4,6,8$ trends and tested widths; no asymptotic claim of exponential algorithmic cost at chemical accuracy or end-to-end comparison with DMRG/CCSD(T)/QMC/selected CI is made.

## Reproduction

Requires Python $\ge 3.10$ (uses `int.bit_count()`) with `sympy`, `python-flint` (`flint`), `numpy`, and `scipy`.

```sh
sh verify.sh
```

Expected final output lines:
- `SUMMARY_JSON { ... "status": "PASS" ... }`
- `ALL CHECKS PASSED: status = PASS`

Runtime: ~20 seconds on a single CPU thread (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).

## Files

- `proof.md` — full proofs, certified tables, Ahn (2026) attribution, Rajakumar et al. (2026) comparison, scope notes, and verified references.
- `verify.py` — self-contained symbolic, exact `Fraction`, `flint.arb` (with outward `Decimal` `ROUND_FLOOR`/`ROUND_CEILING` rounding), `[2b]` rank-one rounding checks, `[2c]` full-model dyadic Pauli-list and shift-error checks, adversarial, 64-dim dyadic Pauli-list toy circuit (including Krylov sampling check and `arb` $T=2, b_{\mathrm{clk}}=57$ check), and ab initio $\mathrm{H}_L$ verification script.
- `verify.sh` — shell entry point running `python3 verify.py`.
- `check_output.txt` — exact stdout recorded from `sh verify.sh`.
- `candidate.json` — machine-readable summary synced against `check_output.txt` and `proof.md`.
- `log.md` — concise research and verification log.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Original research trajectory](trace/events.jsonl) (100 rows; last row records a fresh run of the packaged check) and [revision-1 research trajectory](trace/revision_1_events.jsonl) (51 rows, `2026-12-21T18:13:14Z`–`2026-12-21T18:22:25Z`, containing primary-source fetches, derivations, edits, verification runs, and hygiene/packaging audits) record the recoverable redacted tool calls and their outputs. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
