# PC-234 Partial Result: Classical-Dequantization Boundary for Approximately Sparse Guided Ground-State Problems

**Problem:** PC-000234 — *Exponential quantum advantage for molecular ground-state energies*

**Status:** `partial_result` (PC-234 remains open)

## Summary

This package establishes a sharp classical-dequantization boundary for the approximately sparse guided ground-state regime targeted by Sample-based Krylov Quantum Diagonalization (SKQD, arXiv:2501.09702) and discussed in PC-234's cited literature (Lee et al. 2023, Kirby et al. 2026 arXiv:2603.03496, Chandra–Wang–Zhang 2026 arXiv:2610.05627):

- **Theorem 1 (Peetre $K$-functional TPM):** Replaces the $\ell_1$-norm parameter $\chi_\Omega = \max_{u \in \Omega, \|u\|_2=1} \|u\|_1^2$ of Chandra–Wang–Zhang (2026) with $\rho_\Omega(k) = \max_{u \in \Omega, \|u\|_2=1} K(u, \sqrt{k}; \ell_1, \ell_2)/\sqrt{k} \le \inf_s (\sqrt{s/k} + \sigma_{\Omega, s})$, yielding both gap-independent ground-state energy estimation (Theorem 1a) and gap-dependent state preparation (Theorem 1b).
- **Corollary 2.1 (Weak-$\ell_p$ exponential separation):** Dimension-free truncation width $k = O((C/\rho_*)^{2p/(2-p)})$ for $p \in (1, 2)$ and $\widetilde{O}(C^2/\rho_*^2)$ for $p = 1$, achieving exponential certified separation against $\|\psi\|_1^2 = \Theta(2^{2(1-1/p)n})$ (at $n=128, p=3/2, \rho_*=10^{-2}$: $k_{\ell_1} / k_{\mathrm{w}\ell_{3/2}} \ge 9.7674\times 10^{13}$ against the $\ell_1$ relaxation, and $k_{\mathrm{est}} / k_{\mathrm{w}\ell_{3/2}} \ge 2.4418\times 10^{13}$ directly against Chandra–Wang–Zhang 2026 Theorem 2.1).
- **Corollary 2.2 (Extensive weakly correlated product states):** Super-polynomial separation on $|\Psi_m\rangle = (\sqrt{1-c/m}|0\rangle + \sqrt{c/m}|1\rangle)^{\otimes m}$ ($c=1, m=10^6$: $\log_{10}(\|\Psi_m\|_1^2) \ge 867.72$ vs. $\log_{10}(k_{\mathrm{eff}}) \le 118.88$).
- **Corollary 2.3 (Sharp SKQD projection bound & partial dequantization):** Exact tight inequality $0 \le \langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0 \le (\lambda_{\max}(H) - E_0)(1 - \alpha_S) \le 2\|H\|(1 - \alpha_S)$ (improving Yu et al. 2025 quadratically; $1000\times$ tighter at $\tau = 10^{-3}$), plus deterministic polynomial-time dequantization of SKQD whenever $\tau \le \sqrt{\delta_\Omega}\,\varepsilon / (32\alpha)$.
- **Theorem 3a (Exact TPM failure threshold):** Closed-form $\tau_{\mathrm{crit}}(\delta, \Delta, \lambda) < \sqrt{\delta}\,\lambda/(\lambda-\Delta)$ beyond which single-step TPM annihilates ground-state overlap exactly and stalls permanently at $E_1 = \Delta$ (verified in exact `Fraction`/`flint.arb` arithmetic at $\dim = 7$).
- **Theorem 3b (Factoring-hardness of the general SKQD regime):** Input-check-free biased-clock 5-local reduction from odd semiprime Integer Factorization showing that under SKQD's $(\alpha_1, \beta_1)$-sparsity bound $\tau \le \varepsilon/(c'\alpha)$ (with $\delta = \Theta(\tau^2/T)$ and $\Delta \ge 1/(12T^2)$), no polynomial-time classical algorithm can match SKQD unless Integer Factorization $\in \mathsf{BPP}$.
- **Section 5 (Ab initio STO-3G $\mathrm{H}_L$ benchmark):** Exact RHF, Jordan–Wigner Pauli 1-norm, FCI, $\|\Psi_0\|_0$, $\|\Psi_0\|_1^2$, exact $K$-functional $\rho(k)$ (up to $6.42\times$ tighter than $\|\Psi_0\|_1/\sqrt{k}$ at $\mathrm{H}_8, R=4.0\text{ Bohr}$), and TPM checks, plus `flint.arb`-certified $\mathrm{H}_2$ ($R=1.4\text{ Bohr}$) values.

## Reproduction

Requires Python $\ge 3.10$ (uses `int.bit_count()`) with `sympy`, `python-flint` (`flint`), `numpy`, and `scipy`.

```sh
sh verify.sh
```

Expected final output lines:
- `SUMMARY_JSON { ... "status": "PASS" ... }`
- `ALL CHECKS PASSED: status = PASS`

Runtime: ~19 seconds on a single CPU thread (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).

## Files

- `proof.md` — full proofs, certified tables, scope notes, and verified references.
- `verify.py` — self-contained symbolic, exact `Fraction`, `flint.arb` (with outward `Decimal` `ROUND_FLOOR`/`ROUND_CEILING` rounding), adversarial, toy circuit, and ab initio $\mathrm{H}_L$ verification script.
- `verify.sh` — shell entry point running `python3 verify.py`.
- `check_output.txt` — exact stdout recorded from `sh verify.sh`.
- `candidate.json` — machine-readable summary synced against `check_output.txt` and `proof.md`.
- `log.md` — concise research and verification log.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
