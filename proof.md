# Sufficient Classical-Dequantization Regime and Obstructions for Approximately Sparse Guided Ground-State Problems (Partial Result on PC-234)

**Problem:** PC-000234 (`PC-234`) — *Exponential quantum advantage for molecular ground-state energies*

**Claim type:** `partial_result` (PC-234 itself remains **open**; see Section 6)

---

## 1. Setup, Context, and Relation to PC-234

PC-234 asks whether there exists a concrete, chemically relevant family of molecular electronic-structure Hamiltonians (in a basis of $L$ orbitals growing with system size) for which an end-to-end quantum algorithm—including initial-state preparation and repetition overhead—achieves chemical accuracy ($\varepsilon \approx 1.6\text{ mHa}$) exponentially faster in $L$ than the best classical methods, or whether no such family exists [1, 2]. While Lee et al. [1] established the lack of generic evidence for exponential quantum advantage (EQA) across chemical space and Chen and Chan [6] constructed polynomial correlation-length speedups in a fixed-rank local-excitation regime, the problem's most recent restatement as open (Kirby et al. [3]) focuses on **approximately sparse** ground states targeted by sample-based Krylov quantum diagonalization (SKQD, Yu et al. [4]) compared against classical sparse solvers such as the truncated power method (TPM, Yuan and Zhang [10]).

Chandra, Wang, and Zhang [5] proved that TPM dequantizes the Guided Local Hamiltonian Problem (GLHP) [9] whenever the true ground state $\psi$ has polynomially bounded $\ell_1$-norm ($\|\psi\|_1^2 = \operatorname{poly}(n)$), improving upon the exact-sparsity ($\ell_0$-norm) analysis of Kirby et al. [3]. However, [5] leaves open:
1. whether TPM extends to **approximately $\ell_2$-sparse** and **heavy-tailed** ground states whose $\ell_1$-norm grows exponentially in $n$ (a regime targeted by SKQD [4]); and
2. whether such dequantization covers the full $(\alpha_s, \beta_s)$-sparsity regime of SKQD [4].

This partial result establishes a **sufficient** Peetre $K$-functional TPM dequantization regime (with explicit finite input, minimal iteration budgets, and polynomial bit-complexity control), compares sufficient truncation widths on weak-$\ell_p$ and product-dimer states, gives **specific obstructions** (a single-step TPM failure threshold and a conditional Factoring-hardness reduction) showing that the $\sqrt{\delta_\Omega}$ overlap factor cannot be removed in full generality—while leaving the accuracy dependence **unmatched**—and reports an exact ab initio STO-3G linear $\mathrm{H}_L$ ($L = 2, 4, 6, 8$) benchmark restricted to the observed finite-size trends and tested widths. For the normalized-projection energy inequality in Corollary 2.3(1), we credit **Ahn [15, Theorem A.2 and Eqs. (A2)–(A3)]**. We also explicitly compare all contributions with the contemporaneous work of **Rajakumar et al. [16, `arXiv:2612.31330v1`, Dec 18, 2026]**, which in particular proves $\mathsf{RBQP}$- and $(\mathsf{FNP}\cap\mathsf{FBQP})$-hardness (Theorem 3) and a **stronger squared-tail** gap-independent TPM energy guarantee (Theorem 8); see Section 4.3.

### Notation

Let $H = \sum_{j=1}^M h_j P_j \in \mathbb{C}^{N \times N}$ ($N = 2^n$, $h_j \in \mathbb{R}$, $P_j \in \{I, X, Y, Z\}^{\otimes n}$) be an $n$-qubit Hermitian operator (in particular, any second-quantized molecular electronic-structure Hamiltonian has $M = O(L^4)$). Write:
$$\alpha := \sum_{j=1}^M |h_j| \ge \|H\|, \qquad A := \alpha I - H, \qquad \lambda := \|A\| = \alpha - E_0 \in [0, 2\alpha],$$
where $E_0 = \lambda_{\min}(H)$ is the ground-state energy, $\Omega := \ker(H - E_0 I)$ is the ground space, $P_\Omega$ is the orthogonal projection onto $\Omega$, and (when $\Omega \neq \mathbb{C}^N$) $E_+ := \min(\operatorname{spec}(H) \setminus \{E_0\})$, $\Delta := E_+ - E_0 > 0$, and $\gamma := \Delta / \lambda \in (0, 1]$. For a normalized guiding state $v_{\mathrm{in}} \in \mathbb{C}^N$ supported on $S_0 = |\operatorname{supp}(v_{\mathrm{in}})|$ computational basis states, set $\delta_\Omega := \|P_\Omega v_{\mathrm{in}}\|_2^2$.

For a vector $x \in \mathbb{C}^N$ and integer $k \ge 1$, let $\mathsf{T}_k(x) = \Pi_{F_k(x)} x$ retain the $k$ coordinates of $x$ of largest modulus (breaking ties by a fixed coordinate order), where $\Pi_F$ is the orthogonal coordinate projection onto $F \subseteq [N]$. For a nonzero $v \in \mathbb{C}^N$, define the progress measures
$$C_\Omega(v) := \frac{\|P_\Omega v\|_2}{\|v\|_2}, \qquad T_\Omega(v) := \frac{\|(I - P_\Omega) v\|_2}{\|P_\Omega v\|_2}, \qquad R(v) := \frac{\langle v, A v \rangle}{\|v\|_2^2},$$
with $\langle x, y \rangle = x^\dagger y$. For $u \in \mathbb{C}^N$ and $0 \le s \le N$, let $S_s(u)$ index the $s$ largest entries of $|u|$ (ties broken identically), and let $\sigma_s(u)_2 := \|u_{S_s(u)^c}\|_2 = \min_{\|w\|_0 \le s} \|u - w\|_2$ be the best $s$-term $\ell_2$ approximation error.

**Peetre $K$-functional compressibility.** For $u \in \mathbb{C}^N$ and $t > 0$, define
$$K(u, t; \ell_1, \ell_2) := \inf_{\substack{u_1, u_2 \in \mathbb{C}^N \\ u_1 + u_2 = u}} \bigl(\|u_1\|_1 + t\|u_2\|_2\bigr),$$
and for any integer $k \ge 1$, set
$$\rho_\Omega(k) := \max_{\substack{u \in \Omega \\ \|u\|_2 = 1}} \frac{K(u, \sqrt{k}; \ell_1, \ell_2)}{\sqrt{k}}.$$
Notice $\rho_\Omega(k) \in (0, 1]$ always (taking $u_1 = 0, u_2 = u$ yields $\rho_\Omega(k) \le 1$).

### Finite Input, Arithmetic Model, and Algorithm (Best-Rayleigh-Quotient TPM)

**Finite input model.** An instance supplies:
- An $n$-qubit Hermitian operator $H = \sum_{j=1}^M h_j P_j$ as a finite list of $M$ Pauli strings $P_j \in \{I, X, Y, Z\}^{\otimes n}$ (each encoded as two $n$-bit masks) and dyadic-rational real coefficients $h_j \in \mathbb{Z}[1/2]$ of at most $b_H$ bits each (so $\alpha = \sum_{j=1}^M |h_j|$ is computable exactly in $O(M b_H)$ bit operations; if real $h_j$ are supplied approximately with additive error $\le \epsilon_H / M$ per term, then $\|\widehat{H} - H\| \le \epsilon_H$ is absorbed in Proposition 1.4 below).
- A guiding state $v_{\mathrm{in}} \in \mathbb{C}^N$ given as a finite list of $S_0$ pairs $(x, c_x)$ with $x \in \{0, 1\}^n$ and $c_x \in \mathbb{Z}[1/2][i]$ of at most $b_{\mathrm{in}}$ bits each, with $\|v_{\mathrm{in}}\|_2 = 1$ (or approximately normalized within $|\|v_{\mathrm{in}}\|_2 - 1| \le \epsilon_{\mathrm{nrm}}/2$, normalized once to precision $p$ in Proposition 1.4).
- Computable finite positive lower bounds $\delta_- \in (0, 1]$ satisfying $\delta_- \le \delta_\Omega$ (and for Theorem 1b, $\Delta_- > 0$ satisfying $\Delta_- \le \Delta$, with $\gamma_- := \Delta_- / (2\alpha) \le \gamma$ whenever $\alpha > 0$), target precision $\varepsilon > 0$ (or infidelity $\eta \in (0, 1)$), and truncation width integer $k \ge 1$.

**Algorithm.** Given $A = \alpha I - H$, unit vector $v_{\mathrm{in}}$, truncation width $k \ge 1$, and prescribed minimal iteration budget $L \ge 1$ (see Theorems 1a–1b and Proposition 1.4):
1. Set $v_0 \gets v_{\mathrm{in}}$ and $\mu^* \gets 0$.
2. For $t = 0, 1, \dots, L - 1$:
   - Compute $y_t \gets A v_t$ and $r_t \gets \operatorname{Re}\langle v_t, y_t \rangle$; if $r_t > \mu^*$, set $\mu^* \gets r_t$.
   - Set $z_t \gets \mathsf{T}_k(y_t)$. If $z_t = 0$ (or, in finite precision, $\|z_t\|_2 < \tau_{\mathrm{z}}$), return $(\mu^*, v_t)$.
   - Set $v_{t+1} \gets z_t / \|z_t\|_2$.
3. Return $(\mu^*, v_L)$ and energy estimate $\widehat{E}_0 := \alpha - \mu^*$ (in finite precision, $\widehat{E}_0 := \alpha - \mu^* + \varepsilon/4$; see Proposition 1.4).

(For state preparation, $v_L$ is returned; for energy estimation, $\mu^* = \max_{0 \le t < L} R(v_t)$ is returned.)

**Arithmetic and bit-complexity model.** In exact arithmetic (Theorems 1a–1b), applying $A = \alpha I - \sum_{j=1}^M h_j P_j$ to a vector of support size $s$ generates at most $(M+1)s$ terms; sorting/aggregating duplicate $n$-bit keys, selecting the top $k$ coordinates (ties broken by basis-state integer index), normalizing, and evaluating $r_t = \operatorname{Re}\langle v_t, y_t \rangle$ takes $O(M s \log(M s))$ word-RAM operations (with word size $\Omega(n)$), or $\widetilde{O}(n M (S_0 + L k))$ total for $L$ steps (with $S_0$ on step $0$ and $\le k$ thereafter), where $\widetilde{O}(\cdot)$ suppresses polylogarithmic factors in $n, M, S_0, k$. Finite-precision fixed-point binary arithmetic (explicit bit precision $p$, exact integer squared-magnitude comparisons for $\mathsf{T}_k$, Newton square root/division for normalization, and error bounds through energy evaluation) is established in **Proposition 1.4**, giving polynomial bit complexity $\widetilde{O}((n + p) M (S_0 + L_{\min} k))$ when $M, S_0, k, \alpha, 1/\varepsilon, 1/\Delta_-, 1/\delta_-, 1/\eta$ are $\operatorname{poly}(n)$. (When $\alpha = 0$ or $\lambda = 0$, the algorithm terminates at $t = 0$ without dividing.)

---

## 2. Theorem 1: Peetre $K$-Functional Truncated Power Method

### Lemma 1.1 (Elementary properties and two-sided equivalence of $\rho_\Omega(k)$)

For every $k \ge 1$:
1. **(Attainment)** For each $u \in \mathbb{C}^N$ and $t > 0$, the infimum defining $K(u, t; \ell_1, \ell_2)$ is attained.
2. **($\ell_1$ upper bound)** $\rho_\Omega(k) \le \sqrt{\chi_\Omega / k}$, where $\chi_\Omega := \max_{u \in \Omega, \|u\|_2 = 1} \|u\|_1^2$.
3. **(Best-$s$-term upper bound)** Setting $\sigma_{\Omega, s} := \max_{u \in \Omega, \|u\|_2 = 1} \sigma_s(u)_2$,
   $$\rho_\Omega(k) \le \max_{\substack{u \in \Omega \\ \|u\|_2 = 1}} \inf_{0 \le s \le N} \left(\frac{\|u_{S_s(u)}\|_1}{\sqrt{k}} + \sigma_s(u)_2\right) \le \inf_{0 \le s \le N} \left(\sqrt{\frac{s}{k}} + \sigma_{\Omega, s}\right).$$
4. **(Two-sided equivalence)** Writing $s_k := \min(k, N)$ and $\widehat{\rho}(u, k) := \|u_{S_{s_k}(u)}\|_1 / \sqrt{k} + \sigma_{s_k}(u)_2$,
   $$\frac{1}{3}\,\widehat{\rho}(u, k) \le \frac{K(u, \sqrt{k}; \ell_1, \ell_2)}{\sqrt{k}} \le \widehat{\rho}(u, k).$$

*Proof.* (1) The function $g(u_1) = \|u_1\|_1 + t\|u - u_1\|_2$ is continuous and coercive on finite-dimensional $\mathbb{C}^N$ (since $g(u_1) \ge \|u_1\|_1$), hence attains its minimum. (2) Take $u_1 = u, u_2 = 0$. (3) Take $u_1 = u_{S_s(u)}, u_2 = u_{S_s(u)^c}$, and apply Cauchy–Schwarz $\|u_{S_s(u)}\|_1 \le \sqrt{s}\|u_{S_s(u)}\|_2 \le \sqrt{s}$.

(4) The upper bound follows from (3) at $s = s_k$. For the lower bound, let $u = u_1 + u_2$ be any decomposition and write $B := \|u_1\|_1 + \sqrt{k}\|u_2\|_2$. Set $T := \{j \in [N] : |u_{1,j}| > \|u_1\|_1 / k\}$ (taking $T = \emptyset$ if $u_1 = 0$). By Markov's inequality, $|T| \cdot (\|u_1\|_1 / k) < \sum_{j \in T} |u_{1,j}| \le \|u_1\|_1$, so $|T| < k$ (hence $|T| \le s_k$). Moreover,
$$\|u_{1, T^c}\|_2^2 = \sum_{j \notin T} |u_{1,j}|^2 \le \frac{\|u_1\|_1}{k}\sum_{j \notin T} |u_{1,j}| \le \frac{\|u_1\|_1^2}{k},$$
so $\|u_{T^c}\|_2 \le \|u_{1,T^c}\|_2 + \|u_{2,T^c}\|_2 \le \|u_1\|_1/\sqrt{k} + \|u_2\|_2 = B/\sqrt{k}$. Since $S := S_{s_k}(u)$ minimizes $\|u_{R^c}\|_2$ over all $|R| \le s_k$, we obtain $\sqrt{k}\,\sigma_{s_k}(u)_2 = \sqrt{k}\,\|u_{S^c}\|_2 \le \sqrt{k}\,\|u_{T^c}\|_2 \le B$. For the head, split $S = (S \cap T) \cup (S \setminus T)$:
$$\|u_S\|_1 \le \|u_{1, S \cap T}\|_1 + \|u_{2, S \cap T}\|_1 + \|u_{S \setminus T}\|_1 \le \|u_1\|_1 + \sqrt{|S \cap T|}\,\|u_{2, S \cap T}\|_2 + \sqrt{|S \setminus T|}\,\|u_{T^c}\|_2.$$
Since $|S \cap T| \le k$ and $|S \setminus T| \le k$, we have $\sqrt{|S \cap T|}\|u_{2, S \cap T}\|_2 \le \sqrt{k}\|u_2\|_2$ and $\sqrt{|S \setminus T|}\|u_{T^c}\|_2 \le \sqrt{k}(B/\sqrt{k}) = B$, giving $\|u_S\|_1 \le 2B$. Summing gives $\|u_S\|_1 + \sqrt{k}\,\sigma_{s_k}(u)_2 \le 3B$; taking the infimum over $u_1 + u_2 = u$ and dividing by $\sqrt{k}$ finishes the proof. $\square$

---

### Lemma 1.2 (Exact $K$-functional truncation bounds)

Let $v \in \mathbb{C}^N$ be a unit vector with $a := \|P_\Omega v\|_2 > 0$, $b := \|(I - P_\Omega) v\|_2 = \sqrt{1 - a^2}$, and $T_\Omega(v) = b/a$. For any integer $k \ge 1$, set $\rho := \rho_\Omega(k)$ and $\Pi := \Pi_{F_k(v)}$. Then
$$\|P_\Omega \Pi v\|_2 \ge a\bigl(1 - \rho^2 - \rho T_\Omega(v)\bigr). \tag{1}$$
Consequently, if $\Pi v \neq 0$,
$$C_\Omega(\mathsf{T}_k(v)) \ge C_\Omega(v)\bigl(1 - \rho^2 - \rho T_\Omega(v)\bigr) = C_\Omega(v)(1 - \rho^2) - \rho\sqrt{1 - C_\Omega(v)^2}, \tag{2}$$
and if moreover $1 - \rho^2 - \rho T_\Omega(v) > 0$, then $\Pi v \neq 0$ and
$$T_\Omega(\mathsf{T}_k(v)) \le \frac{T_\Omega(v) + \sqrt{2}\,\rho}{1 - \rho^2 - \rho T_\Omega(v)}. \tag{3}$$

*Proof.* Set $u := P_\Omega v / a \in \Omega$ ($\|u\|_2 = 1$), and write $v = a u + b u^\perp$ where $u^\perp \perp \Omega$ is a unit vector (or $0$ if $b = 0$). By Lemma 1.1(1), choose $u_1, u_2 \in \mathbb{C}^N$ with $u_1 + u_2 = u$ and $\|u_1\|_1 + \sqrt{k}\|u_2\|_2 = K(u, \sqrt{k}; \ell_1, \ell_2) \le \rho\sqrt{k}$. Write $\rho_1 := \|u_1\|_1 / \sqrt{k}$ and $\rho_2 := \|u_2\|_2$, so $\rho_1 + \rho_2 \le \rho$.

If $\|v\|_0 \le k$, then $(I - \Pi)v = 0$ and $\|P_\Omega \Pi v\|_2 = a \ge a(1 - \rho^2 - \rho T_\Omega(v))$ holds trivially. Assume $\|v\|_0 > k$.

First, let $S := \{j \in [N] : |u_{1,j}| > \|u_1\|_1 / k\}$ (taking $S = \emptyset$ if $u_1 = 0$). As in Lemma 1.1(4), $|S| < k$ and $\|u_{1, S^c}\|_2 \le \rho_1$, so $\|(I - \Pi_S) u\|_2 \le \|u_{1, S^c}\|_2 + \|u_{2, S^c}\|_2 \le \rho_1 + \rho_2 \le \rho$. (Note that if $u_1 = 0$, then $S = \emptyset$, $\rho_1 = 0$, and $\|(I - \Pi_S) u\|_2 = \|u\|_2 = \rho_2 \le \rho$ still holds.) Because $\Pi$ retains the $k$ largest-magnitude entries of $v$ and $|S| < k$, we have
$$\|(I - \Pi) v\|_2 \le \|(I - \Pi_S) v\|_2 = \|a(I - \Pi_S) u + b(I - \Pi_S) u^\perp\|_2 \le a\rho + b.$$
By Cauchy–Schwarz,
$$|\langle u_2, (I - \Pi) v \rangle| \le \|u_2\|_2 \|(I - \Pi) v\|_2 \le \rho_2 (a\rho + b).$$

Second, let $m := \|(I - \Pi) v\|_\infty$. Since $\|v\|_0 > k$, every coordinate in $F_k(v)$ has magnitude at least $m > 0$, so
$$k m \le \|\Pi v\|_1 \le a\|\Pi u_1\|_1 + \|\Pi(a u_2 + b u^\perp)\|_1 \le a\|u_1\|_1 + \sqrt{k}\,\|a u_2 + b u^\perp\|_2 \le a\rho_1\sqrt{k} + \sqrt{k}(a\rho_2 + b) \le \sqrt{k}(a\rho + b).$$
Thus $m \le (a\rho + b)/\sqrt{k}$, and by Hölder's inequality,
$$|\langle u_1, (I - \Pi) v \rangle| \le \|u_1\|_1 m = \rho_1\sqrt{k}\, m \le \rho_1(a\rho + b).$$

Summing the two estimates yields $|\langle u, (I - \Pi) v \rangle| \le (\rho_1 + \rho_2)(a\rho + b) \le \rho(a\rho + b) = a\rho^2 + b\rho$. Because $u \in \Omega$ is a unit vector,
$$\|P_\Omega \Pi v\|_2 \ge |\langle u, \Pi v \rangle| \ge |\langle u, v \rangle| - |\langle u, (I - \Pi) v \rangle| \ge a - a\rho^2 - b\rho = a\bigl(1 - \rho^2 - \rho T_\Omega(v)\bigr),$$
proving (1). Dividing by $\|\Pi v\|_2 \le \|v\|_2 = 1$ gives (2) (since $a = C_\Omega(v)$ and $b = \sqrt{1 - C_\Omega(v)^2}$).

Finally, assume $r := \rho^2 + \rho T_\Omega(v) < 1$. Then $\|P_\Omega \Pi v\|_2 \ge a(1 - r) > 0$, so $\Pi v \neq 0$. Using $(1 - r)^2 = 1 - 2r + r^2 \ge 1 - 2r$,
$$\|(I - P_\Omega) \Pi v\|_2^2 = \|\Pi v\|_2^2 - \|P_\Omega \Pi v\|_2^2 \le (a^2 + b^2) - a^2(1 - 2\rho^2 - 2\rho T_\Omega(v)) = b^2 + 2ab\rho + 2a^2\rho^2 \le (b + \sqrt{2}\,a\rho)^2,$$
since $2 \le 2\sqrt{2}$ and $a, b, \rho \ge 0$. Taking square roots and dividing by $\|P_\Omega \Pi v\|_2 \ge a(1 - r)$ yields (3). $\square$

---

### Lemma 1.3 (Power-step bounds and contraction recurrence)

1. **(Gap-independent power step, cf. [5])** For any nonzero $v \in \mathbb{C}^N$ with $R(v) > 0$, $C_\Omega(Av) \ge \sqrt{\lambda / R(v)}\, C_\Omega(v)$.
2. **(Gap-dependent power step, cf. [3, 5])** If $\Omega \neq \mathbb{C}^N$ and $P_\Omega v \neq 0$, then $T_\Omega(Av) \le (1 - \gamma) T_\Omega(v)$.
3. **(Contraction recurrence, adapted from [5, Lemma 4.3 / Appendix A])** Let $\gamma \in (0, 1]$, $\delta \in (0, 1]$, and $0 < \rho \le \frac{1}{4}\gamma\sqrt{\delta}$. Define $f(x) := \frac{(1 - \gamma)x + \sqrt{2}\,\rho}{1 - \rho^2 - \rho(1 - \gamma)x}$. Then on $[0, 1/\sqrt{\delta}]$, the denominator satisfies $1 - \rho^2 - \rho(1 - \gamma)x \ge 1 - \frac{5}{16}\gamma > 0$, $f$ maps $[0, 1/\sqrt{\delta}]$ into itself, $f$ is nondecreasing and $e^{-\gamma/8}$-contractive, and $f$ has a unique fixed point $\xi_\star \in (0, 2\rho/\gamma)$. Thus the recurrence $\xi_0 = T_\Omega(v_{\mathrm{in}}) \le 1/\sqrt{\delta}$, $\xi_{t+1} = f(\xi_t)$ obeys $|\xi_t - \xi_\star| \le e^{-\gamma t/8}/\sqrt{\delta}$ for all $t \ge 0$.

*Proof.* (1) Since $0 \preceq A \preceq \lambda I$, $A^2 \preceq \lambda A$, so $\|Av\|_2^2 = \langle v, A^2 v \rangle \le \lambda \langle v, Av \rangle = \lambda R(v)\|v\|_2^2$, while $\|P_\Omega Av\|_2 = \lambda \|P_\Omega v\|_2$. (2) Write $v = au + bu^\perp$ ($u \in \Omega$, $u^\perp \perp \Omega$); then $\|(I - P_\Omega)Av\|_2 = b\|Au^\perp\|_2 \le b(\lambda - \Delta) = (1 - \gamma)\lambda b$, and $\|P_\Omega Av\|_2 = \lambda a$.

(3) On $[0, 1/\sqrt{\delta}]$, $\rho^2 + \rho(1 - \gamma)x \le \frac{1}{16}\gamma^2\delta + \frac{1}{4}\gamma(1 - \gamma) \le \frac{5}{16}\gamma < 1$. Differentiating gives
$$f'(x) = \frac{(1 - \gamma)\bigl(1 + (\sqrt{2} - 1)\rho^2\bigr)}{\bigl(1 - \rho^2 - \rho(1 - \gamma)x\bigr)^2} \ge 0.$$
Since $\rho^2 \le \gamma^2/16$ and $\sqrt{2} - 1 < 1$, we have
$$0 \le f'(x) \le \frac{(1 - \gamma)(1 + \gamma^2/16)}{(1 - 5\gamma/16)^2} \le 1 - \frac{3\gamma}{8} \le e^{-\gamma/8},$$
using the exact polynomial identity
$$\left(1 - \frac{3\gamma}{8}\right)\left(1 - \frac{5\gamma}{16}\right)^2 - (1 - \gamma)\left(1 + \frac{\gamma^2}{16}\right) = \frac{\gamma^2(552 + 53\gamma)}{2048} \ge 0.$$
At $r = 2\rho/\gamma \le \sqrt{\delta}/2 \le 1/\sqrt{\delta}$, the condition $f(r) < r$ simplifies to $2\rho^2\bigl(1 + \frac{2(1-\gamma)}{\gamma}\bigr) < (2 - \sqrt{2})\gamma$; the left-hand side is at most $\frac{1}{4}\gamma$ (since $\rho/\gamma \le 1/4$ and $2 - \gamma \le 2$), and $\frac{1}{4} < 2 - \sqrt{2}$. Since $f(0) = \sqrt{2}\rho/(1 - \rho^2) > 0$, continuity yields a fixed point $\xi_\star \in (0, r)$. At $x = 1/\sqrt{\delta}$, $f(1/\sqrt{\delta}) < 1/\sqrt{\delta}$ simplifies to $\rho(\sqrt{2}\delta + 1 - \gamma + \rho\sqrt{\delta}) < \gamma\sqrt{\delta}$, which holds because $\sqrt{2} + 1 + \frac{1}{4} < 4$ and $\rho \le \gamma\sqrt{\delta}/4$. Monotonicity gives $f([0, 1/\sqrt{\delta}]) \subseteq [0, 1/\sqrt{\delta}]$, and the mean-value theorem gives $|f(x) - f(y)| \le e^{-\gamma/8}|x - y|$, proving uniqueness of $\xi_\star$ and $|\xi_t - \xi_\star| \le e^{-\gamma t/8}/\sqrt{\delta}$. $\square$

---

### Theorem 1a (Gap-independent ground-state energy estimation, exact arithmetic)

Under the finite input model above, suppose $0 < \delta_- \le \delta_\Omega$ and $\varepsilon > 0$. If $\alpha = 0$, $\lambda = 0$, or $\varepsilon \ge 2\alpha$, then $\widehat{E}_0 = \alpha - R(v_0)$ already satisfies $E_0 \le \widehat{E}_0 \le E_0 + \varepsilon$ at $t = 0$. Otherwise let $0 < \varepsilon < 2\alpha$, choose integer $k \ge 1$ such that
$$\rho_\Omega(k) \le \frac{\sqrt{\delta_-}\,\varepsilon}{16\alpha},$$
and set the minimal sufficient iteration budget
$$L = L_{\min}^{(a)} := \left\lceil \frac{16\alpha}{\varepsilon} \ln\frac{1}{\delta_-} \right\rceil + 1.$$
Then in exact arithmetic, the output $\mu^* = \max_{0 \le t < L} R(v_t)$ of Best-Rayleigh-Quotient TPM satisfies $\lambda - \varepsilon \le \mu^* \le \lambda$, i.e., $E_0 \le \alpha - \mu^* \le E_0 + \varepsilon$, in $\widetilde{O}(n M (S_0 + k \frac{\alpha}{\varepsilon}\log\frac{1}{\delta_-}))$ word-RAM operations (any user-chosen $L \ge L_{\min}^{(a)}$ preserves correctness at cost $\widetilde{O}(n M (S_0 + L k))$).

*Proof.* Set $x := \varepsilon / (2\alpha) \in (0, 1)$ and $\rho := \rho_\Omega(k) \le \sqrt{\delta_-}\, x / 8$. Always $R(v_t) \le \|A\| = \lambda$, so $\mu^* \le \lambda$. Suppose for contradiction that $R(v_t) < \lambda - \varepsilon$ for every $t \in \{0, 1, \dots, L - 1\}$. We prove by induction on $t \in \{0, \dots, L\}$ that $v_t$ is well-defined ($z_{t-1} \neq 0$ for $t \ge 1$) and satisfies
$$C_\Omega(v_t) \ge \left(1 + \frac{x}{8}\right)^t \sqrt{\delta_-}.$$
Base case $t = 0$: $C_\Omega(v_0) = \sqrt{\delta_\Omega} \ge \sqrt{\delta_-}$. For the inductive step ($0 \le t < L$), since $C_\Omega(v_t) \ge \sqrt{\delta_-} > 0$ and $\lambda > 0$, we have $R(v_t) \ge \lambda C_\Omega(v_t)^2 > 0$. By Lemma 1.3(1) and $\lambda \le 2\alpha$,
$$C_\Omega(y_t) \ge \sqrt{\frac{\lambda}{R(v_t)}}\, C_\Omega(v_t) > \left(1 - \frac{\varepsilon}{\lambda}\right)^{-1/2} C_\Omega(v_t) \ge (1 - x)^{-1/2} C_\Omega(v_t) \ge \left(1 + \frac{x}{2}\right) C_\Omega(v_t),$$
since $1 - (1 + x/2)^2(1 - x) = x^2(x + 3)/4 \ge 0$ on $[0, 1]$. In particular, $C_\Omega(y_t) > \sqrt{\delta_-}$. Applying Lemma 1.2(2) to $\hat{y}_t = y_t / \|y_t\|_2$ yields
$$\rho^2 + \frac{\rho}{C_\Omega(\hat{y}_t)} \le \frac{\delta_- x^2}{64} + \frac{x}{8} \le \frac{9x}{64} \le \frac{x}{4},$$
since $\delta_- \le 1$ and $x \in (0, 1)$. In particular $1 - \rho^2 - \rho T_\Omega(\hat{y}_t) \ge 1 - \rho^2 - \rho/C_\Omega(\hat{y}_t) \ge 1 - x/4 > 0$, so $z_t \neq 0$ and
$$C_\Omega(v_{t+1}) \ge \left(1 - \frac{x}{4}\right)\left(1 + \frac{x}{2}\right) C_\Omega(v_t) = \left(1 + \frac{x}{8} + \frac{x(1-x)}{8}\right) C_\Omega(v_t) \ge \left(1 + \frac{x}{8}\right) C_\Omega(v_t).$$
(Note that if the algorithm terminates early with $z_t = 0$ for some $t < L$, then by the contrapositive of the induction some earlier step $j \le t$ already satisfied $R(v_j) \ge \lambda - \varepsilon$.) At $t = L$, since $\ln(1 + u) \ge u/2$ for $u \in [0, 1]$ (as $\frac{d}{du}[\ln(1+u) - u/2] = \frac{1-u}{2(1+u)} \ge 0$),
$$1 \ge C_\Omega(v_L) \ge \exp\!\left(\frac{Lx}{16}\right)\sqrt{\delta_-} = \exp\!\left(\frac{L\varepsilon}{32\alpha} - \frac{1}{2}\ln\frac{1}{\delta_-}\right) > 1,$$
a contradiction (using $L > \frac{16\alpha}{\varepsilon}\ln\frac{1}{\delta_-}$). Hence some $t^* < L$ satisfies $\lambda - \varepsilon \le R(v_{t^*}) \le \mu^* \le \lambda$. $\square$

*(Check: setting $\rho_\Omega(k) \le \sqrt{\chi_\Omega / k}$ recovers the exact $\widetilde{O}(M S_0 + \chi_\Omega M \alpha^3 / (\delta_\Omega \varepsilon^3))$ word-RAM scaling of [5, Theorem 2.1], with $k = \lceil 256 \chi_\Omega \alpha^2 / (\delta_\Omega \varepsilon^2) \rceil$.)*

---

### Theorem 1b (Gap-dependent ground-state preparation, exact arithmetic)

Under the finite input model above, suppose $0 < \delta_- \le \delta_\Omega$, $0 < \eta < 1$, and (when $\Omega \neq \mathbb{C}^N$) $0 < \Delta_- \le \Delta$ with $\gamma_- := \Delta_- / (2\alpha) \le \gamma$. If $\Omega = \mathbb{C}^N$ (in particular if $\alpha = 0$), then $\|P_\Omega v_0\|_2^2 = 1 \ge 1 - \eta$ at $t = 0$. Otherwise choose integer $k \ge 1$ such that
$$\rho_\Omega(k) \le \gamma_- \min\!\left(\frac{\sqrt{\delta_-}}{4},\, \frac{\sqrt{\eta}}{3}\right),$$
and set the minimal sufficient iteration budget
$$L = L_{\min}^{(b)} := \left\lceil \frac{8}{\gamma_-}\ln\frac{3}{\sqrt{\delta_-\,\eta}} \right\rceil.$$
Then in exact arithmetic, $v_L$ is well-defined and satisfies $\|P_\Omega v_L\|_2^2 \ge 1 - \eta$ (and hence $E_0 \le \alpha - R(v_L) \le E_0 + 2\alpha\eta$) in $\widetilde{O}(n M (S_0 + k \frac{\alpha}{\Delta_-}\log\frac{1}{\delta_- \eta}))$ word-RAM operations (any $L \ge L_{\min}^{(b)}$ preserves correctness at cost $\widetilde{O}(n M (S_0 + L k))$).

*Proof.* Since $\gamma_- \le \gamma$ and $\delta_- \le \delta_\Omega$, we have $\rho := \rho_\Omega(k) \le \gamma \min(\sqrt{\delta_-}/4, \sqrt{\eta}/3)$ and $\xi_0 := T_\Omega(v_0) = \sqrt{(1 - \delta_\Omega)/\delta_\Omega} \le 1/\sqrt{\delta_-}$. By induction using Lemma 1.3(2), Lemma 1.2(3), and Lemma 1.3(3) (with $\delta = \delta_-$), at each step $t \ge 0$ we have $T_\Omega(y_t) \le (1 - \gamma)T_\Omega(v_t) \le (1 - \gamma)\xi_t \le 1/\sqrt{\delta_-}$, so $1 - \rho^2 - \rho T_\Omega(y_t) \ge 1 - \frac{5}{16}\gamma > 0$; thus $z_t \neq 0$, and since $z \mapsto \frac{z + \sqrt{2}\,\rho}{1 - \rho^2 - \rho z}$ is increasing on $[0, (1 - \rho^2)/\rho)$, we obtain $T_\Omega(v_{t+1}) \le f(T_\Omega(v_t)) \le f(\xi_t) = \xi_{t+1}$. By Lemma 1.3(3) and $L \ge \frac{8}{\gamma_-}\ln\frac{3}{\sqrt{\delta_-\eta}} \ge \frac{8}{\gamma}\ln\frac{3}{\sqrt{\delta_-\eta}}$,
$$T_\Omega(v_L) \le \xi_L \le \xi_\star + \frac{e^{-\gamma L / 8}}{\sqrt{\delta_-}} \le \frac{2\rho}{\gamma} + \frac{\sqrt{\eta}}{3} \le \frac{2\sqrt{\eta}}{3} + \frac{\sqrt{\eta}}{3} = \sqrt{\eta}.$$
Hence $\|P_\Omega v_L\|_2^2 = \frac{1}{1 + T_\Omega(v_L)^2} \ge \frac{1}{1 + \eta} \ge 1 - \eta$. Finally, writing $v_L = au + bu^\perp$ with $b^2 \le \eta$, $\lambda - R(v_L) = b^2(\langle u^\perp, H u^\perp \rangle - E_0) \le 2\|H\|\eta \le 2\alpha\eta$. $\square$

---

### Proposition 1.4 (Finite-precision error control and polynomial bit complexity)

Let $S_{\max} := \max(S_0, k)$, and run Best-Rayleigh-Quotient TPM in fixed-point binary arithmetic with $p$ fractional bits per real/imaginary coordinate (entries stored as $(a + ib)2^{-p}$ with $a, b \in \mathbb{Z}$, magnitudes bounded by $O(\alpha + 1)$), exact integer squared-magnitude comparisons for $\mathsf{T}_k$ (deterministic tie-breaking by basis-state index), Newton/bisection integer square root and division for normalization, and exact (or $\epsilon_{\mathrm{ip}}$-rounded) binary inner product $\widehat{r}_t = \operatorname{Re}\langle \widehat{v}_t, \widehat{y}_t \rangle$. Assume each Pauli coefficient $h_j$ is known to additive error $\le \epsilon_H / M$ (with $\epsilon_H = 0$ for exact dyadic inputs) and the initial stored vector $\widehat{v}_0$ satisfies $\|\widehat{v}_0 - v_0\|_2 \le \epsilon_{\mathrm{nrm}}$ for a unit vector $v_0$ with $\|P_\Omega v_0\|_2^2 \ge \delta_-$.

1. **(Finite-precision Theorem 1a)** Assume $\alpha > 0$, $0 < \varepsilon < 2\alpha$, $\rho_\Omega(k) \le \frac{\sqrt{\delta_-}\,\varepsilon}{64\alpha}$, and set
   $$L = L_{\min}^{(a,\mathrm{fp})} := \left\lceil \frac{64\alpha}{\varepsilon}\ln\frac{1}{\delta_-} \right\rceil + 1, \qquad \epsilon_{\mathrm{mv}} := \min\!\left(\frac{\varepsilon}{16},\; \frac{\varepsilon^2\delta_-}{256\alpha}\right), \qquad \tau_{\mathrm{z}}^{(a)} := \frac{\varepsilon\sqrt{\delta_-}}{4\sqrt{(M+1)S_{\max}}},$$
   with $\epsilon_{\mathrm{nrm}} \le \frac{\epsilon_{\mathrm{mv}}}{6\alpha}$, $\epsilon_H \le \frac{\epsilon_{\mathrm{mv}}}{6}$, $\epsilon_{\mathrm{ip}} \le \frac{\varepsilon}{16}$, and $p = \lceil \max\{\log_2\frac{3\sqrt{2(M+1)S_{\max}}}{\epsilon_{\mathrm{mv}}},\, \log_2\frac{2\sqrt{2k}}{\epsilon_{\mathrm{nrm}}}\}\rceil = O(\log\frac{M S_{\max}\alpha}{\varepsilon\delta_-})$ (computing the normalization square root to relative error $\epsilon_{\mathrm{sqrt}} \le \epsilon_{\mathrm{nrm}}/4$ in $O(\log\frac{\alpha\sqrt{(M+1)S_{\max}}}{\tau_{\mathrm{z}}^{(a)}\epsilon_{\mathrm{nrm}}}) = O(p)$ fractional bits). Stopping early if $\|\widehat{z}_t\|_2 < \tau_{\mathrm{z}}^{(a)}$ (after updating $\mu^* \gets \max(\mu^*, \widehat{r}_t)$), the shifted estimate $\widehat{E}_0 := \alpha - \mu^* + \frac{\varepsilon}{4}$ satisfies $E_0 \le \widehat{E}_0 \le E_0 + \varepsilon$ in total bit complexity
   $$\widetilde{O}\!\left((n + p) M \left(S_0 + k\,\frac{\alpha}{\varepsilon}\log\frac{1}{\delta_-}\right)\right).$$

2. **(Finite-precision Theorem 1b)** Assume $\alpha > 0$, $0 < \Delta_- \le \Delta$, $\gamma_- := \Delta_-/(2\alpha) \le \gamma$, $0 < \eta < 1$, $\rho_\Omega(k) \le \frac{\gamma_-}{2}\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta/2}}{3})$, and set
   $$L = L_{\min}^{(b,\mathrm{fp})} := \left\lceil \frac{8}{\gamma_-}\ln\frac{3}{\sqrt{\delta_-(\eta/2)}} \right\rceil, \qquad \epsilon_{\mathrm{mv}} := \frac{\Delta_-\sqrt{\delta_-}}{512\sqrt{2}}\,\gamma_-^2 \min(\delta_-, \eta), \qquad \tau_{\mathrm{z}}^{(b)} := \frac{\Delta_-\sqrt{\delta_-}}{2\sqrt{(M+1)S_{\max}}},$$
   with $\epsilon_{\mathrm{nrm}} \le \min(\frac{\epsilon_{\mathrm{mv}}}{6\alpha}, \frac{\eta}{8})$, $\epsilon_H \le \frac{\epsilon_{\mathrm{mv}}}{6}$, and $p = O(\log\frac{M S_{\max}\alpha}{\Delta_-\delta_-\eta})$ (same rounding rule and $\epsilon_{\mathrm{sqrt}} \le \epsilon_{\mathrm{nrm}}/4$). Then $\|\widehat{z}_t\|_2 \ge \tau_{\mathrm{z}}^{(b)}$ holds at every step $0 \le t < L$, and the final vector $\widehat{v}_L$ obeys both $\|P_\Omega \widehat{v}_L\|_2^2 \ge 1 - \eta$ and $\|P_\Omega(\widehat{v}_L/\|\widehat{v}_L\|_2)\|_2^2 \ge 1 - \eta$ in total bit complexity
   $$\widetilde{O}\!\left((n + p) M \left(S_0 + k\,\frac{\alpha}{\Delta_-}\log\frac{1}{\delta_-\eta}\right)\right).$$

*Proof.* At step $t$, let $v_t$ be the exact unit normalization of $\widehat{z}_{t-1}$ (and $v_0$ for $t = 0$) with $\|\widehat{v}_t - v_t\|_2 \le \epsilon_{\mathrm{nrm}}$ and support size $s_t \le S_{\max}$. Forming the exact sparse linear combination $\widetilde{y}_t = \widehat{A}\widehat{v}_t$ (at most $(M+1)s_t$ terms, $\widehat{A} = \widehat{\alpha}I - \widehat{H}$) and rounding each complex coordinate to $p$ fractional bits gives $\widehat{y}_t = A v_t + e_t$ with $|\operatorname{supp}(\widehat{y}_t)| \le (M+1)s_t$ and
$$\|e_t\|_2 \le \|\widehat{y}_t - \widetilde{y}_t\|_2 + \|(\widehat{A} - A)\widehat{v}_t\|_2 + \|A(\widehat{v}_t - v_t)\|_2 \le \sqrt{2(M+1)s_t}\,2^{-p} + \epsilon_H(1 + \epsilon_{\mathrm{nrm}}) + 2\alpha\epsilon_{\mathrm{nrm}} \le \epsilon_{\mathrm{mv}},$$
since $\epsilon_{\mathrm{nrm}} \le 1/6$ (as $\epsilon_{\mathrm{mv}} \le \alpha$). Computing $|\widehat{y}_{t,j}|^2$ exactly in integer arithmetic selects $\widehat{z}_t = \mathsf{T}_k(\widehat{y}_t)$ with **zero** extra error, and averaging gives $\|\widehat{z}_t\|_2 \ge \|\widehat{y}_t\|_2 / \sqrt{(M+1)s_t}$. Whenever $\|\widehat{z}_t\|_2 \ge \tau_{\mathrm{z}}$, computing $\widehat{s}^{1/2}$ approximating $\|\widehat{z}_t\|_2$ to relative error $\epsilon_{\mathrm{sqrt}} \le \epsilon_{\mathrm{nrm}}/4$ and rounding each of the $\le k$ entries of $\widehat{z}_t / \widehat{s}^{1/2}$ to precision $\frac{\epsilon_{\mathrm{nrm}}}{2\sqrt{2k}}$ per real/imaginary part yields $\|\widehat{v}_{t+1} - v_{t+1}\|_2 \le \frac{\epsilon_{\mathrm{nrm}}}{2} + \frac{\epsilon_{\mathrm{sqrt}}}{1 - \epsilon_{\mathrm{sqrt}}} \le \epsilon_{\mathrm{nrm}}$, preventing precision growth across iterations.

*(1) Energy estimation.* For every $t$, $|\widehat{r}_t - R(v_t)| \le 2\alpha\epsilon_{\mathrm{nrm}} + (1 + \epsilon_{\mathrm{nrm}})\epsilon_{\mathrm{mv}} + \epsilon_{\mathrm{ip}} \le (\frac{1}{48} + \frac{7}{96} + \frac{1}{16})\varepsilon = \frac{15}{96}\varepsilon < \frac{\varepsilon}{4}$. Set $\varepsilon' := \varepsilon/2$ and $x' := \varepsilon'/(2\alpha) = \varepsilon/(4\alpha) \in (0, 1/2)$. Suppose for contradiction that $R(v_t) < \lambda - \varepsilon'$ for all $t$ executed (up to $L$ or early stop). Then $\lambda > \varepsilon' = \varepsilon/2$. Inductively assume $C_\Omega(v_t) \ge (1 + x'/16)^t \sqrt{\delta_-} \ge \sqrt{\delta_-}$. Setting $q_t := \frac{\epsilon_{\mathrm{mv}}}{\lambda C_\Omega(v_t)} \le \frac{\varepsilon^2\delta_-/(256\alpha)}{(\varepsilon/2)\sqrt{\delta_-}} = \frac{x'\sqrt{\delta_-}}{32} \le \frac{x'}{32}C_\Omega(v_t)$ (and noting $\|A v_t\|_2 \ge \|P_\Omega A v_t\|_2 = \lambda C_\Omega(v_t)$ and $q_t \le 1/64$), we get $\|\widehat{y}_t\|_2 \ge \lambda C_\Omega(v_t)(1 - q_t) > \frac{1}{4}\varepsilon\sqrt{\delta_-}$, so $\|\widehat{z}_t\|_2 \ge \tau_{\mathrm{z}}^{(a)}$ (ruling out early termination!) and
$$C_\Omega(\widehat{y}_t) \ge \frac{C_\Omega(A v_t) - q_t}{1 + q_t} \ge C_\Omega(A v_t) - 2q_t \ge \left(1 + \frac{x'}{2} - \frac{x'}{16}\right)C_\Omega(v_t) = \left(1 + \frac{7x'}{16}\right)C_\Omega(v_t) \ge \left(1 + \frac{3x'}{8}\right)C_\Omega(v_t).$$
Applying Lemma 1.2(2) with $\rho = \rho_\Omega(k) \le \sqrt{\delta_-}\,x'/8$ gives $\rho^2 + \rho/C_\Omega(\widehat{y}_t) \le 9x'/64 \le x'/4$, so
$$C_\Omega(v_{t+1}) \ge \left(1 - \frac{x'}{4}\right)\left(1 + \frac{3x'}{8}\right)C_\Omega(v_t) = \left(1 + \frac{x'}{16} + \frac{x'(2 - 3x')}{32}\right)C_\Omega(v_t) \ge \left(1 + \frac{x'}{16}\right)C_\Omega(v_t)$$
(as $x' \le 1/2$). At $t = L_{\min}^{(a,\mathrm{fp})}$, $C_\Omega(v_L) \ge \exp(L x'/32)\sqrt{\delta_-} = \exp(\frac{L\varepsilon}{128\alpha} - \frac{1}{2}\ln\frac{1}{\delta_-}) > 1$, a contradiction. Thus some executed step achieved $R(v_t) \ge \lambda - \varepsilon/2$, so $\mu^* = \max_t \widehat{r}_t \in [\lambda - 3\varepsilon/4, \lambda + \varepsilon/4]$, i.e., $\widehat{E}_0 = \alpha - \mu^* + \varepsilon/4 \in [E_0, E_0 + \varepsilon]$.

*(2) State preparation.* Adapting the inexact-tangent perturbation trick of Rajakumar et al. [16, Lemma 9], define $q_{\max} := \frac{\sqrt{2}\,\epsilon_{\mathrm{mv}}}{\Delta_-\sqrt{\delta_-}} = \frac{\gamma_-^2}{512}\min(\delta_-, \eta)$ and $\widehat{\rho} := \rho_\Omega(k) + 2\sqrt{q_{\max}}$. Since $2\sqrt{q_{\max}} = \frac{\gamma_-}{8\sqrt{2}}\min(\sqrt{\delta_-}, \sqrt{\eta}) \le \frac{\gamma_-}{2}\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta/2}}{3})$ (as $8\sqrt{2} > 8$ and $8 > 6$), we have $\widehat{\rho} \le \gamma_-\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta/2}}{3}) \le \gamma\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta/2}}{3})$. Let $\widehat{\xi}_0 = T_\Omega(v_0) \le 1/\sqrt{\delta_-}$ and $\widehat{\xi}_{t+1} = \widehat{f}(\widehat{\xi}_t)$ with $\widehat{\rho}$ in Lemma 1.3(3). Whenever $T_\Omega(v_t) \le \widehat{\xi}_t \le 1/\sqrt{\delta_-}$, we have $C_\Omega(v_t) \ge \sqrt{\delta_-/2}$ and $q_t := \frac{\epsilon_{\mathrm{mv}}}{\lambda C_\Omega(v_t)} \le q_{\max} = \frac{(\widehat{\rho}-\rho)^2}{4}$, so $\|\widehat{y}_t\|_2 \ge \Delta_-\sqrt{\delta_-/2}(1 - 1/512) > \frac{1}{2}\Delta_-\sqrt{\delta_-}$, hence $\|\widehat{z}_t\|_2 \ge \tau_{\mathrm{z}}^{(b)}$. Moreover, $T_\Omega(\widehat{y}_t) \le \frac{T_\Omega(Av_t) + q_t}{1 - q_t}$, $1 - \rho^2 + \rho \le 2$, $2q_t \le (\widehat{\rho} - \rho)^2 \le \widehat{\rho}^2 - \rho^2$, and $q_t \le \sqrt{2}(\widehat{\rho} - \rho)$, so Lemma 1.2(3) gives
$$1 - \rho^2 - \rho T_\Omega(\widehat{y}_t) \ge \frac{1 - \widehat{\rho}^2 - \widehat{\rho} T_\Omega(Av_t)}{1 - q_t} > 0, \qquad T_\Omega(v_{t+1}) \le \frac{T_\Omega(Av_t) + \sqrt{2}\widehat{\rho}}{1 - \widehat{\rho}^2 - \widehat{\rho} T_\Omega(Av_t)} \le \widehat{f}(\widehat{\xi}_t) = \widehat{\xi}_{t+1}.$$
At $L = L_{\min}^{(b,\mathrm{fp})}$, Lemma 1.3(3) yields $T_\Omega(v_L) \le \sqrt{\eta/2}$, hence $\|P_\Omega v_L\|_2^2 \ge 1 - \eta/2$. Since $\epsilon_{\mathrm{nrm}} \le \eta/8$, $\|P_\Omega \widehat{v}_L\|_2 \ge \sqrt{1 - \eta/2} - \eta/8$ gives $\|P_\Omega \widehat{v}_L\|_2^2 \ge 1 - \eta/2 - \eta/4 > 1 - \eta$, and $\|P_\Omega(\widehat{v}_L/\|\widehat{v}_L\|_2)\|_2 \ge \frac{\sqrt{1 - \eta/2} - \epsilon_{\mathrm{nrm}}}{1 + \epsilon_{\mathrm{nrm}}} \ge \sqrt{1 - \eta/2} - 2\epsilon_{\mathrm{nrm}}$ gives $\|P_\Omega(\widehat{v}_L/\|\widehat{v}_L\|_2)\|_2^2 \ge 1 - \eta/2 - 4\epsilon_{\mathrm{nrm}} \ge 1 - \eta$.

Finally, each step performs sorting/aggregation of $O(M S_{\max})$ keys of $n$ bits with $O(p)$-bit values plus $O(k\cdot\operatorname{poly}(p))$ bit operations for Newton square root and division, which is $\widetilde{O}((n + p) M S_{\max})$ bit operations per step (note $p$ is polylogarithmic in $M, S_{\max}, \alpha, 1/\varepsilon, 1/\Delta_-, 1/\delta_-, 1/\eta$); step $0$ uses $S_0$ and steps $1 \dots L-1$ use at most $k$. $\square$

*(Verification in `verify.py`: `[2b]` runs exact Python integer fixed-point arithmetic implementing Proposition 1.4 on nontrivial $k < N$ instances satisfying every hypothesis—`Prop 1.4a`: $N=9000, k=8464, p=24\text{ bits}, L=57$, $E_{\mathrm{init}} - E_0 = 1.280 \to \widehat{E}_0 - E_0 = 0.3000 \in [0, 1.2]$; `Prop 1.4b`: $N=600, k=441, p=25\text{ bits}, L=28$, fidelity $= 1.000000 \ge 0.28$, $\|\widehat{v}_L\|_2 - 1 = 3.67\times 10^{-9}$. Separately, `[2]` runs an empirical heavy-tailed demo at $N=256, k=64$ where $\rho(64) = 0.6974 > \sqrt{\delta}\varepsilon/(16\alpha) = 0.00099$—so outside Theorem 1a's conservative sufficient condition—reaching $\varepsilon = 0.05$ at $t = 8$ vs. $L_{\min}^{(a)} = 585$.)*

---

## 3. Sufficient-Width Separations and Partial SKQD Dequantization

### Corollary 2.1 (Weak-$\ell_p$ ground states: exponential separation between sufficient truncation widths)

Suppose every unit vector $u \in \Omega$ obeys the power-law decay $|u_{(j)}| \le C j^{-1/p}$ for all $j = 1, \dots, 2^n$, where $C > 0$ and $0 < p < 2$ are fixed constants. Then $\rho_\Omega(k) \le \rho_*$ holds for a **sufficient** truncation width $k$ completely independent of $n$ (and $N = 2^n$):
- **$0 < p < 1$:** $\rho_\Omega(k) \le C \zeta(1/p)\, k^{-1/2}$, so $k = \lceil C^2 \zeta(1/p)^2 \rho_*^{-2} \rceil$.
- **$p = 1$:** $\rho_\Omega(k) \le C(2 + \ln k)\, k^{-1/2}$, so $k = \widetilde{O}(C^2 \rho_*^{-2})$ (eliminating the $(\ln N)^2 = \Theta(n^2)$ factor in the $\ell_1$ sufficient width of [5]).
- **$1 < p < 2$:**
  $$\rho_\Omega(k) \le C\left(\frac{p}{p-1} + \sqrt{\frac{p}{2-p}}\right) k^{-\frac{2-p}{2p}}, \qquad k = \left\lceil \left[\frac{C}{\rho_*}\left(\frac{p}{p-1} + \sqrt{\frac{p}{2-p}}\right)\right]^{\frac{2p}{2-p}} \right\rceil.$$

*Proof.* For $0 < p < 1$, $\|u\|_1 \le C \sum_{j=1}^\infty j^{-1/p} = C\zeta(1/p)$, and invoke Lemma 1.1(2). For $1 \le p < 2$, invoke Lemma 1.1(3) at $s = \min(k, N)$:
$$\|u_{S_s(u)}\|_1 \le C\sum_{j=1}^k j^{-1/p} \le C\left(1 + \int_1^k x^{-1/p}\,dx\right) = \begin{cases} C(1 + \ln k), & p = 1, \\ C\left(\frac{p}{p-1}k^{1-1/p} - \frac{1}{p-1}\right) \le C\frac{p}{p-1}k^{1-1/p}, & 1 < p < 2, \end{cases}$$
and
$$\sigma_s(u)_2^2 \le C^2 \sum_{j=k+1}^\infty j^{-2/p} \le C^2 \int_k^\infty x^{-2/p}\,dx = \frac{C^2 p}{2 - p}\, k^{1 - 2/p}.$$
Taking square roots, dividing $\|u_{S_s(u)}\|_1$ by $\sqrt{k}$, and adding yields both bounds. $\square$

**Certified separation between sufficient truncation widths vs. [5].** For the normalized power-law state $u_j = c_n j^{-2/3}$ ($j = 1, \dots, 2^n$, $p = 3/2$, $C = 1$ since $\sum_{j=1}^N j^{-4/3} \ge 1$ for $N \ge 1$), $\|u\|_0 = 2^n$ and $\|u\|_1^2 = \Theta(2^{2n/3})$ grows exponentially in $n$. Using exact integral bounds verified in `flint.arb` with outward `Decimal` rounding (`ROUND_FLOOR`/`ROUND_CEILING`) at $\rho_* = 10^{-2}$:
- Dimension-free sufficient weak-$\ell_{3/2}$ width: $k_{\mathrm{w}\ell_{3/2}} = 11{,}227{,}844{,}616{,}523{,}163$ (independent of $n$); for $p = 1$, $k_{\mathrm{w}\ell_1} = 2{,}842{,}684$.
- Comparison at equal $\rho_* = 10^{-2}$ against the sufficient $\ell_1$ relaxation width $k_{\ell_1}(\rho_*) = \|u\|_1^2 / \rho_*^2$ (Lemma 1.1(2)) and directly against [5, Theorem 2.1]'s sufficient width $k_{\mathrm{est}} = 64\chi_\Omega\alpha^2 / (\delta_\Omega\varepsilon^2) = \|u\|_1^2 / (4\rho_*^2)$ at $\rho_* = \sqrt{\delta_\Omega}\,\varepsilon / (16\alpha)$ ($4\times$ smaller):

| $n$ ($N = 2^n$) | $\|u\|_1^2$ certified interval | $k_{\ell_1}$ lower bound | $k_{\ell_1} / k_{\mathrm{w}\ell_{3/2}}$ lower bound | $k_{\mathrm{est}}$ ([5, Thm 2.1]) lower bound | $k_{\mathrm{est}} / k_{\mathrm{w}\ell_{3/2}}$ lower bound |
|---:|---|---|---|---|---:|
| $16$ | $[3544.1,\; 4836.6]$ | $\ge 3.5441\times 10^{7}$ | $\ge 3.1565\times 10^{-9}$ | $\ge 8.8603\times 10^{6}$ | $\ge 7.8914\times 10^{-10}$ |
| $32$ | $[5.9404\times 10^{6},\; 7.9252\times 10^{6}]$ | $\ge 5.9404\times 10^{10}$ | $\ge 5.2908\times 10^{-6}$ | $\ge 1.4851\times 10^{10}$ | $\ge 1.3227\times 10^{-6}$ |
| $64$ | $[1.5708\times 10^{13},\; 2.0945\times 10^{13}]$ | $\ge 1.5708\times 10^{17}$ | $\ge 13.99$ | $\ge 3.9270\times 10^{16}$ | $\ge 3.4976$ |
| $128$ | $[1.0966\times 10^{26},\; 1.4623\times 10^{26}]$ | $\ge 1.0966\times 10^{30}$ | $\ge 9.7674\times 10^{13}$ | $\ge 2.7416\times 10^{29}$ | $\ge 2.4418\times 10^{13}$ |

*(Scope remark: this comparison separates the **sufficient truncation-width guarantees** $k_{\mathrm{w}\ell_{3/2}}$ vs. $k_{\ell_1}$ and $k_{\mathrm{est}}$; it does **not** prove a lower bound on the actual minimum truncation width needed by TPM on $u$ itself, since TPM runs the same iteration regardless of which certificate bounds $\rho_\Omega(k)$.)*

Moreover, the exponent $\frac{2p}{2-p}$ in $1/\rho_*$ is optimal for certifying $\rho_\Omega(k) \le \rho_*$ uniformly over the weak-$\ell_p$ class: for $u_j = c_n j^{-1/p}$ ($1 < p < 2$) and $2k \le N$, $\sigma_k(u)_2^2 \ge c_n^2 \sum_{j=k+1}^{2k} j^{-2/p} \ge c_n^2 2^{-2/p} k^{1 - 2/p}$, so by Lemma 1.1(4), $\rho(k) = \Omega(k^{-(2-p)/(2p)})$ (again a bound on $\rho(k)$, not a lower bound on TPM runtime).

---

### Corollary 2.2 (Extensive weakly correlated product states: super-polynomial separation between sufficient truncation widths)

For fixed $c > 0$ and integer $m > c$, consider the $m$-qubit product state
$$|\Psi_m\rangle = \left(\sqrt{1 - \frac{c}{m}}\,|0\rangle + \sqrt{\frac{c}{m}}\,|1\rangle\right)^{\otimes m},$$
which is the unique ground state of the decoupled 1-local Hamiltonian $H_m = \sum_{j=1}^m (I - |\phi_j\rangle\langle\phi_j|)$ with gap $\Delta = 1$, $\alpha = \Theta(m)$, and guiding-state overlap $\delta = |\langle 0^{\otimes m} | \Psi_m \rangle|^2 = (1 - c/m)^m \to e^{-c} = \Omega(1)$. Then:
1. $\|\Psi_m\|_1^2 = (\sqrt{1 - c/m} + \sqrt{c/m})^{2m} = \exp(2\sqrt{cm} - 2c + O(m^{-1/2})) = e^{\Theta(\sqrt{m})}$ (since $(\sqrt{1-\epsilon} + \sqrt{\epsilon})^2 = 1 + 2\sqrt{\epsilon} - \epsilon^{3/2} + O(\epsilon^{5/2})$ and $\ln(1 + v) = v - v^2/2 + O(v^3)$ give $2\sqrt{\epsilon} - 2\epsilon + O(\epsilon^{3/2})$).
2. For any $\tau \in (0, 1)$, letting $r \ge c$ satisfy $(ec/r)^r \le \tau^2$ and setting $s = \sum_{j=0}^r \binom{m}{j} \le (em/r)^r$, we have $\sigma_s(\Psi_m)_2 \le \tau$. Hence at $\rho_* = 1/(64 m)$ and $\tau = \rho_*/2 = 1/(128 m)$, choosing $r = O(\frac{\log m}{\log\log m})$ achieves $\rho_{\Psi_m}(k_{\mathrm{eff}}) \le \rho_*$ with **sufficient** truncation width
   $$k_{\mathrm{eff}} = \left\lceil \frac{4s}{\rho_*^2} \right\rceil \le (128 m)^2 \left(\frac{em}{r}\right)^r = m^{O(\log m / \log\log m)} \ll e^{\Theta(\sqrt{m})}.$$

*Proof.* The Hamming weight $W$ of a computational-basis sample from $|\Psi_m\rangle$ is $\mathrm{Binomial}(m, c/m)$, so for any $t > 0$, $\mathbb{E}[e^{tW}] = (1 + \frac{c}{m}(e^t - 1))^m \le \exp(c(e^t - 1))$. Setting $e^t = r/c$ ($r > c$) gives $\Pr[W > r] \le e^{-tr + c(r/c - 1)} = e^{-c}(ec/r)^r \le (ec/r)^r$. The standard bound $\sum_{j=0}^r \binom{m}{j} \le (em/r)^r$ for $1 \le r \le m$ follows from $(\frac{r}{m})^r \sum_{j=0}^r \binom{m}{j} \le \sum_{j=0}^r \binom{m}{j}(\frac{r}{m})^j \le (1 + \frac{r}{m})^m \le e^r$. Applying Lemma 1.1(3) with $\tau = \rho_*/2$ and $\sqrt{s/k} \le \rho_*/2$ completes the proof. $\square$

Certified `flint.arb` bounds comparing the $\ell_1$ sufficient-width parameter $\|\Psi_m\|_1^2$ (note [5, Theorem 2.1] uses $k_{\mathrm{est}} = \|\Psi_m\|_1^2 / (4\rho_*^2) = 1024 m^2 \|\Psi_m\|_1^2$) against $k_{\mathrm{eff}}$ ($c = 1$, $\rho_* = 1/(64 m)$):

| $m$ | $r$ | $\log_{10}(\|\Psi_m\|_1^2)$ lower bound | $\log_{10}(k_{\mathrm{eff}})$ upper bound | $k_{\mathrm{eff}} < \|\Psi_m\|_1^2$? |
|---:|---:|---:|---:|:---:|
| $10^2$ | $13$ | $\ge 7.8818$ | $\le 25.379$ | No |
| $10^3$ | $15$ | $\ge 26.62$ | $\le 44.088$ | No |
| $10^4$ | $16$ | $\ge 85.997$ | $\le 63.898$ | **Yes** |
| $10^6$ | $20$ | $\ge 867.72$ | $\le 118.88$ | **Yes** |

*(Scope remark: $H_m$ is a decoupled 1-local sum solvable classically in $O(m)$ time, and this separation compares **sufficient truncation-width bounds** only—it does not claim that actual TPM execution on $H_m$ requires width $e^{\Theta(\sqrt{m})}$. It illustrates why the global-$\ell_1$ sufficient width fails to stay polynomial even for a weakly correlated product state with $\delta = \Omega(1)$ and $\Delta = 1$.)*

---

### Corollary 2.3 (Normalized-projection bound after Ahn [15] and partial dequantization of SKQD)

1. **(Normalized-projection energy bound; credited to Ahn [15, Theorem A.2 and Eqs. (A2)–(A3)])** Let $|\phi_0\rangle$ be any normalized ground state of a Hermitian operator $H \in \mathbb{C}^{N \times N}$ with energy $E_0$ and maximum eigenvalue $\lambda_{\max}(H)$. For any subset $S \subseteq [N]$ with $\alpha_S := \|\Pi_S \phi_0\|_2^2 \in (0, 1]$ and $\tau^2 := 1 - \alpha_S$, the normalized projection $|\widetilde{\phi}_S\rangle := \Pi_S \phi_0 / \sqrt{\alpha_S}$ obeys
   $$0 \le \langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0 = \frac{\langle (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} | (H - E_0) | (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} \rangle}{\alpha_S} \le \bigl(\lambda_{\max}(H) - E_0\bigr)\tau^2 \le 2\|H\|(1 - \alpha_S).$$
   The first inequality $E(S) - E_0 \le \langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0 \le (\lambda_{\max}(H) - E_0)(1 - \alpha_S)$ (with $E_{\max}$ taken over the relevant symmetry sector and $w(S) = 1 - \alpha_S$) is due to **Ahn [15, Appendix A, Theorem A.2 and Eqs. (A2)–(A3)]**, who also notes that dropping the ground-state component of $(I - \Pi_S)\phi_0$ avoids a spurious $1/(1 - w)$ factor. Independently, the contemporaneous **Rajakumar et al. [16, Lemma 24 and Corollary 25]** recover $E_S - E_0 \le W R_S$ for exact ground-state witnesses ($\varepsilon_K = 0$) with a rank-1 equality witness and extend it to low-energy Krylov witnesses ($\varepsilon_K > 0$). Our addition here is the explicit comparison to Yu et al.'s [4, Lemma `lem:conc-error-bound`] $2\sqrt{2}\|H\|(1 - \sqrt{\alpha_S})^{1/2}$ bound (from [8, App. B.1]) via $2\|H\|(1 - \alpha_S)$, together with the shifted rank-2 equality witness for the latter: equality holds for every $\tau \in (0, 1)$ in $(\lambda_{\max}(H) - E_0)(1 - \alpha_S)$ on the rank-1 operator $H = \Lambda |\phi_1\rangle\langle\phi_1|$ with $|\phi_0\rangle = \sqrt{1 - \tau^2}|0\rangle + \tau|1\rangle$, $|\phi_1\rangle = \tau|0\rangle - \sqrt{1 - \tau^2}|1\rangle$, $S = \{0\}$, and in $2\|H\|(1 - \alpha_S)$ on the shifted rank-2 operator $H = \Lambda(|\phi_1\rangle\langle\phi_1| - |\phi_0\rangle\langle\phi_0|)$ (which satisfies $\|H\| = \Lambda$ and $\lambda_{\max}(H) - E_0 = 2\Lambda$).
2. **(Sufficient dequantization regime for SKQD)** Under the finite input model of Section 1 (given $s$, $\delta_- \le \delta_\Omega$, $\varepsilon$, and for state preparation $\Delta_- \le \Delta$, $\gamma_- = \Delta_-/(2\alpha)$, $\eta$), suppose $\Omega = \operatorname{span}\{\psi\}$ satisfies Yu et al.'s [4] $(\alpha_s, \beta_s)$-sparsity with tail $\tau := \sqrt{1 - \alpha_s}$ and $0 < \varepsilon < 2\alpha$.
   - *Exact arithmetic:* If $\tau \le \frac{\sqrt{\delta_-}\,\varepsilon}{32\alpha}$, setting $k = \lceil 1024\, s \alpha^2 / (\delta_- \varepsilon^2) \rceil$ and $L = L_{\min}^{(a)} = \lceil \frac{16\alpha}{\varepsilon}\ln\frac{1}{\delta_-}\rceil + 1$ gives $\rho_\Omega(k) \le \sqrt{s/k} + \tau \le \frac{\sqrt{\delta_-}\,\varepsilon}{16\alpha}$, so Theorem 1a deterministically estimates $E_0$ to additive error $\varepsilon$ in $\widetilde{O}(n M (S_0 + s \alpha^3 / (\delta_- \varepsilon^3)))$ word-RAM operations—requiring neither $\Delta$, nor $\beta_s$, nor bounded $\|\psi\|_1^2$ or $\|\psi\|_0$.
   - *Finite-precision bit complexity:* By Proposition 1.4(1), if $\tau \le \frac{\sqrt{\delta_-}\,\varepsilon}{128\alpha}$, setting $k = \lceil 16384\, s \alpha^2 / (\delta_- \varepsilon^2) \rceil$ and $L = L_{\min}^{(a,\mathrm{fp})} = \lceil \frac{64\alpha}{\varepsilon}\ln\frac{1}{\delta_-}\rceil + 1$ achieves $E_0 \le \widehat{E}_0 \le E_0 + \varepsilon$ in $\widetilde{O}((n + p_a) M (S_0 + s \alpha^3 / (\delta_- \varepsilon^3)))$ bit operations with $p_a = O(\log\frac{M S_{\max}\alpha}{\varepsilon\delta_-})$.
   - *Gap-dependent state preparation:* If $\tau \le \frac{\gamma_-}{2}\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta}}{3})$, setting $k = \lceil 4 s \gamma_-^{-2}\max(16/\delta_-, 9/\eta) \rceil$ and $L = L_{\min}^{(b)}$ achieves $\|P_\Omega v_L\|_2^2 \ge 1 - \eta$ in exact arithmetic in $\widetilde{O}(n M (S_0 + s \alpha^3 \Delta_-^{-3}\max(\delta_-^{-1}, \eta^{-1})))$ operations; in finite precision (Proposition 1.4(2)), requiring $\tau \le \frac{\gamma_-}{4}\min(\frac{\sqrt{\delta_-}}{4}, \frac{\sqrt{\eta/2}}{3})$ with $k = \lceil 16 s \gamma_-^{-2}\max(16/\delta_-, 18/\eta) \rceil$ and $L = L_{\min}^{(b,\mathrm{fp})}$ achieves $\|P_\Omega \widehat{v}_L\|_2^2 \ge 1 - \eta$ in $\widetilde{O}((n + p_b) M (S_0 + s \alpha^3 \Delta_-^{-3}\max(\delta_-^{-1}, \eta^{-1})))$ bit operations.

   *(Comparison with Rajakumar et al. [16, Theorem 8]: in the gap-independent case, Rajakumar et al. improve the sufficient $\varepsilon$-dependence from linear $\tau = O(\sqrt{\delta_\Omega}\,\varepsilon/\alpha)$ here to the **squared-tail** condition $\tau_s(\psi)^2 \le \delta_\Omega\,\varepsilon/(8\Lambda)$, i.e., $\tau_s(\psi) = O(\sqrt{\delta_\Omega\,\varepsilon/\Lambda})$, with finite-precision runtime in [16, Theorem 15]; see Section 4.3.)*

*Proof of (1) (reproduced for completeness following Ahn [15, Theorem A.2 and Eqs. (A2)–(A3)]).* Set $M := H - E_0 \succeq 0$. Since $M\phi_0 = 0$ and $\phi_S = \phi_0 - \phi_{S^c}$, we have $\langle \phi_S | M | \phi_S \rangle = \langle \phi_{S^c} | M | \phi_{S^c} \rangle = \langle (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} | M | (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} \rangle$. Since $\langle \phi_0, \phi_{S^c} \rangle = \|\phi_{S^c}\|_2^2 = \tau^2$,
$$\|(I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c}\|_2^2 = \tau^2 - \tau^4 = \tau^2(1 - \tau^2) = \alpha_S \tau^2.$$
Applying $\|M\| = \lambda_{\max}(H) - E_0 \le 2\|H\|$ and dividing by $\alpha_S$ yields (1) (and direct substitution into the rank-1 and shifted rank-2 witnesses verifies equality for every $\tau \in (0, 1)$, checked numerically in `verify.py` `[5]`). (2) follows directly from Lemma 1.1(3), Theorems 1a–1b, and Proposition 1.4. $\square$

Certified `flint.arb` comparison of upper bounds on $(\langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0)/\|H\|$:

| $\tau$ | Ours ($2\tau^2$) | Yu et al. [4] ($2\sqrt{2}(1 - \sqrt{1 - \tau^2})^{1/2}$) | Improvement ratio |
|---:|---|---|---:|
| $0.5$ | $[0.5, 0.5]$ | $[1.0352, 1.0353]$ | $\ge 2.0705\times$ |
| $0.1$ | $[0.019999, 0.020001]$ | $[0.20025, 0.20026]$ | $\ge 10.012\times$ |
| $0.01$ | $[1.9999\times 10^{-4}, 2.0001\times 10^{-4}]$ | $[0.02, 0.020001]$ | $\ge 100\times$ |
| $0.001$ | $[1.9999\times 10^{-6}, 2.0001\times 10^{-6}]$ | $[0.002, 0.0020001]$ | $\ge 1000\times$ |

---

## 4. Sufficient Regime, Specific Obstructions, and Comparison with Rajakumar et al. [16]

Corollary 2.3(2) establishes a **sufficient** classical-dequantization regime $\tau \le \frac{\sqrt{\delta_-}\,\varepsilon}{32\alpha}$ (exact arithmetic; $\frac{\sqrt{\delta_-}\,\varepsilon}{128\alpha}$ in finite precision), which the contemporaneous **Rajakumar et al. [16, Theorem 8]** strengthen in accuracy dependence to the squared-tail condition $\tau_s(\psi)^2 \le \frac{\delta_\Omega\,\varepsilon}{8\Lambda}$ (i.e., $\tau_s(\psi) \le \sqrt{\delta_\Omega\,\varepsilon/(8\Lambda)}$). This remains separated from SKQD's hypothesis $\tau \le \frac{\varepsilon}{c\alpha}$ [4] (and [16, Corollary 18]'s $\tau_s(\psi)^2 \le \varepsilon/4$ on normalized $H$) by both the overlap factor $\sqrt{\delta_\Omega}$ and the accuracy scaling. Below, Theorems 3a and 3b provide **specific obstructions** showing that $\sqrt{\delta_\Omega}$ cannot be dropped in full generality (for single-step TPM and, assuming Integer Factorization $\notin \mathsf{BPP}$, for general 5-local $(\alpha_1, \beta_1)$-sparse GLHP); because Theorems 3a–3b leave the accuracy dependence **unmatched** (and [16, Theorem 8] strictly improves our $\varepsilon$-scaling), these results delineate a sufficient regime and specific obstructions rather than a sharp boundary.

### Theorem 3a (Single-step TPM failure threshold at $\tau > \tau_{\mathrm{crit}}$)

Let $\lambda > 2\Delta > 0$, $\delta \in (0, 1)$, and integer $k \ge 1$. Define
$$\tau_{\mathrm{crit}}(\delta, \Delta, \lambda) := \frac{\sqrt{\delta}\,\lambda}{\sqrt{(\lambda - \Delta)^2 + \delta\Delta(2\lambda - \Delta)}} < \sqrt{\delta}\,\frac{\lambda}{\lambda - \Delta}.$$
For any $\tau \in (\tau_{\mathrm{crit}}, 1)$, any integer $r > \frac{k\lambda^2\delta}{\tau^2(\lambda - \Delta)^2(1 - c_0^2 - r c_w^2)}$ with $r \ge \frac{\tau^2}{1 - \tau^2}$ (ensuring sorted-amplitude dominance $\sqrt{1 - \tau^2} \ge \tau/\sqrt{r}$ required by [4, Definition 1]; $c_0, c_w$ below), and any dimension $N \ge 1 + k + r$, there exist a Hermitian operator $H = \Delta(I - |\psi\rangle\langle\psi|) \in \mathbb{C}^{N \times N}$ (unique ground state $|\psi\rangle$ with $E_0 = 0$, gap $\Delta$, shifted $A = \lambda I - H$, and $(1 - \tau^2, 1 - \tau^2)$-sparsity at $s = 1$) and a unit vector $v_{\mathrm{in}} \in \mathbb{C}^N$ with $|\langle \psi | v_{\mathrm{in}} \rangle|^2 = \delta$ such that after **one** step of TPM, $\langle \psi | v_1 \rangle = 0$ exactly, and for all $t \ge 1$, $v_t = v_1$ with $\langle v_t | H | v_t \rangle = \Delta = E_1$.

*Proof.* Define
$$|\psi\rangle := \sqrt{1 - \tau^2}\,|0\rangle + \frac{\tau}{\sqrt{r}}\sum_{j=k+1}^{k+r} |j\rangle, \qquad v_{\mathrm{in}} := c_0|0\rangle + c_d\sum_{j=1}^k |j\rangle + c_w\sum_{j=k+1}^{k+r} |j\rangle,$$
where
$$c_0 := -\frac{\Delta\sqrt{\delta}\sqrt{1 - \tau^2}}{\lambda - \Delta}, \qquad c_w := \frac{\sqrt{\delta}(\lambda - \Delta\tau^2)}{\tau\sqrt{r}(\lambda - \Delta)}, \qquad c_d := \sqrt{\frac{1 - c_0^2 - r c_w^2}{k}}.$$
Direct expansion yields the exact cancellation
$$c_0^2 + r c_w^2 = \frac{\delta}{\tau^2(\lambda - \Delta)^2}\bigl[\Delta^2\tau^2(1 - \tau^2) + (\lambda - \Delta\tau^2)^2\bigr] = \frac{\delta\bigl(\lambda^2 - \Delta(2\lambda - \Delta)\tau^2\bigr)}{\tau^2(\lambda - \Delta)^2}.$$
Hence $1 - c_0^2 - r c_w^2 > 0 \iff \tau^2\bigl((\lambda - \Delta)^2 + \delta\Delta(2\lambda - \Delta)\bigr) > \delta\lambda^2 \iff \tau > \tau_{\mathrm{crit}}$, so $c_d > 0$ is real and $\|v_{\mathrm{in}}\|_2 = 1$. The overlap is
$$\langle \psi | v_{\mathrm{in}} \rangle = \sqrt{1 - \tau^2}\,c_0 + \tau\sqrt{r}\,c_w = \frac{\sqrt{\delta}\bigl(-\Delta(1 - \tau^2) + \lambda - \Delta\tau^2\bigr)}{\lambda - \Delta} = \sqrt{\delta}.$$
Applying $A = (\lambda - \Delta)I + \Delta|\psi\rangle\langle\psi|$ to $v_{\mathrm{in}}$ gives $y_0 = A v_{\mathrm{in}}$ with entries:
- $(y_0)_0 = (\lambda - \Delta)c_0 + \Delta\sqrt{\delta}\sqrt{1 - \tau^2} = 0$;
- $(y_0)_j = y_d := (\lambda - \Delta)c_d$ for $j \in \{1, \dots, k\}$;
- $(y_0)_j = y_w := (\lambda - \Delta)c_w + \Delta\sqrt{\delta}\frac{\tau}{\sqrt{r}} = \frac{\lambda\sqrt{\delta}}{\tau\sqrt{r}}$ for $j \in \{k+1, \dots, k+r\}$;
- $(y_0)_j = 0$ otherwise.

The chosen condition on $r$ is equivalent to $y_d > y_w$ strictly. Thus $\mathsf{T}_k(y_0)$ selects precisely $\{1, \dots, k\}$, giving $v_1 = \frac{1}{\sqrt{k}}\sum_{j=1}^k |j\rangle$. Clearly $\langle \psi | v_1 \rangle = 0$, $A v_1 = (\lambda - \Delta) v_1$, $\|v_1\|_0 = k$, so $v_t = v_1$ and $\langle v_t | H | v_t \rangle = \Delta = E_1$ for all $t \ge 1$. $\square$

*(Concrete exact instance verified in `Fraction` and `flint.arb`: $\lambda = 10, \Delta = 1, \delta = 1/100, k = 4, \tau = 1/5 > \tau_{\mathrm{crit}} \in [0.110981, 0.110982]$, $r_{\min} \in [1.77967, 1.77968]$, $r = 2 \ge \tau^2/(1 - \tau^2) = 1/24$, $\dim = 7$, exact $y_d^2 = 14.0475 > y_w^2 = 12.5$, $\langle \psi | v_1 \rangle = 0$. Scope caveat: $H$ is non-local, $v_{\mathrm{in}}$ has support $1 + k + r$, and $\lambda, \Delta$ are held fixed with no $\varepsilon$-scaling; Theorem 3a is a specific single-step TPM obstruction at $\tau = \Theta(\sqrt{\delta})$ rather than a matching boundary in $\varepsilon$.)*

---

### Theorem 3b (Factoring-hardness of the general $(\alpha_1, \beta_1)$-sparse SKQD regime)

Fix any constant $c \ge 1$. Suppose there exists a classical randomized polynomial-time algorithm that, given a $5$-local Hermitian Pauli sum $H = \sum_{j=1}^M h_j P_j$ on $m$ qubits ($M, \alpha = \operatorname{poly}(m)$), a computational-basis guiding state $v_{\mathrm{in}} = |0^m\rangle$ with overlap $\delta = |\langle v_{\mathrm{in}} | \psi \rangle|^2 \ge 1/\operatorname{poly}(m)$, a spectral gap lower bound $\Delta \ge 1/\operatorname{poly}(m)$, and a precision parameter $\varepsilon \ge 1/\operatorname{poly}(m)$—under the promise that the unique ground state $|\psi\rangle$ is $(\alpha_1, \beta_1)$-sparse with $s = 1$, $\alpha_1 = \beta_1 \ge 1 - 3\tau^2 \ge 1/2$, and Yu et al.'s [4] SKQD error bound $\sqrt{8}\|H\|(1 - \sqrt{\alpha_1})^{1/2} < \varepsilon / (2c)$—outputs $\widehat{E}_0$ satisfying $|\widehat{E}_0 - E_0| \le \varepsilon$ with probability at least $2/3$. Then **Integer Factorization** (for odd semiprimes $N = pq$ with distinct primes $p < q$) is in $\mathsf{BPP}$.

*(Meanwhile, SKQD [4, Theorem 1] solves every instance produced by the reduction below in $\operatorname{poly}(m)$ quantum/classical time and shots.)*

*Proof.* Let $N = pq$ be an odd semiprime with $p < q$ primes and $N < 2^{2n}$.

**Step 1 (Uncomputed Shor circuit and unique classical witness).** Let $C_N$ be a uniform $O(n^2)$-gate Boolean circuit (using 2-input gates) that takes two $2n$-bit unsigned integers $(x, y)$, stores all $g_1 = O(n^2)$ intermediate gate wires in $w$, checks $2 \le x < y$ (ripple-borrow comparator and OR-tree) and $x \cdot y = N$ (binary multiplier). Because $N = pq$ is a semiprime, $(x, y, w) = (p, q, w^*(p, q))$ is the **unique** assignment satisfying every local gate constraint together with $2 \le x < y$ and output $N$.

By Shor's algorithm [11] (amplified by $O(n)$ parallel trials and coherent selection of the first valid factor pair), there is a uniform quantum circuit $U_0$ on $m_0 = \operatorname{poly}(n)$ qubits such that $\|\Pi_{p,q} U_0 |0^{m_0}\rangle\|_2^2 = 1 - \eta_0$ with $\eta_0 \le 2^{-4n}$. Using Bennett's uncomputation principle [12], define a uniform circuit $U_N := (U_0^\dagger \otimes I_{m_1}) W_{\mathrm{copy}} (U_0 \otimes I_{m_1})$ on $m_{\mathrm{sys}} = m_0 + m_1$ qubits ($m_1 = 4n + g_1$), where $W_{\mathrm{copy}}$ CNOT-copies the candidate factor register of $R_{\mathrm{work}}$ into $(R_x, R_y) \subset R_{\mathrm{out}}$ and computes $w^*(x, y)$ into $R_w \subset R_{\mathrm{out}}$. Setting $|z^*\rangle := |0^{m_0}, p, q, w^*(p, q)\rangle$, every basis state with $(x, y) \neq (p, q)$ is mapped to an $R_{\mathrm{out}}$ register orthogonal to $|p, q, w^*(p, q)\rangle$, so
$$\langle z^* | U_N | 0^{m_{\mathrm{sys}}} \rangle = \langle U_0 0^{m_0} | \Pi_{p,q} U_0 0^{m_0} \rangle = 1 - \eta_0 \ge 1 - 2^{-4n}.$$
Decompose $U_N = U_T \cdots U_1$ into $T = \operatorname{poly}(n)$ elementary 2-qubit gates ($T \ge 2$) over a finite universal gate set (or with $O(n)$-bit phase precision, ensuring all Pauli coefficients of $H_{N,k}$ have $\operatorname{poly}(n)$ bit length while keeping $\eta_0 \le 2^{-4n}$).

**Step 2 (Input-check-free biased-clock $5$-local Hamiltonian).** Introduce a $T$-qubit unary clock register with valid states $|t\rangle := |1^t 0^{T-t}\rangle$ ($t = 0, \dots, T$; total qubits $m = T + m_{\mathrm{sys}}$). Let $G = O(n^2)$ be the number of local constraints in $C_N$, set $\alpha_{\mathrm{ub}} := 6T + 4G + m_0$, and set
$$\tau := \frac{1}{8192\, c\, T^2 \alpha_{\mathrm{ub}}}, \qquad w_T := \frac{\sqrt{T}}{\tau}, \qquad \gamma_{\mathrm{bit}} := \frac{1}{36 T^2}, \qquad \varepsilon := \frac{1}{400 T^2}.$$
Define $H_0 := H_{\mathrm{clock}} + H_{\mathrm{prop}} + H_{\mathrm{ver}} + H_{\mathrm{anc}}$, where:
- $H_{\mathrm{clock}} := \sum_{t=1}^{T-1} |01\rangle\langle 01|_{t, t+1}$ (2-local, PSD, kernel $\mathcal{C}_{\mathrm{valid}} = \operatorname{span}\{|t\rangle\}_{t=0}^T$, eigenvalue $\ge 1$ on $\mathcal{C}_{\mathrm{valid}}^\perp$).
- $H_{\mathrm{prop}} := \sum_{t=1}^T H_{\mathrm{prop}, t}$, where each $H_{\mathrm{prop}, t}$ implements $\frac{1}{2}(|t-1\rangle\langle t-1| + |t\rangle\langle t| - |t\rangle\langle t-1|\otimes U_t - |t-1\rangle\langle t|\otimes U_t^\dagger)$ for $t < T$ and $p_T|T-1\rangle\langle T-1| + q_T|T\rangle\langle T| - r_T(|T\rangle\langle T-1|\otimes U_T + |T-1\rangle\langle T|\otimes U_T^\dagger)$ for $t = T$, with $p_T = \frac{w_T^2}{1+w_T^2}$, $q_T = \frac{1}{1+w_T^2}$, $r_T = \frac{w_T}{1+w_T^2}$. On the unary clock, interior terms ($2 \le t \le T-1$) project clock qubits $(t-1, t, t+1)$ onto $\{100, 110\}$ (5-local overall); boundary terms $t = 1$ and $t = T$ check $(1, 2) \in \{00, 10\}$ and $(T-1, T) \in \{10, 11\}$ (4-local). Every $H_{\mathrm{prop}, t}$ is PSD and commutes with $H_{\mathrm{clock}}$ because flipping bit $t$ inside any of these patterns neither creates nor destroys a `01` substring.
- $H_{\mathrm{ver}}$ is the sum of $G$ diagonal PSD projectors (each at most $3$-local on the system register, hence at most $4$-local overall when tensored with $|1\rangle\langle 1|_{\mathrm{clock}_T}$) enforcing every gate of $C_N$, $2 \le x < y$, and output $N$; and $H_{\mathrm{anc}} := \sum_{j=1}^{m_0} |1\rangle\langle 1|_{\mathrm{clock}_T} \otimes |1\rangle\langle 1|_{R_{\mathrm{work}, j}}$ (2-local, diagonal, PSD). On $\mathcal{C}_{\mathrm{valid}}$ at $t = T$, $(H_{\mathrm{ver}} + H_{\mathrm{anc}})|T, z\rangle = d_z |T, z\rangle$ with $d_{z^*} = 0$ and integer $d_z \ge 1$ for all $z \neq z^*$.

Finally, for any bit index $k \in \{0, \dots, n-1\}$ of $p$ (note $p < q$ and $pq = N < 2^{2n}$ imply $p < 2^n$, so $p$ is determined by its lowest $n$ bits), define
$$H_{N, k} := H_0 + \gamma_{\mathrm{bit}}\,|1\rangle\langle 1|_{\mathrm{clock}_T} \otimes |1\rangle\langle 1|_{x_k}.$$
Crucially, $H_{N, k}$ is independent of $(p, q)$ and efficiently constructible from $(N, k)$ in $\operatorname{poly}(n)$ time.

**Step 3 (Pauli 1-norm bound).** Every diagonal computational-basis projector has Pauli 1-norm $1$; each gate projector in $H_{\mathrm{ver}}$ sums at most $4$ bad 3-qubit patterns, so $\|H_{\mathrm{ver}}\|_{P_1} \le 4G$, $\|H_{\mathrm{clock}}\|_{P_1} \le T - 1$, $\|H_{\mathrm{anc}}\|_{P_1} \le m_0$, and $\|H_{\mathrm{bit}}\|_{P_1} = \gamma_{\mathrm{bit}} < 1$. For any 2-qubit unitary $U_t$, Cauchy–Schwarz and Parseval ($\sum_{P \in \mathcal{P}_2} |c_P|^2 = \frac{1}{4}\operatorname{Tr}(U_t^\dagger U_t) = 1$) give $\|U_t\|_{P_1} \le 4$. Since $\||110\rangle\langle 100|\|_{P_1} = 1$ and $r_T \le 1/2$ (and $1/2$ for $t < T$), each $\|H_{\mathrm{prop}, t}\|_{P_1} \le p_t + q_t + 2 r_t \cdot 4 \le 5$. Hence
$$\|H_{N, k}\| \le \alpha \le (T - 1) + 5T + 4G + m_0 + \gamma_{\mathrm{bit}} < 6T + 4G + m_0 = \alpha_{\mathrm{ub}} = \operatorname{poly}(n).$$

**Step 4 (Exact spectral gap, energy separation, concentration, and overlap).** On $\mathcal{C}_{\mathrm{valid}}^\perp$, $H_{N, k} \ge H_{\mathrm{clock}} \ge 1$. On $\mathcal{C}_{\mathrm{valid}}$, conjugation by $W := \sum_{t=0}^T |t\rangle\langle t| \otimes (U_t \cdots U_1 U_N^\dagger)$ (so $W^\dagger(|t\rangle\langle t-1| \otimes U_t)W = |t\rangle\langle t-1| \otimes I$ and $W^\dagger(|T\rangle\langle T| \otimes D)W = |T\rangle\langle T| \otimes D$ for any system operator $D$) decomposes $H_{N, k}$ into orthogonal $(T+1)$-dimensional blocks indexed by the final system state $z \in \{0, 1\}^{m_{\mathrm{sys}}}$:
$$W^\dagger H_{N, k} W\big|_{\mathcal{C}_{\mathrm{valid}}} = \bigoplus_z \bigl(L_w + (d_z + \gamma_{\mathrm{bit}}\, b_k(z))\,|T\rangle\langle T|\bigr),$$
where $b_k(z) = \mathrm{bit}_k(x) \in \{0, 1\}$ and $L_w$ is the $(T+1)\times(T+1)$ biased path Laplacian with unique null vector $|\pi_w\rangle = (T + w_T^2)^{-1/2}(\sum_{t=0}^{T-1}|t\rangle + w_T|T\rangle)$ (so $\pi_T := (1 + \tau^2)^{-1/2}$ and $s_T := \sqrt{1 - \pi_T^2} = \tau(1 + \tau^2)^{-1/2} \le \tau$).

*Gap of $L_w$:* By Cauchy interlacing, $\lambda_2(L_w) \ge \lambda_{\min}(L_w|_{0..T-1})$. Since $p_T = \frac{T}{T + \tau^2} \ge \frac{1}{2}$, we have $L_w|_{0..T-1} \succeq \frac{1}{2} D_T$, where $D_T$ is the $T \times T$ tridiagonal path Laplacian with Neumann boundary at $t = 0$ and Dirichlet boundary at $t = T$. Its exact eigenvectors are $v_j(t) = \cos\frac{(2j-1)\pi(t+1/2)}{2T+1}$ with eigenvalues $4\sin^2\frac{(2j-1)\pi}{2(2T+1)}$ ($j = 1, \dots, T$). Using $\sin\theta \ge \frac{2}{\pi}\theta$ on $[0, \pi/2]$ and $2T + 1 \le 3T$,
$$\lambda_2(L_w) \ge 2\sin^2\!\left(\frac{\pi}{4T + 2}\right) \ge \frac{2}{(2T + 1)^2} \ge \frac{2}{9 T^2}.$$

*All blocks $z \neq z^*$:* Here $d_z \ge 1$. For any unit vector $v = a|\pi_w\rangle + b|\pi_w^\perp\rangle$ with $a, b \in \mathbb{C}$, $|a|^2 + |b|^2 = 1$, and unit vector $|\pi_w^\perp\rangle \perp |\pi_w\rangle$, let $q := \langle T | \pi_w^\perp \rangle \in \mathbb{C}$. By Cauchy–Schwarz, since $|\pi_w^\perp\rangle \perp |\pi_w\rangle$ and $\langle T | \pi_w \rangle = \pi_T$,
$$|q| = \bigl|\langle (I - |\pi_w\rangle\langle\pi_w|)T | \pi_w^\perp \rangle\bigr| \le \|(I - |\pi_w\rangle\langle\pi_w|)T\|_2 = \sqrt{1 - \pi_T^2} = s_T.$$
Using the complex inequality $|x + y|^2 \ge \frac{1}{2}|x|^2 - |y|^2$ (since $2|x+y|^2 + 2|y|^2 - |x|^2 = |x + 2y|^2 \ge 0$), we obtain
$$|\langle T | v \rangle|^2 = |a\pi_T + b q|^2 \ge \frac{\pi_T^2}{2}|a|^2 - |q|^2|b|^2 \ge \frac{\pi_T^2}{2}|a|^2 - s_T^2|b|^2,$$
and therefore
$$v^\dagger(L_w + |T\rangle\langle T|)v \ge \lambda_2(L_w)|b|^2 + |a\pi_T + b q|^2 \ge \frac{\pi_T^2}{2}|a|^2 + \bigl(\lambda_2(L_w) - s_T^2\bigr)|b|^2 \ge \frac{1}{9 T^2},$$
since $\tau \le \frac{1}{8192 \cdot 12\, T^2}$ implies $s_T^2 \le \tau^2 \le \frac{1}{9T^2} \le \frac{1}{2}\lambda_2(L_w)$ and $\pi_T^2 \ge 4/5$. Thus $\Delta(H_0) \ge \frac{1}{9 T^2}$.

*Block $z^*$ when $\mathrm{bit}_k(p) = 0$:* $E_0 = 0$, the unique ground state is $|\psi\rangle = W(|\pi_w\rangle|z^*\rangle)$, the gap is $\Delta(H_{N,k}) \ge \frac{1}{9T^2} > \frac{1}{12T^2}$, the concentration is $|\langle T, z^* | \psi \rangle|^2 = \pi_T^2 = \frac{1}{1+\tau^2} \ge 1 - \tau^2 \ge 1 - 3\tau^2$, and the guiding overlap is $|\langle 0, 0^{m_{\mathrm{sys}}} | \psi \rangle|^2 = \frac{1}{T + w_T^2}|\langle 0^{m_{\mathrm{sys}}} | U_N^\dagger | z^* \rangle|^2 = \frac{\tau^2(1-\eta_0)^2}{T(1+\tau^2)} \ge \frac{\tau^2}{2T}$.

*Block $z^*$ when $\mathrm{bit}_k(p) = 1$:* The operator is $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$ with $\gamma_{\mathrm{bit}} = \frac{1}{36T^2}$. Testing $|\pi_w\rangle$ gives $E_0 \le \gamma_{\mathrm{bit}}\pi_T^2 \le \gamma_{\mathrm{bit}} = \frac{1}{36T^2} < \frac{1}{9T^2}$, so the unique ground state lies in block $z^*$. For any unit vector $v = a|\pi_w\rangle + b|\pi_w^\perp\rangle$ ($a, b \in \mathbb{C}$, $|a|^2 + |b|^2 = 1$, $q = \langle T | \pi_w^\perp \rangle$ with $|q| \le s_T$ as above),
$$v^\dagger(L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)v \ge \lambda_2(L_w)|b|^2 + \gamma_{\mathrm{bit}}|a\pi_T + b q|^2 \ge \frac{\gamma_{\mathrm{bit}}\pi_T^2}{2}|a|^2 + \bigl(\lambda_2(L_w) - \gamma_{\mathrm{bit}} s_T^2\bigr)|b|^2 \ge \frac{\gamma_{\mathrm{bit}}}{4} = \frac{1}{144 T^2},$$
using $\pi_T^2 \ge 1/2$ and $\lambda_2(L_w) - \gamma_{\mathrm{bit}} s_T^2 > \frac{1}{6T^2} > \frac{\gamma_{\mathrm{bit}}}{2}$. Since $\gamma_{\mathrm{bit}} H_{\mathrm{bit}} \succeq 0$, Weyl's inequality gives $\lambda_2(H_{N,k}) \ge \lambda_2(H_0) \ge \frac{1}{9T^2}$, so $\Delta(H_{N,k}) \ge \frac{1}{9T^2} - \frac{1}{36T^2} = \frac{1}{12T^2}$. *(Verified in `verify.py` `[7]` on 1000 random complex unit vectors.)*

*Concentration ($\mathrm{bit}_k(p) = 1$):* Because $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$ is real symmetric with a unique ground eigenvector $\vec{\psi}$, we may take $\vec{\psi} \in \mathbb{R}^{T+1}$ and write $\vec{\psi} = a|\pi_w\rangle + b|\pi_w^\perp\rangle$ with $a \ge 0$, $b := \|(I - |\pi_w\rangle\langle\pi_w|)\vec{\psi}\|_2 \ge 0$, $a^2 + b^2 = 1$, unit vector $|\pi_w^\perp\rangle \perp |\pi_w\rangle$ (when $b > 0$), and real $b_1 := \langle \phi_1 | \vec{\psi} \rangle \in [-b, b]$ where $|\phi_1\rangle := (1 + \tau^2)^{-1/2}(T^{-1/2}\sum_{t=0}^{T-1}|t\rangle - \tau|T\rangle)$ is the unit vector in $\operatorname{span}\{|\pi_w\rangle, |T\rangle\}$ orthogonal to $|\pi_w\rangle$ with $\langle T | \phi_1 \rangle = -s_T$ (so $|T\rangle = \pi_T|\pi_w\rangle - s_T|\phi_1\rangle$, $\langle T | \vec{\psi} \rangle = a\pi_T - b_1 s_T$, and $b_1^2 \le b^2$). Notice $|\pi_w\rangle$ is not an eigenvector of $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$, so $E_0 < \gamma_{\mathrm{bit}}\pi_T^2$ strictly. If $b_1 \le 0$, then using $a^2 = 1 - b^2$ and $\lambda_2(L_w) > \gamma_{\mathrm{bit}}\pi_T^2$,
$$\vec{\psi}^\dagger(L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)\vec{\psi} \ge \lambda_2(L_w)b^2 + \gamma_{\mathrm{bit}}(a\pi_T + |b_1|s_T)^2 \ge \gamma_{\mathrm{bit}}\pi_T^2 + \bigl(\lambda_2(L_w) - \gamma_{\mathrm{bit}}\pi_T^2\bigr)b^2 \ge \gamma_{\mathrm{bit}}\pi_T^2,$$
a contradiction. Thus $0 < b_1 \le b$. From $\lambda_2(L_w)b^2 + \gamma_{\mathrm{bit}}\bigl((1 - b^2)\pi_T^2 - 2ab_1\pi_T s_T + b_1^2 s_T^2\bigr) \le \gamma_{\mathrm{bit}}\pi_T^2$ and $b_1 \le b$,
$$\bigl(\lambda_2(L_w) - \gamma_{\mathrm{bit}}\pi_T^2\bigr)b^2 + \gamma_{\mathrm{bit}} s_T^2 b_1^2 \le 2\gamma_{\mathrm{bit}}\pi_T s_T a b_1 \le 2\gamma_{\mathrm{bit}}\pi_T s_T a b \implies b \le \frac{2\gamma_{\mathrm{bit}}\tau}{\lambda_2(L_w) - \gamma_{\mathrm{bit}}} \le \frac{2}{7}\tau.$$
Hence $|\langle T, z^* | \psi \rangle| = \psi_T = a\pi_T - b_1 s_T \ge a\pi_T - b s_T \ge (1 - \tau^2/2)(1 - b^2) - b\tau \ge 1 - \frac{85}{98}\tau^2 > 1 - \tau^2$, giving $|\langle T, z^* | \psi \rangle|^2 \ge 1 - 2\tau^2 \ge 1 - 3\tau^2$.

*Guiding overlap ($\mathrm{bit}_k(p) = 1$):* The matrix $\alpha_{\mathrm{ub}} I - (L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)$ is irreducible and nonnegative, so by Perron–Frobenius $\psi_t > 0$ for all $t = 0, \dots, T$. Since $E_0 > 0$, row $t = 0$ gives $\frac{1}{2}(\psi_0 - \psi_1) = E_0\psi_0 > 0$, and inductively rows $1 \le t \le T-2$ give $\frac{1}{2}(\psi_t - \psi_{t+1}) = \frac{1}{2}(\psi_{t-1} - \psi_t) + E_0\psi_t > 0$, so $\psi_0 > \psi_1 > \dots > \psi_{T-1} > 0$. Row $T-1$ gives
$$\frac{w_T^2}{1 + w_T^2}\psi_{T-1} = \frac{w_T}{1 + w_T^2}\psi_T + \frac{1}{2}(\psi_{T-2} - \psi_{T-1}) + E_0\psi_{T-1} > \frac{w_T}{1 + w_T^2}\psi_T,$$
so $\psi_0 > \psi_{T-1} > \psi_T / w_T = (\tau / \sqrt{T})\psi_T$. Therefore
$$\delta = |\langle 0, 0^{m_{\mathrm{sys}}} | \psi \rangle|^2 = \psi_0^2(1 - \eta_0)^2 > \frac{\tau^2}{T}(1 - 3\tau^2)(1 - \eta_0)^2 \ge \frac{\tau^2}{2T} = \frac{1}{\operatorname{poly}(n)}.$$

**Step 5 (SKQD condition, computable timestep/simulation precision, and Factoring reduction).** Since $\alpha_1 = \beta_1 \ge 1 - 3\tau^2 \ge 1/2$ and $1 - \sqrt{1 - 3\tau^2} = \frac{3\tau^2}{1 + \sqrt{1 - 3\tau^2}} \le 3\tau^2$,
$$\sqrt{8}\,\|H_{N,k}\|(1 - \sqrt{\alpha_1})^{1/2} \le \sqrt{24}\,\alpha_{\mathrm{ub}}\tau < 5\alpha_{\mathrm{ub}}\cdot\frac{1}{8192\,c\,T^2\alpha_{\mathrm{ub}}} < \frac{1}{800\,c\,T^2} = \frac{\varepsilon}{2c}.$$
Since $E_0(\mathrm{bit}_k(p) = 0) = 0$ and $E_0(\mathrm{bit}_k(p) = 1) \ge \frac{1}{144 T^2} > 2\varepsilon = \frac{1}{200 T^2}$, estimating $E_0$ to additive error $\varepsilon$ determines $\mathrm{bit}_k(p)$ unambiguously. Boosting success probability to $\ge 1 - \frac{1}{3n}$ via $O(\log n)$ repetitions and applying the algorithm to $k = 0, \dots, n - 1$ recovers $p$ (and thus factors $N$) with probability $\ge 2/3$ in $\operatorname{poly}(n)$ time.

*Computable SKQD timestep, sample count, and simulation precision:* Because $0 \preceq H_{N,k} \preceq \alpha_{\mathrm{ub}} I$, the computable quantity $W := \alpha_{\mathrm{ub}} = 6T + 4G + m_0$ upper-bounds the unknown spectral width $\Delta E_{N-1} = E_{\max} - E_0$. Setting the **computable timestep** $\Delta t := \pi / \alpha_{\mathrm{ub}}$ (matching Rajakumar et al. [16, Corollary 11 and Theorem 17], ensuring $0 \le (E_j - E_0)\Delta t \le \pi$), $\delta_- := \tau^2/(2T) \le \delta$, $\Delta_- := 1/(12 T^2) \le \Delta(H_{N,k})$, and $s = 1$, choose the odd Krylov dimension
$$d := 2\left\lceil \frac{\ln\!\bigl(2048\,\alpha_{\mathrm{ub}} / (\delta_-\Delta_-)\bigr)}{2\ln\!\bigl(1 + \pi\Delta_- / \alpha_{\mathrm{ub}}\bigr)} \right\rceil + 1 = O\!\left(T^2 \alpha_{\mathrm{ub}} \log n\right) = \operatorname{poly}(n).$$
Then the KQD filter error bound (Yu et al. [4, Theorem 1] with $W = \alpha_{\mathrm{ub}} \ge \Delta E_{N-1}$, $\Delta_- \le \Delta E_1$, $\delta_- \le |\gamma_0|^2$) obeys
$$\varepsilon_{\mathrm{KQD}} := 8\alpha_{\mathrm{ub}}\frac{1 - \delta_-}{\delta_-}\left(1 + \frac{\pi\Delta_-}{\alpha_{\mathrm{ub}}}\right)^{-(d-1)} \le \frac{\Delta_-}{256},$$
so $\tilde{\varepsilon} = 2 - 2\sqrt{1 - \varepsilon_{\mathrm{KQD}}/\Delta_-} \le 2/256$ satisfies $2\sqrt{\tilde{\varepsilon}} \le 1/(4\sqrt{2}) < 1/4$, and hence $\beta_1 - 2\sqrt{\tilde{\varepsilon}} \ge 1/4$. Let $\gamma_{\mathrm{sim}} := \frac{\delta_-}{8 d^2} = \frac{\tau^2}{16 T d^2} = \frac{1}{\operatorname{poly}(n)}$. Approximate $\Delta t$ by a dyadic rational $\widehat{\Delta t}$ satisfying $|\widehat{\Delta t} - \Delta t| \le \frac{\gamma_{\mathrm{sim}}}{2 d \alpha_{\mathrm{ub}}}$ (requiring $O(\log(d\alpha_{\mathrm{ub}}/\gamma_{\mathrm{sim}})) = O(\log n)$ bits), and for each $j \in \{0, \dots, d-1\}$ simulate $U_j = e^{-i j \widehat{\Delta t} H_{N,k}}$ by a quantum circuit $V_j$ to operator-norm error $\|V_j - e^{-i j \widehat{\Delta t} H_{N,k}}\|_{\mathrm{op}} \le \gamma_{\mathrm{sim}}/2$ (possible in $\operatorname{poly}(n)$ gates via standard Trotter–Suzuki or QSVT/qubitization since $H_{N,k}$ has $\operatorname{poly}(n)$ 5-local Pauli terms with $\operatorname{poly}(n)$-bit coefficients, $\alpha \le \alpha_{\mathrm{ub}} = \operatorname{poly}(n)$, and $j\widehat{\Delta t} = \operatorname{poly}(n)$). By the triangle inequality, $\|V_j - e^{-i j \Delta t H_{N,k}}\|_{\mathrm{op}} \le \gamma_{\mathrm{sim}}$, so the exact total-variation / trace-distance bound gives $|p_j(z) - \hat{p}_j(z)| \le D_{\mathrm{TV}}(p_j, \hat{p}_j) \le \|V_j - e^{-i j \Delta t H_{N,k}}\|_{\mathrm{op}} \le \gamma_{\mathrm{sim}}$ for every basis state $z$ (avoiding the mixed $\ell_1$/$\ell_2$ notation in [4, Appendix `sec:trotter_error`]). Taking
$$M_{\mathrm{shots}} := \left\lceil \frac{8 d^2 \ln(1/\eta_{\mathrm{fail}})}{\delta_-} \right\rceil = \operatorname{poly}(n)$$
samples from each of the $d$ Krylov states (with $\eta_{\mathrm{fail}} = 1/3$, or $1/(3n)$ in the factoring loop) yields total sample count $d M_{\mathrm{shots}} = \operatorname{poly}(n)$ and captures $|T, z^*\rangle$ with probability $\ge 1 - \eta_{\mathrm{fail}}$. Finally, constructing $H_{N,k}[S]$ ($|S| \le d M_{\mathrm{shots}}$) and approximating $\lambda_{\min}(H_{N,k}[S])$ to additive error $\varepsilon/4$ runs in $\operatorname{poly}(n)$ classical bit operations, yielding total energy error $< \frac{\varepsilon}{2c} + \frac{\varepsilon}{4} \le \frac{3\varepsilon}{4} < \varepsilon$. (Equivalently, applying Rajakumar et al. [16, Theorem 17 and Corollary 18] to $\widetilde{H}_{N,k} = H_{N,k}/\alpha_{\mathrm{ub}}$ with $s = 1$, $p = \varepsilon/(4\alpha_{\mathrm{ub}})$, $3\tau^2 < \varepsilon/(4\alpha_{\mathrm{ub}})$, and timestep $\Delta t = \pi/\alpha_{\mathrm{ub}}$ certifies $\operatorname{poly}(n)$ total runtime with trace-distance simulation precision $\xi = 1/(24 d M)$.)

*Verified numerical table (`verify.py` `[7]`, $T = 2, 4, 8, 16, 32$ with $\alpha_{\mathrm{ub}} = 8T$, $\Delta t = \pi/\alpha_{\mathrm{ub}}$, $\gamma_{\mathrm{sim}} = \delta_-/(8d^2)$):*

| $T$ | $\lambda_2(L_w)$ | $E_0(\mathrm{bit}_k=1)$ | $\Delta(\mathrm{bit}_k=1)$ | Yu err / $\varepsilon$ | $\Delta t = \pi/\alpha_{\mathrm{ub}}$ | $d$ | $\log_{10}(1/\gamma_{\mathrm{sim}})$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $2$ | $2.9289\times 10^{-1}$ | $6.9444\times 10^{-3}$ | $2.8595\times 10^{-1}$ | $0.1691$ | $1.963\times 10^{-1}$ | $10{,}289$ | $20.97$ |
| $4$ | $7.6120\times 10^{-2}$ | $1.7361\times 10^{-3}$ | $7.4384\times 10^{-2}$ | $0.1691$ | $9.817\times 10^{-2}$ | $95{,}711$ | $25.01$ |
| $8$ | $1.9215\times 10^{-2}$ | $4.3403\times 10^{-4}$ | $1.8781\times 10^{-2}$ | $0.1691$ | $4.909\times 10^{-2}$ | $873{,}949$ | $29.04$ |
| $16$ | $4.8153\times 10^{-3}$ | $1.0851\times 10^{-4}$ | $4.7068\times 10^{-3}$ | $0.1691$ | $2.454\times 10^{-2}$ | $7{,}858{,}953$ | $33.06$ |
| $32$ | $1.2045\times 10^{-3}$ | $2.7127\times 10^{-5}$ | $1.1774\times 10^{-3}$ | $0.1691$ | $1.227\times 10^{-2}$ | $69{,}811{,}995$ | $37.06$ |

*(On the 64-dim $T = 2, \tau = 1/50$ toy circuit with computable $W_{\mathrm{toy}} = 16 \ge \|H_1^{\mathrm{toy}}\|_{\mathrm{op}}$, $\Delta t = \pi/16$, and $d = 5753$, exact matrix-exponential evolution gives $\max_{0 \le j < d} |\langle 11, z^* | e^{-ij\Delta t H_1^{\mathrm{toy}}} | 00, 0000\rangle|^2 = 1.2201\times 10^{-3} \gg \delta_-/(4 d^2)$.)* $\square$

*(Scope caveat: Theorem 3b proves a conditional Factoring-hardness obstruction for the **general** 5-local $(\alpha_1, \beta_1)$-sparse GLHP with $\tau = \frac{1}{8192\,c\,T^2\alpha_{\mathrm{ub}}} = \Theta(\frac{\varepsilon}{c\alpha_{\mathrm{ub}}})$ and $\delta = \Theta(\tau^2/T)$, NOT for a chemically relevant molecular electronic-structure Hamiltonian. Because $\tau / \sqrt{\delta} = \Theta(\sqrt{T})$ and $\tau^2 / (\delta \varepsilon) = \Theta(T / \varepsilon)$, it rules out removing $\sqrt{\delta}$ under Integer Factorization $\notin \mathsf{BPP}$, while leaving the exact accuracy dependence between $\tau = O(\sqrt{\delta}\varepsilon/\alpha)$ [Corollary 2.3(2)], $\tau = O(\sqrt{\delta\varepsilon/\Lambda})$ [16, Theorem 8], and SKQD's $\tau = O(\varepsilon/(c\alpha))$ [4] unmatched.)*

---

### 4.3 Comparison with Contemporaneous Rajakumar et al. (`arXiv:2612.31330v1`, Dec 18, 2026)

Our initial submission (Dec 20, 2026) is contemporaneous with Rajakumar et al. [16] (`arXiv:2612.31330v1`, Dec 18, 2026). To compare results accurately, note the notation correspondence: Rajakumar et al. write $\delta_{\mathrm{Raj}} := |\langle \psi | \phi_0 \rangle| = \sqrt{\delta_\Omega}$ (overlap *amplitude*, so $\delta_{\mathrm{Raj}}^2 = \delta_\Omega$), $\Lambda = c - E_0 = \lambda$, $W \ge E_{\max} - E_0$, $\tau_s(\psi) = \sigma_s(\psi)_2$, and $\varepsilon_{\mathrm{out}} = \varepsilon$.

| Topic | Rajakumar et al. [16] (`arXiv:2612.31330v1`) | This work | Relationship |
|---|---|---|---|
| **Complexity hardness** | **Theorem 3** (`thm:embedding`) & **Corollary 4**: reduces all of $\mathsf{RBQP}$ (decision) and $\mathsf{FNP}\cap\mathsf{FBQP}$ (search) to 6-local $\mathsf{LH}(6,a,b)$ with promises (0), (1), (2), (4) (and (3) for factoring), proving completeness; **Theorem 12** shows diffuse-history obstruction to TPM on factoring | **Theorem 3b**: reduces odd semiprime Factoring ($\mathrm{bit}_k(p)$) to 5-local unique-ground-state GLHP without a selector qubit, matching Yu et al. [4] single-state $(\alpha_1, \beta_1)$ condition | [16] is strictly stronger in complexity scope ($\mathsf{RBQP}$ and $\mathsf{FNP}\cap\mathsf{FBQP}$ completeness vs. Factoring only); ours uses locality 5 (vs. 6), no selector qubit, and explicit $T=2\text{--}32$ / 64-dim toy checks |
| **Gap-dependent TPM** | **Theorem 7** (`thm:tpm`): unique ground state, $\rho_k := \min_{s}\{\tau_s(\psi) + \|P_s(\psi)\|_1/\sqrt{k}\}$, condition $\rho_k^2 \le \gamma^2\delta_{\mathrm{Raj}}^2/16$, transient $e^{-t\gamma/2}/\delta_{\mathrm{Raj}}$, energy error $\le 9\Lambda\rho_k^2/\gamma^2$ | **Theorem 1b**: arbitrary **degenerate** ground space $\Omega$, exact Peetre $K$-functional $\rho_\Omega(k)$ (within $1/3$ of $\widehat{\rho}$ by Lemma 1.1(4)), condition $\rho_\Omega(k) \le \gamma\min(\sqrt{\delta_\Omega}/4, \sqrt{\eta}/3)$, transient $e^{-\gamma t/8}/\sqrt{\delta_\Omega}$, fidelity $\ge 1-\eta$ | [16] achieves a $4\times$ faster transient exponent ($e^{-t\gamma/2}$ vs. $e^{-t\gamma/8}$); ours covers degenerate ground spaces $\Omega$, state fidelity, weak-$\ell_p$ optimality (Cor. 2.1), and $m$-dimer widths (Cor. 2.2) |
| **Gap-independent TPM** | **Theorem 8** (`thm:tpm-gapfree`): $\nu_k := \min_{s}\{2\tau_s(\psi)^2/\delta_{\mathrm{Raj}} + \|P_s(\psi)\|_1/\sqrt{k}\} \le \varepsilon\delta_{\mathrm{Raj}}/(4\Lambda)$ — **squared-tail** requirement $\tau_s(\psi)^2 \le \delta_\Omega\varepsilon/(8\Lambda)$ (final iterate) | **Theorem 1a & Cor. 2.3(2)**: $\rho_\Omega(k) \le \sqrt{\delta_\Omega}\,\varepsilon/(16\alpha)$ — linear tail requirement $\tau \le \sqrt{\delta_\Omega}\,\varepsilon/(32\alpha)$ (best Rayleigh quotient over $t < L$) | **[16, Theorem 8] is strictly stronger in $\varepsilon$-dependence** ($\sqrt{\varepsilon}$ vs. $\varepsilon$ for $\tau$); ours uses $\rho_\Omega(k)$ over the whole ground space $\Omega$ |
| **Finite precision / bit complexity** | **Lemma 9** (`lem:tpm-inexact`) & **Theorem 15** (`thm:tpm-runtime`): inexact matvec tolerance $\epsilon_{\mathrm{mv}}$, normalization bound, bit complexity | **Proposition 1.4** (added in revision 1): self-contained fixed-point binary error control and polynomial bit complexity for Theorems 1a–1b (adapting [16, Lemma 9]'s tangent trick) + integer fixed-point test in `verify.py` | Both establish polynomial bit complexity for TPM; [16] pairs it with the stronger squared-tail Theorem 8 |
| **Normalized-projection energy bound** | **Lemma 24** (`lem:ritz`) & **Corollary 25** (`cor:skqd-sharp-energy`): $E_S - E_0 \le W R_S$ at $\varepsilon_K = 0$ (rank-1 tight) and general $\varepsilon_K > 0$ bound; eliminates $\beta_s$ in SKQD | **Corollary 2.3(1)**: credits **Ahn [15, Theorem A.2 and Eqs. (A2)–(A3)]**, adds explicit $2\|H\|(1-\alpha_S)$ comparison to [4, `lem:conc-error-bound`], shifted rank-2 equality witness, and `flint.arb` table | Ahn [15] has priority for the exact normalized-projection inequality; [16] extends it to $\varepsilon_K > 0$ witnesses |

---

## 5. Exact Ab Initio Molecular Benchmark: Linear STO-3G $\mathrm{H}_L$ Chains

To connect Theorems 1–3 back to finite-size molecular electronic-structure Hamiltonians, we benchmark 1D linear hydrogen chains $\mathrm{H}_L$ ($L = 2, 4, 6, 8$, half-filled $S_z = 0$ sector, $\dim = \binom{L}{L/2}^2 \in \{4, 36, 400, 4900\}$) in the STO-3G minimal Gaussian basis using textbook 6-digit parameters ($\zeta = 1.24$, [13, 14]), with exact analytic integrals, symmetric Löwdin orthogonalization, RHF, exact Jordan–Wigner Pauli decomposition (`M`, $\alpha_{\mathrm{el}} = \sum_j |h_j|$ including the electronic identity term), exact FCI ($E_0, E_1, \Delta, \delta_{\mathrm{HF}}$), exact $\|\Psi_0\|_0$, $\|\Psi_0\|_1^2$, exact $K$-functional $\rho(k) = K(\Psi_0, \sqrt{k}; \ell_1, \ell_2)/\sqrt{k}$, its computable top-$k$ upper bound $\widehat{\rho}(k)$ (Lemma 1.1(4)), the conservative Theorem 1a threshold $\mathrm{thr}_{1a} := \sqrt{\delta_{\mathrm{HF}}}\,\varepsilon_{\mathrm{chem}}/(16\alpha_{\mathrm{el}})$ ($\varepsilon_{\mathrm{chem}} = 1.6\text{ mHa}$), and—for $L \le 6$—the smallest width $k_{\mathrm{TPM}}$ in the **tested grid** $\{1, 2, 4, 8, 16, 32, 64, 128, 200, 400\} \cap [1, \dim]$ that reached $\le 1.6\text{ mHa}$ starting from the HF determinant within the iteration cap (`max_it = 1000` for $L \le 4$, `6000` for $L = 6$), along with the actual iteration count $t_{\mathrm{hit}}$.

**Certified `flint.arb` benchmark for $\mathrm{H}_2$ ($R = 1.4\text{ Bohr}$, using exact 6-digit textbook STO-3G parameters; outward `ROUND_FLOOR`/`ROUND_CEILING`):**
- $E_{\mathrm{HF}} \in [-1.11671428,\; -1.11671427]\text{ Ha}$ (note: matches the textbook value $-1.11671\text{ Ha}$ [14] to 6 digits; $S_{00} = 1.0000014$ reflects the 6-digit contraction rounding),
- $E_{\mathrm{FCI}} \in [-1.13727591,\; -1.1372759]\text{ Ha}$,
- $\Delta = E_1 - E_0 \in [0.605467703,\; 0.605467704]\text{ Ha}$,
- $\delta_{\mathrm{HF}} \in [0.987295187,\; 0.987295188]$,
- $\|\Psi_0\|_1^2 \in [1.22399464,\; 1.22399465]$.

The Jordan–Wigner Pauli matrices were cross-checked directly against the exact FCI Hamiltonian eigenvalues for both $\mathrm{H}_2$ and $\mathrm{H}_4$ at $R = 1.4\text{ Bohr}$ (agreement $< 10^{-10}\text{ Ha}$).

| $L$ | $R$ (Bohr) | $E_{\mathrm{FCI}}$ (Ha) | $\Delta$ (Ha) | $\delta_{\mathrm{HF}}$ | $\|\Psi_0\|_0$ | $\|\Psi_0\|_1^2$ | $M$ | $\alpha_{\mathrm{el}}$ | $k$ | $\rho(k)$ | $\widehat{\rho}(k)$ | $\|\Psi_0\|_1/\sqrt{k}$ | Ratio | $\mathrm{thr}_{1a}$ | $k_{\mathrm{TPM}}$ ($t_{\mathrm{hit}}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $2$ | $1.4$ | $-1.137276$ | $0.6055$ | $0.98730$ | $2$ | $1.224$ | $15$ | $2.70$ | $1$ | $1.0000$ | $1.1063$ | $1.1063$ | $1.11\times$ | $3.68\times 10^{-5}$ | $2$ ($3$) |
| $2$ | $3.0$ | $-0.985157$ | $0.0845$ | $0.84712$ | $2$ | $1.720$ | $15$ | $2.01$ | $1$ | $1.0000$ | $1.3114$ | $1.3114$ | $1.31\times$ | $4.57\times 10^{-5}$ | $2$ ($10$) |
| $2$ | $4.0$ | $-0.943778$ | $0.0164$ | $0.67804$ | $2$ | $1.934$ | $15$ | $1.84$ | $1$ | $1.0000$ | $1.3908$ | $1.3908$ | $1.39\times$ | $4.47\times 10^{-5}$ | $2$ ($13$) |
| $4$ | $1.4$ | $-2.139443$ | $0.4114$ | $0.97402$ | $20$ | $2.030$ | $185$ | $11.21$ | $4$ | $0.6275$ | $0.6788$ | $0.7124$ | $1.14\times$ | $8.80\times 10^{-6}$ | $16$ ($19$) |
| $4$ | $2.2$ | $-2.115718$ | $0.1618$ | $0.89464$ | $20$ | $3.565$ | $185$ | $9.10$ | $4$ | $0.7492$ | $0.8644$ | $0.9441$ | $1.26\times$ | $1.04\times 10^{-5}$ | $16$ ($36$) |
| $4$ | $3.0$ | $-1.970870$ | $0.0555$ | $0.70122$ | $20$ | $6.408$ | $185$ | $7.90$ | $4$ | $0.8910$ | $1.1083$ | $1.2657$ | $1.42\times$ | $1.06\times 10^{-5}$ | $16$ ($56$) |
| $4$ | $4.0$ | $-1.887903$ | $0.0109$ | $0.43408$ | $20$ | $9.622$ | $185$ | $7.04$ | $4$ | $0.9809$ | $1.3109$ | $1.5510$ | $1.58\times$ | $9.36\times 10^{-6}$ | $16$ ($102$) |
| $6$ | $1.4$ | $-3.143508$ | $0.3132$ | $0.95940$ | $200$ | $4.480$ | $919$ | $26.15$ | $16$ | $0.4154$ | $0.4656$ | $0.5291$ | $1.27\times$ | $3.75\times 10^{-6}$ | $64$ ($60$) |
| $6$ | $2.2$ | $-3.170202$ | $0.1204$ | $0.84060$ | $200$ | $13.014$ | $919$ | $21.00$ | $16$ | $0.5856$ | $0.7024$ | $0.9019$ | $1.54\times$ | $4.37\times 10^{-6}$ | $128$ ($117$) |
| $6$ | $3.0$ | $-2.957646$ | $0.0414$ | $0.57328$ | $200$ | $36.612$ | $919$ | $18.30$ | $16$ | $0.8016$ | $1.0238$ | $1.5127$ | $1.89\times$ | $4.14\times 10^{-6}$ | $200$ ($154$) |
| $6$ | $4.0$ | $-2.832213$ | $0.0081$ | $0.27200$ | $200$ | $69.848$ | $919$ | $16.38$ | $16$ | $0.9530$ | $1.2889$ | $2.0894$ | $2.19\times$ | $3.18\times 10^{-6}$ | $200$ ($160$) |
| $8$ | $1.4$ | $-4.149425$ | $0.2533$ | $0.94401$ | $2468$ | $11.960$ | $2913$ | $47.91$ | $16$ | $0.4535$ | $0.5272$ | $0.8646$ | $1.91\times$ | $2.03\times 10^{-6}$ | — |
| $8$ | $3.0$ | $-3.944748$ | $0.0330$ | $0.46479$ | $2468$ | $261.838$ | $2913$ | $33.55$ | $16$ | $0.8706$ | $1.1508$ | $4.0454$ | $4.65\times$ | $2.03\times 10^{-6}$ | — |
| $8$ | $4.0$ | $-3.776585$ | $0.0065$ | $0.16849$ | $2468$ | $639.896$ | $2913$ | $30.29$ | $16$ | $0.9855$ | $1.3352$ | $6.3240$ | $6.42\times$ | $1.36\times 10^{-6}$ | — |

Observed finite-size findings (restricted strictly to the tested STO-3G $L = 2, 4, 6, 8$ geometries and grid widths):
1. At every tested $L \ge 4$ geometry and evaluation width $k$, $\rho(k)$ is strictly tighter than the $\ell_1$ bound $\|\Psi_0\|_1/\sqrt{k}$ (ratios $1.14\times$ to $6.42\times$, largest at $\mathrm{H}_8, R = 4.0\text{ Bohr}$ where $\rho(16) = 0.9855 < 1$ vs. $\|\Psi_0\|_1/\sqrt{16} = 6.3240$). However, even at those widths $\rho(k)$ remains orders of magnitude above the conservative sufficient Theorem 1a threshold $\mathrm{thr}_{1a}$ (e.g., $\mathrm{thr}_{1a} = 1.36\times 10^{-6}$ at $\mathrm{H}_8, R = 4.0\text{ Bohr}$).
2. In the tested $L \le 6$ chains, $k_{\mathrm{TPM}}$ records the smallest **tested** grid width succeeding within `max_it` (with actual step counts $t_{\mathrm{hit}} = 3\text{--}160$); for stretched $\mathrm{H}_6$ ($R = 3.0, 4.0\text{ Bohr}$), the smallest succeeding tested width is $200 = \|\Psi_0\|_0$ (half the $S_z = 0$ sector dimension $\dim = 400$, equal to the full nonzero support). No claim is made about untested intermediate widths or $L > 6$.
3. Across the four tested sizes $L = 2, 4, 6, 8$ at $R = 4.0\text{ Bohr}$, $\|\Psi_0\|_1^2$ rises from $1.934$ to $9.622$ to $69.848$ to $639.896$ (step ratios $\times 4.97, \times 7.26, \times 9.16$), while $\delta_{\mathrm{HF}}$ drops from $0.67804$ to $0.43408$ to $0.27200$ to $0.16849$ (step ratios $\times 0.640, \times 0.627, \times 0.619$). These four finite minimal-basis geometries illustrate rapid tightening of the sufficient parameter requirements on stretched $\mathrm{H}_L$, but do **not** establish asymptotic exponential algorithmic cost at chemical accuracy and provide **no** end-to-end comparison with leading classical electronic-structure methods (such as DMRG, CCSD(T), AFQMC, or selected CI; note that 1D linear $\mathrm{H}_L$ is classically tractable via DMRG).

---

## 6. Open-Problem Status and Honest Limitations

This work is a **partial result** and does **not** resolve PC-234 unconditionally:
- It provides a **sufficient** classical-dequantization regime for approximately sparse guided ground-state problems (Theorems 1a–1b, finite-precision Proposition 1.4, and Corollary 2.3(2)), sufficient truncation-width comparisons (Corollaries 2.1–2.2), and **specific obstructions** (Theorems 3a–3b). It does **not** establish a sharp boundary: Theorems 3a–3b leave the accuracy dependence unmatched, and the contemporaneous Rajakumar et al. [16, Theorem 8] achieve a stronger squared-tail energy guarantee ($\tau_s(\psi)^2 \le \delta_\Omega\varepsilon/(8\Lambda)$).
- The normalized-projection inequality in Corollary 2.3(1) is credited to Ahn [15, Theorem A.2 and Eqs. (A2)–(A3)]; the $\mathsf{RBQP}$/$(\mathsf{FNP}\cap\mathsf{FBQP})$-completeness generalization is established by Rajakumar et al. [16, Theorem 3].
- Theorem 3a uses a non-local Hamiltonian and dense $v_{\mathrm{in}}$; Theorem 3b assumes Integer Factorization $\notin \mathsf{BPP}$ and constructs a synthetic 5-local Hamiltonian rather than a Coulomb electronic-structure Hamiltonian.
- Section 5 reports finite-size STO-3G linear $\mathrm{H}_L$ ($L = 2, 4, 6, 8$) observations and tested-grid TPM widths only, with no asymptotic claim of exponential algorithmic cost at chemical accuracy and no end-to-end comparison against leading classical chemistry methods (DMRG, coupled cluster, QMC, selected CI).
- Whether any concrete, chemically relevant molecular Hamiltonian family exhibits an unconditional or widely-believed end-to-end exponential quantum advantage over *all* classical heuristics remains **open**.

---

## References

1. S. Lee, J. Lee, H. Zhai, Y. Tong, A. M. Dalzell, A. Kumar, P. Helms, J. Gray, Z.-H. Cui, W. Liu, M. Kastoryano, R. Babbush, J. Preskill, D. R. Reichman, E. T. Campbell, E. F. Valeev, L. Lin, and G. K.-L. Chan, *Evaluating the evidence for exponential quantum advantage in ground-state quantum chemistry*, Nature Communications **14**, 1952 (2023). DOI: `10.1038/s41467-023-37587-6`. arXiv: `https://arxiv.org/abs/2208.02199`.
2. J. Preskill, *Quantum Computing in the NISQ era and beyond*, Quantum **2**, 79 (2018). DOI: `10.22331/q-2018-08-06-79`.
3. W. Kirby, B. Pokharel, J. Robledo Moreno, K. C. Smith, S. Bravyi, A. Deshpande, C. Evangelinos, B. Fuller, J. R. Garrison, B. Jaderberg, C. Johnson, P. Jurcevic, S.-u. Lee, S. Martiel, M. Motta, S. Seelam, O. Shtanko, K. J. Sung, M. Tran, V. Tripathi, K. Seki, K. Shinjo, H. Xu, L. Broers, T. Shirakawa, S. Yunoki, K. Sharma, and A. Mezzacapo, *Observation of Improved Accuracy over Classical Sparse Ground-State Solvers using a Quantum Computer* (2026). arXiv: `https://arxiv.org/abs/2603.03496`.
4. J. Yu, J. Robledo Moreno, J. T. Iosue, M. Amico, L. Bertels, D. Claudino, B. Fuller, P. Groszkowski, T. S. Humble, P. Jurcevic, W. Kirby, T. A. Maier, M. Motta, B. Pokharel, A. Seif, A. Shehata, K. J. Sung, M. C. Tran, V. Tripathi, A. Mezzacapo, and K. Sharma, *Quantum-Centric Algorithm for Sample-Based Krylov Diagonalization* (2025). arXiv: `https://arxiv.org/abs/2501.09702`.
5. S. L. Chandra, D. Wang, and C. Zhang, *Ground state energy estimation and preparation by the truncated power method* (2026). arXiv: `https://arxiv.org/abs/2610.05627`.
6. J. Chen and G. K.-L. Chan, *Framework for robust quantum speedups in practical correlated electronic structure and dynamics* (2025). arXiv: `https://arxiv.org/abs/2508.15765`.
7. G. Waite, K. Lin, S. J. Elman, and M. J. Bremner, *Physically-Motivated Guiding States for Local Hamiltonians* (2025). arXiv: `https://arxiv.org/abs/2509.25815`.
8. J. Robledo-Moreno, M. Motta, H. Haas, A. Javadi-Abhari, P. Jurcevic, W. Kirby, S. Martiel, K. Sharma, S. Sharma, T. Shirakawa, I. Sitdikov, R.-Y. Sun, K. J. Sung, M. Takita, M. C. Tran, S. Yunoki, and A. Mezzacapo, *Chemistry beyond the scale of exact diagonalization on a quantum-centric supercomputer*, Science Advances **11**(25), eadu9991 (2025). DOI: `10.1126/sciadv.adu9991`. arXiv: `https://arxiv.org/abs/2405.05068`.
9. S. Gharibian and F. Le Gall, *Dequantizing the Quantum Singular Value Transformation: Hardness and Applications to Quantum Chemistry and the Quantum PCP Conjecture*, SIAM J. Comput. **52**(4), 1009–1038 (2023). DOI: `10.1137/22M1513721`.
10. X.-T. Yuan and T. Zhang, *Truncated power method for sparse eigenvalue problems*, J. Mach. Learn. Res. **14**, 899–925 (2013). URL: `https://jmlr.org/papers/v14/yuan13a.html`.
11. P. W. Shor, *Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer*, SIAM J. Comput. **26**(5), 1484–1509 (1997). DOI: `10.1137/S0097539795293172`.
12. C. H. Bennett, *Logical Reversibility of Computation*, IBM J. Res. Dev. **17**(6), 525–532 (1973). DOI: `10.1147/rd.176.0525`.
13. W. J. Hehre, R. F. Stewart, and J. A. Pople, *Self-Consistent Molecular-Orbital Methods. I. Use of Gaussian Expansions of Slater-Type Atomic Orbitals*, J. Chem. Phys. **51**, 2657–2664 (1969). DOI: `10.1063/1.1672392`.
14. A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry: Introduction to Advanced Electronic Structure Theory*, Dover Publications (1996).
15. D. (David) Ahn, *Frontier-orbital initial states in sample-based quantum diagonalization: electron-pair breaking and reference switching in open-shell reduction steps* (2026). arXiv: `https://arxiv.org/abs/2612.05710v1`.
16. J. Rajakumar, S.-u. Lee, R. Molteni, L. Zhou, J. Robledo-Moreno, K. Sharma, W. Kirby, and A. Deshpande, *Computational complexity of sample-based quantum diagonalization* (2026). arXiv: `https://arxiv.org/abs/2612.31330v1`.
