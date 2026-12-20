# Sharp Classical-Dequantization Boundary for Approximately Sparse Guided Ground-State Problems (Partial Result on PC-234)

**Problem:** PC-000234 (`PC-234`) — *Exponential quantum advantage for molecular ground-state energies*

**Claim type:** `partial_result` (PC-234 itself remains **open**; see Section 6)

---

## 1. Setup, Context, and Relation to PC-234

PC-234 asks whether there exists a concrete, chemically relevant family of molecular electronic-structure Hamiltonians (in a basis of $L$ orbitals growing with system size) for which an end-to-end quantum algorithm—including initial-state preparation and repetition overhead—achieves chemical accuracy ($\varepsilon \approx 1.6\text{ mHa}$) exponentially faster in $L$ than the best classical methods, or whether no such family exists [1, 2]. While Lee et al. [1] established the lack of generic evidence for exponential quantum advantage (EQA) across chemical space and Chen and Chan [6] constructed polynomial correlation-length speedups in a fixed-rank local-excitation regime, the problem's most recent restatement as open (Kirby et al. [3]) focuses on **approximately sparse** ground states targeted by sample-based Krylov quantum diagonalization (SKQD, Yu et al. [4]) compared against classical sparse solvers such as the truncated power method (TPM, Yuan and Zhang [10]).

Very recently, Chandra, Wang, and Zhang [5] proved that TPM dequantizes the Guided Local Hamiltonian Problem (GLHP) [9] whenever the true ground state $\psi$ has polynomially bounded $\ell_1$-norm ($\|\psi\|_1^2 = \operatorname{poly}(n)$), improving upon the exact-sparsity ($\ell_0$-norm) analysis of Kirby et al. [3]. However, [5] leaves open both:
1. whether TPM extends to **approximately $\ell_2$-sparse** and **heavy-tailed** ground states whose $\ell_1$-norm grows exponentially in $n$ (the exact regime invoked by SKQD [4]); and
2. whether the resulting dequantization can close the entire $(\alpha_s, \beta_s)$-sparsity regime of SKQD [4].

We resolve both questions sharply with three main results, followed by an exact ab initio benchmark on linear STO-3G hydrogen chains $\mathrm{H}_L$ ($L = 2, 4, 6, 8$).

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

### Algorithm (Best-Rayleigh-Quotient TPM)

Given $A = \alpha I - H$, unit vector $v_{\mathrm{in}}$, truncation width $k \ge 1$, and iteration count $L \ge 1$:
1. Set $v_0 \gets v_{\mathrm{in}}$ and $\mu^* \gets 0$.
2. For $t = 0, 1, \dots, L - 1$:
   - Compute $y_t \gets A v_t$ and $r_t \gets \langle v_t, y_t \rangle$; if $r_t > \mu^*$, set $\mu^* \gets r_t$.
   - Set $z_t \gets \mathsf{T}_k(y_t)$. If $z_t = 0$, return $(\mu^*, v_t)$.
   - Set $v_{t+1} \gets z_t / \|z_t\|_2$.
3. Return $(\mu^*, v_L)$ and energy estimate $\widehat{E}_0 := \alpha - \mu^*$.

(For state preparation, $v_L$ is returned; for energy estimation, $\mu^* = \max_{0 \le t < L} R(v_t)$ is returned.)

**Word-RAM sparse arithmetic cost.** Applying $A = \alpha I - \sum_{j=1}^M h_j P_j$ to a vector of support size $s$ generates at most $(M+1)s$ terms; aggregating duplicates, selecting the top $k$ coordinates, normalizing, and evaluating $r_t = \langle v_t, y_t \rangle$ takes $O(M s \log(M s))$ operations (or $O(Ms)$ for selection with hashing). Thus the total runtime is
$$\widetilde{O}(M S_0 + L k M)$$
word-RAM arithmetic operations, where $\widetilde{O}(\cdot)$ suppresses polylogarithmic factors in $M, S_0, k$.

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

### Theorem 1a (Gap-independent ground-state energy estimation)

Suppose $\delta_\Omega > 0$ and $\varepsilon > 0$. If $\lambda = 0$ or $\varepsilon \ge 2\alpha$, then $\widehat{E}_0 = \alpha - R(v_0)$ already satisfies $E_0 \le \widehat{E}_0 \le E_0 + \varepsilon$ at $t = 0$. Otherwise let $0 < \varepsilon < 2\alpha$, and choose integers $k \ge 1$ and $L \ge 1$ such that
$$\rho_\Omega(k) \le \frac{\sqrt{\delta_\Omega}\,\varepsilon}{16\alpha}, \qquad L \ge \left\lceil \frac{16\alpha}{\varepsilon} \ln\frac{1}{\delta_\Omega} \right\rceil + 1.$$
Then the output $\mu^* = \max_{0 \le t < L} R(v_t)$ of Best-Rayleigh-Quotient TPM satisfies $\lambda - \varepsilon \le \mu^* \le \lambda$, i.e., $E_0 \le \alpha - \mu^* \le E_0 + \varepsilon$, in $\widetilde{O}(M S_0 + k M \frac{\alpha}{\varepsilon}\log\frac{1}{\delta_\Omega})$ word-RAM operations.

*Proof.* Set $x := \varepsilon / (2\alpha) \in (0, 1)$ and $\rho := \rho_\Omega(k) \le \sqrt{\delta_\Omega}\, x / 8$. Always $R(v_t) \le \|A\| = \lambda$, so $\mu^* \le \lambda$. Suppose for contradiction that $R(v_t) < \lambda - \varepsilon$ for every $t \in \{0, 1, \dots, L - 1\}$. We prove by induction on $t \in \{0, \dots, L\}$ that $v_t$ is well-defined ($z_{t-1} \neq 0$ for $t \ge 1$) and satisfies
$$C_\Omega(v_t) \ge \left(1 + \frac{x}{8}\right)^t \sqrt{\delta_\Omega}.$$
Base case $t = 0$: $C_\Omega(v_0) = \sqrt{\delta_\Omega}$. For the inductive step ($0 \le t < L$), since $C_\Omega(v_t) \ge \sqrt{\delta_\Omega} > 0$ and $\lambda > 0$, we have $R(v_t) \ge \lambda C_\Omega(v_t)^2 > 0$. By Lemma 1.3(1) and $\lambda \le 2\alpha$,
$$C_\Omega(y_t) \ge \sqrt{\frac{\lambda}{R(v_t)}}\, C_\Omega(v_t) > \left(1 - \frac{\varepsilon}{\lambda}\right)^{-1/2} C_\Omega(v_t) \ge (1 - x)^{-1/2} C_\Omega(v_t) \ge \left(1 + \frac{x}{2}\right) C_\Omega(v_t),$$
since $1 - (1 + x/2)^2(1 - x) = x^2(x + 3)/4 \ge 0$ on $[0, 1]$. In particular, $C_\Omega(y_t) > \sqrt{\delta_\Omega}$. Applying Lemma 1.2(2) to $\hat{y}_t = y_t / \|y_t\|_2$ yields
$$\rho^2 + \frac{\rho}{C_\Omega(\hat{y}_t)} \le \frac{\delta_\Omega x^2}{64} + \frac{x}{8} \le \frac{9x}{64} \le \frac{x}{4},$$
since $\delta_\Omega \le 1$ and $x \in (0, 1)$. In particular $1 - \rho^2 - \rho T_\Omega(\hat{y}_t) \ge 1 - \rho^2 - \rho/C_\Omega(\hat{y}_t) \ge 1 - x/4 > 0$, so $z_t \neq 0$ and
$$C_\Omega(v_{t+1}) \ge \left(1 - \frac{x}{4}\right)\left(1 + \frac{x}{2}\right) C_\Omega(v_t) = \left(1 + \frac{x}{8} + \frac{x(1-x)}{8}\right) C_\Omega(v_t) \ge \left(1 + \frac{x}{8}\right) C_\Omega(v_t).$$
At $t = L$, since $\ln(1 + u) \ge u/2$ for $u \in [0, 1]$ (as $\frac{d}{du}[\ln(1+u) - u/2] = \frac{1-u}{2(1+u)} \ge 0$),
$$1 \ge C_\Omega(v_L) \ge \exp\!\left(\frac{Lx}{16}\right)\sqrt{\delta_\Omega} = \exp\!\left(\frac{L\varepsilon}{32\alpha} - \frac{1}{2}\ln\frac{1}{\delta_\Omega}\right) > 1,$$
a contradiction (using $L > \frac{16\alpha}{\varepsilon}\ln\frac{1}{\delta_\Omega}$). Hence some $t^* < L$ satisfies $\lambda - \varepsilon \le R(v_{t^*}) \le \mu^* \le \lambda$. $\square$

*(Check: setting $\rho_\Omega(k) \le \sqrt{\chi_\Omega / k}$ recovers the exact $\widetilde{O}(M S_0 + \chi_\Omega M \alpha^3 / (\delta_\Omega \varepsilon^3))$ scaling of [5, Theorem 2.1], with $k = \lceil 256 \chi_\Omega \alpha^2 / (\delta_\Omega \varepsilon^2) \rceil$.)*

---

### Theorem 1b (Gap-dependent ground-state preparation)

Suppose $\delta_\Omega > 0$ and $0 < \eta < 1$. If $\Omega = \mathbb{C}^N$, then $\|P_\Omega v_0\|_2^2 = 1 \ge 1 - \eta$ at $t = 0$. Otherwise choose integers $k \ge 1$ and $L \ge 1$ such that
$$\rho_\Omega(k) \le \gamma \min\!\left(\frac{\sqrt{\delta_\Omega}}{4},\, \frac{\sqrt{\eta}}{3}\right), \qquad L \ge \frac{8}{\gamma}\ln\frac{3}{\sqrt{\delta_\Omega\,\eta}}.$$
Then $v_L$ is well-defined and satisfies $\|P_\Omega v_L\|_2^2 \ge 1 - \eta$ (and hence $E_0 \le \alpha - R(v_L) \le E_0 + 2\alpha\eta$) in $\widetilde{O}(M S_0 + k M \frac{\alpha}{\Delta}\log\frac{1}{\delta_\Omega \eta})$ word-RAM operations.

*Proof.* Set $\rho := \rho_\Omega(k)$ and $\xi_0 := T_\Omega(v_0) = \sqrt{(1 - \delta_\Omega)/\delta_\Omega} \le 1/\sqrt{\delta_\Omega}$. By induction using Lemma 1.3(2), Lemma 1.2(3), and Lemma 1.3(3), at each step $t \ge 0$ we have $T_\Omega(y_t) \le (1 - \gamma)T_\Omega(v_t) \le (1 - \gamma)\xi_t \le 1/\sqrt{\delta_\Omega}$, so $1 - \rho^2 - \rho T_\Omega(y_t) \ge 1 - \frac{5}{16}\gamma > 0$; thus $z_t \neq 0$, and since $z \mapsto \frac{z + \sqrt{2}\,\rho}{1 - \rho^2 - \rho z}$ is increasing on $[0, (1 - \rho^2)/\rho)$, we obtain $T_\Omega(v_{t+1}) \le f(T_\Omega(v_t)) \le f(\xi_t) = \xi_{t+1}$. By Lemma 1.3(3) and $L \ge \frac{8}{\gamma}\ln\frac{3}{\sqrt{\delta_\Omega\eta}}$,
$$T_\Omega(v_L) \le \xi_L \le \xi_\star + \frac{e^{-\gamma L / 8}}{\sqrt{\delta_\Omega}} \le \frac{2\rho}{\gamma} + \frac{\sqrt{\eta}}{3} \le \frac{2\sqrt{\eta}}{3} + \frac{\sqrt{\eta}}{3} = \sqrt{\eta}.$$
Hence $\|P_\Omega v_L\|_2^2 = \frac{1}{1 + T_\Omega(v_L)^2} \ge \frac{1}{1 + \eta} \ge 1 - \eta$. Finally, writing $v_L = au + bu^\perp$ with $b^2 \le \eta$, $\lambda - R(v_L) = b^2(\langle u^\perp, H u^\perp \rangle - E_0) \le 2\|H\|\eta \le 2\alpha\eta$. $\square$

---

## 3. Sharp Consequences, Exponential Separations, and SKQD Dequantization

### Corollary 2.1 (Weak-$\ell_p$ ground states: exponential separation vs. $\ell_1$ and $\ell_0$)

Suppose every unit vector $u \in \Omega$ obeys the power-law decay $|u_{(j)}| \le C j^{-1/p}$ for all $j = 1, \dots, 2^n$, where $C > 0$ and $0 < p < 2$ are fixed constants. Then $\rho_\Omega(k) \le \rho_*$ holds for a truncation width $k$ **completely independent of $n$ (and $N = 2^n$)**:
- **$0 < p < 1$:** $\rho_\Omega(k) \le C \zeta(1/p)\, k^{-1/2}$, so $k = \lceil C^2 \zeta(1/p)^2 \rho_*^{-2} \rceil$.
- **$p = 1$:** $\rho_\Omega(k) \le C(2 + \ln k)\, k^{-1/2}$, so $k = \widetilde{O}(C^2 \rho_*^{-2})$ (eliminating the $(\ln N)^2 = \Theta(n^2)$ factor of [5]).
- **$1 < p < 2$:**
  $$\rho_\Omega(k) \le C\left(\frac{p}{p-1} + \sqrt{\frac{p}{2-p}}\right) k^{-\frac{2-p}{2p}}, \qquad k = \left\lceil \left[\frac{C}{\rho_*}\left(\frac{p}{p-1} + \sqrt{\frac{p}{2-p}}\right)\right]^{\frac{2p}{2-p}} \right\rceil.$$

*Proof.* For $0 < p < 1$, $\|u\|_1 \le C \sum_{j=1}^\infty j^{-1/p} = C\zeta(1/p)$, and invoke Lemma 1.1(2). For $1 \le p < 2$, invoke Lemma 1.1(3) at $s = \min(k, N)$:
$$\|u_{S_s(u)}\|_1 \le C\sum_{j=1}^k j^{-1/p} \le C\left(1 + \int_1^k x^{-1/p}\,dx\right) = \begin{cases} C(1 + \ln k), & p = 1, \\ C\left(\frac{p}{p-1}k^{1-1/p} - \frac{1}{p-1}\right) \le C\frac{p}{p-1}k^{1-1/p}, & 1 < p < 2, \end{cases}$$
and
$$\sigma_s(u)_2^2 \le C^2 \sum_{j=k+1}^\infty j^{-2/p} \le C^2 \int_k^\infty x^{-2/p}\,dx = \frac{C^2 p}{2 - p}\, k^{1 - 2/p}.$$
Taking square roots, dividing $\|u_{S_s(u)}\|_1$ by $\sqrt{k}$, and adding yields both bounds. $\square$

**Certified exponential separation vs. [5] and [3].** For the normalized power-law state $u_j = c_n j^{-2/3}$ ($j = 1, \dots, 2^n$, $p = 3/2$, $C = 1$ since $\sum_{j=1}^N j^{-4/3} \ge 1$ for $N \ge 1$), $\|u\|_0 = 2^n$ and $\|u\|_1^2 = \Theta(2^{2n/3})$ grows exponentially in $n$. Using exact integral bounds verified in `flint.arb` with outward `Decimal` rounding (`ROUND_FLOOR`/`ROUND_CEILING`) at $\rho_* = 10^{-2}$:
- Dimension-free weak-$\ell_{3/2}$ width: $k_{\mathrm{w}\ell_{3/2}} = 11{,}227{,}844{,}616{,}523{,}163$ (independent of $n$); for $p = 1$, $k_{\mathrm{w}\ell_1} = 2{,}842{,}684$.
- Comparison at equal $\rho_* = 10^{-2}$ against the $\ell_1$ relaxation $k_{\ell_1}(\rho_*) = \|u\|_1^2 / \rho_*^2$ (Lemma 1.1(2)) and directly against [5, Theorem 2.1]'s $k_{\mathrm{est}} = 64\chi_\Omega\alpha^2 / (\delta_\Omega\varepsilon^2) = \|u\|_1^2 / (4\rho_*^2)$ at $\rho_* = \sqrt{\delta_\Omega}\,\varepsilon / (16\alpha)$ ($4\times$ smaller):

| $n$ ($N = 2^n$) | $\|u\|_1^2$ certified interval | $k_{\ell_1}$ lower bound | $k_{\ell_1} / k_{\mathrm{w}\ell_{3/2}}$ lower bound | $k_{\mathrm{est}}$ ([5, Thm 2.1]) lower bound | $k_{\mathrm{est}} / k_{\mathrm{w}\ell_{3/2}}$ lower bound |
|---:|---|---|---|---|---:|
| $16$ | $[3544.1,\; 4836.6]$ | $\ge 3.5441\times 10^{7}$ | $\ge 3.1565\times 10^{-9}$ | $\ge 8.8603\times 10^{6}$ | $\ge 7.8914\times 10^{-10}$ |
| $32$ | $[5.9404\times 10^{6},\; 7.9252\times 10^{6}]$ | $\ge 5.9404\times 10^{10}$ | $\ge 5.2908\times 10^{-6}$ | $\ge 1.4851\times 10^{10}$ | $\ge 1.3227\times 10^{-6}$ |
| $64$ | $[1.5708\times 10^{13},\; 2.0945\times 10^{13}]$ | $\ge 1.5708\times 10^{17}$ | $\ge 13.99$ | $\ge 3.9270\times 10^{16}$ | $\ge 3.4976$ |
| $128$ | $[1.0966\times 10^{26},\; 1.4623\times 10^{26}]$ | $\ge 1.0966\times 10^{30}$ | $\ge 9.7674\times 10^{13}$ | $\ge 2.7416\times 10^{29}$ | $\ge 2.4418\times 10^{13}$ |

Moreover, the exponent $\frac{2p}{2-p}$ in $1/\rho_*$ is optimal for the weak-$\ell_p$ class: for $u_j = c_n j^{-1/p}$ ($1 < p < 2$) and $2k \le N$, $\sigma_k(u)_2^2 \ge c_n^2 \sum_{j=k+1}^{2k} j^{-2/p} \ge c_n^2 2^{-2/p} k^{1 - 2/p}$, so by Lemma 1.1(4), $\rho(k) = \Omega(k^{-(2-p)/(2p)})$.

---

### Corollary 2.2 (Extensive weakly correlated product states: super-polynomial separation)

For fixed $c > 0$ and integer $m > c$, consider the $m$-qubit product state
$$|\Psi_m\rangle = \left(\sqrt{1 - \frac{c}{m}}\,|0\rangle + \sqrt{\frac{c}{m}}\,|1\rangle\right)^{\otimes m},$$
which is the unique ground state of the decoupled 1-local Hamiltonian $H_m = \sum_{j=1}^m (I - |\phi_j\rangle\langle\phi_j|)$ with gap $\Delta = 1$, $\alpha = \Theta(m)$, and guiding-state overlap $\delta = |\langle 0^{\otimes m} | \Psi_m \rangle|^2 = (1 - c/m)^m \to e^{-c} = \Omega(1)$. Then:
1. $\|\Psi_m\|_1^2 = (\sqrt{1 - c/m} + \sqrt{c/m})^{2m} = \exp(2\sqrt{cm} - 2c + O(m^{-1/2})) = e^{\Theta(\sqrt{m})}$ (since $(\sqrt{1-\epsilon} + \sqrt{\epsilon})^2 = 1 + 2\sqrt{\epsilon} - \epsilon^{3/2} + O(\epsilon^{5/2})$ and $\ln(1 + v) = v - v^2/2 + O(v^3)$ give $2\sqrt{\epsilon} - 2\epsilon + O(\epsilon^{3/2})$).
2. For any $\tau \in (0, 1)$, letting $r \ge c$ satisfy $(ec/r)^r \le \tau^2$ and setting $s = \sum_{j=0}^r \binom{m}{j} \le (em/r)^r$, we have $\sigma_s(\Psi_m)_2 \le \tau$. Hence at $\rho_* = 1/(64 m)$ and $\tau = \rho_*/2 = 1/(128 m)$, choosing $r = O(\frac{\log m}{\log\log m})$ achieves $\rho_{\Psi_m}(k) \le \rho_*$ with
   $$k_{\mathrm{eff}} = \left\lceil \frac{4s}{\rho_*^2} \right\rceil \le (128 m)^2 \left(\frac{em}{r}\right)^r = m^{O(\log m / \log\log m)} \ll e^{\Theta(\sqrt{m})}.$$

*Proof.* The Hamming weight $W$ of a computational-basis sample from $|\Psi_m\rangle$ is $\mathrm{Binomial}(m, c/m)$, so for any $t > 0$, $\mathbb{E}[e^{tW}] = (1 + \frac{c}{m}(e^t - 1))^m \le \exp(c(e^t - 1))$. Setting $e^t = r/c$ ($r > c$) gives $\Pr[W > r] \le e^{-tr + c(r/c - 1)} = e^{-c}(ec/r)^r \le (ec/r)^r$. The standard bound $\sum_{j=0}^r \binom{m}{j} \le (em/r)^r$ for $1 \le r \le m$ follows from $(\frac{r}{m})^r \sum_{j=0}^r \binom{m}{j} \le \sum_{j=0}^r \binom{m}{j}(\frac{r}{m})^j \le (1 + \frac{r}{m})^m \le e^r$. Applying Lemma 1.1(3) with $\tau = \rho_*/2$ and $\sqrt{s/k} \le \rho_*/2$ completes the proof. $\square$

Certified `flint.arb` bounds ($c = 1$, $\rho_* = 1/(64 m)$):

| $m$ | $r$ | $\log_{10}(\|\Psi_m\|_1^2)$ lower bound | $\log_{10}(k_{\mathrm{eff}})$ upper bound | $k_{\mathrm{eff}} < \|\Psi_m\|_1^2$? |
|---:|---:|---:|---:|:---:|
| $10^2$ | $13$ | $\ge 7.8818$ | $\le 25.379$ | No |
| $10^3$ | $15$ | $\ge 26.62$ | $\le 44.088$ | No |
| $10^4$ | $16$ | $\ge 85.997$ | $\le 63.898$ | **Yes** |
| $10^6$ | $20$ | $\ge 867.72$ | $\le 118.88$ | **Yes** |

*(Scope remark: $H_m$ is a decoupled 1-local sum solvable classically in $O(m)$ time; this example specifically isolates why $\|\psi\|_1^2$ fails to yield polynomial scaling even for an exact weakly correlated product state with $\delta = \Omega(1)$ and $\Delta = 1$ in the extensive regime discussed by Lee et al. [1].)*

---

### Corollary 2.3 (Sharp quadratic SKQD projection bound and partial dequantization of SKQD)

1. **(Exact sharp projection bound)** Let $|\phi_0\rangle$ be any normalized ground state of a Hermitian operator $H$ with energy $E_0$ and maximum eigenvalue $\lambda_{\max}(H)$. For any subset $S \subseteq [N]$ with $\alpha_S := \|\Pi_S \phi_0\|_2^2 \in (0, 1]$ and $\tau^2 := 1 - \alpha_S$, the normalized projection $|\widetilde{\phi}_S\rangle := \Pi_S \phi_0 / \sqrt{\alpha_S}$ obeys
   $$0 \le \langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0 = \frac{\langle (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} | (H - E_0) | (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} \rangle}{\alpha_S} \le \bigl(\lambda_{\max}(H) - E_0\bigr)\tau^2 \le 2\|H\|(1 - \alpha_S).$$
   Equality holds for every $\tau \in (0, 1)$ in $(\lambda_{\max}(H) - E_0)(1 - \alpha_S)$ on the rank-1 operator $H = \Lambda |\phi_1\rangle\langle\phi_1|$ with $|\phi_0\rangle = \sqrt{1 - \tau^2}|0\rangle + \tau|1\rangle$, $|\phi_1\rangle = \tau|0\rangle - \sqrt{1 - \tau^2}|1\rangle$, $S = \{0\}$ (and in $2\|H\|(1 - \alpha_S)$ on the shifted rank-2 operator $H = \Lambda(|\phi_1\rangle\langle\phi_1| - |\phi_0\rangle\langle\phi_0|)$, which satisfies $\|H\| = \Lambda$ and $\lambda_{\max}(H) - E_0 = 2\Lambda$). This improves the $2\sqrt{2}\|H\|(1 - \sqrt{\alpha_S})^{1/2}$ bound of Yu et al. [4, Lemma `lem:conc-error-bound`] (from [8, App. B.1]) quadratically in $\tau$.
2. **(Dequantization of SKQD under $\tau \le \frac{\sqrt{\delta_\Omega}\,\varepsilon}{32\alpha}$)** Suppose $\Omega = \operatorname{span}\{\psi\}$ satisfies Yu et al.'s [4] $(\alpha_s, \beta_s)$-sparsity with tail $\tau := \sqrt{1 - \alpha_s}$.
   - If $\tau \le \frac{\sqrt{\delta_\Omega}\,\varepsilon}{32\alpha}$ (with $0 < \varepsilon < 2\alpha$), then choosing $k = \lceil 1024\, s \alpha^2 / (\delta_\Omega \varepsilon^2) \rceil$ gives $\rho_\Omega(k) \le \sqrt{s/k} + \tau \le \frac{\sqrt{\delta_\Omega}\,\varepsilon}{16\alpha}$, so Theorem 1a deterministically estimates $E_0$ to additive error $\varepsilon$ in time $\widetilde{O}(M S_0 + s M \alpha^3 / (\delta_\Omega \varepsilon^3))$—requiring **neither** the spectral gap $\Delta$, **nor** the entry floor $\beta_s$, **nor** bounded $\|\psi\|_1^2$ or $\|\psi\|_0$.
   - If $\tau \le \frac{\gamma}{2}\min(\frac{\sqrt{\delta_\Omega}}{4}, \frac{\sqrt{\eta}}{3})$, then Theorem 1b deterministically prepares an explicit vector with fidelity $\ge 1 - \eta$ in time $\widetilde{O}(M S_0 + s M \alpha^3 \Delta^{-3}\max(\delta_\Omega^{-1}, \eta^{-1}))$.

*Proof of (1).* Set $M := H - E_0 \succeq 0$. Since $M\phi_0 = 0$ and $\phi_S = \phi_0 - \phi_{S^c}$, we have $\langle \phi_S | M | \phi_S \rangle = \langle \phi_{S^c} | M | \phi_{S^c} \rangle = \langle (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} | M | (I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c} \rangle$. Since $\langle \phi_0, \phi_{S^c} \rangle = \|\phi_{S^c}\|_2^2 = \tau^2$,
$$\|(I - |\phi_0\rangle\langle\phi_0|)\phi_{S^c}\|_2^2 = \tau^2 - \tau^4 = \tau^2(1 - \tau^2) = \alpha_S \tau^2.$$
Applying $\|M\| = \lambda_{\max}(H) - E_0 \le 2\|H\|$ and dividing by $\alpha_S$ yields the result. (2) follows directly from Lemma 1.1(3) and Theorems 1a–1b. $\square$

Certified `flint.arb` comparison of upper bounds on $(\langle \widetilde{\phi}_S | H | \widetilde{\phi}_S \rangle - E_0)/\|H\|$:

| $\tau$ | Ours ($2\tau^2$) | Yu et al. [4] ($2\sqrt{2}(1 - \sqrt{1 - \tau^2})^{1/2}$) | Improvement ratio |
|---:|---|---|---:|
| $0.5$ | $[0.5, 0.5]$ | $[1.0352, 1.0353]$ | $\ge 2.0705\times$ |
| $0.1$ | $[0.019999, 0.020001]$ | $[0.20025, 0.20026]$ | $\ge 10.012\times$ |
| $0.01$ | $[1.9999\times 10^{-4}, 2.0001\times 10^{-4}]$ | $[0.02, 0.020001]$ | $\ge 100\times$ |
| $0.001$ | $[1.9999\times 10^{-6}, 2.0001\times 10^{-6}]$ | $[0.002, 0.0020001]$ | $\ge 1000\times$ |

---

## 4. Sharpness and Obstructions: Why $\sqrt{\delta}$ Cannot Be Removed

Corollary 2.3 leaves a gap between $\tau \le \frac{\sqrt{\delta_\Omega}\,\varepsilon}{32\alpha}$ (where deterministic TPM succeeds in polynomial time) and SKQD's hypothesis $\tau \le \frac{\varepsilon}{c\alpha}$ [4] (missing a single factor of $\sqrt{\delta_\Omega}$). We prove that **neither** TPM **nor** any polynomial-time classical algorithm (under Factoring hardness) can close this gap in general.

### Theorem 3a (Exact TPM failure threshold at $\tau > \tau_{\mathrm{crit}}$)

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

*(Concrete exact instance verified in `Fraction` and `flint.arb`: $\lambda = 10, \Delta = 1, \delta = 1/100, k = 4, \tau = 1/5 > \tau_{\mathrm{crit}} \in [0.110981, 0.110982]$, $r_{\min} \in [1.77967, 1.77968]$, $r = 2 \ge \tau^2/(1 - \tau^2) = 1/24$, $\dim = 7$, exact $y_d^2 = 14.0475 > y_w^2 = 12.5$, $\langle \psi | v_1 \rangle = 0$. Scope caveat: $H$ is non-local and $v_{\mathrm{in}}$ has support $1 + k + r$; Theorem 3a establishes sharpness of the abstract TPM truncation threshold $\tau = O(\sqrt{\delta})$.)*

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

*All blocks $z \neq z^*$:* Here $d_z \ge 1$, so for any unit vector $v = a|\pi_w\rangle + b|\pi_w^\perp\rangle$, using $(x + y)^2 \ge \frac{1}{2}x^2 - y^2$,
$$v^\dagger(L_w + |T\rangle\langle T|)v \ge \lambda_2(L_w) b^2 + (a\pi_T + b s_T)^2 \ge \frac{\pi_T^2}{2} a^2 + (\lambda_2(L_w) - s_T^2) b^2 \ge \frac{1}{9 T^2},$$
since $\tau \le \frac{1}{8192 \cdot 12\, T^2}$ implies $s_T^2 \le \tau^2 \le \frac{1}{9T^2} \le \frac{1}{2}\lambda_2(L_w)$ and $\pi_T^2 \ge 4/5$. Thus $\Delta(H_0) \ge \frac{1}{9 T^2}$.

*Block $z^*$ when $\mathrm{bit}_k(p) = 0$:* $E_0 = 0$, the unique ground state is $|\psi\rangle = W(|\pi_w\rangle|z^*\rangle)$, the gap is $\Delta(H_{N,k}) \ge \frac{1}{9T^2} > \frac{1}{12T^2}$, the concentration is $|\langle T, z^* | \psi \rangle|^2 = \pi_T^2 = \frac{1}{1+\tau^2} \ge 1 - \tau^2 \ge 1 - 3\tau^2$, and the guiding overlap is $|\langle 0, 0^{m_{\mathrm{sys}}} | \psi \rangle|^2 = \frac{1}{T + w_T^2}|\langle 0^{m_{\mathrm{sys}}} | U_N^\dagger | z^* \rangle|^2 = \frac{\tau^2(1-\eta_0)^2}{T(1+\tau^2)} \ge \frac{\tau^2}{2T}$.

*Block $z^*$ when $\mathrm{bit}_k(p) = 1$:* The operator is $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$ with $\gamma_{\mathrm{bit}} = \frac{1}{36T^2}$. Testing $|\pi_w\rangle$ gives $E_0 \le \gamma_{\mathrm{bit}}\pi_T^2 \le \gamma_{\mathrm{bit}} = \frac{1}{36T^2} < \frac{1}{9T^2}$, so the unique ground state lies in block $z^*$. For any unit vector $v = a|\pi_w\rangle + b|\pi_w^\perp\rangle$,
$$v^\dagger(L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)v \ge \frac{\gamma_{\mathrm{bit}}\pi_T^2}{2} a^2 + (\lambda_2(L_w) - \gamma_{\mathrm{bit}} s_T^2) b^2 \ge \frac{\gamma_{\mathrm{bit}}}{4} = \frac{1}{144 T^2},$$
using $\pi_T^2 \ge 1/2$ and $\lambda_2(L_w) - \gamma_{\mathrm{bit}} s_T^2 > \frac{1}{6T^2} > \frac{\gamma_{\mathrm{bit}}}{2}$. Since $\gamma_{\mathrm{bit}} H_{\mathrm{bit}} \succeq 0$, Weyl's inequality gives $\lambda_2(H_{N,k}) \ge \lambda_2(H_0) \ge \frac{1}{9T^2}$, so $\Delta(H_{N,k}) \ge \frac{1}{9T^2} - \frac{1}{36T^2} = \frac{1}{12T^2}$.

*Concentration ($\mathrm{bit}_k(p) = 1$):* Write the ground eigenvector of $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$ as $\vec{\psi} = a|\pi_w\rangle + b|\pi_w^\perp\rangle$ with global phase chosen so $a \ge 0$, unit vector $|\pi_w^\perp\rangle \perp |\pi_w\rangle$, and real $b_1 := \langle \phi_1 | \vec{\psi} \rangle \in [-b, b]$ where $|\phi_1\rangle := (1 + \tau^2)^{-1/2}(T^{-1/2}\sum_{t=0}^{T-1}|t\rangle - \tau|T\rangle)$ is the unit vector in $\operatorname{span}\{|\pi_w\rangle, |T\rangle\}$ orthogonal to $|\pi_w\rangle$ with $\langle T | \phi_1 \rangle = -s_T$ (so $\langle T | \vec{\psi} \rangle = a\pi_T - b_1 s_T$ and $b_1^2 \le b^2$; note $\vec{\psi}$ is real positive by Perron–Frobenius below). Notice $|\pi_w\rangle$ is not an eigenvector of $L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|$, so $E_0 < \gamma_{\mathrm{bit}}\pi_T^2$ strictly. If $b_1 \le 0$, then using $a^2 = 1 - b^2$ and $\lambda_2(L_w) > \gamma_{\mathrm{bit}}\pi_T^2$,
$$\vec{\psi}^\dagger(L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)\vec{\psi} \ge \lambda_2(L_w)b^2 + \gamma_{\mathrm{bit}}(a\pi_T + |b_1|s_T)^2 \ge \gamma_{\mathrm{bit}}\pi_T^2 + \bigl(\lambda_2(L_w) - \gamma_{\mathrm{bit}}\pi_T^2\bigr)b^2 \ge \gamma_{\mathrm{bit}}\pi_T^2,$$
a contradiction. Thus $0 < b_1 \le b$. From $\lambda_2(L_w)b^2 + \gamma_{\mathrm{bit}}\bigl((1 - b^2)\pi_T^2 - 2ab_1\pi_T s_T + b_1^2 s_T^2\bigr) \le \gamma_{\mathrm{bit}}\pi_T^2$ and $b_1 \le b$,
$$\bigl(\lambda_2(L_w) - \gamma_{\mathrm{bit}}\pi_T^2\bigr)b^2 + \gamma_{\mathrm{bit}} s_T^2 b_1^2 \le 2\gamma_{\mathrm{bit}}\pi_T s_T a b_1 \le 2\gamma_{\mathrm{bit}}\pi_T s_T a b \implies b \le \frac{2\gamma_{\mathrm{bit}}\tau}{\lambda_2(L_w) - \gamma_{\mathrm{bit}}} \le \frac{2}{7}\tau.$$
Hence $|\langle T, z^* | \psi \rangle| = \psi_T = a\pi_T - b_1 s_T \ge a\pi_T - b s_T \ge (1 - \tau^2/2)(1 - b^2) - b\tau \ge 1 - \frac{85}{98}\tau^2 > 1 - \tau^2$, giving $|\langle T, z^* | \psi \rangle|^2 \ge 1 - 2\tau^2 \ge 1 - 3\tau^2$.

*Guiding overlap ($\mathrm{bit}_k(p) = 1$):* The matrix $\alpha_{\mathrm{ub}} I - (L_w + \gamma_{\mathrm{bit}}|T\rangle\langle T|)$ is irreducible and nonnegative, so by Perron–Frobenius $\psi_t > 0$ for all $t = 0, \dots, T$. Since $E_0 > 0$, row $t = 0$ gives $\frac{1}{2}(\psi_0 - \psi_1) = E_0\psi_0 > 0$, and inductively rows $1 \le t \le T-2$ give $\frac{1}{2}(\psi_t - \psi_{t+1}) = \frac{1}{2}(\psi_{t-1} - \psi_t) + E_0\psi_t > 0$, so $\psi_0 > \psi_1 > \dots > \psi_{T-1} > 0$. Row $T-1$ gives
$$\frac{w_T^2}{1 + w_T^2}\psi_{T-1} = \frac{w_T}{1 + w_T^2}\psi_T + \frac{1}{2}(\psi_{T-2} - \psi_{T-1}) + E_0\psi_{T-1} > \frac{w_T}{1 + w_T^2}\psi_T,$$
so $\psi_0 > \psi_{T-1} > \psi_T / w_T = (\tau / \sqrt{T})\psi_T$. Therefore
$$\delta = |\langle 0, 0^{m_{\mathrm{sys}}} | \psi \rangle|^2 = \psi_0^2(1 - \eta_0)^2 > \frac{\tau^2}{T}(1 - 3\tau^2)(1 - \eta_0)^2 \ge \frac{\tau^2}{2T} = \frac{1}{\operatorname{poly}(n)}.$$

**Step 5 (SKQD condition and Factoring reduction).** Since $\alpha_1 = \beta_1 \ge 1 - 3\tau^2 \ge 1/2$ and $1 - \sqrt{1 - 3\tau^2} = \frac{3\tau^2}{1 + \sqrt{1 - 3\tau^2}} \le 3\tau^2$,
$$\sqrt{8}\,\|H_{N,k}\|(1 - \sqrt{\alpha_1})^{1/2} \le \sqrt{24}\,\alpha_{\mathrm{ub}}\tau < 5\alpha_{\mathrm{ub}}\cdot\frac{1}{8192\,c\,T^2\alpha_{\mathrm{ub}}} < \frac{1}{800\,c\,T^2} = \frac{\varepsilon}{2c}.$$
Since $E_0(\mathrm{bit}_k(p) = 0) = 0$ and $E_0(\mathrm{bit}_k(p) = 1) \ge \frac{1}{144 T^2} > 2\varepsilon = \frac{1}{200 T^2}$, estimating $E_0$ to additive error $\varepsilon$ determines $\mathrm{bit}_k(p)$ unambiguously. Boosting success probability to $\ge 1 - \frac{1}{3n}$ via $O(\log n)$ repetitions and applying the algorithm to $k = 0, \dots, n - 1$ recovers $p$ (and thus factors $N$) with probability $\ge 2/3$ in $\operatorname{poly}(n)$ time. $\square$

*(Scope caveat: Theorem 3b proves a hardness obstruction for the **general** 5-local $(\alpha_1, \beta_1)$-sparse GLHP with $\tau = \varepsilon / (c'\alpha)$ and $\delta = \Theta(\tau^2/T)$, NOT for a chemically relevant molecular electronic-structure Hamiltonian. It shows that dequantizing SKQD in full generality requires the stronger $\tau \le c\sqrt{\delta}\,\varepsilon/\alpha$ condition of Corollary 2.3 unless Integer Factorization $\in \mathsf{BPP}$.)*

---

## 5. Exact Ab Initio Molecular Benchmark: Linear STO-3G $\mathrm{H}_L$ Chains

To connect Theorems 1–3 back to actual molecular electronic-structure Hamiltonians, we benchmark 1D linear hydrogen chains $\mathrm{H}_L$ ($L = 2, 4, 6, 8$, half-filled $S_z = 0$ sector, $\dim = \binom{L}{L/2}^2$) in the STO-3G minimal Gaussian basis using textbook 6-digit parameters ($\zeta = 1.24$, [13, 14]), with exact analytic integrals, symmetric Löwdin orthogonalization, RHF, exact Jordan–Wigner Pauli decomposition (`M`, $\alpha_{\mathrm{el}} = \sum_j |h_j|$ including the electronic identity term), exact FCI ($E_0, E_1, \Delta, \delta_{\mathrm{HF}}$), exact $\|\Psi_0\|_0$, $\|\Psi_0\|_1^2$, exact $K$-functional $\rho(k) = K(\Psi_0, \sqrt{k}; \ell_1, \ell_2)/\sqrt{k}$, its computable top-$k$ upper bound $\widehat{\rho}(k)$ (Lemma 1.1(4)), and actual TPM chemical-accuracy ($1.6\text{ mHa}$) truncation width $k_{\mathrm{TPM}}$ starting from the HF determinant (for $L \le 6$).

**Certified `flint.arb` benchmark for $\mathrm{H}_2$ ($R = 1.4\text{ Bohr}$, using exact 6-digit textbook STO-3G parameters; outward `ROUND_FLOOR`/`ROUND_CEILING`):**
- $E_{\mathrm{HF}} \in [-1.11671428,\; -1.11671427]\text{ Ha}$ (note: matches the textbook value $-1.11671\text{ Ha}$ [14] to 6 digits; $S_{00} = 1.0000014$ reflects the 6-digit contraction rounding),
- $E_{\mathrm{FCI}} \in [-1.13727591,\; -1.1372759]\text{ Ha}$,
- $\Delta = E_1 - E_0 \in [0.605467703,\; 0.605467704]\text{ Ha}$,
- $\delta_{\mathrm{HF}} \in [0.987295187,\; 0.987295188]$,
- $\|\Psi_0\|_1^2 \in [1.22399464,\; 1.22399465]$.

The Jordan–Wigner Pauli matrices were cross-checked directly against the exact FCI Hamiltonian eigenvalues for both $\mathrm{H}_2$ and $\mathrm{H}_4$ at $R = 1.4\text{ Bohr}$ (agreement $< 10^{-10}\text{ Ha}$).

| $L$ | $R$ (Bohr) | $E_{\mathrm{FCI}}$ (Ha) | $\Delta$ (Ha) | $\delta_{\mathrm{HF}}$ | $\|\Psi_0\|_0$ | $\|\Psi_0\|_1^2$ | $M$ | $\alpha_{\mathrm{el}}$ | $k$ | $\rho(k)$ | $\widehat{\rho}(k)$ | $\|\Psi_0\|_1/\sqrt{k}$ | Ratio | $k_{\mathrm{TPM}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $2$ | $1.4$ | $-1.137276$ | $0.6055$ | $0.98730$ | $2$ | $1.224$ | $15$ | $2.70$ | $1$ | $1.0000$ | $1.1063$ | $1.1063$ | $1.11\times$ | $2$ |
| $2$ | $3.0$ | $-0.985157$ | $0.0845$ | $0.84712$ | $2$ | $1.720$ | $15$ | $2.01$ | $1$ | $1.0000$ | $1.3114$ | $1.3114$ | $1.31\times$ | $2$ |
| $2$ | $4.0$ | $-0.943778$ | $0.0164$ | $0.67804$ | $2$ | $1.934$ | $15$ | $1.84$ | $1$ | $1.0000$ | $1.3908$ | $1.3908$ | $1.39\times$ | $2$ |
| $4$ | $1.4$ | $-2.139443$ | $0.4114$ | $0.97402$ | $20$ | $2.030$ | $185$ | $11.21$ | $4$ | $0.6275$ | $0.6788$ | $0.7124$ | $1.14\times$ | $16$ |
| $4$ | $2.2$ | $-2.115718$ | $0.1618$ | $0.89464$ | $20$ | $3.565$ | $185$ | $9.10$ | $4$ | $0.7492$ | $0.8644$ | $0.9441$ | $1.26\times$ | $16$ |
| $4$ | $3.0$ | $-1.970870$ | $0.0555$ | $0.70122$ | $20$ | $6.408$ | $185$ | $7.90$ | $4$ | $0.8910$ | $1.1083$ | $1.2657$ | $1.42\times$ | $16$ |
| $4$ | $4.0$ | $-1.887903$ | $0.0109$ | $0.43408$ | $20$ | $9.622$ | $185$ | $7.04$ | $4$ | $0.9809$ | $1.3109$ | $1.5510$ | $1.58\times$ | $16$ |
| $6$ | $1.4$ | $-3.143508$ | $0.3132$ | $0.95940$ | $200$ | $4.480$ | $919$ | $26.15$ | $16$ | $0.4154$ | $0.4656$ | $0.5291$ | $1.27\times$ | $64$ |
| $6$ | $2.2$ | $-3.170202$ | $0.1204$ | $0.84060$ | $200$ | $13.014$ | $919$ | $21.00$ | $16$ | $0.5856$ | $0.7024$ | $0.9019$ | $1.54\times$ | $128$ |
| $6$ | $3.0$ | $-2.957646$ | $0.0414$ | $0.57328$ | $200$ | $36.612$ | $919$ | $18.30$ | $16$ | $0.8016$ | $1.0238$ | $1.5127$ | $1.89\times$ | $200$ |
| $6$ | $4.0$ | $-2.832213$ | $0.0081$ | $0.27200$ | $200$ | $69.848$ | $919$ | $16.38$ | $16$ | $0.9530$ | $1.2889$ | $2.0894$ | $2.19\times$ | $200$ |
| $8$ | $1.4$ | $-4.149425$ | $0.2533$ | $0.94401$ | $2468$ | $11.960$ | $2913$ | $47.91$ | $16$ | $0.4535$ | $0.5272$ | $0.8646$ | $1.91\times$ | — |
| $8$ | $3.0$ | $-3.944748$ | $0.0330$ | $0.46479$ | $2468$ | $261.838$ | $2913$ | $33.55$ | $16$ | $0.8706$ | $1.1508$ | $4.0454$ | $4.65\times$ | — |
| $8$ | $4.0$ | $-3.776585$ | $0.0065$ | $0.16849$ | $2468$ | $639.896$ | $2913$ | $30.29$ | $16$ | $0.9855$ | $1.3352$ | $6.3240$ | $6.42\times$ | — |

Key observations:
1. Across every $L \ge 4$ geometry, $\rho(k)$ is strictly tighter than the $\ell_1$ bound $\|\Psi_0\|_1/\sqrt{k}$ (by $1.91\times$ at equilibrium $\mathrm{H}_8$ and $6.42\times$ at stretched $\mathrm{H}_8$, $R = 4.0\text{ Bohr}$), and remains strictly nontrivial ($< 1$) even at $k = 16 \ll \|\Psi_0\|_0 = 2468$ where $\|\Psi_0\|_1 / \sqrt{16} = 6.3240 \gg 1$.
2. In stretched $\mathrm{H}_L$ ($R = 4.0\text{ Bohr}$), $\|\Psi_0\|_1^2$ explodes exponentially ($1.934 \to 9.622 \to 69.848 \to 639.896$, tracking $\approx 0.26\,\|\Psi_0\|_0$ at $L = 8$), while $\delta_{\mathrm{HF}}$ decays exponentially ($0.67804 \to 0.43408 \to 0.27200 \to 0.16849$, factor $\approx 0.62$–$0.64$ per two H atoms). Thus neither exact sparsity [3], nor $\ell_1$-TPM [5], nor $K$-functional TPM (Theorem 1), nor HF-guided QPE/SKQD avoids exponential cost in the stretched-bond static-correlation limit of $\mathrm{H}_L$ (consistent with Lee et al. [1] and noting that 1D $\mathrm{H}_L$ is classically tractable via DMRG).

---

## 6. Open-Problem Status and Honest Limitations

This work is a **partial result** and does **not** resolve PC-234 unconditionally:
- It sharply delineates the classical-dequantization boundary for approximately sparse guided ground-state problems (Theorems 1a–1b, Corollaries 2.1–2.3, Theorems 3a–3b), directly addressing the approximate-sparsity regime left open between [3], [4], and [5].
- Theorem 3a uses a non-local Hamiltonian and dense $v_{\mathrm{in}}$; Theorem 3b assumes Integer Factorization $\notin \mathsf{BPP}$ and constructs a synthetic 5-local Hamiltonian rather than a Coulomb electronic-structure Hamiltonian.
- Whether any concrete, chemically relevant molecular Hamiltonian family exhibits an unconditional or widely-believed end-to-end exponential quantum advantage over *all* classical heuristics (including DMRG, coupled cluster, QMC, and tensor networks) remains **open**.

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
