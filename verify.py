#!/usr/bin/env python3
"""Self-contained exact and certified verification for PC-234 partial result.

Verifies:
  1. Symbolic identities (SymPy) for Theorem 1a/1b, Proposition 1.4 (finite
     precision), Corollary 2.3, and Theorem 3a/3b (incl. complex Step 4 bound
     with q = <T|pi_w^perp> and computable SKQD timestep rounding).
  2. Adversarial checks of Lemma 1.1 (K-functional equivalence) and Lemma 1.2
     (cosine and tangent truncation inequalities), empirical heavy-tailed TPM
     demo (with actual t_hit vs L_min), [2b] rank-one fixed-point rounding
     checks (nonqubit dims 9000, 600; NOT full finite-input-model tests), and
     [2c] genuine full-model n-qubit dyadic Pauli-list verification (including
     the H=-2^{-n^2} sum Z_j counterexample, recomputed-shift 2*eps_H matvec /
     eps_H final shift-back errors, and k < 2^n sparse Pauli-list TPM runs).
  3. Corollary 2.1 (weak-l_p exponential separation between sufficient
     truncation widths) with certified flint.arb + outward-rounded Decimal intervals.
  4. Corollary 2.2 (extensive m-dimer product state: ||Psi||_1^2 vs K-functional
     sufficient truncation width) with exact certified bounds.
  5. Corollary 2.3 (quadratic SKQD projection bound, credited to Ahn 2026
     Theorem A.2 / Eqs. A2-A3, plus rank-1/rank-2 equality witnesses and
     comparison vs Yu et al. 2025).
  6. Theorem 3a (exact Fraction/arb single-step TPM failure counterexample).
  7. Theorem 3b (biased-clock spectral gap, energy separation, concentration,
     arbitrary-vector q = <T|pi_w^perp> check, Perron-Frobenius overlap,
     Pauli 1-norm bounds, uniform b_clk-bit dyadic perturbation budget for all
     6 properties, computable SKQD timestep/simulation precision, arb T=2
     b_clk=57 certification, and full 64-dim toy Hamiltonian converted to an
     exact dyadic Pauli list including Krylov-sampling probability check).
  8. Section 5 (ab initio STO-3G linear H_L chains, L=2,4,6,8: exact RHF, JW
     Pauli 1-norm, exact FCI, ||Psi_0||_0, ||Psi_0||_1^2, K-functional rho(k)
     and rho_hat(k), and tested-grid TPM convergence with actual iteration
     counts; flint.arb residual certification for H_2).
"""

import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction

import flint
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla
import sympy as sp

flint.ctx.dps = 80


# ---------------------------------------------------------------------------
# Exact outward-rounding helpers (Decimal ROUND_FLOOR / ROUND_CEILING)
# ---------------------------------------------------------------------------

def arf_to_fraction(a):
    """Convert a finite flint.arb point (mid or rad) to an exact Fraction."""
    man, exp = a.man_exp()
    man = int(man)
    exp = int(exp)
    if man == 0:
        return Fraction(0, 1)
    if exp >= 0:
        return Fraction(man << exp, 1)
    return Fraction(man, 1 << (-exp))


def arb_bounds_fraction(x):
    """Return exact (lo, hi) Fractions guaranteed to enclose the flint.arb ball x."""
    mid = arf_to_fraction(x.mid())
    rad = arf_to_fraction(x.rad())
    assert rad >= 0
    return mid - rad, mid + rad


def round_frac_decimal(q, sig=6, rounding=ROUND_FLOOR):
    """Round an exact Fraction q to `sig` significant digits with explicit rounding."""
    if q == 0:
        return Decimal("0")
    neg = q < 0
    aq = -q if neg else q
    # Compute Decimal with high precision first, check exact sign of rounding error.
    with localcontext() as ctx:
        ctx.prec = max(120, sig + 40)
        d = Decimal(aq.numerator) / Decimal(aq.denominator)
        # Find decimal exponent of leading digit.
        e = d.adjusted()
        quant = Decimal(f"1e{e - sig + 1}")
        if rounding == ROUND_FLOOR:
            r_dir = ROUND_CEILING if neg else ROUND_FLOOR
        else:
            r_dir = ROUND_FLOOR if neg else ROUND_CEILING
        dr = d.quantize(quant, rounding=r_dir)
        out = -dr if neg else dr
    # Certify exact containment against q!
    out_q = Fraction(out)
    if rounding == ROUND_FLOOR:
        if out_q > q:
            # Step one ulp downward and re-assert.
            with localcontext() as ctx:
                ctx.prec = max(120, sig + 40)
                out = out - quant
            out_q = Fraction(out)
        assert out_q <= q, f"Outward floor failed: {out} > {float(q)}"
    else:
        if out_q < q:
            with localcontext() as ctx:
                ctx.prec = max(120, sig + 40)
                out = out + quant
            out_q = Fraction(out)
        assert out_q >= q, f"Outward ceil failed: {out} < {float(q)}"
    return out


def fmt_dec(d):
    """Format Decimal cleanly without dropping precision."""
    if d == 0:
        return "0"
    ad = abs(d)
    if Decimal("1e-3") <= ad < Decimal("1e6"):
        s = format(d, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return format(d, "e")


def fmt_arb_interval(x, sig=6):
    """Return outward-rounded [lo, hi] string enclosing flint.arb ball x."""
    lo_q, hi_q = arb_bounds_fraction(x)
    lo_d = round_frac_decimal(lo_q, sig=sig, rounding=ROUND_FLOOR)
    hi_d = round_frac_decimal(hi_q, sig=sig, rounding=ROUND_CEILING)
    assert Fraction(lo_d) <= lo_q <= hi_q <= Fraction(hi_d)
    return f"[{fmt_dec(lo_d)}, {fmt_dec(hi_d)}]"


def fmt_arb_lo(x, sig=6):
    lo_q, _ = arb_bounds_fraction(x)
    d = round_frac_decimal(lo_q, sig=sig, rounding=ROUND_FLOOR)
    assert Fraction(d) <= lo_q
    return fmt_dec(d)


def fmt_arb_hi(x, sig=6):
    _, hi_q = arb_bounds_fraction(x)
    d = round_frac_decimal(hi_q, sig=sig, rounding=ROUND_CEILING)
    assert Fraction(d) >= hi_q
    return fmt_dec(d)


def fmt_frac_interval(q_lo, q_hi, sig=6):
    lo_d = round_frac_decimal(q_lo, sig=sig, rounding=ROUND_FLOOR)
    hi_d = round_frac_decimal(q_hi, sig=sig, rounding=ROUND_CEILING)
    assert Fraction(lo_d) <= q_lo <= q_hi <= Fraction(hi_d)
    return f"[{fmt_dec(lo_d)}, {fmt_dec(hi_d)}]"


# ---------------------------------------------------------------------------
# 1. Exact SymPy Algebraic Verification
# ---------------------------------------------------------------------------

def verify_symbolic():
    print("=== [1] Symbolic Algebra Verification (SymPy) ===")
    x, gam, rho, a, b, lam, Del, tau, del_s = sp.symbols(
        "x gam rho a b lam Del tau del_s", real=True, nonnegative=True
    )

    # Lemma 1.2: (1 - r)^2 - (1 - 2r) = r^2 >= 0
    r = sp.Symbol("r", real=True)
    assert sp.expand((1 - r) ** 2 - (1 - 2 * r)) == r ** 2

    # Lemma 1.2: (b + sqrt(2) a rho)^2 - (b^2 + 2 a b rho + 2 a^2 rho^2) = 2(sqrt(2)-1) a b rho >= 0
    diff_tan = sp.expand((b + sp.sqrt(2) * a * rho) ** 2 - (b ** 2 + 2 * a * b * rho + 2 * a ** 2 * rho ** 2))
    assert sp.simplify(diff_tan - 2 * (sp.sqrt(2) - 1) * a * b * rho) == 0

    # Theorem 1a: 1 - (1 + x/2)^2 (1 - x) = x^2 (3 + x) / 4 >= 0 on [0, 1]
    assert sp.factor(1 - (1 + x / 2) ** 2 * (1 - x)) == x ** 2 * (x + 3) / 4

    # Theorem 1a: (1 + x/2)(1 - x/4) - (1 + x/8) = x(1 - x)/8 >= 0 on [0, 1]
    assert sp.factor((1 + x / 2) * (1 - x / 4) - (1 + x / 8)) == -x * (x - 1) / 8

    # Theorem 1a: for rho <= sqrt(delta)*x/8, sqrt(delta)<=1, x in (0,1):
    # rho^2 + rho/C <= x^2/64 + x/8 <= 9x/64 <= x/4
    assert Fraction(1, 64) + Fraction(1, 8) == Fraction(9, 64) < Fraction(1, 4)

    # Theorem 1a: ln(1 + u) >= u/2 for u in [0, 1/8] (check via u - u^2/2 >= u/2 for u <= 1,
    # and concavity: f(u) = ln(1+u) - u/2 has f(0)=0, f'(u) = 1/(1+u) - 1/2 > 0 on [0,1]).
    u = sp.Symbol("u", real=True)
    assert sp.simplify(sp.diff(sp.log(1 + u) - u / 2, u) - (1 - u) / (2 * (1 + u))) == 0

    # Theorem 1b: contraction recurrence f(x) = ((1-gam)*x + sqrt(2)*rho)/(1 - rho^2 - rho*(1-gam)*x)
    f = ((1 - gam) * x + sp.sqrt(2) * rho) / (1 - rho ** 2 - rho * (1 - gam) * x)
    fp = sp.simplify(sp.diff(f, x))
    fp_expected = (1 - gam) * (1 + (sp.sqrt(2) - 1) * rho ** 2) / (1 - rho ** 2 - rho * (1 - gam) * x) ** 2
    assert sp.simplify(fp - fp_expected) == 0

    # Derivative bound identity (adapted from Chandra-Wang-Zhang 2026 Lemma 4.3 / Appendix A):
    id_cwz = sp.expand((1 - 3 * gam / 8) * (1 - 5 * gam / 16) ** 2 - (1 - gam) * (1 + gam ** 2 / 16))
    assert sp.factor(id_cwz) == gam ** 2 * (53 * gam + 552) / 2048

    # Theorem 1b: check f(r) < r condition for r = 2*rho/gam
    r_sym = 2 * rho / gam
    lhs_r = sp.simplify((r_sym * (1 - rho ** 2 - rho * (1 - gam) * r_sym) - ((1 - gam) * r_sym + sp.sqrt(2) * rho)) / rho)
    # Must equal (2 - sqrt(2)) - 2 rho^2 (1 + 2(1-gam)/gam)/gam
    expected_r = (2 - sp.sqrt(2)) - (2 * rho ** 2 / gam) * (1 + 2 * (1 - gam) / gam)
    assert sp.simplify(lhs_r - expected_r) == 0
    # When rho <= gam*sqrt(delta)/4 <= gam/4: 2*rho^2/gam * (2-gam)/gam <= (2-gam)/8 <= 1/4?
    # Better: 1 + 2(1-gam)/gam = (2-gam)/gam; 2*rho^2/gam * (2-gam)/gam = 2*(rho/gam)^2*(2-gam) <= 2*(1/16)*2 = 1/4 < 2 - sqrt(2)
    # Even tighter: (2/16)*2 = 1/4 = 0.25, while 2 - sqrt(2) > 0.585.
    assert flint.arb(2) - flint.arb(2).sqrt() > flint.arb(1) / flint.arb(4)
    # Note: also check CWZ's exact bound 6*C^2 = 3/8 < 2 - sqrt(2):
    assert flint.arb(3) / flint.arb(8) < flint.arb(2) - flint.arb(2).sqrt()

    # Theorem 1b: check f(1/sqrt(delta)) < 1/sqrt(delta) <=> rho*(sqrt(2)*delta + 1 - gam + rho*sqrt(delta)) < gam*sqrt(delta)
    inv_sd = 1 / sp.sqrt(del_s)
    num_sd = sp.simplify(inv_sd * (1 - rho ** 2 - rho * (1 - gam) * inv_sd) - ((1 - gam) * inv_sd + sp.sqrt(2) * rho))
    exp_sd = (gam * sp.sqrt(del_s) - rho * (sp.sqrt(2) * del_s + 1 - gam + rho * sp.sqrt(del_s))) / del_s
    assert sp.simplify(num_sd - exp_sd) == 0
    # With del_s <= 1, gam in (0,1], rho <= gam*sqrt(del_s)/4 <= 1/4:
    # sqrt(2)*del_s + 1 - gam + rho*sqrt(del_s) <= sqrt(2) + 1 + 1/4 < 4.
    assert flint.arb(2).sqrt() + flint.arb(1) + flint.arb(1) / flint.arb(4) < flint.arb(4)

    # Theorem 3a: exact algebraic cancellation for c_0^2 + r*c_w^2
    c0 = -Del * sp.sqrt(del_s) * sp.sqrt(1 - tau ** 2) / (lam - Del)
    rcw2 = del_s * (lam - Del * tau ** 2) ** 2 / (tau ** 2 * (lam - Del) ** 2)
    sum_sq = sp.simplify(c0 ** 2 + rcw2)
    expected_sq = del_s * (lam ** 2 - Del * (2 * lam - Del) * tau ** 2) / (tau ** 2 * (lam - Del) ** 2)
    assert sp.simplify(sum_sq - expected_sq) == 0
    # Overlap <psi | v_in> = sqrt(1-tau^2)*c0 + tau*sqrt(r)*c_w = sqrt(del_s)
    ov = sp.simplify(sp.sqrt(1 - tau ** 2) * c0 + sp.sqrt(del_s) * (lam - Del * tau ** 2) / (lam - Del))
    assert sp.simplify(ov - sp.sqrt(del_s)) == 0
    # Entry 0 of A v_in = (lam - Del)*c0 + Del*sqrt(del_s)*sqrt(1-tau^2) = 0
    assert sp.simplify((lam - Del) * c0 + Del * sp.sqrt(del_s) * sp.sqrt(1 - tau ** 2)) == 0
    # Critical threshold check: sum_sq < 1 <=> tau^2 * ((lam-Del)^2 + del_s*Del*(2*lam-Del)) > del_s*lam^2
    ineq_diff = sp.expand(tau ** 2 * (lam - Del) ** 2 * (1 - expected_sq))
    ineq_target = sp.expand(tau ** 2 * ((lam - Del) ** 2 + del_s * Del * (2 * lam - Del)) - del_s * lam ** 2)
    assert sp.simplify(ineq_diff - ineq_target) == 0

    # Theorem 3b: check Yu et al. constant sqrt(24) < 5, and 5/8192 < 1/800
    assert flint.arb(24).sqrt() < flint.arb(5)
    assert Fraction(5, 8192) < Fraction(1, 800)

    # Proposition 1.4 (finite-precision Theorem 1a & 1b inequalities, rev-2 shift error)
    assert sp.simplify((1 - x / 4) * (1 + 3 * x / 8) - (1 + x / 16) - x * (2 - 3 * x) / 32) == 0
    # For x' = eps/(4*alpha) in (0, 1/2): 2 - 3*x' >= 1/2 > 0.
    assert sp.simplify((1 + x / 2 - x / 16) - (1 + 3 * x / 8) - x / 16) == 0
    # Matvec error budget with recomputed shift (2*eps_H <= eps_mv/4, eps_nrm <= 1/6):
    assert Fraction(1, 3) + Fraction(1, 4) * Fraction(7, 6) + Fraction(1, 3) == Fraction(23, 24) < Fraction(1, 1)
    # Part 1 IP + shift-back + optional output rounding budgets:
    assert Fraction(1, 384) + Fraction(7, 768) + Fraction(1, 16) == Fraction(19, 256)
    assert Fraction(1, 4) - Fraction(19, 256) - Fraction(1, 1024) == Fraction(179, 1024) > 0
    assert Fraction(3, 4) + Fraction(19, 256) + Fraction(1, 1024) == Fraction(845, 1024) < 1
    assert Fraction(1, 4) - Fraction(19, 256) - Fraction(1, 1024) - Fraction(1, 16) == Fraction(115, 1024) > 0
    assert Fraction(3, 4) + Fraction(19, 256) + Fraction(1, 1024) + Fraction(1, 16) == Fraction(909, 1024) < 1
    # Part 1 eps_mv simplification check: eps^2*delta_-/(256*alpha) < eps/128 < eps/16 (for eps < 2*alpha, delta_- <= 1)
    assert Fraction(2, 256) == Fraction(1, 128) < Fraction(1, 16)
    # Part 2 eps_nrm simplification check: 1/(1536*sqrt(2)) < 1/8
    assert flint.arb(1) / (flint.arb(1536) * flint.arb(2).sqrt()) < flint.arb(1) / flint.arb(8)
    # Part 2 optional energy evaluation shift-back bound: 1/8 + 1/3 + 7/6 = 13/8
    assert Fraction(1, 8) + Fraction(1, 3) + Fraction(7, 6) == Fraction(13, 8)
    assert flint.arb(1) / flint.arb(2).sqrt() - flint.arb(1) / flint.arb(4) > flint.arb(1) / flint.arb(4)
    assert flint.arb(1) / flint.arb(2).sqrt() * (flint.arb(511) / flint.arb(512)) > flint.arb(1) / flint.arb(2)
    # 1 - rho^2 + rho <= 2 for rho in [0, 1/4] (in fact <= 1 + rho <= 5/4 < 2)
    assert Fraction(1, 1) + Fraction(1, 4) < Fraction(2, 1)
    # Theorem 1b: 2*sqrt(q_max) = (gamma_-/(8*sqrt(2)))*min(sqrt(delta_-), sqrt(eta))
    # <= (gamma_-/2)*min(sqrt(delta_-)/4, sqrt(eta/2)/3)
    assert flint.arb(1) / (flint.arb(8) * flint.arb(2).sqrt()) <= flint.arb(1) / flint.arb(8)
    assert flint.arb(1) / (flint.arb(8) * flint.arb(2).sqrt()) <= flint.arb(1) / (flint.arb(6) * flint.arb(2).sqrt())
    # Theorem 3b Step 4 complex inequality: 2*|x+y|^2 + 2*|y|^2 - |x|^2 = |x+2*y|^2 >= 0
    xr, xi, yr, yi = sp.symbols("xr xi yr yi", real=True)
    lhs_c = 2 * ((xr + yr) ** 2 + (xi + yi) ** 2) + 2 * (yr ** 2 + yi ** 2) - (xr ** 2 + xi ** 2)
    rhs_c = (xr + 2 * yr) ** 2 + (xi + 2 * yi) ** 2
    assert sp.expand(lhs_c - rhs_c) == 0
    # Theorem 3b Step 5 dyadic perturbation budget constants:
    # sqrt(2)*3/16 < 1/3, (1 - 4*u/3)^2 >= 1 - 8*u/3 >= 1 - 3*u (for u in [0, 1/6]), 5/8192 < 1/1600
    assert flint.arb(3) * flint.arb(2).sqrt() / flint.arb(16) < flint.arb(1) / flint.arb(3)
    assert sp.expand((1 - 4 * u / 3) ** 2 - (1 - 8 * u / 3)) == 16 * u ** 2 / 9
    assert Fraction(8, 3) < Fraction(3, 1)
    assert Fraction(5, 8192) < Fraction(1, 1600)
    assert Fraction(1, 400) < Fraction(1, 300) < Fraction(1, 144) - Fraction(1, 400)
    # Theorem 3b SKQD filter error: eps_KQD/Delta_- <= 1/256 => 2*sqrt(2 - 2*sqrt(1 - 1/256)) < 1/4
    te_max = flint.arb(2) - flint.arb(2) * (flint.arb(1) - flint.arb(1) / flint.arb(256)).sqrt()
    assert flint.arb(2) * te_max.sqrt() < flint.arb(1) / flint.arb(4)
    # Rajakumar et al. (arXiv:2612.31330v1, Theorem 8) squared-tail comparison check:
    # For 0 < eps < 2*alpha and Lambda = alpha - E_0 <= 2*alpha, (sqrt(delta)*eps/(32*alpha))^2 < delta*eps/(8*Lambda)
    assert sp.simplify(del_s * x / 16 - (del_s * x ** 2 / 256) - del_s * x * (16 - x) / 256) == 0

    # Theorem 3b: check exact tridiagonal Neumann-Dirichlet eigenvalues D_T for T=1..20
    for T in range(1, 21):
        D = np.zeros((T, T))
        for t in range(T):
            D[t, t] = 2.0 if t > 0 else 1.0
            if t + 1 < T:
                D[t, t + 1] = -1.0
                D[t + 1, t] = -1.0
        evals = np.sort(la.eigvalsh(D))
        exact = np.sort([4.0 * math.sin((2 * j - 1) * math.pi / (2 * (2 * T + 1))) ** 2 for j in range(1, T + 1)])
        assert np.max(np.abs(evals - exact)) < 1e-12
        assert evals[0] >= 4.0 / (9.0 * T * T) - 1e-15

    # Theorem 3b: Pauli 1-norm exact check for arbitrary 2-qubit unitary and 3-qubit gate projector
    rng = np.random.default_rng(234)
    paulis_1 = [
        np.eye(2, dtype=complex),
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    paulis_2 = [np.kron(p, q) for p in paulis_1 for q in paulis_1]
    paulis_3 = [np.kron(p, q) for p in paulis_2 for q in paulis_1]

    def pauli_l1(mat, basis):
        d = mat.shape[0]
        return sum(abs(np.trace(P.conj().T @ mat) / d) for P in basis)

    # Random 2-qubit Haar-like unitaries via QR: ||U||_{Pauli,1} <= 4 always
    max_u_l1 = 0.0
    for _ in range(50):
        Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(Z)
        U = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
        assert np.max(np.abs(U @ U.conj().T - np.eye(4))) < 1e-13
        l1 = pauli_l1(U, paulis_2)
        max_u_l1 = max(max_u_l1, l1)
        assert l1 <= 4.0 + 1e-12

    # All 16 Boolean 2-input gates g: {0,1}^2 -> {0,1}: bad-pattern 3-qubit projector has Pauli-1-norm <= 4
    max_gate_l1 = 0.0
    for mask in range(16):
        P_bad = np.zeros((8, 8), dtype=complex)
        for ab in range(4):
            g_val = (mask >> ab) & 1
            bad_w = 1 - g_val
            idx = ab * 2 + bad_w
            P_bad[idx, idx] = 1.0
        l1 = pauli_l1(P_bad, paulis_3)
        max_gate_l1 = max(max_gate_l1, l1)
        assert l1 <= 4.0 + 1e-12

    # Check H_prop,t (5-qubit interior propagation term) Pauli-1-norm <= 5
    paulis_5 = [np.kron(p, q) for p in paulis_2 for q in paulis_3]
    P100 = np.zeros((8, 8), dtype=complex); P100[4, 4] = 1.0
    P110 = np.zeros((8, 8), dtype=complex); P110[6, 6] = 1.0
    E10 = np.zeros((8, 8), dtype=complex); E10[6, 4] = 1.0
    E01 = E10.conj().T
    max_prop_l1 = 0.0
    for wT in [1.0, 100.0]:
        p_c = wT * wT / (1.0 + wT * wT)
        q_c = 1.0 / (1.0 + wT * wT)
        r_c = wT / (1.0 + wT * wT)
        Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(Z)
        U = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
        assert np.max(np.abs(U @ U.conj().T - np.eye(4))) < 1e-13
        Hp = p_c * np.kron(P100, np.eye(4)) + q_c * np.kron(P110, np.eye(4)) \
            - r_c * np.kron(E10, U) - r_c * np.kron(E01, U.conj().T)
        l1 = pauli_l1(Hp, paulis_5)
        max_prop_l1 = max(max_prop_l1, l1)
        # Note: ||E10||_{P1} = 1, ||U||_{P1} <= 4, r_c <= 1/2, p_c + q_c = 1 => ||Hp||_{P1} <= 1 + 8*(1/2) = 5!
        assert l1 <= 5.0 + 1e-12

    print(f"  All SymPy identities PASS; max_U_P1={max_u_l1:.4f}<=4, max_gate_P1={max_gate_l1:.4f}<=4, max_Hprop_P1={max_prop_l1:.4f}<=5")
    return {
        "max_u_pauli_l1": round(max_u_l1, 6),
        "max_gate_pauli_l1": round(max_gate_l1, 6),
        "max_hprop_pauli_l1": round(max_prop_l1, 6),
    }


# ---------------------------------------------------------------------------
# 2. Adversarial Verification of Lemmas 1.1, 1.2 & Theorem 1a/1b
# ---------------------------------------------------------------------------

def k_func_top_k(u, k):
    """Exact computable upper bound rho_hat(k) = ||u_{S_k}||_1 / sqrt(k) + ||u_{S_k^c}||_2."""
    mag = np.sort(np.abs(u))[::-1]
    s = min(k, len(mag))
    l1_head = float(np.sum(mag[:s]))
    l2_tail = float(np.sqrt(np.sum(mag[s:] ** 2)))
    return l1_head / math.sqrt(k) + l2_tail


def k_func_exact_real(u, t):
    """Compute exact K(u, t; l_1, l_2) = min_{u1+u2=u} (||u1||_1 + t||u2||_2).

    Coordinate-wise optimality: for given multiplier mu > 0, soft-thresholding
    u1_j = sign(u_j) max(|u_j| - mu, 0), u2_j = sign(u_j) min(|u_j|, mu) minimizes
    ||u1||_1 + (1/(2 mu)) ||u2||_2^2. Exact minimizer satisfies ||u2||_2 = t * mu
    (unless ||u||_2 <= t, in which case u1 = 0 and K = t * ||u||_2).
    """
    a = np.abs(u).astype(np.float64)
    nrm2 = float(np.linalg.norm(a))
    if nrm2 <= 0.0:
        return 0.0
    # Check boundary: if u1 = 0 is optimal, we need dual norm max_j |u_j| / ||u||_2 <= 1/t
    if float(np.max(a)) * t <= nrm2 + 1e-15:
        return t * nrm2
    # Otherwise solve g(mu) = ||min(a, mu)||_2 / mu - t = 0 (strictly decreasing on (0, max a)).
    lo, hi = 0.0, float(np.max(a))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid == 0.0:
            break
        u2_norm = float(np.linalg.norm(np.minimum(a, mid)))
        if u2_norm / mid > t:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    u1 = np.maximum(a - mu, 0.0)
    u2 = np.minimum(a, mu)
    return float(np.sum(u1) + t * np.linalg.norm(u2))


def verify_lemmas_and_tpm():
    print("=== [2] Adversarial Checks: Lemmas 1.1, 1.2 & Theorem 1a/1b ===")
    rng = np.random.default_rng(12345)
    min_ratio = float("inf")
    max_ratio = 0.0
    max_trunc_gap = -float("inf")
    for trial in range(200):
        N = 64
        k = int(rng.choice([2, 4, 8, 16, 32, 64]))
        # Mix of power-law, sparse+tail, and dense random states.
        mode = trial % 3
        if mode == 0:
            u = rng.normal(size=N) + 1j * rng.normal(size=N)
            u *= (np.arange(1, N + 1) ** (-0.75))
        elif mode == 1:
            u = np.zeros(N, dtype=complex)
            u[:min(4, N)] = rng.normal(size=min(4, N))
            u += 0.05 * (rng.normal(size=N) + 1j * rng.normal(size=N)) / math.sqrt(N)
        else:
            u = rng.normal(size=N) + 1j * rng.normal(size=N)
        u /= np.linalg.norm(u)
        rho_exact = k_func_exact_real(u, math.sqrt(k)) / math.sqrt(k)
        rho_hat = k_func_top_k(u, k)
        ratio = rho_exact / rho_hat
        min_ratio = min(min_ratio, ratio)
        max_ratio = max(max_ratio, ratio)
        assert ratio >= 1.0 / 3.0 - 1e-12, f"Lemma 1.1(d) lower failed: {ratio}"
        assert ratio <= 1.0 + 1e-12, f"Lemma 1.1(d) upper failed: {ratio}"

        # Lemma 1.2 on random unit v with positive overlap a = |<u, v>|
        w = rng.normal(size=N) + 1j * rng.normal(size=N)
        w -= np.vdot(u, w) * u
        w /= np.linalg.norm(w)
        a = float(rng.uniform(0.05, 0.99))
        b = math.sqrt(1.0 - a * a)
        v = a * u + b * w
        idx = np.argsort(-np.abs(v), kind="stable")[:k]
        pv = np.zeros(N, dtype=complex)
        pv[idx] = v[idx]
        lhs = abs(np.vdot(u, pv))
        rhs = a * (1.0 - rho_exact ** 2 - rho_exact * (b / a))
        assert lhs >= rhs - 1e-12, f"Lemma 1.2 failed: {lhs} < {rhs}"
        max_trunc_gap = max(max_trunc_gap, rhs - lhs)

        if 1.0 - rho_exact ** 2 - rho_exact * (b / a) > 1e-6:
            pv_nrm = np.linalg.norm(pv)
            t_lhs = math.sqrt(max(0.0, pv_nrm ** 2 - lhs ** 2)) / lhs
            t_rhs = (b / a + math.sqrt(2.0) * rho_exact) / (1.0 - rho_exact ** 2 - rho_exact * (b / a))
            assert t_lhs <= t_rhs + 1e-11, f"Tangent bound failed: {t_lhs} > {t_rhs}"

    # Empirical heavy-tailed TPM demonstration (N = 256, k = 64, ||psi||_1^2 large).
    # NOTE: rho(64) exceeds the conservative sufficient threshold of Theorem 1a/1b;
    # this checks empirical TPM behavior and compares actual t_eps against L_min^(a).
    N = 256
    psi = (np.arange(1, N + 1, dtype=float) ** (-0.75))
    psi /= np.linalg.norm(psi)
    # Build Hermitian H with unique ground state psi, E_0 = 0, gap = 0.5, ||H|| <= 2.0
    e0 = np.zeros(N); e0[0] = 1.0
    w_hh = psi - e0
    w_hh /= np.linalg.norm(w_hh)
    Hh = np.eye(N) - 2.0 * np.outer(w_hh, w_hh)
    spec = np.concatenate([[0.0], np.linspace(0.5, 2.0, N - 1)])
    H = (Hh * spec) @ Hh.T
    alpha = 2.0
    A = alpha * np.eye(N) - H
    v0 = np.zeros(N); v0[0] = 1.0
    delta = float(abs(np.vdot(psi, v0)) ** 2)
    eps = 0.05
    k_demo = 64
    rho_demo = k_func_exact_real(psi, math.sqrt(k_demo)) / math.sqrt(k_demo)
    target_rho = math.sqrt(delta) * eps / (16.0 * alpha)
    L_1a_theory = math.ceil((16.0 * alpha / eps) * math.log(1.0 / delta)) + 1
    v = v0.copy()
    best_mu = 0.0
    t_eps = None
    for t in range(80):
        y = A @ v
        rq = float(np.vdot(v, y).real)
        if rq > best_mu:
            best_mu = rq
        if t_eps is None and alpha - best_mu <= eps:
            t_eps = t
        idx = np.argsort(-np.abs(y), kind="stable")[:k_demo]
        z = np.zeros(N)
        z[idx] = y[idx]
        v = z / np.linalg.norm(z)
    e_hat = alpha - best_mu
    fid = float(abs(np.vdot(psi, v)) ** 2)
    opt_fid = float(np.sum(np.sort(np.abs(psi))[::-1][:k_demo] ** 2))
    assert t_eps is not None
    assert 0.0 <= e_hat <= eps, f"TPM energy failed: {e_hat} > {eps}"
    assert fid >= 0.98 * opt_fid, f"TPM fidelity failed: {fid} < 0.98 * {opt_fid}"

    print(f"  200/200 trials PASS; K/K_hat in [{min_ratio:.4f}, {max_ratio:.4f}] subset [1/3, 1]; "
          f"empirical TPM(N=256,k={k_demo}): E_err={e_hat:.3e} (t_eps={t_eps} vs L_1a={L_1a_theory}; "
          f"rho={rho_demo:.4f} > thr={target_rho:.5f}), fid={fid:.6f} (opt={opt_fid:.6f}), ||psi||_1^2={np.sum(np.abs(psi))**2:.2f}")
    return {
        "k_ratio_min": round(min_ratio, 6),
        "k_ratio_max": round(max_ratio, 6),
        "tpm_demo_e_err": round(e_hat, 8),
        "tpm_demo_t_eps": t_eps,
        "tpm_demo_L_1a": L_1a_theory,
        "tpm_demo_rho": round(rho_demo, 6),
        "tpm_demo_fid": round(fid, 8),
        "tpm_demo_l1_sq": round(float(np.sum(np.abs(psi)) ** 2), 4),
    }


def _round_div_nearest_int(num, den):
    """Exact deterministic integer rounding of num / den (round half up)."""
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((2 * (-num) + den) // (2 * den))


def _fixed_point_tpm_run(psi_int, scale, alpha, lam_H, v0_int, k, L_max, tau_z_sq_int, p_bits, do_shift_eps=None):
    """Run TPM in exact Python integer fixed-point arithmetic (coordinates scaled by 2^p_bits).

    Here A = lam_H * |psi><psi| (with H = alpha*I - A, ||H|| <= alpha).
    Supports exact integer squared-magnitude top-k selection, Newton integer square root
    for normalization, exact integer inner product r_hat, and early termination on tau_z.
    """
    N = len(psi_int)
    S = 1 << p_bits
    assert scale == S
    # psi_int is scaled by S; A v = lam_H * (<psi, v> / S^2) * psi.
    # For lam_H given as Fraction (num, den):
    lam_num, lam_den = lam_H.numerator, lam_H.denominator
    v_int = list(v0_int)
    best_r_num = -10 ** 60
    best_r_den = 1
    early_stop_t = None
    max_e_err = 0.0
    for t in range(L_max):
        # Exact integer inner product <psi_int, v_int> (scaled by S^2)
        dot_int = sum(psi_int[j] * v_int[j] for j in range(N))
        # Exact y_j = lam_H * dot_int * psi_int[j] / S^2, rounded to scale S (i.e., divide by S^2)
        y_int = [
            _round_div_nearest_int(lam_num * dot_int * psi_int[j], lam_den * S * S)
            for j in range(N)
        ]
        # Exact integer inner product r_hat = <v_int, y_int> / S^2
        r_int_num = sum(v_int[j] * y_int[j] for j in range(N))
        if r_int_num > best_r_num:
            best_r_num = r_int_num
            best_r_den = S * S
        # Exact squared magnitudes for top-k truncation (deterministic tie-break by index)
        if k < N:
            nz = [(y_int[j] * y_int[j], -j, j) for j in range(N) if y_int[j] != 0]
            nz.sort(reverse=True)
            keep = nz[:k]
            z_sq_int = sum(item[0] for item in keep)
            z_map = {item[2]: y_int[item[2]] for item in keep}
        else:
            z_sq_int = sum(val * val for val in y_int)
            z_map = {j: y_int[j] for j in range(N) if y_int[j] != 0}
        if tau_z_sq_int is not None and z_sq_int < tau_z_sq_int:
            early_stop_t = t
            break
        # Integer square root of z_sq_int * S^2 gives ||z|| * S^2 with additive error <= 1
        # So v_{t+1}[j] * S = round(z[j] * S^2 / sqrt(z_sq_int * S^2))
        nrm_hi_int = math.isqrt(z_sq_int * S * S)
        assert nrm_hi_int > 0
        new_v = [0] * N
        for j, val in z_map.items():
            new_v[j] = _round_div_nearest_int(val * S * S, nrm_hi_int)
        v_int = new_v
    mu_hat = best_r_num / best_r_den
    if do_shift_eps is not None:
        e_hat = alpha - mu_hat + do_shift_eps / 4.0
    else:
        e_hat = alpha - mu_hat
    return v_int, e_hat, early_stop_t


def verify_finite_precision_prop14():
    print("=== [2b] Proposition 1.4: Rank-One Fixed-Point Rounding Checks (non-full-model) ===")
    # NOTE: Both tests below are rank-one fixed-point rounding checks ONLY (NOT full finite-input-model
    # instances): they use nonqubit dimensions (N = 9000, 600), direct rank-one matvecs, and alpha = 1
    # chosen from the operator norm rather than a Pauli coefficient sum. Full finite-input-model
    # dyadic Pauli-list checks appear in [2c] below.
    # (a) Rank-one rounding check for Theorem 1a finite-precision arithmetic with k < N.
    # H = I - 2 |psi><psi|, alpha = 1 (operator norm), E_0 = -1, E_1 = +1, lam = 2, Delta = 2.
    # |psi> = sqrt(1 - tau^2)|0> + (tau / sqrt(N - 1)) sum_{j=1}^{N-1} |j>
    # v_0 = (3/5)|0> + (4/5)|1> => delta_Omega ~ 0.36 >= delta_- = 0.35, init E_err ~ 1.28 > eps = 1.2!
    alpha_a = 1.0
    lam_a = Fraction(2, 1)
    eps_a = 1.2
    delta_m_a = 0.35
    N_a = 9000
    k_a = 8464  # < N_a, 1/sqrt(k_a) = 1/92 = 0.010870
    tau_a = 1e-4
    rho_ub_a = 1.0 / math.sqrt(k_a) + tau_a
    thr_a = math.sqrt(delta_m_a) * eps_a / (64.0 * alpha_a)
    assert rho_ub_a <= thr_a, f"Prop 1.4a rho failed: {rho_ub_a} > {thr_a}"
    L_a = math.ceil((64.0 * alpha_a / eps_a) * math.log(1.0 / delta_m_a)) + 1
    eps_mv_a = min(eps_a / 16.0, eps_a * eps_a * delta_m_a / (256.0 * alpha_a))
    eps_nrm_a = eps_mv_a / (6.0 * alpha_a)
    # p_bits chosen so rounding error sqrt(N_a)*2^{-p} <= eps_mv_a/3 and nrm rounding <= eps_nrm_a/2
    p_a = max(
        math.ceil(math.log2(3.0 * math.sqrt(N_a) / eps_mv_a)),
        math.ceil(math.log2(2.0 * math.sqrt(k_a) / eps_nrm_a)),
        math.ceil(math.log2(6.0 * lam_a / eps_mv_a)),
    ) + 4
    S_a = 1 << p_a
    psi_a_fl = np.full(N_a, tau_a / math.sqrt(N_a - 1), dtype=float)
    psi_a_fl[0] = math.sqrt(1.0 - tau_a * tau_a)
    psi_a_int = [_round_div_nearest_int(int(round(val * S_a)), 1) for val in psi_a_fl]
    # Exact dyadic check of ||psi_hat - psi||_2 <= eps_mv_a / 12
    psi_a_dyad = np.array(psi_a_int, dtype=float) / S_a
    assert np.linalg.norm(psi_a_dyad - psi_a_fl) <= eps_mv_a / 12.0
    v0_a_int = [0] * N_a
    v0_a_int[0] = _round_div_nearest_int(3 * S_a, 5)
    v0_a_int[1] = _round_div_nearest_int(4 * S_a, 5)
    v0_a_fl = np.array(v0_a_int, dtype=float) / S_a
    delta_actual_a = float(np.dot(psi_a_fl, v0_a_fl) ** 2)
    assert delta_actual_a >= delta_m_a
    # Check initial error exceeds eps_a (non-trivial!)
    e_init_a = (1.0 - 2.0 * delta_actual_a) - (-1.0)
    assert e_init_a > eps_a
    tau_z_a = eps_a * math.sqrt(delta_m_a) / (4.0 * math.sqrt(N_a))
    tau_z_sq_int_a = int(math.ceil((tau_z_a * S_a) ** 2))
    vL_a_int, e_hat_a, stop_a = _fixed_point_tpm_run(
        psi_a_int, S_a, alpha_a, lam_a, v0_a_int, k_a, L_a, tau_z_sq_int_a, p_a, do_shift_eps=eps_a
    )
    assert -1.0 <= e_hat_a <= -1.0 + eps_a, f"Prop 1.4a failed: E_hat={e_hat_a} not in [-1, {-1+eps_a}]"

    # (b) Rank-one rounding check for Theorem 1b finite-precision arithmetic with k < N.
    # H = I - |psi><psi|, alpha = 1 (operator norm), E_0 = 0, E_1 = 1, lam = 1, Delta = 1, gamma_- = 1/2.
    alpha_b = 1.0
    lam_b = Fraction(1, 1)
    Delta_m_b = 1.0
    gamma_m_b = Delta_m_b / (2.0 * alpha_b)  # 0.5
    delta_m_b = 0.81
    eta_b = 0.72
    N_b = 600
    k_b = 441  # < N_b, 1/sqrt(k_b) = 1/21 = 0.04762
    tau_b = 1e-4
    rho_ub_b = 1.0 / math.sqrt(k_b) + tau_b
    thr_b = (gamma_m_b / 2.0) * min(math.sqrt(delta_m_b) / 4.0, math.sqrt(eta_b / 2.0) / 3.0)
    assert rho_ub_b <= thr_b, f"Prop 1.4b rho failed: {rho_ub_b} > {thr_b}"
    L_b = math.ceil((8.0 / gamma_m_b) * math.log(3.0 / math.sqrt(delta_m_b * eta_b / 2.0)))
    eps_mv_b = (Delta_m_b * math.sqrt(delta_m_b) / (512.0 * math.sqrt(2.0))) * (gamma_m_b ** 2) * min(delta_m_b, eta_b)
    eps_nrm_b = min(eps_mv_b / (6.0 * alpha_b), eta_b / 8.0)
    p_b = max(
        math.ceil(math.log2(3.0 * math.sqrt(N_b) / eps_mv_b)),
        math.ceil(math.log2(2.0 * math.sqrt(k_b) / eps_nrm_b)),
        math.ceil(math.log2(6.0 / eps_mv_b)),
    ) + 4
    S_b = 1 << p_b
    psi_b_fl = np.full(N_b, tau_b / math.sqrt(N_b - 1), dtype=float)
    psi_b_fl[0] = math.sqrt(1.0 - tau_b * tau_b)
    psi_b_int = [_round_div_nearest_int(int(round(val * S_b)), 1) for val in psi_b_fl]
    # Initial state v_0 with exact delta_Omega ~ 0.85 >= 0.81 (support size 2)
    v0_b_fl = np.zeros(N_b, dtype=float)
    v0_b_fl[0] = math.sqrt(0.85)
    v0_b_fl[1] = math.sqrt(0.15)
    v0_b_int = [_round_div_nearest_int(int(round(val * S_b)), 1) for val in v0_b_fl]
    tau_z_b = Delta_m_b * math.sqrt(delta_m_b) / (2.0 * math.sqrt(N_b))
    tau_z_sq_int_b = int(math.ceil((tau_z_b * S_b) ** 2))
    vL_b_int, _, stop_b = _fixed_point_tpm_run(
        psi_b_int, S_b, alpha_b, lam_b, v0_b_int, k_b, L_b, tau_z_sq_int_b, p_b, do_shift_eps=None
    )
    assert stop_b is None, "Prop 1.4b must not terminate early"
    vL_b_fl = np.array(vL_b_int, dtype=float) / S_b
    fid_raw = float(np.dot(psi_b_fl, vL_b_fl) ** 2)
    fid_nrm = fid_raw / float(np.dot(vL_b_fl, vL_b_fl))
    assert fid_raw >= 1.0 - eta_b and fid_nrm >= 1.0 - eta_b
    assert abs(np.linalg.norm(vL_b_fl) - 1.0) <= eps_nrm_b
    print(f"  Rank-1 rounding 1.4a (N={N_a}, k={k_a}, p={p_a}b, L={L_a}, stop={stop_a}): "
          f"E_init-E0={e_init_a:.3f} -> E_hat-E0={e_hat_a+1.0:.4f} in [0, {eps_a}] PASS")
    print(f"  Rank-1 rounding 1.4b (N={N_b}, k={k_b}, p={p_b}b, L={L_b}): "
          f"fid_raw={fid_raw:.6f}, fid_nrm={fid_nrm:.6f} >= {1.0-eta_b:.2f}, ||v_hat||-1={np.linalg.norm(vL_b_fl)-1.0:.2e} PASS")
    return {
        "fp1a_rank1_p_bits": p_a,
        "fp1a_rank1_L": L_a,
        "fp1a_rank1_e_err": round(e_hat_a + 1.0, 6),
        "fp1b_rank1_p_bits": p_b,
        "fp1b_rank1_L": L_b,
        "fp1b_rank1_fid": round(fid_nrm, 6),
    }


def _sparse_pauli_tpm_fixed_point(
    paulis,
    alpha_exact,
    v0_dict,
    k,
    L_max,
    tau_z_sq_int,
    p_bits,
    p_sqrt_bits,
    recompute_shift=False,
    h_hat_override=None,
    p_H_override=None,
    eps_H=None,
    do_shift_eps=None,
):
    """Full-model fixed-point TPM using a sparse Pauli-list representation and coefficient-sum shift.

    `paulis`: list of (z_mask, x_mask, h_frac) with exact dyadic real `h_frac` (real symmetric terms,
    asserting (z_mask & x_mask) == 0). Coordinates of `v` and `y` are integers scaled by 2^p_bits;
    normalization uses `math.isqrt` at precision 2^p_sqrt_bits.
    """
    M = len(paulis)
    S = 1 << p_bits
    q_extra = p_sqrt_bits - p_bits
    assert q_extra >= 0

    if h_hat_override is not None:
        h_list = h_hat_override
        p_H = p_H_override if p_H_override is not None else max(
            0, max(hf.denominator.bit_length() - 1 for _, _, hf in h_list)
        )
        assert all(hf.denominator & (hf.denominator - 1) == 0 for _, _, hf in h_list)
        S_H = 1 << p_H
        h_ints = [(zm, xm, int(hf * S_H)) for zm, xm, hf in h_list]
        alpha_hat_int = sum(abs(hi) for _, _, hi in h_ints) if recompute_shift else int(alpha_exact * S_H)
        alpha_hat_frac = Fraction(alpha_hat_int, S_H)
    elif recompute_shift:
        assert eps_H is not None and eps_H > 0
        p_H = p_H_override if p_H_override is not None else max(0, math.ceil(math.log2(float(M / eps_H))))
        S_H = 1 << p_H
        h_ints = [(zm, xm, _round_div_nearest_int(hf.numerator * S_H, hf.denominator)) for zm, xm, hf in paulis]
        alpha_hat_int = sum(abs(hi) for _, _, hi in h_ints)
        alpha_hat_frac = Fraction(alpha_hat_int, S_H)
    else:
        assert all(hf.denominator & (hf.denominator - 1) == 0 for _, _, hf in paulis)
        p_H = max(0, max(hf.denominator.bit_length() - 1 for _, _, hf in paulis))
        S_H = 1 << p_H
        h_ints = [(zm, xm, int(hf * S_H)) for zm, xm, hf in paulis]
        alpha_hat_int = sum(abs(hi) for _, _, hi in h_ints)
        alpha_hat_frac = Fraction(alpha_hat_int, S_H)
        assert alpha_hat_frac == alpha_exact

    for zm, xm, _ in h_ints:
        assert (zm & xm) == 0, "Expected real symmetric Pauli strings (no Y)"

    v = dict(v0_dict)
    best_r_num = None
    early_stop_t = None
    max_nnz = len(v)
    for t in range(L_max):
        y_acc = {}
        for st, amp in v.items():
            y_acc[st] = y_acc.get(st, 0) + alpha_hat_int * amp
        for zm, xm, hi in h_ints:
            if hi == 0:
                continue
            for st, amp in v.items():
                tgt = st ^ xm
                sgn = -1 if ((zm & st).bit_count() & 1) else 1
                y_acc[tgt] = y_acc.get(tgt, 0) - hi * sgn * amp
        y = {}
        for st, val in y_acc.items():
            rv = _round_div_nearest_int(val, S_H)
            if rv != 0:
                y[st] = rv
        max_nnz = max(max_nnz, len(y))
        r_num = 0
        for st, amp in v.items():
            yv = y.get(st, 0)
            if yv:
                r_num += amp * yv
        if best_r_num is None or r_num > best_r_num:
            best_r_num = r_num
        if len(y) > k:
            items = [(val * val, -st, st, val) for st, val in y.items()]
            items.sort(reverse=True)
            keep = items[:k]
            z_map = {st: val for _, _, st, val in keep}
            z_sq_int = sum(sq for sq, _, _, _ in keep)
        else:
            z_map = y
            z_sq_int = sum(val * val for val in y.values())
        if tau_z_sq_int is not None and z_sq_int < tau_z_sq_int:
            early_stop_t = t
            break
        nrm_int = math.isqrt(z_sq_int << (2 * q_extra))
        assert nrm_int > 0
        num_scale = S << q_extra
        new_v = {}
        for st, val in z_map.items():
            nv = _round_div_nearest_int(val * num_scale, nrm_int)
            if nv != 0:
                new_v[st] = nv
        v = new_v
    mu_hat = Fraction(best_r_num, S * S)
    e_hat = alpha_hat_frac - mu_hat + (do_shift_eps / 4 if do_shift_eps is not None else Fraction(0, 1))
    return v, e_hat, early_stop_t, max_nnz, p_H, alpha_hat_frac


def verify_full_model_prop14():
    print("=== [2c] Proposition 1.4: Full-Model Dyadic Pauli-List & Shift-Error Checks ===")
    # (i) Reviewer counterexample: H = -2^{-n^2} sum_{j=0}^{n-1} Z_j, eps = alpha/2, delta_- = 1/2, k = 65536, S_0 = 1.
    # Proves unrescaled fixed-point precision prescription requires p = Theta(n^2) fractional bits (NOT O(log n)).
    ce_rows = []
    for n in [4, 6, 8, 16, 64]:
        M = n
        k = 65536
        S_max = k
        alpha_log2 = math.log2(n) - n * n
        eps_mv_log2 = alpha_log2 - 11.0  # eps = alpha/2, delta_- = 1/2 => eps_mv = alpha/2048
        eps_nrm_log2 = -math.log2(12288.0)
        p_frac = math.ceil(max(
            math.log2(3.0 * math.sqrt(2.0 * (M + 1) * S_max)) - eps_mv_log2,
            math.log2(2.0 * math.sqrt(2.0 * S_max)) - eps_nrm_log2,
        ))
        p_H = max(0, math.ceil(math.log2(M) - (eps_mv_log2 - 3.0)))
        b_int = max(2, math.ceil(math.log2(3.0 * n * (2.0 ** (-n * n)) + 1.0)) + 1)
        assert p_frac >= n * n + 11, f"Expected Omega(n^2) fractional bits, got {p_frac} for n={n}"
        ce_rows.append({"n": n, "p_frac": p_frac, "p_H": p_H, "b_int": b_int})
    print(f"  Counterexample H=-2^(-n^2) sum Z_j (eps=alpha/2, delta_-=1/2, k=65536): "
          + ", ".join(f"n={r['n']}:p={r['p_frac']}" for r in ce_rows))

    # Exact 2*eps_H matvec shift error and eps_H final shift-back error on n=4, 6 dyadic Pauli lists:
    for n_sh in [4, 6]:
        paulis_sh = [(1 << j, 0, Fraction(-1, 1 << (n_sh * n_sh))) for j in range(n_sh)]
        alpha_sh = sum(abs(hf) for _, _, hf in paulis_sh)
        eps_sh = alpha_sh / 2
        eps_mv_sh = eps_sh * eps_sh * Fraction(1, 2) / (256 * alpha_sh)
        eps_H_sh = eps_mv_sh / 8
        # Choose exact dyadic perturbation delta_h = -eps_H / n_sh (or exact power-of-2 multiple <= eps_H/n_sh)
        p_H_sh = max(0, math.ceil(math.log2(float(n_sh / eps_H_sh))))
        dh_num = (eps_H_sh.numerator << p_H_sh) // (n_sh * eps_H_sh.denominator)
        assert dh_num > 0
        dh = Fraction(dh_num, 1 << p_H_sh)
        actual_eps_H = dh * n_sh
        assert actual_eps_H <= eps_H_sh
        h_hat_sh = [(zm, xm, hf - dh) for zm, xm, hf in paulis_sh]
        alpha_hat_sh = sum(abs(hf) for _, _, hf in h_hat_sh)
        assert alpha_hat_sh - alpha_sh == actual_eps_H  # exact shift-back error = eps_H!
        # Check exact diagonal eigenvalue shift of (alpha_hat I - H_hat) - (alpha I - H) on all 2^n basis states:
        max_op_err = Fraction(0, 1)
        for st in range(1 << n_sh):
            z_sum = sum(-1 if ((st >> j) & 1) else 1 for j in range(n_sh))
            e_orig = alpha_sh - Fraction(-1, 1 << (n_sh * n_sh)) * z_sum
            e_pert = alpha_hat_sh - (Fraction(-1, 1 << (n_sh * n_sh)) - dh) * z_sum
            diff = abs(e_pert - e_orig)
            if diff > max_op_err:
                max_op_err = diff
            if st == 0:
                assert e_pert - e_orig == 2 * actual_eps_H  # exact tight 2*eps_H on |0^n>!
        assert max_op_err == 2 * actual_eps_H
    # Run end-to-end fixed-point sparse Pauli-list TPM on n=4 counterexample with recomputed shift!
    n_ce = 4
    paulis_ce = [(1 << j, 0, Fraction(-1, 1 << (n_ce * n_ce))) for j in range(n_ce)]
    alpha_ce = sum(abs(hf) for _, _, hf in paulis_ce)
    eps_ce = alpha_ce / 2
    delta_m_ce = Fraction(1, 2)
    k_ce = 65536
    Smax_ce = k_ce
    L_ce = math.ceil(float(64 * alpha_ce / eps_ce) * math.log(float(1 / delta_m_ce))) + 1
    eps_mv_ce = eps_ce * eps_ce * delta_m_ce / (256 * alpha_ce)
    eps_nrm_ce = eps_mv_ce / (6 * alpha_ce)
    eps_H_ce = eps_mv_ce / 8
    tau_z_ce = float(eps_ce) * math.sqrt(float(delta_m_ce)) / (4.0 * math.sqrt((n_ce + 1) * Smax_ce))
    p_ce = max(
        math.ceil(math.log2(3.0 * math.sqrt(2.0 * (n_ce + 1) * Smax_ce) / float(eps_mv_ce))),
        math.ceil(math.log2(2.0 * math.sqrt(2.0 * Smax_ce) / float(eps_nrm_ce))),
    )
    assert p_ce == 37
    p_sqrt_ce = max(p_ce, math.ceil(math.log2(4.0 / (tau_z_ce * float(eps_nrm_ce)))))
    p_H_ce = max(0, math.ceil(math.log2(float(n_ce / eps_H_ce))))
    dh_ce = Fraction((eps_H_ce.numerator << p_H_ce) // (n_ce * eps_H_ce.denominator), 1 << p_H_ce)
    h_hat_ce = [(zm, xm, hf - dh_ce) for zm, xm, hf in paulis_ce]
    S_ce = 1 << p_ce
    inv_sqrt2 = (flint.arb(1) / flint.arb(2)).sqrt()
    inv_s2_int = _round_div_nearest_int(int(arf_to_fraction(inv_sqrt2.mid()).numerator * S_ce),
                                        arf_to_fraction(inv_sqrt2.mid()).denominator)
    v0_ce = {0: inv_s2_int, (1 << n_ce) - 1: inv_s2_int}
    v0_err_ce = math.sqrt(2.0 * (inv_s2_int / S_ce - 1.0 / math.sqrt(2.0)) ** 2)
    assert v0_err_ce <= float(eps_nrm_ce)
    tau_z_sq_ce = math.ceil((tau_z_ce * S_ce) ** 2)
    _, e_hat_ce, stop_ce, _, _, a_hat_ce = _sparse_pauli_tpm_fixed_point(
        paulis_ce, alpha_ce, v0_ce, k_ce, L_ce, tau_z_sq_ce, p_ce, p_sqrt_ce,
        recompute_shift=True, h_hat_override=h_hat_ce, p_H_override=p_H_ce, do_shift_eps=eps_ce,
    )
    assert -alpha_ce <= e_hat_ce <= -alpha_ce + eps_ce
    assert a_hat_ce - alpha_ce == dh_ce * n_ce > 0
    print(f"  n=4 counterexample run (p={p_ce}b, p_H={p_H_ce}b, L={L_ce}, stop={stop_ce}, shift_err=eps_H>0, "
          f"matvec_err=2*eps_H): (E_hat-E0)/eps={float((e_hat_ce+alpha_ce)/eps_ce):.4f} in [0, 1] PASS")

    # (ii) Full-model 1.4a: n=14 qubits (N=16384), interacting 3-local non-diagonal dyadic Pauli list, k=8649 < N.
    n_a = 14
    r_a = 16
    paulis_a = [(1 << j, 0, Fraction(-1, 1)) for j in range(n_a)]
    paulis_a.append((0b111, 0, Fraction(-1, 2)))
    paulis_a.extend([(0, 1 << j, Fraction(-1, 1 << r_a)) for j in range(n_a)])
    M_a = len(paulis_a)
    alpha_a = sum(abs(hf) for _, _, hf in paulis_a)
    V_a = Fraction(n_a, 1 << r_a)
    # Exact ground-state tail bound via Davis-Kahan (Delta(H_diag) = 2, ||V|| <= V_a <= 1):
    # sigma_1(psi)_2 <= V_a / (2 - V_a) <= V_a.
    sigma1_a = V_a / (2 - V_a)
    k_a = 8649
    eps_a = Fraction(6, 5) * alpha_a  # < 2 * alpha_a
    delta_m_a = Fraction(35, 100)
    assert 1.0 / math.sqrt(k_a) + float(sigma1_a) <= math.sqrt(float(delta_m_a)) * float(eps_a) / (64.0 * float(alpha_a))
    Smax_a = max(2, k_a)
    L_a = math.ceil(float(64 * alpha_a / eps_a) * math.log(float(1 / delta_m_a))) + 1
    eps_mv_a = eps_a * eps_a * delta_m_a / (256 * alpha_a)
    eps_nrm_a = eps_mv_a / (6 * alpha_a)
    eps_H_a = eps_mv_a / 8
    tau_z_a = float(eps_a) * math.sqrt(float(delta_m_a)) / (4.0 * math.sqrt((M_a + 1) * Smax_a))
    p_a = max(
        math.ceil(math.log2(3.0 * math.sqrt(2.0 * (M_a + 1) * Smax_a) / float(eps_mv_a))),
        math.ceil(math.log2(2.0 * math.sqrt(2.0 * Smax_a) / float(eps_nrm_a))),
    )
    p_sqrt_a = max(p_a, math.ceil(math.log2(4.0 / (tau_z_a * float(eps_nrm_a)))))
    S_a = 1 << p_a
    v0_a = {0: _round_div_nearest_int(3 * S_a, 5), (1 << n_a) - 1: _round_div_nearest_int(4 * S_a, 5)}
    v0_err_a = math.sqrt((v0_a[0] / S_a - 0.6) ** 2 + (v0_a[(1 << n_a) - 1] / S_a - 0.8) ** 2)
    assert v0_err_a <= float(eps_nrm_a)
    # Initial overlap >= (0.6*(1-sigma1) - 0.8*sigma1)^2 >= delta_-; E_init - E_0 >= 18.56 > eps_a
    ov_a_lb = 0.6 * math.sqrt(1.0 - float(sigma1_a) ** 2) - 0.8 * float(sigma1_a)
    assert ov_a_lb * ov_a_lb >= float(delta_m_a)
    E0_ub_a = Fraction(-29, 2)  # <0^14|H|0^14> = -14.5
    E0_lb_a = E0_ub_a - V_a
    assert (0.36 * (-14.5) + 0.64 * 14.5) - float(E0_ub_a) > float(eps_a)
    tau_z_sq_a = math.ceil((tau_z_a * S_a) ** 2)
    _, e_a_ex, stop_a_ex, nnz_a_ex, pH_a_ex, _ = _sparse_pauli_tpm_fixed_point(
        paulis_a, alpha_a, v0_a, k_a, L_a, tau_z_sq_a, p_a, p_sqrt_a,
        recompute_shift=False, do_shift_eps=eps_a,
    )
    _, e_a_rc, stop_a_rc, nnz_a_rc, pH_a_rc, ahat_a_rc = _sparse_pauli_tpm_fixed_point(
        paulis_a, alpha_a, v0_a, k_a, L_a, tau_z_sq_a, p_a, p_sqrt_a,
        recompute_shift=True, eps_H=eps_H_a, do_shift_eps=eps_a,
    )
    assert E0_ub_a <= e_a_ex <= E0_lb_a + eps_a
    assert E0_ub_a <= e_a_rc <= E0_lb_a + eps_a
    assert abs(ahat_a_rc - alpha_a) <= eps_H_a and ahat_a_rc != alpha_a
    print(f"  Full-model 1.4a (n={n_a}, N={1<<n_a}, M={M_a}, k={k_a}, L={L_a}, p={p_a}b, p_sqrt={p_sqrt_a}b, "
          f"pH_rc={pH_a_rc}b, nnz={nnz_a_ex}/{nnz_a_rc}): "
          f"E_hat-E0 in [{float(e_a_rc - E0_ub_a):.4f}, {float(e_a_rc - E0_lb_a):.4f}] subset [0, {float(eps_a):.4f}] PASS")

    # (iii) Full-model 1.4b: n=16 qubits (N=65536), non-diagonal dyadic Pauli list, k=46851 < N,
    # target fidelity 1 - eta = 0.50 > init fidelity 0.36, recomputed shift with nonzero coeff rounding!
    n_b = 16
    r_b = 22
    paulis_b = [(1 << j, 0, Fraction(-1, 1)) for j in range(n_b)]
    paulis_b.extend([(0, 1 << j, Fraction(-1, 1 << r_b)) for j in range(n_b)])
    M_b = len(paulis_b)
    alpha_b = sum(abs(hf) for _, _, hf in paulis_b)
    V_b = Fraction(n_b, 1 << r_b)
    Delta_m_b = Fraction(2, 1) - 2 * V_b  # exact Weyl lower bound
    gamma_m_b = Delta_m_b / (2 * alpha_b)
    delta_m_b = Fraction(35, 100)
    eta_b = Fraction(1, 2)
    sigma1_b = V_b / (2 - V_b)
    rho_thr_b = float(gamma_m_b / 2) * min(math.sqrt(float(delta_m_b)) / 4.0, math.sqrt(float(eta_b / 2)) / 3.0)
    k_b = math.ceil((1.0 / (rho_thr_b - float(sigma1_b))) ** 2)
    assert k_b < (1 << n_b)
    assert 1.0 / math.sqrt(k_b) + float(sigma1_b) <= rho_thr_b
    Smax_b = max(2, k_b)
    L_b = math.ceil((8.0 / float(gamma_m_b)) * math.log(3.0 / math.sqrt(float(delta_m_b * eta_b / 2))))
    eps_mv_b = float(Delta_m_b) * math.sqrt(float(delta_m_b)) / (512.0 * math.sqrt(2.0)) * float(gamma_m_b ** 2) * float(min(delta_m_b, eta_b))
    eps_nrm_b = eps_mv_b / (6.0 * float(alpha_b))
    assert eps_nrm_b < float(eta_b) / 8.0
    eps_H_b = Fraction.from_float(eps_mv_b / 8.0).limit_denominator(10 ** 30)
    tau_z_b = float(Delta_m_b) * math.sqrt(float(delta_m_b)) / (2.0 * math.sqrt((M_b + 1) * Smax_b))
    p_b = max(
        math.ceil(math.log2(3.0 * math.sqrt(2.0 * (M_b + 1) * Smax_b) / eps_mv_b)),
        math.ceil(math.log2(2.0 * math.sqrt(2.0 * Smax_b) / eps_nrm_b)),
    )
    p_sqrt_b = max(p_b, math.ceil(math.log2(4.0 / (tau_z_b * eps_nrm_b))))
    p_H_b = max(0, math.ceil(math.log2(float(M_b / eps_H_b))))
    dh_b = Fraction((eps_H_b.numerator << p_H_b) // (M_b * eps_H_b.denominator), 1 << p_H_b)
    assert dh_b > 0 and dh_b * M_b <= eps_H_b
    h_hat_b = [(zm, xm, hf - dh_b) for zm, xm, hf in paulis_b]
    S_b = 1 << p_b
    v0_b = {0: _round_div_nearest_int(3 * S_b, 5), (1 << n_b) - 1: _round_div_nearest_int(4 * S_b, 5)}
    v0_err_b = math.sqrt((v0_b[0] / S_b - 0.6) ** 2 + (v0_b[(1 << n_b) - 1] / S_b - 0.8) ** 2)
    assert v0_err_b <= eps_nrm_b
    ov_b_lb = 0.6 * math.sqrt(1.0 - float(sigma1_b) ** 2) - 0.8 * float(sigma1_b)
    assert ov_b_lb * ov_b_lb >= float(delta_m_b)
    tau_z_sq_b = math.ceil((tau_z_b * S_b) ** 2)
    vL_b, _, stop_b, nnz_b, _, ahat_b = _sparse_pauli_tpm_fixed_point(
        paulis_b, alpha_b, v0_b, k_b, L_b, tau_z_sq_b, p_b, p_sqrt_b,
        recompute_shift=True, h_hat_override=h_hat_b, p_H_override=p_H_b,
    )
    assert stop_b is None
    assert ahat_b - alpha_b == dh_b * M_b > 0
    c0_fl = vL_b.get(0, 0) / S_b
    nrm_fl = math.sqrt(sum((val / S_b) ** 2 for val in vL_b.values()))
    ov_final_lb = abs(c0_fl) * math.sqrt(1.0 - float(sigma1_b) ** 2) - nrm_fl * float(sigma1_b)
    fid_raw_lb = ov_final_lb * ov_final_lb
    fid_nrm_lb = (ov_final_lb / nrm_fl) ** 2
    assert fid_raw_lb >= 1.0 - float(eta_b) and fid_nrm_lb >= 1.0 - float(eta_b)
    assert abs(nrm_fl - 1.0) <= eps_nrm_b
    print(f"  Full-model 1.4b (n={n_b}, N={1<<n_b}, M={M_b}, k={k_b}, L={L_b}, p={p_b}b, p_sqrt={p_sqrt_b}b, "
          f"pH={p_H_b}b, nnz={nnz_b}, shift_err>0): fid_lb={fid_raw_lb:.6f} >= {1-float(eta_b):.2f}, "
          f"||v_hat||-1={nrm_fl-1.0:.2e} PASS")
    return {
        "ce_n64_p_frac": ce_rows[-1]["p_frac"],
        "ce_n4_p_frac": p_ce,
        "full14a_n": n_a,
        "full14a_k": k_a,
        "full14a_p_bits": p_a,
        "full14a_L": L_a,
        "full14b_n": n_b,
        "full14b_k": k_b,
        "full14b_p_bits": p_b,
        "full14b_L": L_b,
        "full14b_fid_lb": round(fid_raw_lb, 6),
    }


# ---------------------------------------------------------------------------
# 3. Corollary 2.1: Certified Weak-l_p Exponential Separation (p = 3/2)
# ---------------------------------------------------------------------------

def verify_weak_lp():
    print("=== [3] Corollary 2.1: Weak-l_p Exponential Separation (p = 3/2) ===")
    # Unit weak-l_p vector: u_j = c_N * j^{-2/3}, j = 1..2^n, C = 1 => c_N = 1/sqrt(sum j^{-4/3}).
    # Exact bounds: sum_{j=1}^N j^{-4/3} <= 1 + int_1^N x^{-4/3} dx = 1 + 3(1 - N^{-1/3}) < 4.
    # For ||u||_1^2: (sum_{j=1}^N j^{-2/3})^2 / sum_{j=1}^N j^{-4/3}.
    # Lower bound on sum_{j=1}^N j^{-2/3} >= int_1^{N+1} x^{-2/3} dx = 3((N+1)^{1/3} - 1).
    # Upper bound on sum_{j=1}^N j^{-4/3} <= 4.
    # Hence ||u||_1^2 >= (9/4) * ((N+1)^{1/3} - 1)^2 = Theta(2^{2n/3}).
    # Meanwhile Corollary 2.1 with C = 1, p = 3/2:
    # rho_Omega(k) <= (p/(p-1) + sqrt(p/(2-p))) * k^{-(2-p)/(2p)} = (3 + sqrt(3)) * k^{-1/6}.
    # So k_{wlp}(rho_*) = ceil(((3 + sqrt(3)) / rho_*)^6), INDEPENDENT of n!
    rho_star = flint.arb(1) / flint.arb(100)  # 1e-2
    factor_p = flint.arb(3) + flint.arb(3).sqrt()
    k_wlp_arb = (factor_p / rho_star) ** 6
    _, k_wlp_hi = arb_bounds_fraction(k_wlp_arb)
    k_wlp_int = int(math.ceil(k_wlp_hi))
    # Verify exact containment via arb:
    assert factor_p * (flint.arb(k_wlp_int) ** (-flint.arb(1) / flint.arb(6))) <= rho_star
    assert factor_p * (flint.arb(k_wlp_int - 1) ** (-flint.arb(1) / flint.arb(6))) > rho_star
    # Required k for l_1 relaxation (Lemma 1.1(2)) at rho_* = 1e-2 is ||u||_1^2 / rho_*^2;
    # CWZ [5, Theorem 2.1] at rho_* = sqrt(delta_Omega)*eps/(16*alpha) has k_est = ||u||_1^2 / (4*rho_*^2).
    rows = []
    for n in [16, 32, 64, 128]:
        N = 1 << n
        # Certified lower bound on ||u||_1^2 using exact arb cube root:
        l1_sum_lo = flint.arb(3) * ((flint.arb(N + 1) ** (flint.arb(1) / flint.arb(3))) - flint.arb(1))
        l2_sq_hi = flint.arb(1) + flint.arb(3) * (flint.arb(1) - flint.arb(N) ** (-flint.arb(1) / flint.arb(3)))
        l1_sq_lo = (l1_sum_lo ** 2) / l2_sq_hi
        # Certified upper bound on ||u||_1^2:
        l1_sum_hi = flint.arb(1) + flint.arb(3) * (flint.arb(N) ** (flint.arb(1) / flint.arb(3)) - flint.arb(1))
        # Left Riemann sum lower bound: int_1^{N+1} x^{-4/3} dx <= sum_{j=1}^N j^{-4/3}.
        l2_sq_lo = flint.arb(3) * (flint.arb(1) - flint.arb(N + 1) ** (-flint.arb(1) / flint.arb(3)))
        l1_sq_hi = (l1_sum_hi ** 2) / l2_sq_lo
        k_l1_lo = l1_sq_lo / (rho_star ** 2)
        k_cwz_est_lo = l1_sq_lo / (4 * rho_star ** 2)
        ratio_l1_lo = k_l1_lo / flint.arb(k_wlp_int)
        ratio_cwz_lo = k_cwz_est_lo / flint.arb(k_wlp_int)
        # Check exact bounds using n=16 brute-force summation as cross-check
        if n == 16:
            j = np.arange(1, N + 1, dtype=np.float64)
            s1 = float(np.sum(j ** (-2.0 / 3.0)))
            s2 = float(np.sum(j ** (-4.0 / 3.0)))
            l1_sq_exact = s1 * s1 / s2
            lo_q, _ = arb_bounds_fraction(l1_sq_lo)
            _, hi_q = arb_bounds_fraction(l1_sq_hi)
            assert float(lo_q) <= l1_sq_exact <= float(hi_q)
        lo_str = fmt_arb_lo(l1_sq_lo, sig=5)
        hi_str = fmt_arb_hi(l1_sq_hi, sig=5)
        k_l1_lo_str = fmt_arb_lo(k_l1_lo, sig=5)
        k_cwz_lo_str = fmt_arb_lo(k_cwz_est_lo, sig=5)
        ratio_l1_str = fmt_arb_lo(ratio_l1_lo, sig=5)
        ratio_cwz_str = fmt_arb_lo(ratio_cwz_lo, sig=5)
        print(f"  n={n:3d} (N=2^{n}): ||u||_1^2 in [{lo_str}, {hi_str}], "
              f"k_l1 >= {k_l1_lo_str} (ratio >= {ratio_l1_str}), "
              f"k_CWZ_est >= {k_cwz_lo_str} (ratio >= {ratio_cwz_str})")
        rows.append({
            "n": n,
            "l1_sq_interval": f"[{lo_str}, {hi_str}]",
            "k_l1_lower": k_l1_lo_str,
            "k_cwz_est_lower": k_cwz_lo_str,
            "k_wlp": k_wlp_int,
            "ratio_l1_lower": ratio_l1_str,
            "ratio_cwz_lower": ratio_cwz_str,
        })
    print(f"  Dimension-free weak-l_{{3/2}} threshold (C=1, rho_*=1e-2): k_wlp = {k_wlp_int}")
    # Also verify exact p = 1 weak-l_1 bound: (2 + ln k) / sqrt(k) <= rho_*
    k1 = 1
    # Quick binary search
    lo_b, hi_b = 1, 10 ** 8
    while lo_b < hi_b:
        mid = (lo_b + hi_b) // 2
        if (flint.arb(2) + flint.arb(mid).log()) / flint.arb(mid).sqrt() <= rho_star:
            hi_b = mid
        else:
            lo_b = mid + 1
    k_wl1 = lo_b
    assert (flint.arb(2) + flint.arb(k_wl1).log()) / flint.arb(k_wl1).sqrt() <= rho_star
    assert (flint.arb(2) + flint.arb(k_wl1 - 1).log()) / flint.arb(k_wl1 - 1).sqrt() > rho_star
    print(f"  Dimension-free weak-l_1 threshold (C=1, rho_*=1e-2): k_wl1 = {k_wl1}")
    return {"k_wlp_p1p5_rho1e2": k_wlp_int, "k_wl1_rho1e2": k_wl1, "rows": rows}


# ---------------------------------------------------------------------------
# 4. Corollary 2.2: Extensive m-Dimer Product State
# ---------------------------------------------------------------------------

def verify_product_dimers():
    print("=== [4] Corollary 2.2: Extensive m-Dimer Product State (c = 1) ===")
    # |Psi_m> = (sqrt(1 - 1/m)|0> + sqrt(1/m)|1>)^{\otimes m}, delta = (1 - 1/m)^m -> 1/e.
    # ||Psi_m||_1^2 = (sqrt(1 - 1/m) + sqrt(1/m))^{2m} = exp(2*sqrt(m) - 2 + O(m^{-1/2})).
    # For target rho_* = 1/(64 m), set tau = rho_*/2 = 1/(128 m).
    # Exact Chernoff bound: Pr[W > r] <= (e*c / r)^r for all r > c=1.
    # Require (e/r)^r <= tau^2 <=> r * ln(r/e) >= 2 * ln(1/tau).
    # Then s = sum_{j=0}^r binom(m, j) <= (e*m/r)^r (for 1 <= r <= m), and k = ceil(4*s / rho_*^2).
    # Verify exact binomial tail sum for m = 20 as well.
    m_small = 20
    c = 1
    p_frac = Fraction(c, m_small)
    exact_tail = Fraction(0)
    r_test = 6
    for j in range(r_test + 1, m_small + 1):
        exact_tail += Fraction(math.comb(m_small, j)) * (p_frac ** j) * ((1 - p_frac) ** (m_small - j))
    chernoff_arb = (flint.arb(1).exp() / flint.arb(r_test)) ** r_test
    assert flint.arb(exact_tail.numerator) / flint.arb(exact_tail.denominator) <= chernoff_arb

    rows = []
    for log10m in [2, 3, 4, 6]:
        m = 10 ** log10m
        # Exact arb computation of log ||Psi_m||_1^2:
        val_1 = (flint.arb(1) - flint.arb(1) / flint.arb(m)).sqrt() + (flint.arb(1) / flint.arb(m)).sqrt()
        log10_l1_sq = (flint.arb(2 * m) * val_1.log()) / flint.arb(10).log()
        # Find smallest integer r >= 2 with (e/r)^r <= (1/(128 m))^2
        tau_inv = flint.arb(128 * m)
        rhs = flint.arb(2) * tau_inv.log()
        r = 2
        while flint.arb(r) * (flint.arb(r).log() - flint.arb(1)) < rhs:
            r += 1
        # Verify exact inequality
        assert flint.arb(r) * (flint.arb(r).log() - flint.arb(1)) >= rhs
        assert flint.arb(r - 1) * (flint.arb(r - 1).log() - flint.arb(1)) < rhs
        # s <= (e*m/r)^r, k <= ceil(4 * (128*m)^2/4 * s) = ceil((64*m)^2 * 4 * s)
        # Wait: rho_* = 1/(64m) => 4/rho_*^2 = 4 * 64^2 * m^2 = (128m)^2.
        log10_k_hi = (flint.arb(2) * flint.arb(128 * m).log()
                      + flint.arb(r) * (flint.arb(1) + flint.arb(m).log() - flint.arb(r).log())) / flint.arb(10).log()
        l1_str = fmt_arb_lo(log10_l1_sq, sig=5)
        k_str = fmt_arb_hi(log10_k_hi, sig=5)
        print(f"  m=10^{log10m}: r={r}, log10(||Psi_m||_1^2) >= {l1_str}, log10(k_eff) <= {k_str}, "
              f"k_eff < ||Psi_m||_1^2? {bool(log10_k_hi < log10_l1_sq)}")
        rows.append({
            "m": m,
            "r": r,
            "log10_l1_sq_lower": l1_str,
            "log10_k_eff_upper": k_str,
            "k_eff_beats_l1_sq": bool(log10_k_hi < log10_l1_sq),
        })
    # Assert crossover clearly demonstrated at m = 10^4 and 10^6
    assert rows[-1]["k_eff_beats_l1_sq"] is True
    assert rows[-2]["k_eff_beats_l1_sq"] is True
    return rows


# ---------------------------------------------------------------------------
# 5. Corollary 2.3: Sharp Quadratic SKQD Projection Bound
# ---------------------------------------------------------------------------

def verify_skqd_projection_bound():
    print("=== [5] Corollary 2.3: Quadratic SKQD Projection Bound (Ahn 2026 Thm A.2) ===")
    rng = np.random.default_rng(777)
    max_ratio_ours = 0.0
    # 200 random Hermitian matrices of size 16, random subset S
    for _ in range(200):
        d = 16
        G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (G + G.conj().T)
        evals, evecs = la.eigh(H)
        E0, Emax = evals[0], evals[-1]
        psi = evecs[:, 0]
        s = int(rng.integers(1, 10))
        S = np.argsort(-np.abs(psi))[:s]
        psi_S = np.zeros(d, dtype=complex)
        psi_S[S] = psi[S]
        alpha_s = float(np.sum(np.abs(psi_S) ** 2))
        tau2 = 1.0 - alpha_s
        tilde_phi = psi_S / math.sqrt(alpha_s)
        err = float((np.vdot(tilde_phi, H @ tilde_phi) - E0).real)
        bound = (Emax - E0) * tau2
        assert err >= -1e-12
        assert err <= bound + 1e-12
        if bound > 1e-14:
            max_ratio_ours = max(max_ratio_ours, err / bound)

    # Exact rank-1 sharpness witness for (lambda_max - E_0)(1 - alpha_S) and
    # shifted rank-2 sharpness witness for 2*||H||*(1 - alpha_S), plus comparison
    # against Yu et al. 2025 Lemma lem:conc-error-bound: 2*sqrt(2)*(1 - sqrt(1 - tau^2))^{1/2} (per ||H||).
    rows = []
    for t_str in ["0.5", "0.1", "0.01", "0.001"]:
        t = flint.arb(t_str)
        # Rank-1 witness: H = |phi1><phi1|, E0=0, Emax=1, <0|H|0> = tau^2
        t_f = float(t_str)
        phi0_w = np.array([math.sqrt(1.0 - t_f * t_f), t_f])
        phi1_w = np.array([t_f, -math.sqrt(1.0 - t_f * t_f)])
        H_r1 = np.outer(phi1_w, phi1_w)
        H_r2 = H_r1 - np.outer(phi0_w, phi0_w)
        assert abs(H_r1[0, 0] - t_f * t_f) < 1e-15
        assert abs((H_r2[0, 0] - (-1.0)) - 2.0 * t_f * t_f) < 1e-15
        assert abs(la.norm(H_r2, ord=2) - 1.0) < 1e-14
        ours = flint.arb(2) * (t ** 2)
        yu = flint.arb(8).sqrt() * (flint.arb(1) - (flint.arb(1) - t ** 2).sqrt()).sqrt()
        ratio = yu / ours
        assert ours < yu
        print(f"  tau={t_str:>5s}: ours/||H||={fmt_arb_interval(ours, 5)}, "
              f"Yu2025/||H||={fmt_arb_interval(yu, 5)}, improvement={fmt_arb_lo(ratio, 5)}x")
        rows.append({
            "tau": t_str,
            "ours_over_normH": fmt_arb_hi(ours, 5),
            "yu2025_over_normH": fmt_arb_lo(yu, 5),
            "improvement_lower": fmt_arb_lo(ratio, 5),
        })
    print(f"  200/200 random Hermitian + rank-1/rank-2 equality witnesses PASS; max err/((Emax-E0)*tau^2)={max_ratio_ours:.6f} <= 1")
    return {"max_random_ratio": round(max_ratio_ours, 6), "comparison": rows}


# ---------------------------------------------------------------------------
# 6. Theorem 3a: Exact TPM Failure Counterexample
# ---------------------------------------------------------------------------

def verify_thm3a_counterexample():
    print("=== [6] Theorem 3a: Exact TPM Failure Counterexample ===")
    lam = Fraction(10, 1)
    Del = Fraction(1, 1)
    delta = Fraction(1, 100)
    k = 4
    tau = Fraction(1, 5)
    # Exact critical threshold squared:
    tau_crit_sq = delta * lam * lam / ((lam - Del) ** 2 + delta * Del * (2 * lam - Del))
    assert tau * tau > tau_crit_sq, "tau must exceed tau_crit"
    tau_crit_arb = (flint.arb(tau_crit_sq.numerator) / flint.arb(tau_crit_sq.denominator)).sqrt()

    # Exact rational c_0^2 + r*c_w^2
    c0_sq = Del * Del * delta * (1 - tau * tau) / ((lam - Del) ** 2)
    rcw_sq = delta * ((lam - Del * tau * tau) ** 2) / (tau * tau * (lam - Del) ** 2)
    rem_sq = 1 - c0_sq - rcw_sq
    assert rem_sq > 0
    # Need r > k * lam^2 * delta / (tau^2 * (lam - Del)^2 * rem_sq)
    r_min = (k * lam * lam * delta) / (tau * tau * (lam - Del) ** 2 * rem_sq)
    r = int(math.floor(r_min)) + 1
    assert Fraction(r) > r_min
    assert Fraction(r) >= (tau * tau) / (1 - tau * tau), "Need r >= tau^2/(1-tau^2) for s=1 sorted sparsity"

    # Verify explicitly in flint.arb (dim = 1 + k + r)
    dim = 1 + k + r
    fl_lam = flint.arb(10)
    fl_Del = flint.arb(1)
    fl_sd = flint.arb(delta.numerator).sqrt() / flint.arb(delta.denominator).sqrt()
    fl_tau = flint.arb(1) / flint.arb(5)
    fl_s1 = (flint.arb(1) - fl_tau ** 2).sqrt()
    psi = [flint.arb(0)] * dim
    psi[0] = fl_s1
    for j in range(k + 1, k + r + 1):
        psi[j] = fl_tau / flint.arb(r).sqrt()
    # Norm check
    nrm_psi_sq = sum(x * x for x in psi)
    assert nrm_psi_sq.contains(1)

    c0 = -fl_Del * fl_sd * fl_s1 / (fl_lam - fl_Del)
    cw = fl_sd * (fl_lam - fl_Del * fl_tau ** 2) / (fl_tau * flint.arb(r).sqrt() * (fl_lam - fl_Del))
    cd = (flint.arb(1) - c0 ** 2 - flint.arb(r) * cw ** 2).sqrt() / flint.arb(k).sqrt()
    v0 = [flint.arb(0)] * dim
    v0[0] = c0
    for j in range(1, k + 1):
        v0[j] = cd
    for j in range(k + 1, k + r + 1):
        v0[j] = cw
    assert sum(x * x for x in v0).contains(1)
    ov0 = sum(psi[j] * v0[j] for j in range(dim))
    assert (ov0 ** 2).contains(flint.arb(1) / flint.arb(100))

    # Apply A = (lam - Del) I + Del |psi><psi|
    y0 = [(fl_lam - fl_Del) * v0[j] + fl_Del * ov0 * psi[j] for j in range(dim)]
    assert y0[0].contains(0)
    yd = y0[1]
    yw = y0[k + 1]
    assert yd > yw, f"Need strict yd > yw: {yd} vs {yw}"
    # Truncate to top k: exact indices {1, ..., k}
    v1 = [flint.arb(0)] * dim
    for j in range(1, k + 1):
        v1[j] = flint.arb(1) / flint.arb(k).sqrt()
    ov1 = sum(psi[j] * v1[j] for j in range(dim))
    assert ov1 == 0
    # Energy <v1 | H | v1> = Del*(1 - ov1^2) = Del = 1 for all t >= 1
    e1 = fl_Del * (flint.arb(1) - ov1 ** 2)
    assert e1 == 1
    # Check invariance: A v1 = (lam - Del) v1, support size k
    av1 = [(fl_lam - fl_Del) * v1[j] + fl_Del * ov1 * psi[j] for j in range(dim)]
    for j in range(dim):
        assert av1[j] == (fl_lam - fl_Del) * v1[j]

    # Exact Fraction verification of yd^2 - yw^2 > 0
    yd_sq_exact = (lam - Del) ** 2 * rem_sq / k
    yw_sq_exact = (lam * lam * delta) / (tau * tau * r)
    assert yd_sq_exact > yw_sq_exact

    print(f"  lam=10, Del=1, delta=1/100, k=4, tau=1/5 > tau_crit in {fmt_arb_interval(tau_crit_arb, 6)}")
    print(f"  r_min={fmt_frac_interval(r_min, r_min, 6)}, chosen r={r} (dim={dim})")
    print(f"  Exact yd^2={fmt_frac_interval(yd_sq_exact, yd_sq_exact, 6)} > yw^2={fmt_frac_interval(yw_sq_exact, yw_sq_exact, 6)}")
    print(f"  <psi|v_1> = 0 EXACTLY; <v_t|H|v_t> = 1 = E_1 for all t >= 1 (PASS)")
    return {
        "tau_crit_interval": fmt_arb_interval(tau_crit_arb, 6),
        "r_min_exact": str(r_min),
        "r_chosen": r,
        "dim": dim,
        "yd_sq_gt_yw_sq": True,
        "overlap_v1": "0",
    }


# ---------------------------------------------------------------------------
# 7. Theorem 3b: Biased-Clock Spectral Checks & Concrete N=15 Toy Instance
# ---------------------------------------------------------------------------

def biased_clock_matrix(T, wT):
    """Return exact (T+1)x(T+1) biased path Laplacian L_w."""
    L = np.zeros((T + 1, T + 1), dtype=np.float64)
    for t in range(1, T):
        L[t - 1, t - 1] += 0.5
        L[t, t] += 0.5
        L[t - 1, t] -= 0.5
        L[t, t - 1] -= 0.5
    p = wT * wT / (1.0 + wT * wT)
    q = 1.0 / (1.0 + wT * wT)
    r = wT / (1.0 + wT * wT)
    L[T - 1, T - 1] += p
    L[T, T] += q
    L[T - 1, T] -= r
    L[T, T - 1] -= r
    return L


def verify_thm3b_clock_and_toy():
    print("=== [7] Theorem 3b: Biased-Clock Bounds & Concrete N=15 Toy Verification ===")
    clock_rows = []
    for T in [2, 4, 8, 16, 32]:
        alpha_ub = 8 * T
        M_ub = 37 * alpha_ub
        tau_inv = 8192 * T * T * alpha_ub
        tau = 1.0 / tau_inv
        wT = math.sqrt(T) / tau
        gamma_bit = 1.0 / (36.0 * T * T)
        eps = 1.0 / (400.0 * T * T)
        b_clk = math.ceil(math.log2(128 * T * T * M_ub * tau_inv * tau_inv))
        eta_pert_q = Fraction(M_ub, 1 << b_clk)
        assert eta_pert_q <= Fraction(1, 128 * T * T * tau_inv * tau_inv)
        assert Fraction(1, 12 * T * T) - 2 * eta_pert_q > Fraction(1, 16 * T * T)
        assert Fraction(1, 144 * T * T) - 2 * eta_pert_q > Fraction(1, 150 * T * T) > Fraction(1, 200 * T * T)
        eps_dyad_q = Fraction(1, 1 << math.ceil(math.log2(400 * T * T)))
        assert Fraction(1, 800 * T * T) < eps_dyad_q <= Fraction(1, 400 * T * T)
        Lw = biased_clock_matrix(T, wT)
        ev0 = la.eigvalsh(Lw)
        assert abs(ev0[0]) < 1e-12
        lam2_Lw = float(ev0[1])
        lam2_lb = 2.0 / (9.0 * T * T)
        assert lam2_Lw >= lam2_lb - 1e-15

        # Penalty >= 1 block: L_w + |T><T|
        P_T = np.zeros((T + 1, T + 1)); P_T[T, T] = 1.0
        ev_pen = la.eigvalsh(Lw + P_T)
        assert ev_pen[0] >= 1.0 / (9.0 * T * T) - 1e-15

        # bit_k = 1 block: L_w + gamma_bit |T><T|
        ev_b1, vec_b1 = la.eigh(Lw + gamma_bit * P_T)
        E0_b1 = float(ev_b1[0])
        psi_b1 = vec_b1[:, 0]
        if psi_b1[T] < 0:
            psi_b1 = -psi_b1
        assert np.all(psi_b1 > 0), "Perron-Frobenius positivity failed"
        # Check strict monotonicity psi_0 > psi_1 > ... > psi_{T-1}
        for t in range(T - 1):
            assert psi_b1[t] > psi_b1[t + 1]
        assert E0_b1 >= 1.0 / (144.0 * T * T) - 1e-15
        assert E0_b1 <= gamma_bit + 1e-15
        gap_b1 = float(min(ev_b1[1], ev_pen[0]) - E0_b1)
        assert gap_b1 >= 1.0 / (12.0 * T * T) - 1e-15
        conc_b1 = float(psi_b1[T] ** 2)
        assert conc_b1 >= 1.0 - 3.0 * tau * tau - 1e-15
        delta_b1 = float(psi_b1[0] ** 2)
        assert delta_b1 >= (tau * tau) / (2.0 * T) - 1e-22

        # Check Yu et al. error bound < eps / 2 using alpha_1 = 1 - 3*tau^2 (cancellation-free)
        one_minus_sqrt = (3.0 * tau * tau) / (1.0 + math.sqrt(1.0 - 3.0 * tau * tau))
        yu_err = math.sqrt(8.0) * alpha_ub * math.sqrt(one_minus_sqrt)
        assert yu_err < 0.5 * eps
        # Check computable SKQD timestep dt = pi / alpha_ub and simulation precision gamma_sim
        delta_m = (tau * tau) / (2.0 * T)
        Delta_m = 1.0 / (16.0 * T * T)  # Delta_-^{dyad} = 2^{-ceil(log2(16*T^2))} = 1/(16*T^2) for power-of-two T
        dt_skqd = math.pi / alpha_ub
        d_skqd = 2 * math.ceil(
            math.log(2048.0 * alpha_ub / (delta_m * Delta_m)) / (2.0 * math.log(1.0 + math.pi * Delta_m / alpha_ub))
        ) + 1
        eps_kqd = 8.0 * alpha_ub * ((1.0 - delta_m) / delta_m) * ((1.0 + math.pi * Delta_m / alpha_ub) ** (-(d_skqd - 1)))
        assert eps_kqd <= Delta_m / 256.0
        tilde_eps = (2.0 * eps_kqd / Delta_m) / (1.0 + math.sqrt(1.0 - eps_kqd / Delta_m))
        assert 2.0 * math.sqrt(tilde_eps) < 0.25
        gamma_sim = delta_m / (8.0 * d_skqd * d_skqd)
        assert gamma_sim > 0.0
        clock_rows.append({
            "T": T,
            "lam2_Lw": f"{lam2_Lw:.6e}",
            "lam2_lb": f"{lam2_lb:.6e}",
            "E0_bit1": f"{E0_b1:.6e}",
            "gap_bit1": f"{gap_b1:.6e}",
            "yu_err_over_eps": f"{yu_err / eps:.4f}",
            "b_clk": b_clk,
            "dt_skqd": f"{dt_skqd:.4e}",
            "d_skqd": d_skqd,
            "log10_inv_gamma_sim": round(math.log10(1.0 / gamma_sim), 2),
        })
        print(f"  T={T:2d}: lam2(Lw)={lam2_Lw:.4e}>={lam2_lb:.4e}, E0(b=1)={E0_b1:.4e}>={1/(144*T*T):.4e}, "
              f"gap={gap_b1:.4e}>={1/(12*T*T):.4e}, yu_err/eps={yu_err/eps:.4f}<0.5, b_clk={b_clk}, "
              f"dt={dt_skqd:.3e}, d={d_skqd}, log10(1/gsim)={math.log10(1.0/gamma_sim):.2f}")

    # Adversarial check of Step 4 arbitrary-vector terminal-amplitude lower bound
    # using actual q = <T | pi_w^perp> and |q| <= s_T (1000 random complex unit vectors).
    rng_q = np.random.default_rng(31330)
    T_q = 8
    tau_q = 1.0 / 500.0
    wT_q = math.sqrt(T_q) / tau_q
    Lw_q = biased_clock_matrix(T_q, wT_q)
    pi_w = np.ones(T_q + 1, dtype=complex)
    pi_w[T_q] = wT_q
    pi_w /= np.linalg.norm(pi_w)
    pi_T_q = 1.0 / math.sqrt(1.0 + tau_q * tau_q)
    s_T_q = tau_q / math.sqrt(1.0 + tau_q * tau_q)
    gam_q = 1.0 / (36.0 * T_q * T_q)
    P_Tq = np.zeros((T_q + 1, T_q + 1), dtype=complex); P_Tq[T_q, T_q] = 1.0
    for _ in range(1000):
        vec = rng_q.normal(size=T_q + 1) + 1j * rng_q.normal(size=T_q + 1)
        vec /= np.linalg.norm(vec)
        a_c = np.vdot(pi_w, vec)
        perp = vec - a_c * pi_w
        b_mag = float(np.linalg.norm(perp))
        if b_mag > 1e-14:
            u_perp = perp / b_mag
            q_val = u_perp[T_q]
            assert abs(q_val) <= s_T_q + 1e-14
            lhs_t = abs(vec[T_q]) ** 2
            rhs_t = 0.5 * (pi_T_q ** 2) * (abs(a_c) ** 2) - (s_T_q ** 2) * (b_mag ** 2)
            assert lhs_t >= rhs_t - 1e-14
        val_pen = float((np.vdot(vec, (Lw_q + P_Tq) @ vec)).real)
        val_bit = float((np.vdot(vec, (Lw_q + gam_q * P_Tq) @ vec)).real)
        assert val_pen >= 1.0 / (9.0 * T_q * T_q) - 1e-14
        assert val_bit >= 1.0 / (144.0 * T_q * T_q) - 1e-14

    # Full Hilbert-space toy circuit-to-Hamiltonian test for N = 15 = 3 x 5 (p=3=0011_2, q=5=0101_2).
    # Note: 4-qubit system R_out = (x0,x1,y0,y1) encoding (x,y) with x in {2,3,4,5}, y in {4,5,6,7}
    # simplified via a 2-qubit R_work (|00> -> |11>, unique solution z^* = |00, 11> for bit_0(p)=1, bit_2(p)=0).
    # Using exact unary clock T=2 (2 clock qubits + 4 system qubits = 6 qubits, dim = 64).
    # U_1 = CNOT-like gate (X_2 X_3 on R_out), U_2 = I (so U_2 U_1 |0000> = |0011> = z^*).
    # Wait: use two distinct 2-qubit gates so H_prop is non-trivial:
    # q0,q1 = R_work, q2,q3 = R_out (bit 2 = x_0, bit 3 = x_1).
    # U_1 = X_2 (maps |0000> -> |0010>), U_2 = X_3 (maps |0010> -> |0011> = z^*).
    T = 2
    n_sys = 4
    d_sys = 1 << n_sys
    d_clk = 1 << T  # 4 clock states: 00 (t=0), 10 (t=1), 11 (t=2), 01 (INVALID!)
    D = d_clk * d_sys  # 64
    idx_c = lambda t_bits, z: t_bits * d_sys + z
    I_sys = np.eye(d_sys, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    U1 = np.kron(np.kron(I2, I2), np.kron(X_mat, I2))  # flips q2
    U2 = np.kron(np.kron(I2, I2), np.kron(I2, X_mat))  # flips q3
    z_star = 0b0011  # R_work = 00, R_out = 11 (represents p=3 = 11_2)
    tau_toy = 1.0 / 50.0  # tiny enough for exact test
    wT_toy = math.sqrt(T) / tau_toy
    gamma_toy = 1.0 / (36.0 * T * T)

    H_clk = np.zeros((D, D), dtype=complex)
    for z in range(d_sys):
        H_clk[idx_c(0b01, z), idx_c(0b01, z)] = 1.0  # penalize 01

    H_prop = np.zeros((D, D), dtype=complex)
    # t=1: (00, 10)
    for z1 in range(d_sys):
        H_prop[idx_c(0b00, z1), idx_c(0b00, z1)] += 0.5
        H_prop[idx_c(0b10, z1), idx_c(0b10, z1)] += 0.5
        for z2 in range(d_sys):
            H_prop[idx_c(0b10, z1), idx_c(0b00, z2)] -= 0.5 * U1[z1, z2]
            H_prop[idx_c(0b00, z2), idx_c(0b10, z1)] -= 0.5 * np.conj(U1[z1, z2])
    # t=2: (10, 11) with bias wT_toy
    p_c = wT_toy ** 2 / (1.0 + wT_toy ** 2)
    q_c = 1.0 / (1.0 + wT_toy ** 2)
    r_c = wT_toy / (1.0 + wT_toy ** 2)
    for z1 in range(d_sys):
        H_prop[idx_c(0b10, z1), idx_c(0b10, z1)] += p_c
        H_prop[idx_c(0b11, z1), idx_c(0b11, z1)] += q_c
        for z2 in range(d_sys):
            H_prop[idx_c(0b11, z1), idx_c(0b10, z2)] -= r_c * U2[z1, z2]
            H_prop[idx_c(0b10, z2), idx_c(0b11, z1)] -= r_c * np.conj(U2[z1, z2])

    # H_ver + H_anc at clock_2 = 1 (i.e. clock bits 11 and 01): force z = z_star = 0011
    H_ver_anc = np.zeros((D, D), dtype=complex)
    for t_bits in [0b11, 0b01]:
        for z in range(d_sys):
            pen = sum(((z >> b) & 1) != ((z_star >> b) & 1) for b in range(4))
            H_ver_anc[idx_c(t_bits, z), idx_c(t_bits, z)] = float(pen)

    H0_toy = H_clk + H_prop + H_ver_anc
    assert np.max(np.abs(H0_toy - H0_toy.conj().T)) < 1e-14
    ev_t0, vec_t0 = la.eigh(H0_toy)
    assert abs(ev_t0[0]) < 1e-12
    assert ev_t0[1] >= 1.0 / (9.0 * T * T) - 1e-12
    # Check unique ground state concentration on |11, z_star> and overlap with |00, 0000>
    gs0 = vec_t0[:, 0]
    assert abs(gs0[idx_c(0b11, z_star)]) ** 2 >= 1.0 - tau_toy ** 2 - 1e-12
    assert abs(gs0[idx_c(0b00, 0)]) ** 2 >= (tau_toy ** 2) / (2.0 * T) - 1e-12

    # Probe bit_1(p) = 1 (qubit q2 of R_out = 1)
    H_bit = np.zeros((D, D), dtype=complex)
    for t_bits in [0b11, 0b01]:
        for z in range(d_sys):
            if (z >> 1) & 1:
                H_bit[idx_c(t_bits, z), idx_c(t_bits, z)] = gamma_toy
    H1_toy = H0_toy + H_bit
    ev_t1, vec_t1 = la.eigh(H1_toy)
    gs1 = vec_t1[:, 0]
    assert ev_t1[0] >= 1.0 / (144.0 * T * T) - 1e-12
    assert (ev_t1[1] - ev_t1[0]) >= 1.0 / (12.0 * T * T) - 1e-12
    assert abs(gs1[idx_c(0b11, z_star)]) ** 2 >= 1.0 - 3.0 * tau_toy ** 2 - 1e-12
    assert abs(gs1[idx_c(0b00, 0)]) ** 2 >= (tau_toy ** 2) / (2.0 * T) - 1e-12

    # Certify exact Theorem 3b regime (T=2, alpha_ub=16, tau=2^{-19}, b_clk=57) in flint.arb!
    fl_T = flint.arb(2)
    tau_inv_t2 = 8192 * 4 * 16
    M_ub_t2 = 37 * 16
    b_clk_t2 = math.ceil(math.log2(128 * 4 * M_ub_t2 * tau_inv_t2 * tau_inv_t2))
    assert b_clk_t2 == 57
    fl_tau = flint.arb(1) / flint.arb(tau_inv_t2)
    fl_wT = fl_T.sqrt() / fl_tau
    fl_p = (fl_wT * fl_wT) / (1 + fl_wT * fl_wT)
    fl_q = 1 / (1 + fl_wT * fl_wT)
    fl_r = fl_wT / (1 + fl_wT * fl_wT)
    fl_gam = flint.arb(1) / flint.arb(144)

    def rnd_arb_dyad(x_arb, b):
        qf = arf_to_fraction(x_arb.mid())
        S = 1 << b
        out = Fraction(_round_div_nearest_int(qf.numerator * S, qf.denominator), S)
        assert abs(out - qf) <= Fraction(1, 1 << b)
        return flint.arb(out.numerator) / flint.arb(out.denominator)

    fl_p_d, fl_q_d, fl_r_d, fl_gam_d = [rnd_arb_dyad(v, b_clk_t2) for v in (fl_p, fl_q, fl_r, fl_gam)]
    fl_L1_d = flint.arb_mat([
        [flint.arb("0.5"), flint.arb("-0.5"), flint.arb(0)],
        [flint.arb("-0.5"), flint.arb("0.5") + fl_p_d, -fl_r_d],
        [flint.arb(0), -fl_r_d, fl_q_d + fl_gam_d],
    ])
    eta_t2 = flint.arb(M_ub_t2) / flint.arb(1 << b_clk_t2)
    eps_dyad_t2 = flint.arb(1) / flint.arb(1 << math.ceil(math.log2(400 * 4)))
    # Sylvester PSD check: L1_d - (1/(150*T^2)) I is strictly positive definite (E0_d(b=1) > 1/600)
    fl_shift = fl_L1_d - (flint.arb(1) / flint.arb(600)) * flint.arb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])
    assert fl_shift[0, 0] > 0
    assert (fl_shift[0, 0] * fl_shift[1, 1] - fl_shift[0, 1] * fl_shift[1, 0]) > 0
    assert fl_shift.det() > 0
    assert (flint.arb(1) / flint.arb(600)) - eta_t2 > 2 * eps_dyad_t2
    # Check SKQD error promise with exact perturbation bound alpha_1 >= 1 - 3*tau^2
    oms_t2 = (3 * fl_tau * fl_tau) / (1 + (1 - 3 * fl_tau * fl_tau).sqrt())
    assert flint.arb(8).sqrt() * flint.arb(16) * oms_t2.sqrt() < eps_dyad_t2 / 2

    # Full 64-dim toy circuit converted to an EXPLICIT 6-qubit Pauli list and uniformly rounded
    # to b_clk_toy fractional bits in exact Fraction arithmetic, verifying ALL 6 properties + SKQD!
    def kron_pauli(plist):
        mat = np.array([[1.0]], dtype=complex)
        for ch in plist:
            mat = np.kron(mat, {"I": I2, "X": X_mat, "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
                                "Z": np.array([[1, 0], [0, -1]], dtype=complex)}[ch])
        return mat

    # Exact Pauli dictionaries for H0_toy and H1_toy (qubits: 0=clk0, 1=clk1, 2=q0, 3=q1, 4=q2, 5=q3)
    def add_pauli_term(d, pstr, coeff):
        d[pstr] = d.get(pstr, 0.0) + coeff

    def build_toy_paulis(include_bit):
        pd = {}
        # H_clk = |01><01|_{0,1} = 1/4(I+Z0)(I-Z1)
        for s0, c0 in [("I", 0.5), ("Z", 0.5)]:
            for s1, c1 in [("I", 0.5), ("Z", -0.5)]:
                add_pauli_term(pd, s0 + s1 + "IIII", c0 * c1)
        # H_prop,1 = 1/2 (|00><00| + |10><10| - |10><00| X2 - |00><10| X2)
        for s1, c1 in [("I", 0.5), ("Z", 0.5)]:
            add_pauli_term(pd, "I" + s1 + "IIII", 0.5 * c1)
            add_pauli_term(pd, "X" + s1 + "IIXI", -0.5 * c1)
        # H_prop,2 = p_c |10><10| + q_c |11><11| - r_c (|11><10| X3 + |10><11| X3)
        for s0, c0 in [("I", 0.5), ("Z", -0.5)]:
            for s1, c1 in [("I", 0.5), ("Z", 0.5)]:
                add_pauli_term(pd, s0 + s1 + "IIII", p_c * c0 * c1)
            for s1, c1 in [("I", 0.5), ("Z", -0.5)]:
                add_pauli_term(pd, s0 + s1 + "IIII", q_c * c0 * c1)
            add_pauli_term(pd, s0 + "XIIIX", -r_c * c0)
        # H_ver_anc: z_star = 0011 => penalize q0=1, q1=1, q2=0, q3=0 when clk1=1
        for q_idx, z_sgn in [(2, -0.5), (3, -0.5), (4, 0.5), (5, 0.5)]:
            for s1, c1 in [("I", 0.5), ("Z", -0.5)]:
                for sq, cq in [("I", 0.5), ("Z", z_sgn)]:
                    chars = ["I"] * 6
                    chars[1] = s1
                    chars[q_idx] = sq
                    add_pauli_term(pd, "".join(chars), c1 * cq)
        if include_bit:
            # H_bit = gamma_toy * |1><1|_{clk1} |1><1|_{q2}
            for s1, c1 in [("I", 0.5), ("Z", -0.5)]:
                for sq, cq in [("I", 0.5), ("Z", -0.5)]:
                    chars = ["I"] * 6
                    chars[1] = s1
                    chars[4] = sq
                    add_pauli_term(pd, "".join(chars), gamma_toy * c1 * cq)
        return {k: v for k, v in pd.items() if abs(v) > 1e-15}

    pd0 = build_toy_paulis(False)
    pd1 = build_toy_paulis(True)
    # Verify exact Pauli reconstruction matches H0_toy and H1_toy!
    H0_rec = sum(c * kron_pauli(pstr) for pstr, c in pd0.items())
    H1_rec = sum(c * kron_pauli(pstr) for pstr, c in pd1.items())
    assert np.max(np.abs(H0_rec - H0_toy)) < 1e-14
    assert np.max(np.abs(H1_rec - H1_toy)) < 1e-14
    # Uniformly round every Pauli coeff to b_clk_toy fractional bits in exact Fraction arithmetic:
    M_toy = len(pd1)
    b_clk_toy = math.ceil(math.log2(128.0 * T * T * M_toy / (tau_toy * tau_toy)))
    S_toy = 1 << b_clk_toy
    pd0_d = {pstr: Fraction(_round_div_nearest_int(int(round(c * S_toy)), 1), S_toy) for pstr, c in pd0.items()}
    pd1_d = {pstr: Fraction(_round_div_nearest_int(int(round(c * S_toy)), 1), S_toy) for pstr, c in pd1.items()}
    eta_pert_toy = Fraction(M_toy, S_toy)
    assert eta_pert_toy <= Fraction(1, 128 * T * T) * Fraction(1, 2500)
    H0_toy_d = sum(float(c) * kron_pauli(pstr) for pstr, c in pd0_d.items())
    H1_toy_d = sum(float(c) * kron_pauli(pstr) for pstr, c in pd1_d.items())
    assert la.norm(H0_toy_d - H0_toy, ord=2) <= float(eta_pert_toy) + 1e-14
    assert la.norm(H1_toy_d - H1_toy, ord=2) <= float(eta_pert_toy) + 1e-14
    alpha_toy_d = sum(abs(c) for c in pd1_d.values())
    W_toy = 16.0
    assert float(alpha_toy_d) < W_toy
    ev_t0_d, vec_t0_d = la.eigh(H0_toy_d)
    ev_t1_d, vec_t1_d = la.eigh(H1_toy_d)
    gs0_d, gs1_d = vec_t0_d[:, 0], vec_t1_d[:, 0]
    # Check ALL 6 properties on the dyadic-rounded Pauli-list toy instances:
    assert (ev_t0_d[1] - ev_t0_d[0]) >= 1.0 / (16.0 * T * T)  # 1 & 2: unique GS + gap
    assert (ev_t1_d[1] - ev_t1_d[0]) >= 1.0 / (16.0 * T * T)
    assert abs(gs0_d[idx_c(0b00, 0)]) ** 2 >= (tau_toy ** 2) / (2.0 * T)  # 3: overlap
    assert abs(gs1_d[idx_c(0b00, 0)]) ** 2 >= (tau_toy ** 2) / (2.0 * T)
    assert abs(gs0_d[idx_c(0b11, z_star)]) ** 2 >= 1.0 - 3.0 * tau_toy ** 2  # 4: concentration
    assert abs(gs1_d[idx_c(0b11, z_star)]) ** 2 >= 1.0 - 3.0 * tau_toy ** 2
    assert float(alpha_toy_d) < W_toy  # 5: Pauli 1-norm
    assert (ev_t1_d[0] - ev_t0_d[0]) > 1.0 / (150.0 * T * T) > 1.0 / (200.0 * T * T)  # 6: bit separation

    # Verify Krylov sampling lower bound directly on the DYADIC-rounded H1_toy_d!
    assert float(ev_t1_d[-1] - ev_t1_d[0]) <= W_toy
    dt_toy = math.pi / W_toy
    delta_m_toy = (tau_toy * tau_toy) / (2.0 * T)
    Delta_m_toy = 1.0 / (16.0 * T * T)
    d_toy = 2 * math.ceil(
        math.log(2048.0 * W_toy / (delta_m_toy * Delta_m_toy)) / (2.0 * math.log(1.0 + math.pi * Delta_m_toy / W_toy))
    ) + 1
    v_init_toy = np.zeros(D, dtype=complex); v_init_toy[0] = 1.0
    c_init = vec_t1_d.conj().T @ v_init_toy
    c_tgt = vec_t1_d[idx_c(0b11, z_star), :].conj()
    js = np.arange(d_toy, dtype=float)
    phases = np.exp(-1j * np.outer(js, dt_toy * ev_t1_d))
    amps = phases @ (c_tgt * c_init)
    max_p_tgt = float(np.max(np.abs(amps) ** 2))
    assert max_p_tgt >= delta_m_toy / (4.0 * d_toy * d_toy)

    print(f"  Step 4 arbitrary-vector q=<T|pi_w^perp> (1000 random complex vectors): PASS")
    print(f"  arb T=2 (alpha_ub=16, tau=2^-19, b_clk={b_clk_t2}, eps_dyad=1/2048) Sylvester/SKQD check: PASS")
    print(f"  Full 64-dim dyadic toy circuit (T=2, tau=1/50, M={M_toy}, b_clk={b_clk_toy}, alpha={float(alpha_toy_d):.4f}<16): "
          f"E0(b=0)={ev_t0_d[0]:.2e}, E0(b=1)={ev_t1_d[0]:.6e}, gap(b=1)={ev_t1_d[1]-ev_t1_d[0]:.6e}, "
          f"conc={abs(gs1_d[idx_c(0b11, z_star)])**2:.8f}, delta={abs(gs1_d[idx_c(0b00, 0)])**2:.6e}, "
          f"SKQD(dt=pi/16,d={d_toy}) max_p={max_p_tgt:.4e}, conc+other 5 props PASS (SKQD err promise certified at tau=2^-19, b_clk=57)")
    return {
        "clock_rows": clock_rows,
        "arb_t2_b_clk": b_clk_t2,
        "toy_M_pauli": M_toy,
        "toy_b_clk": b_clk_toy,
        "toy_alpha_dyad": round(float(alpha_toy_d), 6),
        "toy_E0_b0": round(float(ev_t0_d[0].real), 12),
        "toy_E0_b1": round(float(ev_t1_d[0].real), 10),
        "toy_gap_b1": round(float((ev_t1_d[1] - ev_t1_d[0]).real), 10),
        "toy_conc_b1": round(float(abs(gs1_d[idx_c(0b11, z_star)]) ** 2), 10),
        "toy_delta_b1": f"{float(abs(gs1_d[idx_c(0b00, 0)]) ** 2):.8e}",
        "toy_skqd_d": d_toy,
        "toy_skqd_max_p": f"{max_p_tgt:.6e}",
    }


# ---------------------------------------------------------------------------
# 8. Section 5: Ab Initio STO-3G Linear H_L Chains (L = 2, 4, 6, 8)
# ---------------------------------------------------------------------------

# Textbook STO-3G H 1s parameters (Hehre, Stewart, Pople 1969; Szabo & Ostlund 1996, Eq. 3.220, zeta = 1.24).
STO3G_ZETA = 1.24
STO3G_ALPHA = np.array([0.109818, 0.405771, 2.22766]) * (STO3G_ZETA ** 2)
STO3G_COEFF = np.array([0.444635, 0.535328, 0.154329])
STO3G_NORM = STO3G_COEFF * ((2.0 * STO3G_ALPHA / math.pi) ** 0.75)


def boys_f0(t):
    if t < 1e-12:
        return 1.0 - t / 3.0 + t * t / 10.0 - t ** 3 / 42.0
    return 0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t))


def sto3g_integrals(coords):
    """Exact analytic 1s STO-3G AO integrals (S, T, V, ERI in chemist notation (pq|rs))."""
    L = len(coords)
    S = np.zeros((L, L))
    T = np.zeros((L, L))
    V = np.zeros((L, L))
    ERI = np.zeros((L, L, L, L))
    for i in range(L):
        Ri = coords[i]
        for j in range(L):
            Rj = coords[j]
            Rij2 = (Ri - Rj) ** 2
            for a in range(3):
                aa = STO3G_ALPHA[a]
                na = STO3G_NORM[a]
                for b in range(3):
                    bb = STO3G_ALPHA[b]
                    nb = STO3G_NORM[b]
                    p = aa + bb
                    mu = aa * bb / p
                    Rp = (aa * Ri + bb * Rj) / p
                    K = math.exp(-mu * Rij2)
                    sab = na * nb * ((math.pi / p) ** 1.5) * K
                    S[i, j] += sab
                    T[i, j] += mu * (3.0 - 2.0 * mu * Rij2) * sab
                    for C in range(L):
                        Rpc2 = (Rp - coords[C]) ** 2
                        V[i, j] += -na * nb * (2.0 * math.pi / p) * K * boys_f0(p * Rpc2)
    # 2-electron repulsion (ij|kl) = int phi_i(1) phi_j(1) r12^-1 phi_k(2) phi_l(2)
    # Precompute pair data for speed.
    pairs = []
    for i in range(L):
        for j in range(i, L):
            Rij2 = (coords[i] - coords[j]) ** 2
            plist = []
            for a in range(3):
                for b in range(3):
                    p = STO3G_ALPHA[a] + STO3G_ALPHA[b]
                    mu = STO3G_ALPHA[a] * STO3G_ALPHA[b] / p
                    Rp = (STO3G_ALPHA[a] * coords[i] + STO3G_ALPHA[b] * coords[j]) / p
                    pref = STO3G_NORM[a] * STO3G_NORM[b] * math.exp(-mu * Rij2) / p
                    plist.append((p, Rp, pref))
            pairs.append((i, j, plist))
    for i, j, pl1 in pairs:
        for k, l, pl2 in pairs:
            if (i, j) > (k, l):
                continue
            val = 0.0
            for p, Rp, pre1 in pl1:
                for q, Rq, pre2 in pl2:
                    t = (p * q / (p + q)) * ((Rp - Rq) ** 2)
                    val += pre1 * pre2 * (2.0 * (math.pi ** 2.5) / math.sqrt(p + q)) * boys_f0(t)
            ERI[i, j, k, l] = ERI[j, i, k, l] = ERI[i, j, l, k] = ERI[j, i, l, k] = val
            ERI[k, l, i, j] = ERI[l, k, i, j] = ERI[k, l, j, i] = ERI[l, k, j, i] = val
    E_nuc = sum(1.0 / abs(coords[i] - coords[j]) for i in range(L) for j in range(i + 1, L))
    return S, T + V, ERI, E_nuc


def run_rhf(S, h_ao, eri_ao, n_occ):
    L = S.shape[0]
    ev, U = la.eigh(S)
    X = (U / np.sqrt(ev)) @ U.T  # symmetric Lowdin X = S^{-1/2}
    P = np.zeros((L, L))
    for it in range(200):
        J = np.einsum("rs,pqrs->pq", P, eri_ao)
        K = np.einsum("rs,prqs->pq", P, eri_ao)
        F = h_ao + J - 0.5 * K
        Fp = X.T @ F @ X
        eps, Cp = la.eigh(Fp)
        C = X @ Cp
        Cocc = C[:, :n_occ]
        P_new = 2.0 * (Cocc @ Cocc.T)
        if np.max(np.abs(P_new - P)) < 1e-13:
            P = P_new
            break
        P = 0.5 * P_new + 0.5 * P
    E_hf = 0.5 * float(np.sum(P * (h_ao + F)))
    # Transform integrals to MO basis
    h_mo = C.T @ h_ao @ C
    g = np.einsum("pi,pqrs->iqrs", C, eri_ao)
    g = np.einsum("qj,iqrs->ijrs", C, g)
    g = np.einsum("rk,ijrs->ijks", C, g)
    g = np.einsum("sl,ijks->ijkl", C, g)  # chemist (ij|kl)
    return E_hf, h_mo, g


def jw_pauli_l1(h_mo, g_mo, E_nuc):
    """Exact Jordan-Wigner Pauli decomposition and 1-norm alpha = sum |h_j|.

    Uses spin-orbital indexing s = 2*p + sigma (sigma in {0, 1}), Hamiltonian
      H_el = sum_{pq,s} h_{pq} a_{ps}^dag a_{qs}
           + 1/2 sum_{pqrs,s,t} (pq|rs) a_{ps}^dag a_{rt}^dag a_{st} a_{qs}.
    Returns (n_pauli_terms, alpha_el_excl_I, alpha_el_incl_I, c_I_el).
    """
    L = h_mo.shape[0]
    n_q = 2 * L
    # Represent each Pauli string as (z_mask, x_mask) -> complex coeff.
    # Single-qubit multiplication: P1 * P2 -> (z1^z2, x1^x2, phase)
    def pmul(z1, x1, z2, x2):
        # Phase exponent of i from multiplying sigma_a * sigma_b per qubit:
        # I=(0,0), X=(0,1), Z=(1,0), Y=(1,1)
        # X*Y=iZ, Y*Z=iX, Z*X=iY (+1); reverse (-1).
        xz1 = x1 & z1
        xz2 = x2 & z2
        # Count per-qubit +i and -i:
        plus = (x1 & ~z1 & xz2) | (xz1 & ~x2 & z2) | (~x1 & z1 & x2 & ~z2)
        minus = (xz1 & x2 & ~z2) | (~x1 & z1 & xz2) | (x1 & ~z1 & ~x2 & z2)
        exp_i = (plus.bit_count() - minus.bit_count()) & 3
        ph = (1, 1j, -1, -1j)[exp_i]
        return z1 ^ z2, x1 ^ x2, ph

    def dict_mul(d1, d2):
        out = {}
        for (z1, x1), c1 in d1.items():
            for (z2, x2), c2 in d2.items():
                z, x, ph = pmul(z1, x1, z2, x2)
                key = (z, x)
                out[key] = out.get(key, 0.0) + c1 * c2 * ph
        return {k: v for k, v in out.items() if abs(v) > 1e-15}

    # Build creation/annihilation Pauli representations
    adag = []
    aops = []
    for k in range(n_q):
        z_str = (1 << k) - 1
        xk = 1 << k
        yk = 1 << k
        adag.append({(z_str, xk): 0.5, (z_str | xk, yk): -0.5j})
        aops.append({(z_str, xk): 0.5, (z_str | xk, yk): 0.5j})

    # Convert to normal-ordered Majorana / directly accumulate number-preserving 1-body + 2-body:
    # Fast path using exact Wick/two-body coefficient dictionary for L <= 6,
    # and exact symbolic spin-orbital grouping for L = 8:
    # Note: a_p^dag a_q = (1/2) delta_{pq} - (1/2) Z_p (if p=q), and for p!=q:
    #   a_p^dag a_q = (1/4) Z_{p+1..q-1} (X_p X_q + Y_p Y_q + i X_p Y_q - i Y_p X_q)
    # Using exact operator dictionary in the standard JW representation:
    H_dict = {}

    def add_dict(d, coeff):
        if abs(coeff) < 1e-14:
            return
        for k, v in d.items():
            H_dict[k] = H_dict.get(k, 0.0) + coeff * v

    # Use exact symmetric 1-body + 2-body spin-orbital transformation (Chem. Rev. / McArdle 2020):
    # H_el = E_c I + sum_k c_k Z_k + sum_{k<l} c_{kl} Z_k Z_l + ...
    # Actually directly accumulate via exact Pauli product of (a_p^dag a_q) which only has <=4 terms!
    def pair_op(p, q):
        if p == q:
            return {(0, 0): 0.5, (1 << p, 0): -0.5}
        return dict_mul(adag[p], aops[q])

    # 1-body
    for p in range(L):
        for q in range(L):
            val = h_mo[p, q]
            if abs(val) < 1e-14:
                continue
            for s in (0, 1):
                add_dict(pair_op(2 * p + s, 2 * q + s), val)

    # 2-body: 0.5 * sum_{pqrs,s,t} (pq|rs) (a_{ps}^dag a_{qs})(a_{rt}^dag a_{st}) - 0.5 * sum_{pqs,s} (pq|qs) a_{ps}^dag a_{ss}
    # Check identity: a_1^dag a_2^dag a_4 a_3 = (a_1^dag a_3)(a_2^dag a_4) - delta_{23} a_1^dag a_4!
    # In chemist order: a_{ps}^dag a_{rt}^dag a_{st} a_{qs} = (a_{ps}^dag a_{qs})(a_{rt}^dag a_{st}) - delta_{qs,rt} a_{ps}^dag a_{st}.
    # Precompute pair operators for nonzero spatial pairs.
    pairs_cache = {}
    for p in range(L):
        for q in range(L):
            for s in (0, 1):
                pairs_cache[(2 * p + s, 2 * q + s)] = pair_op(2 * p + s, 2 * q + s)

    # Subtract one-body correction -0.5 * sum_{p,q,r} (pq|qr) sum_s a_{ps}^dag a_{rs}
    corr = -0.5 * np.einsum("pqqr->pr", g_mo)
    for p in range(L):
        for r in range(L):
            if abs(corr[p, r]) > 1e-14:
                for s in (0, 1):
                    add_dict(pairs_cache[(2 * p + s, 2 * r + s)], corr[p, r])

    # Add 0.5 * sum_{p,q,r,s} (pq|rs) [sum_sigma E_{pq,sigma}] [sum_tau E_{rs,tau}]
    # Exploit 8-fold symmetry: group unique (p<=q) pairs to stay fast at L=8!
    pq_ops = {}
    for p in range(L):
        for q in range(p, L):
            d = {}
            for s in (0, 1):
                for key, v in pairs_cache[(2 * p + s, 2 * q + s)].items():
                    d[key] = d.get(key, 0.0) + v
            if p != q:
                # Add (q, p) which is Hermitian conjugate -> cancels imaginary parts!
                for s in (0, 1):
                    for key, v in pairs_cache[(2 * q + s, 2 * p + s)].items():
                        d[key] = d.get(key, 0.0) + v
            d = {k: v for k, v in d.items() if abs(v) > 1e-14}
            pq_ops[(p, q)] = d
    # Check: sum_{p<=q} pq_ops[(p,q)] = sum_{pq,s} a_{ps}^dag a_{qs} (all real coefficients!).
    pq_list = [(p, q) for p in range(L) for q in range(p, L)]
    for i_idx, (p, q) in enumerate(pq_list):
        d1 = pq_ops[(p, q)]
        for j_idx in range(i_idx, len(pq_list)):
            r, s = pq_list[j_idx]
            val = g_mo[p, q, r, s]
            if abs(val) < 1e-14:
                continue
            if i_idx == j_idx:
                add_dict(dict_mul(d1, d1), 0.5 * val)
            else:
                d2 = pq_ops[(r, s)]
                add_dict(dict_mul(d1, d2), 0.5 * val)
                add_dict(dict_mul(d2, d1), 0.5 * val)

    # Assert Hermiticity (all coeffs real!)
    cleaned = {}
    for k, v in H_dict.items():
        if abs(v) > 1e-12:
            assert abs(v.imag) < 1e-10, f"Non-Hermitian Pauli coeff: {k}: {v}"
            cleaned[k] = float(v.real)
    c_I = cleaned.get((0, 0), 0.0)
    alpha_excl = sum(abs(v) for k, v in cleaned.items() if k != (0, 0))
    alpha_incl = alpha_excl + abs(c_I)
    alpha_tot = alpha_excl + abs(c_I + E_nuc)
    return len(cleaned), alpha_excl, alpha_incl, alpha_tot, c_I, cleaned


def build_fci_dets(L, n_occ):
    dets = []
    for x in range(1 << L):
        if x.bit_count() == n_occ:
            dets.append(x)
    return dets


def fci_matvec_factory(L, n_occ, h_mo, g_mo):
    """Matrix-free exact Slater-Condon matvec in Sz=0 (n_occ, n_occ) sector."""
    dets = build_fci_dets(L, n_occ)
    na = len(dets)
    dim = na * na
    idx_map = {d: i for i, d in enumerate(dets)}

    # Precompute single excitations (p <- q) for each determinant: list of (target_idx, p, q, sign)
    singles = []
    occ_list = []
    for d in dets:
        occ = [i for i in range(L) if (d >> i) & 1]
        vir = [i for i in range(L) if not ((d >> i) & 1)]
        occ_list.append(occ)
        sl = []
        for q in occ:
            dq = d ^ (1 << q)
            sq = -1 if ((d & ((1 << q) - 1)).bit_count() & 1) else 1
            for p in vir:
                dp = dq | (1 << p)
                sp_ = -1 if ((dq & ((1 << p) - 1)).bit_count() & 1) else 1
                sl.append((idx_map[dp], p, q, sq * sp_))
        singles.append(sl)

    # Diagonal energies for (ia, ib)
    J_mat = np.einsum("ppqq->pq", g_mo)
    K_mat = np.einsum("pqqp->pq", g_mo)
    h_diag = np.diag(h_mo)
    # E_1a[ia] = sum_{p in a} h_pp + 0.5 sum_{p,q in a} (J_pq - K_pq)
    E_a = np.zeros(na)
    occ_mat = np.zeros((na, L))
    for ia, occ in enumerate(occ_list):
        occ_mat[ia, occ] = 1.0
        e = sum(h_diag[p] for p in occ)
        e += 0.5 * sum(J_mat[p, q] - K_mat[p, q] for p in occ for q in occ)
        E_a[ia] = e
    diag = (E_a[:, None] + E_a[None, :] + (occ_mat @ J_mat @ occ_mat.T)).ravel()

    # Precompute same-spin single excitation matrix entries (ia -> ja) parameterized by ib's occ
    # Plus same-spin double excitations (ia -> ja, sign * (<pq||rs>))
    doubles_ss = []
    for ia, d in enumerate(dets):
        occ = occ_list[ia]
        vir = [i for i in range(L) if not ((d >> i) & 1)]
        dl = []
        for a_i in range(len(occ)):
            r = occ[a_i]
            dr = d ^ (1 << r)
            sr = -1 if ((d & ((1 << r) - 1)).bit_count() & 1) else 1
            for b_i in range(a_i + 1, len(occ)):
                s = occ[b_i]
                drs = dr ^ (1 << s)
                ss = -1 if ((dr & ((1 << s) - 1)).bit_count() & 1) else 1
                for c_i in range(len(vir)):
                    p = vir[c_i]
                    drsp = drs | (1 << p)
                    sp_ = -1 if ((drs & ((1 << p) - 1)).bit_count() & 1) else 1
                    for d_i in range(c_i + 1, len(vir)):
                        q = vir[d_i]
                        # Note: apply a_p^dag a_q^dag a_s a_r: removes r, s (r < s), creates q then p (p < q)
                        val = g_mo[p, r, q, s] - g_mo[p, s, q, r]
                        if abs(val) < 1e-14:
                            continue
                        # Sign: remove r, then s, then create q, then p.
                        # Above applied p first, then q -> opposite sign! Flip sign once.
                        dpq = drsp | (1 << q)
                        sq_ = -1 if ((drsp & ((1 << q) - 1)).bit_count() & 1) else 1
                        sgn = -sr * ss * sp_ * sq_
                        dl.append((idx_map[dpq], sgn * val))
        doubles_ss.append(dl)

    # Precompute 1-body + same-spin-2-body effective integral: F_ss[ia_idx] = (ja, val_base + occ_other @ g[p,q,t,t])
    # For speed: build sparse matrix for H_el when dim <= 4900!
    # Check memory: at L=8, dim=4900, 1+alpha-beta coupling has ~4900 * 100 = 5e5 nonzeros (fast!).
    def matvec(v):
        V = v.reshape(na, na)
        out = (diag.reshape(na, na)) * V
        # Precompute effective alpha-single matrices: for each (p, q), C_pq[ib] = sum_{t in occ(ib)} (pq|tt)
        # Actually use Knowles-Handy / loop over ia, singles:
        # For each ia -> ja with (p, q, sgn):
        #   coeff_same(ia) = h[p,q] + sum_{t in occ(ia) \ {q}} ((pq|tt) - (pt|tq))
        #   coeff_opp(ib) = sum_{t in occ(ib)} (pq|tt)
        # Precompute J_pq_vec[p, q, :] = occ_mat @ g_mo[p, q, :, :].diagonal()
        J_diag_mo = np.diagonal(g_mo, axis1=2, axis2=3)  # (L, L, L): (p, q, t) = (pq|tt)
        J_opp = np.einsum("pqt,jt->pqj", J_diag_mo, occ_mat)  # (L, L, na)
        # alpha singles + alpha-beta single-with-diag
        for ia in range(na):
            occ_a = occ_list[ia]
            for ja, p, q, sgn in singles[ia]:
                base = h_mo[p, q] + sum(g_mo[p, q, t, t] - g_mo[p, t, t, q] for t in occ_a if t != q)
                out[ja, :] += sgn * (base + J_opp[p, q, :]) * V[ia, :]
            for ja, val in doubles_ss[ia]:
                out[ja, :] += val * V[ia, :]
        # beta singles + beta-alpha single-with-diag
        for ib in range(na):
            occ_b = occ_list[ib]
            for jb, p, q, sgn in singles[ib]:
                base = h_mo[p, q] + sum(g_mo[p, q, t, t] - g_mo[p, t, t, q] for t in occ_b if t != q)
                out[:, jb] += sgn * (base + J_opp[p, q, :]) * V[:, ib]
            for jb, val in doubles_ss[ib]:
                out[:, jb] += val * V[:, ib]
        # Opposite-spin double excitations: (ia->ja, p<-q, s1) and (ib->jb, r<-s, s2) with (pq|rs)
        # Group singles by (p, q) -> sparse list of (ia, ja, sgn)!
        # Do outside matvec in closure for speed.
        for ia, ja, s1, ib, jb, s2, val in opp_cache:
            out[ja, jb] += val * V[ia, ib]
        return out.ravel()

    # Wait: even faster — represent opposite-spin doubles as sum_{p,q,r,s} (pq|rs) E_{pq}^a V (E_{rs}^b)^T!
    from scipy import sparse
    E_mats = {}
    for p in range(L):
        for q in range(L):
            if p == q:
                continue
            rows_e, cols_e, data_e = [], [], []
            for ia in range(na):
                for ja, pp, qq, sgn in singles[ia]:
                    if pp == p and qq == q:
                        rows_e.append(ja); cols_e.append(ia); data_e.append(float(sgn))
            if data_e:
                E_mats[(p, q)] = sparse.csr_matrix((data_e, (rows_e, cols_e)), shape=(na, na))

    # Build fast matvec using matrix products!
    J_diag_mo = np.diagonal(g_mo, axis1=2, axis2=3)
    J_opp = np.einsum("pqt,jt->pqj", J_diag_mo, occ_mat)  # (L, L, na)
    # 1-body + same-spin 2-body matrix H1_ss of shape (na, na) + J_opp contribution via sparse E_{pq}
    H_ss = np.zeros((na, na))
    for ia in range(na):
        occ_a = occ_list[ia]
        for ja, p, q, sgn in singles[ia]:
            base = h_mo[p, q] + sum(g_mo[p, q, t, t] - g_mo[p, t, t, q] for t in occ_a if t != q)
            H_ss[ja, ia] += sgn * base
        for ja, val in doubles_ss[ia]:
            H_ss[ja, ia] += val
    H_ss_sp = sparse.csr_matrix(H_ss)
    H_ss_T = H_ss_sp.T.tocsr()
    pq_keys = list(E_mats.keys())
    # Precompute opposite-spin operator list: for each (p, q), sum_{r,s} (pq|rs) E_{rs}^T
    opp_right = {}
    for p, q in pq_keys:
        M = None
        for r, s in pq_keys:
            val = g_mo[p, q, r, s]
            if abs(val) > 1e-14:
                term = val * E_mats[(r, s)].T
                M = term if M is None else M + term
        if M is not None:
            opp_right[(p, q)] = M.tocsr()

    def fast_matvec(v):
        V = v.reshape(na, na)
        out = diag.reshape(na, na) * V + H_ss_sp @ V + V @ H_ss_T
        for (p, q), Epq in E_mats.items():
            EV = Epq @ V
            out += EV * J_opp[p, q, :][None, :]
            if (p, q) in opp_right:
                out += EV @ opp_right[(p, q)]
        # Symmetric beta-alpha single-with-diag:
        for (p, q), Epq in E_mats.items():
            out += (J_opp[p, q, :][:, None] * V) @ Epq.T
        return out.ravel()

    # For dim <= 450, also assemble dense matrix for exact eigh and direct checks.
    H_dense = None
    if dim <= 450:
        H_dense = np.zeros((dim, dim))
        for j in range(dim):
            ej = np.zeros(dim); ej[j] = 1.0
            H_dense[:, j] = fast_matvec(ej)
        assert np.max(np.abs(H_dense - H_dense.T)) < 1e-11, "FCI matrix not symmetric!"
    return dim, dets, idx_map, fast_matvec, H_dense


def verify_h2_arb():
    """Certify STO-3G H_2 (R = 1.4 Bohr) FCI, gap, overlap, ||Psi||_1^2, and K-functional in flint.arb."""
    R = flint.arb("1.4")
    zeta = flint.arb("1.24")
    alphas = [flint.arb(a) * zeta ** 2 for a in ["0.109818", "0.405771", "2.22766"]]
    coeffs = [flint.arb(c) for c in ["0.444635", "0.535328", "0.154329"]]
    pi = flint.arb.pi()
    norms = [coeffs[i] * ((2 * alphas[i] / pi) ** flint.arb("0.75")) for i in range(3)]

    def f0_arb(t):
        # t >= 0 mathematically; if arb ball touches 0 or is near 0, use alternating Taylor series bound
        if t.contains(0) or not (t > flint.arb("1e-25")):
            t_hi = t.upper()
            if not (t_hi > 0):
                return flint.arb(1)
            assert t_hi < flint.arb("1e-10")
            # For 0 <= t <= t_hi: 1 - t/3 <= f0(t) <= 1, and even tighter via 4-term alternating series:
            # 1 - t/3 + t^2/10 - t^3/42 <= f0(t) <= 1 - t/3 + t^2/10.
            lo_f = flint.arb(1) - t_hi / 3
            hi_f = flint.arb(1)
            return flint.arb.union(lo_f, hi_f)
        return flint.arb("0.5") * (pi / t).sqrt() * t.sqrt().erf()

    def sq(z):
        return z * z

    coords = [flint.arb(0), R]
    S = [[flint.arb(0)] * 2 for _ in range(2)]
    h = [[flint.arb(0)] * 2 for _ in range(2)]
    for i in range(2):
        for j in range(2):
            Rij2 = sq(coords[i] - coords[j])
            for a in range(3):
                for b in range(3):
                    p = alphas[a] + alphas[b]
                    mu = alphas[a] * alphas[b] / p
                    Rp = (alphas[a] * coords[i] + alphas[b] * coords[j]) / p
                    K = (-mu * Rij2).exp()
                    sab = norms[a] * norms[b] * ((pi / p) ** (flint.arb(3) / 2)) * K
                    S[i][j] += sab
                    h[i][j] += mu * (3 - 2 * mu * Rij2) * sab
                    for C in range(2):
                        h[i][j] -= norms[a] * norms[b] * (2 * pi / p) * K * f0_arb(p * sq(Rp - coords[C]))
    # Orthogonal molecular orbitals by exact symmetry: phi_g = (chi_0 + chi_1)/sqrt(2(1+s)), phi_u = (chi_0 - chi_1)/sqrt(2(1-s))
    s = S[0][1]
    assert S[0][0].contains(1) or abs(S[0][0] - 1) < flint.arb("1e-4")
    # Use exact diagonalized S[0][0] = s00:
    s00 = S[0][0]
    cg = 1 / (2 * (s00 + s)).sqrt()
    cu = 1 / (2 * (s00 - s)).sqrt()
    hg = 2 * cg * cg * (h[0][0] + h[0][1])
    hu = 2 * cu * cu * (h[0][0] - h[0][1])

    def eri_ao(i, j, k, l):
        Rij2 = sq(coords[i] - coords[j])
        Rkl2 = sq(coords[k] - coords[l])
        val = flint.arb(0)
        for a in range(3):
            for b in range(3):
                p = alphas[a] + alphas[b]
                mu1 = alphas[a] * alphas[b] / p
                Rp = (alphas[a] * coords[i] + alphas[b] * coords[j]) / p
                pre1 = norms[a] * norms[b] * (-mu1 * Rij2).exp() / p
                for c in range(3):
                    for d in range(3):
                        q = alphas[c] + alphas[d]
                        mu2 = alphas[c] * alphas[d] / q
                        Rq = (alphas[c] * coords[k] + alphas[d] * coords[l]) / q
                        pre2 = norms[c] * norms[d] * (-mu2 * Rkl2).exp() / q
                        t = (p * q / (p + q)) * sq(Rp - Rq)
                        val += pre1 * pre2 * (2 * (pi ** (flint.arb(5) / 2)) / (p + q).sqrt()) * f0_arb(t)
        return val

    # 2x2 singlet ground block spanned by |g g> and |u u>
    C_mo = [[cg, cu], [cg, -cu]]
    def eri_mo(p, q, r, s_):
        v = flint.arb(0)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        v += C_mo[i][p] * C_mo[j][q] * C_mo[k][r] * C_mo[l][s_] * eri_ao(i, j, k, l)
        return v

    Jgg = eri_mo(0, 0, 0, 0)
    Juu = eri_mo(1, 1, 1, 1)
    Kgu = eri_mo(0, 1, 1, 0)
    E_nuc = 1 / R
    H11 = 2 * hg + Jgg + E_nuc
    H22 = 2 * hu + Juu + E_nuc
    H12 = Kgu
    # Exact 2x2 eigenvalues:
    tr = H11 + H22
    df = H22 - H11
    disc = (df * df + 4 * H12 * H12).sqrt()
    E0 = (tr - disc) / 2
    E3 = (tr + disc) / 2
    # Also |g u> / |u g> energies: Jgu +/- Kgu
    Jgu = eri_mo(0, 0, 1, 1)
    E_T = hg + hu + Jgu - Kgu + E_nuc
    E_S1 = hg + hu + Jgu + Kgu + E_nuc
    assert E0 < E_T < E_S1 < E3
    gap = E_T - E0
    # Ground-state amplitudes (c0, c1):
    # c0^2 = (1 + df / disc) / 2, c1^2 = (1 - df / disc) / 2
    delta_hf = (1 + df / disc) / 2
    c0_abs = delta_hf.sqrt()
    c1_abs = ((1 - df / disc) / 2).sqrt()
    l1_sq = (c0_abs + c1_abs) ** 2
    # Check k = 1 K-functional: c0 + 1*c1 = ||Psi||_1 for k=1!
    rho_hat_k1 = c0_abs + c1_abs
    # Cross-check exact Szabo-Ostlund H_2 R=1.4 Bohr: E_HF ~ -1.116714, E_FCI ~ -1.137276
    assert abs(H11 - flint.arb("-1.116714325")) < flint.arb("1e-5")
    assert abs(E0 - flint.arb("-1.137275944")) < flint.arb("1e-5")
    return {
        "E_hf": fmt_arb_interval(H11, 9),
        "E_fci": fmt_arb_interval(E0, 9),
        "gap": fmt_arb_interval(gap, 9),
        "delta_hf": fmt_arb_interval(delta_hf, 9),
        "l1_sq": fmt_arb_interval(l1_sq, 9),
        "rho_hat_k1": fmt_arb_interval(rho_hat_k1, 9),
        "E_fci_arb": E0,
        "H11_arb": H11,
    }


def verify_hydrogen_chains():
    print("=== [8] Section 5: Ab Initio STO-3G Linear H_L Chains ===")
    h2_arb = verify_h2_arb()
    print(f"  arb H_2 (R=1.4): E_HF={h2_arb['E_hf']}, E_FCI={h2_arb['E_fci']}, "
          f"gap={h2_arb['gap']}, delta_HF={h2_arb['delta_hf']}, ||Psi_0||_1^2={h2_arb['l1_sq']}")

    configs = [
        (2, 1.4), (2, 3.0), (2, 4.0),
        (4, 1.4), (4, 2.2), (4, 3.0), (4, 4.0),
        (6, 1.4), (6, 2.2), (6, 3.0), (6, 4.0),
        (8, 1.4), (8, 3.0), (8, 4.0),
    ]
    rows = []
    for L, R in configs:
        coords = np.array([i * R for i in range(L)], dtype=float)
        S, h_ao, eri_ao, E_nuc = sto3g_integrals(coords)
        n_occ = L // 2
        E_hf_el, h_mo, g_mo = run_rhf(S, h_ao, eri_ao, n_occ)
        E_hf = E_hf_el + E_nuc
        dim, dets, idx_map, mv, H_dense = fci_matvec_factory(L, n_occ, h_mo, g_mo)
        if H_dense is not None:
            evals, evecs = la.eigh(H_dense)
            E0_el, E1_el = float(evals[0]), float(evals[1])
            psi = evecs[:, 0]
            # Cross-check H_2 R=1.4 against flint.arb
            if L == 2 and R == 1.4:
                assert abs(E_hf - float(h2_arb["H11_arb"].mid())) < 1e-10
                assert abs(E0_el + E_nuc - float(h2_arb["E_fci_arb"].mid())) < 1e-10
        else:
            linop = spla.LinearOperator((dim, dim), matvec=mv, dtype=float)
            # Start deterministic Lanczos vector
            rng_l = np.random.default_rng(234 + L)
            v_init_l = rng_l.normal(size=dim)
            v_init_l /= np.linalg.norm(v_init_l)
            evals, evecs = spla.eigsh(linop, k=2, which="SA", tol=1e-10, v0=v_init_l)
            order = np.argsort(evals)
            E0_el, E1_el = float(evals[order[0]]), float(evals[order[1]])
            psi = evecs[:, order[0]]
            # Residual certification
            res = float(np.linalg.norm(mv(psi) - E0_el * psi))
            assert res < 1e-8, f"FCI residual too large at L={L}, R={R}: {res}"

        E0 = E0_el + E_nuc
        gap = E1_el - E0_el
        # HF determinant index: lowest n_occ orbitals occupied in both alpha and beta
        hf_mask = (1 << n_occ) - 1
        hf_i = idx_map[hf_mask]
        hf_idx = hf_i * len(dets) + hf_i
        delta_hf = float(abs(psi[hf_idx]) ** 2)
        l0 = int(np.sum(np.abs(psi) > 1e-12))
        l1 = float(np.sum(np.abs(psi)))
        l1_sq = l1 * l1
        # Exact K-functional upper bound rho_hat(k) and exact rho(k) at k = 1 (H_2), 4 (H_4), 16 (H_6, H_8)
        k_eval = 1 if L == 2 else (4 if L == 4 else 16)
        rho_hat = k_func_top_k(psi, k_eval)
        rho_exact = k_func_exact_real(psi, math.sqrt(k_eval)) / math.sqrt(k_eval)
        assert rho_hat / 3.0 - 1e-12 <= rho_exact <= rho_hat + 1e-12
        rho_l1 = l1 / math.sqrt(k_eval)
        # Jordan-Wigner Pauli 1-norm (exact across all L = 2, 4, 6, 8)
        n_pauli, alpha_excl, alpha_incl, alpha_tot, c_I, H_jw = jw_pauli_l1(h_mo, g_mo, E_nuc)
        # Verify ||H_el|| <= alpha_incl via E0_el sanity check
        assert abs(E0_el) <= alpha_incl + 1e-8
        # Cross-check exact JW Pauli matrix elements against FCI H_dense for H_2 and H_4 at R=1.4
        if L in (2, 4) and R == 1.4:
            na = len(dets)
            n_q = 2 * L
            # Build exact computational basis integer for each (ia, ib) with qubit s = 2*p + sigma
            states = []
            for ia in range(na):
                da = dets[ia]
                for ib in range(na):
                    db = dets[ib]
                    st = 0
                    for p in range(L):
                        if (da >> p) & 1:
                            st |= (1 << (2 * p))
                        if (db >> p) & 1:
                            st |= (1 << (2 * p + 1))
                    states.append(st)
            st_to_idx = {st: idx for idx, st in enumerate(states)}
            H_jw_sec = np.zeros((dim, dim), dtype=complex)
            for (zm, xm), coeff in H_jw.items():
                for col, st in enumerate(states):
                    tgt = st ^ xm
                    if tgt not in st_to_idx:
                        continue
                    # Phase of Z^zm X^xm |st>: wait, Y = i X Z, so for qubit k with z=1,x=1:
                    # Y |0> = i|1>, Y |1> = -i|0>; Z |b> = (-1)^b |b>; X |b> = |1-b>.
                    # For (z,x) = (1,1), apply Y = i X Z: sign (-1)^b * i!
                    # Let's compute exact phase directly:
                    #   z only: (-1)^{popcount(zm & ~xm & st)}
                    #   both z,x (Y): i^{popcount(zm & xm)} * (-1)^{popcount(zm & xm & st)}
                    yz = zm & xm
                    ny = yz.bit_count()
                    ns = (zm & st).bit_count()
                    # Wait: check (1,1) = Y = i X Z on |0> (st=0): ns=0, ny=1 => i. On |1>: ns=1, ny=1 => -i.
                    # Check order: in jw_pauli_l1, (z, x) represents Z^z X^x? No! Check adag:
                    #   (z_str, xk) = Z_{<k} X_k; (z_str|xk, xk) = Z_{<k} Y_k (coeff -0.5j)!
                    # So (z, x) with z_k=1, x_k=1 represents Y_k!
                    ph = ((-1) ** ns) * ((1j) ** ny)
                    H_jw_sec[st_to_idx[tgt], col] += coeff * ph
            assert np.max(np.abs(H_jw_sec.imag)) < 1e-10
            # Note: orbital ordering sign difference between (alpha-block, beta-block) and interleaved (2p, 2p+1)
            # is a diagonal +/-1 gauge transformation, so compare exact eigenvalues!
            ev_jw = np.sort(la.eigvalsh(H_jw_sec.real))
            ev_fci = np.sort(evals)
            assert np.max(np.abs(ev_jw - ev_fci)) < 1e-10, f"JW vs FCI eigenvalue mismatch at H_{L}!"
        # Verify TPM on exact FCI sector for L <= 6 (H_2, H_4, H_6) starting from HF determinant
        # Records smallest *tested* grid width reaching 1.6 mHa within max_it and its actual iteration count t_hit.
        tpm_k_chem = None
        tpm_t_hit = None
        if H_dense is not None:
            eps_chem = 1.6e-3
            max_it = 6000 if L == 6 else 1000
            for k_try in [1, 2, 4, 8, 16, 32, 64, 128, 200, 400]:
                if k_try > dim:
                    break
                v = np.zeros(dim); v[hf_idx] = 1.0
                best_rq = -1e100
                t_hit = None
                for t in range(max_it):
                    y = alpha_incl * v - H_dense @ v
                    rq = float(np.dot(v, y))
                    if rq > best_rq:
                        best_rq = rq
                    if (alpha_incl - best_rq) - E0_el <= eps_chem:
                        t_hit = t
                        break
                    idx = np.argsort(-np.abs(y), kind="stable")[:k_try]
                    z = np.zeros(dim); z[idx] = y[idx]
                    zn = float(np.linalg.norm(z))
                    if zn == 0.0:
                        break
                    v = z / zn
                if t_hit is not None:
                    tpm_k_chem = k_try
                    tpm_t_hit = t_hit
                    break
            assert tpm_k_chem is not None, f"TPM did not converge at H_{L} R={R}"

        ratio_l1_to_kfunc = rho_l1 / rho_hat
        ratio_l1_to_exact = rho_l1 / rho_exact
        thr_1a = math.sqrt(delta_hf) * 1.6e-3 / (16.0 * alpha_incl)
        extra_tpm = (f", TPM_k={tpm_k_chem}{'=dim' if tpm_k_chem == dim else ''} (t={tpm_t_hit})"
                     if tpm_k_chem is not None else "")
        print(f"  H_{L} R={R:3.1f}: E0={E0:10.6f}, gap={gap:.4f}, d_HF={delta_hf:.5f}, "
              f"||psi||_0={l0:4d}, ||psi||_1^2={l1_sq:8.3f}, M={n_pauli:4d}, alpha={alpha_incl:7.2f}, "
              f"k={k_eval:2d}: rho={rho_exact:.4f}, rho_hat={rho_hat:.4f}, l1/sqrt(k)={rho_l1:.4f} ({ratio_l1_to_exact:.2f}x), "
              f"thr_1a={thr_1a:.2e}" + extra_tpm)
        rows.append({
            "L": L,
            "R_bohr": R,
            "dim_fci": dim,
            "E_hf": round(E_hf, 8),
            "E_fci": round(E0, 8),
            "gap": round(gap, 6),
            "delta_hf": round(delta_hf, 8),
            "l0_gt_1e12": l0,
            "l1_sq": round(l1_sq, 4),
            "n_pauli": n_pauli,
            "alpha_el": round(alpha_incl, 4),
            "alpha_el_excl_I": round(alpha_excl, 4),
            "k_eval": k_eval,
            "rho_exact": round(rho_exact, 6),
            "rho_hat": round(rho_hat, 6),
            "rho_l1": round(rho_l1, 6),
            "l1_over_kfunc": round(ratio_l1_to_kfunc, 4),
            "l1_over_rho_exact": round(ratio_l1_to_exact, 4),
            "thr_1a": f"{thr_1a:.3e}",
            "tpm_k_chem": tpm_k_chem,
            "tpm_t_hit": tpm_t_hit,
        })

    # Verify observed finite-size trends across tested L = 2, 4, 6, 8 at R = 4.0 vs R = 1.4
    r4_l1 = [r["l1_sq"] for r in rows if r["R_bohr"] == 4.0]
    r14_l1 = [r["l1_sq"] for r in rows if r["R_bohr"] == 1.4]
    r4_d = [r["delta_hf"] for r in rows if r["R_bohr"] == 4.0]
    assert r4_l1[-1] > 10.0 * r14_l1[-1], "Stretched H_8 should have much larger ||Psi_0||_1^2 than equilibrium"
    assert r4_d[-1] < 0.30 * r4_d[0], "Stretched H_L HF overlap decays across tested L=2,4,6,8"
    l1_ratios = [r4_l1[i + 1] / r4_l1[i] for i in range(3)]
    d_ratios = [r4_d[i + 1] / r4_d[i] for i in range(3)]
    assert all(q < 0.70 for q in d_ratios)
    print(f"  Observed R=4.0 finite-size step ratios (L=2->4->6->8): "
          f"||Psi_0||_1^2 x[{', '.join(f'{q:.2f}' for q in l1_ratios)}], "
          f"delta_HF x[{', '.join(f'{q:.3f}' for q in d_ratios)}]")
    return {
        "h2_arb_R1p4": {k: v for k, v in h2_arb.items() if not k.endswith("_arb")},
        "chains": rows,
    }


def main():
    r1 = verify_symbolic()
    r2 = verify_lemmas_and_tpm()
    r2b = verify_finite_precision_prop14()
    r2c = verify_full_model_prop14()
    r3 = verify_weak_lp()
    r4 = verify_product_dimers()
    r5 = verify_skqd_projection_bound()
    r6 = verify_thm3a_counterexample()
    r7 = verify_thm3b_clock_and_toy()
    r8 = verify_hydrogen_chains()
    summary = {
        "problem": "PC-234",
        "claim_type": "partial_result",
        "status": "PASS",
        "symbolic": r1,
        "lemmas_tpm": r2,
        "prop14_rank1_rounding": r2b,
        "prop14_full_model": r2c,
        "weak_lp_p1p5_k_wlp": r3["k_wlp_p1p5_rho1e2"],
        "weak_l1_k_wl1": r3["k_wl1_rho1e2"],
        "product_dimers_m1e6_beats_l1": r4[-1]["k_eff_beats_l1_sq"],
        "skqd_proj_max_random_ratio": r5["max_random_ratio"],
        "thm3a_tau_crit_interval": r6["tau_crit_interval"],
        "thm3a_r_chosen": r6["r_chosen"],
        "thm3b_arb_t2_b_clk": r7["arb_t2_b_clk"],
        "thm3b_toy_M_pauli": r7["toy_M_pauli"],
        "thm3b_toy_b_clk": r7["toy_b_clk"],
        "thm3b_toy_E0_b1": r7["toy_E0_b1"],
        "thm3b_toy_gap_b1": r7["toy_gap_b1"],
        "thm3b_toy_skqd_d": r7["toy_skqd_d"],
        "h2_R1p4_E_fci_interval": r8["h2_arb_R1p4"]["E_fci"],
        "h8_R4p0_l1_sq": r8["chains"][-1]["l1_sq"],
        "h8_R1p4_l1_sq": [c["l1_sq"] for c in r8["chains"] if c["L"] == 8 and c["R_bohr"] == 1.4][0],
    }
    print("SUMMARY_JSON " + json.dumps(summary))
    print("ALL CHECKS PASSED: status = PASS")


if __name__ == "__main__":
    main()
