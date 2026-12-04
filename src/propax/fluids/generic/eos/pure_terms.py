from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array


def int_pow(x, k: int):
    """Unroll static int powers to avoid SFU speicific kernels (power, exp...)"""
    if k == 0:
        # the identity of whatever x is: an mpf on the offline path, a JAX
        # array on the runtime one. `jnp.ones_like` would only serve the second
        return x**0
    if k < 0:
        return 1.0 / int_pow(x, -k)
    r, b = None, x
    while k:
        if k & 1:
            r = b if r is None else r * b
        k >>= 1
        if k:
            b = b * b
    return r


def static_pow(x, e):
    if isinstance(e, int) or (float(e).is_integer() and abs(e) <= 32):
        return int_pow(x, int(e))
    return x**e


def static_floats(values) -> tuple:
    return tuple(float(v) for v in np.asarray(values, dtype=float).tolist())


def static_exponents(values) -> tuple:
    out = []
    for v in np.asarray(values, dtype=float).tolist():
        out.append(int(round(v)) if float(v).is_integer() else float(v))
    return tuple(out)


def _from_log_derivatives(base, delta, tau, d, t, L_d, dL_d, L_t, dL_t):
    """(docstring edited with latex-input V2.3.0)

    All available EOS families of terms write as :

        f(δ, τ) = n · δ^d · τ^t · exp(g(δ) + k(τ))

    Each family merely consists in a choice of k and g. Taking the logarithm this
    becomes :

        ln|f(δ, τ)| = ln|n| + d·ln|δ| + t·ln|τ| + g(δ) + k(τ)

    And now, note that : ∂ln|f| = f′/f, so all partial
    derivatives wrt τ of δ can be computed by simply multiplying the forward
    computation f.

    Finally :

        p_d = ∂ln|f|/∂δ = d/δ + L_d

    And a similar computation for τ.

    All derivatives are then naturally retrieved explicitely, this method thus returns :

    ```python
    tuple(
        ∂f/∂δ
        ∂f/∂τ
        ∂²f/∂δ²
        ∂²f/∂τ²
        ∂²f/∂δ∂τ
    )
    ```
    """

    p_d = d / delta + L_d
    p_t = t / tau + L_t
    return (
        base,
        base * p_d,
        base * p_t,
        base * (p_d * p_d - d / (delta * delta) + dL_d),
        base * (p_t * p_t - t / (tau * tau) + dL_t),
        base * p_d * p_t,
    )


def _magnitudes(base, delta, tau, d, t, L_d, L_t):
    size = jnp.abs(base)
    return (
        size,
        size * (abs(d) / delta + jnp.abs(L_d)),
        size * (abs(t) / tau + jnp.abs(L_t)),
    )


def _accumulated(delta, tau, terms) -> Tuple:
    out = [jnp.zeros_like(delta * tau)] * 6
    size = [jnp.zeros_like(delta * tau)] * 3
    for base, d, t, L_d, dL_d, L_t, dL_t in terms:
        part = _from_log_derivatives(base, delta, tau, d, t, L_d, dL_d, L_t, dL_t)
        out = [a + b for a, b in zip(out, part)]
        part = _magnitudes(base, delta, tau, d, t, L_d, L_t)
        size = [a + b for a, b in zip(size, part)]
    return tuple(out), tuple(size)


def _by_autodiff(f, delta, tau) -> Tuple[Array, ...]:
    x = jnp.stack([delta, tau])

    def g(z):
        return f(z[0], z[1])

    val, grad = jax.value_and_grad(g)(x)
    hess = jax.jacfwd(jax.grad(g))(x)
    return val, grad[0], grad[1], hess[0, 0], hess[1, 1], hess[0, 1]


# All parameters are either static floats improving vectorized calls efficiency
# for multiple values for a single fluid, or jax.Arrays allowing to stack up
# several fluids in one solve (e.g when performing cycle optimization)
def _as_array(values) -> Array:
    return jnp.asarray(values, dtype=jnp.result_type(float))


def _along_terms(x) -> Array:
    return jnp.asarray(x)[..., None]


class IdealTerm(eqx.Module):
    """One additive contribution to the reduced ideal-gas Helmholtz energy
    alpha0(delta, tau). Subclasses implement `contribution`.

    /!\\ Read eos.md

    All variables computed in HelmholtzEOS.props_rhoT use first order derivatives
    of both Ideal and Residual terms. tau_derivatives returns these derivatives'
    values along with their scale used to estimate the numerical noise due to
    downstream computations.
    """

    def contribution(self, delta, tau):
        raise NotImplementedError

    def tau_derivatives(self, delta, tau) -> Tuple:
        a, _, a_t, _, a_tt, _ = _by_autodiff(self.contribution, delta, tau)
        return (a, a_t, a_tt), (jnp.abs(a), jnp.abs(a_t))


class ResidualTerm(eqx.Module):
    """One functional family of the residual Helmholtz energy.

    One additive contribution to the reduced residual Helmholtz energy
    alphar(delta, tau). Subclasses implement `contribution`.

    /!\\ Read eos.md

    All variables computed in HelmholtzEOS.props_rhoT use first order derivatives
    of both Ideal and Residual terms. derivatives returns these derivatives'
    values along with their scale used to estimate the numerical noise due to
    downstream computations.
    """

    def contribution(self, delta, tau, namespace=jnp):
        raise NotImplementedError

    def derivatives(self, delta, tau) -> Tuple:
        out = _by_autodiff(self.contribution, delta, tau)
        return out, tuple(jnp.abs(v) for v in out[:3])


class IdealLead(IdealTerm):
    """ln(delta) + a_log*ln(tau) + a1 + a2*tau

    - Lead + log(tau) + reference offset, all folded into a1/a2/a_log (CoolProp
    IdealGasHelmholtzLead + LogTau + EnthalpyEntropyOffset)

    - a_log is c_v0/R in the low-T limit
    """

    a1: float
    a2: float
    a_log: float

    def contribution(self, delta, tau):
        return jnp.log(delta) + self.a_log * jnp.log(tau) + self.a1 + self.a2 * tau

    def tau_derivatives(self, delta, tau) -> Tuple:
        a = self.contribution(delta, tau)
        size = (
            jnp.abs(jnp.log(delta))
            + abs(self.a_log) * jnp.abs(jnp.log(tau))
            + abs(self.a1)
            + abs(self.a2) * tau
        )
        size_t = abs(self.a_log) / tau + abs(self.a2)
        values = (a, self.a_log / tau + self.a2, -self.a_log / (tau * tau))
        return values, (size, size_t)


class IdealPlanckEinstein(IdealTerm):
    """sum n_k * ln(1 - exp(-theta_k * tau))

    - theta_k are reduced Einstein temperatures (CoolProp pe_v / T_c)

    - Covers CoolProp IdealGasHelmholtzPlanckEinstein and ...PlanckEinsteinFunctionT
      (repetition in types)
    """

    n: tuple = eqx.field(static=True)
    theta: tuple = eqx.field(static=True)

    def contribution(self, delta, tau):
        total = jnp.zeros_like(tau)
        for n, theta in zip(self.n, self.theta):
            total = total + n * jnp.log(1.0 - jnp.exp(-theta * tau))
        return total

    def tau_derivatives(self, delta, tau) -> Tuple:
        # d/dtau ln(1 - e^-x) = theta e^-x / (1 - e^-x) with x = theta tau, and
        # one more derivative gives -theta^2 e^-x / (1 - e^-x)^2
        # Be cautious here, prior to this version e^x was used and sometimes led
        # to nan in gradients which led to non converging solves

        a = jnp.zeros_like(tau)
        a_t = jnp.zeros_like(tau)
        a_tt = jnp.zeros_like(tau)
        size = jnp.zeros_like(tau)
        size_t = jnp.zeros_like(tau)
        for n, theta in zip(self.n, self.theta):
            e = jnp.exp(-theta * tau)
            gap = -jnp.expm1(-theta * tau)  # 1 - e^-x
            value = n * jnp.log(gap)
            slope = n * theta * e / gap
            a = a + value
            a_t = a_t + slope
            a_tt = a_tt - n * theta * theta * e / (gap * gap)
            size = size + jnp.abs(value)
            size_t = size_t + jnp.abs(slope)
        return (a, a_t, a_tt), (size, size_t)


class Polynomial(ResidualTerm):
    """
    sum n * delta^d * tau^t

    - Covers (CoolProp ResidualHelmholtzPower, l = 0)

    The sum is unrolled into a scalar accumulator rather than a `jnp.sum` as done
    in the previous verision: the reduction would otherwise materialise a whole vector
    of terms and split the kernel in two for the sake of summing a handful of numbers !
    """

    n: tuple = eqx.field(static=True)
    d: tuple = eqx.field(static=True)
    t: tuple = eqx.field(static=True)

    def contribution(self, delta, tau, namespace=jnp):
        total = 0.0 * delta * tau
        for n, d, t in zip(self.n, self.d, self.t):
            total = total + n * static_pow(delta, d) * static_pow(tau, t)
        return total

    def derivatives(self, delta, tau) -> Tuple:
        zero = jnp.zeros_like(delta)

        def terms():
            for n, d, t in zip(self.n, self.d, self.t):
                base = n * static_pow(delta, d) * static_pow(tau, t)
                yield base, d, t, zero, zero, zero, zero

        return _accumulated(delta, tau, terms())


class ExponentialDensity(ResidualTerm):
    """sum n * delta^d * tau^t * exp(-delta^p)
    (CoolProp ResidualHelmholtzPower, l = p > 0)."""

    n: tuple = eqx.field(static=True)
    d: tuple = eqx.field(static=True)
    t: tuple = eqx.field(static=True)
    p: tuple = eqx.field(static=True)

    @property
    def g(self) -> tuple:
        return (1.0,) * len(self.n)

    def contribution(self, delta, tau, namespace=jnp):
        groups: dict = {}
        for n, d, t, p in zip(self.n, self.d, self.t, self.p):
            groups.setdefault(p, []).append((n, d, t))

        total = 0.0 * delta * tau
        for p, items in groups.items():
            inner = 0.0 * delta * tau
            for n, d, t in items:
                inner = inner + n * static_pow(delta, d) * static_pow(tau, t)
            total = total + inner * namespace.exp(-static_pow(delta, p))
        return total

    def derivatives(self, delta, tau) -> Tuple:
        zero = jnp.zeros_like(delta)

        def terms():
            for n, d, t, p in zip(self.n, self.d, self.t, self.p):
                L_d = -p * static_pow(delta, p - 1)
                dL_d = -p * (p - 1) * static_pow(delta, p - 2)
                base = (
                    n
                    * static_pow(delta, d)
                    * static_pow(tau, t)
                    * jnp.exp(-static_pow(delta, p))
                )
                yield base, d, t, L_d, dL_d, zero, zero

        return _accumulated(delta, tau, terms())


class Gaussian(ResidualTerm):
    """sum n * delta^d * tau^t * exp(phi*(delta-D)^2 + beta*(tau-gamma)^2)

    CoolProp ResidualHelmholtzGaussian, with phi = -eta, beta = -beta_cp,
    D = epsilon (the definition file already stores the signed coefficients).
    """

    n: tuple = eqx.field(static=True)
    d: tuple = eqx.field(static=True)
    t: tuple = eqx.field(static=True)
    phi: tuple = eqx.field(static=True)
    beta: tuple = eqx.field(static=True)
    D: tuple = eqx.field(static=True)
    gamma: tuple = eqx.field(static=True)

    def contribution(self, delta, tau, namespace=jnp):
        total = 0.0 * delta * tau
        for n, d, t, phi, beta, D, gamma in zip(
            self.n, self.d, self.t, self.phi, self.beta, self.D, self.gamma
        ):
            dd = delta - D
            dt = tau - gamma
            exponent = phi * dd * dd + beta * dt * dt
            total = total + n * static_pow(delta, d) * static_pow(
                tau, t
            ) * namespace.exp(exponent)
        return total

    def derivatives(self, delta, tau) -> Tuple:
        def terms():
            for n, d, t, phi, beta, D, gamma in zip(
                self.n, self.d, self.t, self.phi, self.beta, self.D, self.gamma
            ):
                dd = delta - D
                dt = tau - gamma
                base = (
                    n
                    * static_pow(delta, d)
                    * static_pow(tau, t)
                    * jnp.exp(phi * dd * dd + beta * dt * dt)
                )
                yield (
                    base,
                    d,
                    t,
                    2.0 * phi * dd,
                    jnp.full_like(delta, 2.0 * phi),
                    2.0 * beta * dt,
                    jnp.full_like(tau, 2.0 * beta),
                )

        return _accumulated(delta, tau, terms())


class GeneralizedExponential(ResidualTerm):
    """sum n * delta^d * tau^t * exp(-g * delta^l)

    Covers CoolProp ResidualHelmholtzExponential. Generalizes `ExponentialDensity`
    (which is the g = 1 case) with an explicit coefficient g in the
    exponential, the exponent 'l' in `ExponentialDensity` does not allow to
    make it a special case and required another class.

    NOTE :
    Terms with g = 0 are plain polynomials; the converter (in make_utils/eos.py)
    routes those to `Polynomial` instead
    """

    n: tuple = eqx.field(static=True)
    d: tuple = eqx.field(static=True)
    t: tuple = eqx.field(static=True)
    p: tuple = eqx.field(static=True)
    g: tuple = eqx.field(static=True)

    def contribution(self, delta, tau, namespace=jnp):
        groups: dict = {}
        for n, d, t, p, g in zip(self.n, self.d, self.t, self.p, self.g):
            groups.setdefault((g, p), []).append((n, d, t))

        total = 0.0 * delta * tau
        for (g, p), items in groups.items():
            inner = 0.0 * delta * tau
            for n, d, t in items:
                inner = inner + n * static_pow(delta, d) * static_pow(tau, t)
            total = total + inner * namespace.exp(-g * static_pow(delta, p))
        return total

    def derivatives(self, delta, tau) -> Tuple:
        zero = jnp.zeros_like(delta)

        def terms():
            for n, d, t, p, g in zip(self.n, self.d, self.t, self.p, self.g):
                L_d = -g * p * static_pow(delta, p - 1)
                dL_d = -g * p * (p - 1) * static_pow(delta, p - 2)
                base = (
                    n
                    * static_pow(delta, d)
                    * static_pow(tau, t)
                    * jnp.exp(-g * static_pow(delta, p))
                )
                yield base, d, t, L_d, dL_d, zero, zero

        return _accumulated(delta, tau, terms())


# - Following terms are less common and might pose numerical issues, they are to be dealt with
class NonAnalytic(ResidualTerm):
    """TODO  CoolProp ResidualHelmholtzNonAnalytic (Span-Wagner critical terms):

        sum n * Delta^b * delta * psi
        Delta = theta^2 + B*((delta-1)^2)^a
        theta = (1-tau) + A*((delta-1)^2)^(1/(2*beta))
        psi   = exp(-C*(delta-1)^2 - D*(tau-1)^2)

    Needed only for CO2 and water. It is quite delicate; fractional powers of
    (delta-1)^2 give infinite grad at delta = 1, so `contribution` will need a
    double-where guard, the one term that stresses differentiability at the
    critical point.

    Ref: Span & Wagner (1996) doi:10.1063/1.555991.
    """

    def contribution(self, delta, tau, namespace=jnp):
        raise NotImplementedError("NonAnalytic not implemented yet")


class GaoB(ResidualTerm):
    """TODO  CoolProp ResidualHelmholtzGaoB (Gao et al. generalized bell term).
    Needed for ammonia.

    Ref: Gao et al. (2020) doi:10.1063/5.0021459.
    """

    def contribution(self, delta, tau, namespace=jnp):
        raise NotImplementedError("GaoB not implemented yet")


class DynamicIdeal(IdealTerm):
    a1: Array
    a2: Array
    a_log: Array
    n: Array
    theta: Array

    @classmethod
    def from_terms(cls, terms) -> "DynamicIdeal":
        lead = next(term for term in terms if isinstance(term, IdealLead))
        planck = [term for term in terms if isinstance(term, IdealPlanckEinstein)]
        return cls(
            a1=_as_array(lead.a1),
            a2=_as_array(lead.a2),
            a_log=_as_array(lead.a_log),
            n=_as_array([v for term in planck for v in term.n]),
            theta=_as_array([v for term in planck for v in term.theta]),
        )

    def contribution(self, delta, tau):
        gap = -jnp.expm1(-self.theta * _along_terms(tau))
        return (
            jnp.log(delta)
            + self.a_log * jnp.log(tau)
            + self.a1
            + self.a2 * tau
            + (self.n * jnp.log(gap)).sum(-1)
        )

    def tau_derivatives(self, delta, tau) -> Tuple:
        x = self.theta * _along_terms(tau)
        e = jnp.exp(-x)
        gap = -jnp.expm1(-x)
        value = self.n * jnp.log(gap)
        slope = self.n * self.theta * e / gap
        curve = -self.n * self.theta * self.theta * e / (gap * gap)
        log_d, log_t = jnp.log(delta), jnp.log(tau)
        values = (
            log_d + self.a_log * log_t + self.a1 + self.a2 * tau + value.sum(-1),
            self.a_log / tau + self.a2 + slope.sum(-1),
            -self.a_log / (tau * tau) + curve.sum(-1),
        )
        sizes = (
            jnp.abs(log_d)
            + jnp.abs(self.a_log) * jnp.abs(log_t)
            + jnp.abs(self.a1)
            + jnp.abs(self.a2) * tau
            + jnp.abs(value).sum(-1),
            jnp.abs(self.a_log) / tau + jnp.abs(self.a2) + jnp.abs(slope).sum(-1),
        )
        return values, sizes


class DynamicResidual(ResidualTerm):
    n: Array
    d: Array
    t: Array
    g: Array
    p: Array
    phi: Array
    D: Array
    beta: Array
    gamma: Array

    @classmethod
    def from_terms(cls, terms) -> "DynamicResidual":
        families = (Polynomial, ExponentialDensity, GeneralizedExponential, Gaussian)
        for term in terms:
            if not isinstance(term, families):
                raise NotImplementedError(
                    f"{type(term).__name__} has no dynamic form yet"
                )

        def column(name):
            return _as_array(
                [v for term in terms for v in getattr(term, name, (0.0,) * len(term.n))]
            )

        return cls(
            n=column("n"),
            d=column("d"),
            t=column("t"),
            g=column("g"),
            p=column("p"),
            phi=column("phi"),
            D=column("D"),
            beta=column("beta"),
            gamma=column("gamma"),
        )

    def _base(self, delta, tau):
        dl, tl = _along_terms(delta), _along_terms(tau)
        dd, dt = dl - self.D, tl - self.gamma
        dp = jnp.power(dl, self.p)
        base = (
            self.n
            * jnp.power(dl, self.d)
            * jnp.power(tl, self.t)
            * jnp.exp(-self.g * dp + self.phi * dd * dd + self.beta * dt * dt)
        )
        return base, dl, tl, dd, dt, dp

    def contribution(self, delta, tau, namespace=jnp):
        return self._base(delta, tau)[0].sum(-1)

    def derivatives(self, delta, tau) -> Tuple:
        base, dl, tl, dd, dt, dp = self._base(delta, tau)
        d, t = self.d, self.t
        L_d = -self.g * self.p * dp / dl + 2.0 * self.phi * dd
        dL_d = -self.g * self.p * (self.p - 1.0) * dp / (dl * dl) + 2.0 * self.phi
        L_t = 2.0 * self.beta * dt
        dL_t = 2.0 * self.beta
        values = _from_log_derivatives(base, dl, tl, d, t, L_d, dL_d, L_t, dL_t)
        sizes = _magnitudes(base, dl, tl, d, t, L_d, L_t)
        return tuple(v.sum(-1) for v in values), tuple(s.sum(-1) for s in sizes)
