"""
tidal_decay_Hof.py
==================

(Hof Co-op project, 2026-12-17) Tidal orbital decay of planets "parked" at the disc inner
edge r_min. This is Step 1 of the tidal-decay plan: the physics module and its checks. It is
the planned alternative to the phenomenological survival fraction f_surv
(Hof_planet-occurence-comp.ipynb, Section 3, cells poc030-038).

The question it answers
-----------------------
A planet that migrates in to r_min stays there while the disc lasts (the 5 Myr run). After
that, the tide it raises on the star (and, if the orbit is eccentric, the tide the star
raises on it) can keep shrinking its semimajor axis a. Over the age of the Cumming et al.
(2008) stars (Gyr), does a fall from r_min to the star? That is: is
    t_decay(a0 = r_min)  <=  t_obs ?

Physics (all equations quoted with their source page)
-----------------------------------------------------
Jackson, Greenberg & Barnes (2008, ApJ 678, 1396), "JGB08" below, Eq. 1-2 (p. 1397):

    (1/e) de/dt = -[ (63/4)  (G M*^3)^(1/2) Rp^5 / (Qp M_p) + (171/16) (G/M*)^(1/2) R*^5 M_p / Q* ] a^(-13/2)
    (1/a) da/dt = -[ (63/2)  (G M*^3)^(1/2) Rp^5 / (Qp M_p) e^2 + (9/2) (G/M*)^(1/2) R*^5 M_p / Q* ] a^(-13/2)

    Here Q means Q' (the Love number is absorbed into Q; JGB08 p. 1397).
    Written with the four coefficients used in JGB08 Eq. 3 (p. 1398):
        E_p = (63/4)   (G M*^3)^(1/2) Rp^5 / (Qp M_p)      [planet tide, in de/dt]
        A_p = (63/2)   (G M*^3)^(1/2) Rp^5 / (Qp M_p)      [planet tide, in da/dt; multiplies e^2]
        E*  = (171/16) (G/M*)^(1/2)   R*^5 M_p / Q*        [stellar tide, in de/dt]
        A*  = (9/2)    (G/M*)^(1/2)   R*^5 M_p / Q*        [stellar tide, in da/dt]
    so that
        d ln e / dt = -(E_p + E*)          a^(-13/2)
        d ln a / dt = -(A_p e^2 + A*)      a^(-13/2)
    In cgs each coefficient has units cm^(13/2) s^-1.

    The stellar-tide term of the da/dt equation (A*) is Armitage (2017) Eq. 304 (p. 69) up to
    numerical factors.

    Validity (JGB08 p. 1398): small e (terms of higher order in e dropped); the planet rotates
    synchronously; M_p << M*; the star spins SLOWER than the orbit, P* > P_orb for Eq. 2
    (P* > (2/3) P_orb for Eq. 1). If the star spins faster, the stellar bulge leads the planet
    and the planet moves OUTWARD instead (Armitage p. 68). This module assumes the JGB08 sign
    throughout; the spin check is Step 4 of the plan.

JGB08 Eq. 3 (p. 1398), the exact a-e relation for constant coefficients (constant R*):

    (E_p + E*) ln(a/a0) = (1/2) A_p (e^2 - e0^2) + A* ln(e/e0)

    Consequence: if the planet's own tide dominates (A_p, E_p >> A*, E*), circularisation ends
    at a_final = a0 exp(-e0^2) whatever Qp is (Qp only sets HOW FAST). So the planet tide alone
    cannot bring a parked planet from r_min to the star; only the stellar tide (Q*) can.

Circular orbit (e = 0) closed form, derived here from JGB08 Eq. 2 with e = 0:

    da/dt = -(9/2) (G/M*)^(1/2) R*^5 M_p / Q*  a^(-11/2)
    =>  d(a^(13/2))/dt = -(13/2)(9/2) (G/M*)^(1/2) R*^5 M_p / Q*
                       = -(117/4)     (G/M*)^(1/2) R*^5 M_p / Q*

    Decay time from a0 to a_end (constant R*):
        t_decay = (4/117) Q* (a0^(13/2) - a_end^(13/2)) / [ (G/M*)^(1/2) R*^5 M_p ]
    Critical stellar Q for loss by t_obs (R* may vary in time; the planet is lost if Q* < Q*_crit):
        Q*_crit = (117/4) (G/M*)^(1/2) M_p  INT_{t_start}^{t_obs} R*(t)^5 dt  / (a0^(13/2) - a_end^(13/2))
    Q_p does not enter at e = 0. Q* and t_obs are degenerate for constant R*: only Q*/t_obs matters.

Where the planet is counted as "lost" (a_stop)
----------------------------------------------
    a_stop = max(R*, a_Roche). a_Roche is where the planet fills its Roche lobe, using the
    Eggleton (1983) lobe radius, Armitage (2017) Eq. 285 (p. 64):
        R_RL / a = 0.49 q^(2/3) / (0.6 q^(2/3) + ln(1 + q^(1/3))),   q = M_p / M*
    so a_Roche = R_p / f(q). For Jupiter around the Sun, a_Roche ~ 0.0099 au ~ 2.1 R_sun.
    Since a_stop^(13/2) << r_min^(13/2) (e.g. (0.01/0.03)^6.5 ~ 8e-4) the result is insensitive
    to the exact a_stop; it is kept for completeness.

Units
-----
    Inputs/outputs use astronomer units: M* [Msun], R* [Rsun], M_p [M_J], R_p [R_J], a [au],
    t [yr]. Internally everything is converted to cgs, with G_cgs = 6.674e-8 cm^3 g^-1 s^-2.
    NOTE: DiscEvolution.constants.G = 1 and DiscEvolution.constants.yr = 2 pi are CODE units and
    are deliberately NOT imported here. Msun, Rsun, Mjup, AU from DiscEvolution.constants are cgs.
    The ODE is solved with a [au] and t [yr] so that the numbers are O(1); the coefficients are
    converted once (see _coeffs_au_yr_Hof).

Tracking Tabone et al. (2022) / Balogh (2026): neither paper treats post-disc tides; the disc
model that delivers planets to r_min (MHD-wind transport, Tabone et al. 2022 Eq. 7-10) only sets
the INITIAL condition (a0 = r_min, t_start = end of the run) for this module.

Public functions (all names end in _Hof)
----------------------------------------
    tidal_coeffs_Hof(Mstar, Rstar, Mp, Rp, Qp, Qstar)   -> E_p, A_p, E*, A* [cgs, cm^(13/2)/s]
    roche_limit_au_Hof(Mstar, Mp, Rp)                    -> a_Roche [au]
    a_stop_au_Hof(Mstar, Rstar, Mp, Rp)                  -> max(R*, a_Roche) [au]
    orbital_period_days_Hof(Mstar, a)                    -> P_orb [d] (for the P* > P_orb check)
    tidal_decay_time_circular_Hof(Mstar, Rstar, Mp, a0, Qstar, a_end=0) -> t_decay [yr]
    Qstar_crit_Hof(Mstar, Mp, a0, t_obs, Rstar, t_start=5e6, a_end=0)   -> Q*_crit [-]
    a_of_e_Jackson_Hof(e, a0, e0, Mstar, Rstar, Mp, Rp, Qp, Qstar)      -> a [au] (JGB08 Eq. 3)
    integrate_tidal_Hof(...)                              -> dict with t [yr], a [au], e [-]

Run `python tidal_decay_Hof.py` for the validation (JGB08 Fig. 3, closed form vs integrator,
Eq. 3 conservation).
"""

import numpy as np
from scipy.integrate import solve_ivp

from DiscEvolution.constants import Msun, Rsun, Mjup, AU   # all cgs: g, cm, g, cm

# ---------------------------------------------------------------------------------------------
# Constants not in DiscEvolution.constants (cgs)
# ---------------------------------------------------------------------------------------------
G_CGS = 6.674e-8          # cm^3 g^-1 s^-2   (DiscEvolution.constants.G = 1 is the CODE unit)
RJUP = 7.1492e9           # cm, Jupiter equatorial radius 71492 km (JGB08 Table 1 notes, p. 1401)
YR_S = 3.15576e7          # s per (Julian) year (DiscEvolution.constants.yr = 2 pi is the CODE unit)


# ---------------------------------------------------------------------------------------------
# Coefficients of JGB08 Eq. 1-3
# ---------------------------------------------------------------------------------------------
def tidal_coeffs_Hof(Mstar, Rstar, Mp, Rp, Qp, Qstar):
    """
    The four tidal coefficients of JGB08 Eq. 1-3 (p. 1397-1398), in cgs.

    Parameters
    ----------
    Mstar : stellar mass [Msun]
    Rstar : stellar radius [Rsun]
    Mp    : planet mass [M_J]
    Rp    : planet radius [R_J]
    Qp    : planetary tidal quality factor Q'_p [-]  (np.inf switches the planet tide off)
    Qstar : stellar tidal quality factor Q'_* [-]    (np.inf switches the stellar tide off)

    Returns
    -------
    E_p, A_p, E_s, A_s : floats or arrays [cm^(13/2) s^-1]
        d ln e/dt = -(E_p + E_s) a^(-13/2),   d ln a/dt = -(A_p e^2 + A_s) a^(-13/2),  a in cm.
    """
    Ms = np.asarray(Mstar, float) * Msun      # g
    Rs = np.asarray(Rstar, float) * Rsun      # cm
    Mpl = np.asarray(Mp, float) * Mjup        # g
    Rpl = np.asarray(Rp, float) * RJUP        # cm

    # Planet tide (raised on the planet by the star): (G M*^3)^(1/2) Rp^5 / (Qp Mp)
    planet = np.sqrt(G_CGS * Ms**3) * Rpl**5 / (Qp * Mpl)       # cm^(13/2) s^-1
    # Stellar tide (raised on the star by the planet): (G/M*)^(1/2) R*^5 Mp / Q*
    star = np.sqrt(G_CGS / Ms) * Rs**5 * Mpl / Qstar            # cm^(13/2) s^-1

    E_p = (63.0 / 4.0) * planet       # JGB08 Eq. 1, first term
    A_p = (63.0 / 2.0) * planet       # JGB08 Eq. 2, first term (multiplies e^2)
    E_s = (171.0 / 16.0) * star       # JGB08 Eq. 1, second term
    A_s = (9.0 / 2.0) * star          # JGB08 Eq. 2, second term (= Armitage Eq. 304 up to factors)
    return E_p, A_p, E_s, A_s


def _to_au_yr_Hof(coef_cgs):
    """
    Convert a coefficient [cm^(13/2) s^-1] to [au^(13/2) yr^-1], so that with a in au and t in yr
        d ln a / dt [1/yr] = -coef_au_yr * a_au^(-13/2).
    a_cm^(-13/2) = AU^(-13/2) a_au^(-13/2); one yr = YR_S s.
    """
    return coef_cgs * YR_S / AU**6.5


# ---------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------
def roche_limit_au_Hof(Mstar, Mp, Rp):
    """
    Orbital distance [au] at which the planet fills its Roche lobe.

    Eggleton (1983) lobe radius, Armitage (2017) Eq. 285 (p. 64), with q = M_p / M_*:
        R_RL / a = 0.49 q^(2/3) / (0.6 q^(2/3) + ln(1 + q^(1/3)))
    The planet overflows when R_p > R_RL, i.e. for a < a_Roche = R_p / (R_RL/a).

    Mstar [Msun], Mp [M_J], Rp [R_J]  ->  a_Roche [au]
    """
    q = np.asarray(Mp, float) * Mjup / (np.asarray(Mstar, float) * Msun)   # dimensionless
    f = 0.49 * q**(2.0 / 3.0) / (0.6 * q**(2.0 / 3.0) + np.log1p(q**(1.0 / 3.0)))
    return np.asarray(Rp, float) * RJUP / f / AU


def a_stop_au_Hof(Mstar, Rstar, Mp, Rp):
    """Where the planet is counted as lost [au]: max(stellar surface, Roche limit)."""
    return np.maximum(np.asarray(Rstar, float) * Rsun / AU, roche_limit_au_Hof(Mstar, Mp, Rp))


def orbital_period_days_Hof(Mstar, a):
    """Keplerian period [d] for M* [Msun] and a [au] (M_p neglected). For the P* > P_orb check."""
    a_cm = np.asarray(a, float) * AU
    return 2.0 * np.pi * np.sqrt(a_cm**3 / (G_CGS * np.asarray(Mstar, float) * Msun)) / 86400.0


# ---------------------------------------------------------------------------------------------
# Circular-orbit closed form
# ---------------------------------------------------------------------------------------------
def tidal_decay_time_circular_Hof(Mstar, Rstar, Mp, a0, Qstar, a_end=0.0):
    """
    Time [yr] for a circular orbit to decay from a0 to a_end by the stellar tide, constant R*.

    From JGB08 Eq. 2 with e = 0 (derivation in the module docstring):
        t_decay = (4/117) Q* (a0^(13/2) - a_end^(13/2)) / [ (G/M*)^(1/2) R*^5 M_p ]

    Mstar [Msun], Rstar [Rsun], Mp [M_J], a0 and a_end [au], Qstar [-]  ->  t [yr].
    Vectorised by numpy broadcasting.
    """
    Ms = np.asarray(Mstar, float) * Msun
    Rs = np.asarray(Rstar, float) * Rsun
    Mpl = np.asarray(Mp, float) * Mjup
    da65 = (np.asarray(a0, float) * AU)**6.5 - (np.asarray(a_end, float) * AU)**6.5   # cm^(13/2)
    t_s = (4.0 / 117.0) * Qstar * da65 / (np.sqrt(G_CGS / Ms) * Rs**5 * Mpl)        # s
    return t_s / YR_S


def _int_R5_dt_Hof(Rstar, t_start, t_obs, n=2000):
    """
    INT_{t_start}^{t_obs} R*(t)^5 dt  in  [Rsun^5 yr].

    Rstar : float/array (constant radius [Rsun]) or callable R*(t [yr]) -> [Rsun].
    A callable is integrated with np.trapezoid (np.trapz is gone in NumPy 2) on a geometric
    time grid, which resolves the fast pre-main-sequence contraction at early t.
    """
    if callable(Rstar):
        t = np.geomspace(t_start, t_obs, n)                 # yr
        return np.trapezoid(np.asarray(Rstar(t), float)**5, t)
    return np.asarray(Rstar, float)**5 * (t_obs - t_start)


def Qstar_crit_Hof(Mstar, Mp, a0, t_obs, Rstar, t_start=5.0e6, a_end=0.0, n=2000):
    """
    Critical stellar Q'_*: a circular orbit at a0 reaches a_end within [t_start, t_obs] iff Q* < Q*_crit.

        Q*_crit = (117/4) (G/M*)^(1/2) M_p INT R*(t)^5 dt / (a0^(13/2) - a_end^(13/2))

    Parameters
    ----------
    Mstar   : [Msun]
    Mp      : [M_J]
    a0      : starting semimajor axis [au] (r_min for parked planets)
    t_obs   : age at which the planet is observed [yr] (Cumming et al. 2008 stars: ~Gyr)
    Rstar   : [Rsun], a constant (float/array) or a callable R*(t [yr])
    t_start : when tidal decay starts [yr]; default 5e6 yr = end of the disc run (disc gone)
    a_end   : where the planet counts as lost [au] (e.g. a_stop_au_Hof); default 0
    n       : grid points for a callable R*(t)

    Returns Q*_crit [-]. Q_p plays no role at e = 0. Vectorised for constant R*.
    """
    Ms = np.asarray(Mstar, float) * Msun
    Mpl = np.asarray(Mp, float) * Mjup
    I = _int_R5_dt_Hof(Rstar, t_start, t_obs, n) * Rsun**5 * YR_S                    # cm^5 s
    da65 = (np.asarray(a0, float) * AU)**6.5 - (np.asarray(a_end, float) * AU)**6.5   # cm^(13/2)
    return (117.0 / 4.0) * np.sqrt(G_CGS / Ms) * Mpl * I / da65


# ---------------------------------------------------------------------------------------------
# JGB08 Eq. 3: exact a(e) for constant coefficients
# ---------------------------------------------------------------------------------------------
def a_of_e_Jackson_Hof(e, a0, e0, Mstar, Rstar, Mp, Rp, Qp, Qstar):
    """
    a [au] on the trajectory through (a0 [au], e0) when e has changed to e, JGB08 Eq. 3 (p. 1398):
        (E_p + E*) ln(a/a0) = (1/2) A_p (e^2 - e0^2) + A* ln(e/e0)
    Exact for constant R* (independent of time; used to check the integrator).
    """
    E_p, A_p, E_s, A_s = tidal_coeffs_Hof(Mstar, Rstar, Mp, Rp, Qp, Qstar)
    e = np.asarray(e, float)
    lna = (0.5 * A_p * (e**2 - e0**2) + A_s * np.log(e / e0)) / (E_p + E_s)
    return a0 * np.exp(lna)


# ---------------------------------------------------------------------------------------------
# General integrator of JGB08 Eq. 1-2
# ---------------------------------------------------------------------------------------------
def integrate_tidal_Hof(Mstar, Rstar, Mp, Rp, Qp, Qstar, a0, e0, t_span,
                        a_stop=None, rtol=1e-10, atol=1e-12, max_step=np.inf, n_out=400):
    """
    Integrate JGB08 Eq. 1-2 (p. 1397) forward (t_span[1] > t_span[0]) or backward in time.

    Variables: y = (ln a [ln au], ln e). Using ln e keeps e > 0 exactly as e -> 0 (e decays
    exponentially and never reaches 0); e0 = 0 integrates ln a only (circular orbit stays circular).

    Parameters
    ----------
    Mstar [Msun]; Rstar [Rsun] constant or callable R*(t [yr]); Mp [M_J]; Rp [R_J];
    Qp, Qstar : Q'_p, Q'_* [-] (np.inf switches a tide off);
    a0 [au], e0 [-] at t_span[0];
    t_span    : (t0, t1) [yr];
    a_stop    : forward runs stop when a <= a_stop [au]. Default a_stop_au_Hof() = max(R*, a_Roche)
                (with R* at t0 for a callable). Backward runs stop when e >= 1 (JGB08 clip e > 1
                to 1, p. 1402; the small-e equations are meaningless there anyway).

    Returns
    -------
    dict: t [yr], a [au], e [-] (dense output), status ('stopped_a', 'stopped_e', 'completed'),
          t_event [yr] or None, a_stop [au].
    """
    t0, t1 = float(t_span[0]), float(t_span[1])
    forward = t1 > t0

    def coeffs(t):
        R = Rstar(t) if callable(Rstar) else Rstar
        return [_to_au_yr_Hof(c) for c in tidal_coeffs_Hof(Mstar, R, Mp, Rp, Qp, Qstar)]  # au^(13/2)/yr

    if a_stop is None:
        R0 = Rstar(t0) if callable(Rstar) else Rstar
        a_stop = float(a_stop_au_Hof(Mstar, R0, Mp, Rp))

    circular = (e0 == 0)

    def rhs(t, y):
        E_p, A_p, E_s, A_s = coeffs(t)
        a_m65 = np.exp(-6.5 * y[0])                  # a^(-13/2), a in au
        if circular:
            return [-A_s * a_m65]                    # d ln a/dt [1/yr], e = 0
        e2 = np.exp(2.0 * y[1])
        return [-(A_p * e2 + A_s) * a_m65,           # d ln a/dt [1/yr], JGB08 Eq. 2
                -(E_p + E_s) * a_m65]                # d ln e/dt [1/yr], JGB08 Eq. 1

    events = []
    if forward:
        ev_a = lambda t, y: y[0] - np.log(a_stop)    # a = a_stop
        ev_a.terminal, ev_a.direction = True, -1
        events.append(ev_a)
    elif not circular:
        ev_e = lambda t, y: y[1]                     # ln e = 0, e = 1
        ev_e.terminal, ev_e.direction = True, +1
        events.append(ev_e)

    y0 = [np.log(a0)] if circular else [np.log(a0), np.log(e0)]
    sol = solve_ivp(rhs, (t0, t1), y0, method="LSODA", rtol=rtol, atol=atol,
                    events=events or None, dense_output=True, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"integrate_tidal_Hof: solve_ivp failed: {sol.message}")

    t_end = sol.t[-1]
    t_out = np.linspace(t0, t_end, n_out)
    Y = sol.sol(t_out)
    status, t_event = "completed", None
    if sol.status == 1:                              # a terminal event fired
        t_event = float(t_end)
        status = "stopped_a" if forward else "stopped_e"
    return dict(t=t_out, a=np.exp(Y[0]),
                e=np.zeros_like(t_out) if circular else np.exp(Y[1]),
                status=status, t_event=t_event, a_stop=a_stop)


# ---------------------------------------------------------------------------------------------
# Validation (run this file directly)
# ---------------------------------------------------------------------------------------------
def _validate_Hof(outdir="."):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok_all = True

    # ---- (a) JGB08 Fig. 3 (p. 1400): tau Boo b, backward 15 Gyr -------------------------------
    # Star/planet: JGB08 Table 1 (p. 1401): M* = 1.35 Msun, R* = 1.43 Rsun, Mp = 4.13 M_J
    # (Mp sin i used as Mp), Rp = 1.20 R_J, Q* = 10^4 ... 10^7 as in Fig. 3.
    # Targets at t = -15 Gyr, read off the rendered Fig. 3 (2026-12-17; reading error ~0.005 au in a,
    # ~0.02 in e). Note the non-monotonic order in Q*, which JGB08 discuss on p. 1399-1400:
    #     Q*  =  1e4    1e5    1e6    1e7
    #     a  ~=  0.178  0.123  0.088  0.087  au
    #     e  ~=  0.51   0.27   0.26   0.70
    #
    # FINDING (2026-12-17): the Fig. 3 CAPTION says e = 0.023, a = 0.0595 au, Qp = 1e5, but
    #   * the a-panel curves (and the "da/dt = 0" line) start at a = 0.05 au, the rounded Table 1 value;
    #   * with Qp = 1e5 the planet tide grows e far faster than plotted (e -> 1 by -15 Gyr for Q* >= 1e6).
    # A grid fit of separate multipliers on the planet (E_p, A_p) and stellar (E*, A*) coefficients
    # gives: stellar x 10^(0.1 +- 0.1) (i.e. as printed), planet x ~10^-0.9, starting from a0 = 0.05 au.
    # So the figure is reproduced by the PRINTED Eq. 1-2 with a0 = 0.05 au and an effective
    # Qp ~ 1e6 (not 1e5). The inconsistency is between JGB08's figure and its own caption, not in
    # this module. For this project it matters little: the circular-orbit decay (Q*_crit) uses
    # ONLY the stellar term A*, and the Q* = 1e4 a-curve (dominated by A*) matches whatever Qp is
    # (0.176-0.177 au for Qp = 1e5 or 1e6, vs 0.178 in the figure). It matters for the e0 / Qp
    # variant (plan Step 5): keep in mind that the Qp of JGB08's figures may be ~10x off.
    pars = dict(Mstar=1.35, Rstar=1.43, Mp=4.13, Rp=1.20)
    target = {1e4: (0.178, 0.51), 1e5: (0.123, 0.27), 1e6: (0.088, 0.26), 1e7: (0.087, 0.70)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    print("(a) JGB08 Fig. 3, tau Boo b, back to -15 Gyr  [targets read off the rendered figure]")
    for Qs, (a_t, e_t) in target.items():
        # Reproduction case: a0 = 0.05 au (Table 1), Qp = 1e6 (see FINDING above).
        r = integrate_tidal_Hof(Qp=1e6, Qstar=Qs, a0=0.05, e0=0.023, t_span=(0.0, -15e9), **pars)
        a_f, e_f = r["a"][-1], r["e"][-1]
        # Tolerances: 10 % in a, 0.08 in e (figure-reading error plus thin-line ambiguity).
        ok = abs(a_f / a_t - 1) < 0.10 and abs(e_f - e_t) < 0.08
        ok_all &= ok
        # Caption case (a0 = 0.0595 au, Qp = 1e5), printed for transparency, not tested.
        rc = integrate_tidal_Hof(Qp=1e5, Qstar=Qs, a0=0.0595, e0=0.023, t_span=(0.0, -15e9), **pars)
        print(f"    Q*={Qs:.0e}: a={a_f:.3f} au (fig {a_t}), e={e_f:.3f} (fig {e_t})  -> "
              f"{'PASS' if ok else 'FAIL'}   | caption params: a={rc['a'][-1]:.3f}, e={rc['e'][-1]:.3f}")

        # ---- (c) JGB08 Eq. 3 (p. 1398) along the same trajectory (constant R*) ----
        a_eq3 = a_of_e_Jackson_Hof(r["e"], 0.05, 0.023, Qp=1e6, Qstar=Qs, **pars)
        dev = np.max(np.abs(a_eq3 / r["a"] - 1))
        ok3 = dev < 1e-6
        ok_all &= ok3
        print(f"        (c) Eq. 3 max |a_Eq3/a_num - 1| = {dev:.1e}  -> {'PASS' if ok3 else 'FAIL'}")

        ln, = ax[0].plot(r["t"] / 1e9, r["e"], label=f"Q*=1e{int(np.log10(Qs))}")
        ax[1].plot(r["t"] / 1e9, r["a"], color=ln.get_color())
        ax[0].plot(-15, e_t, "o", color=ln.get_color())     # figure-read target at -15 Gyr
        ax[1].plot(-15, a_t, "o", color=ln.get_color())
    ax[0].set(xlabel="t [Gyr]", ylabel="e", xlim=(0.5, -15.5),
              title="tau Boo b, a0=0.05 au, Qp=1e6 (dots: JGB08 Fig. 3)")
    ax[1].set(xlabel="t [Gyr]", ylabel="a [au]", xlim=(0.5, -15.5), ylim=(0, 0.2))
    ax[0].legend()
    fig.tight_layout()
    path = os.path.join(outdir, "tidal_decay_Hof_JGB08_fig3.png")
    fig.savefig(path, dpi=120)
    print(f"    figure: {path}")

    # ---- (b) circular closed form vs integrator ------------------------------------------------
    # 1 M_J, R_p = 1 R_J around 0.25 Msun (R* = 0.25 Rsun, ~main sequence), a0 = 0.047 au, Q* = 1e4.
    print("(b) circular closed form vs integrator")
    Ms, Rs, Mp, Rp, a0, Qs = 0.25, 0.25, 1.0, 1.0, 0.047, 1e4
    a_st = float(a_stop_au_Hof(Ms, Rs, Mp, Rp))
    t_cf = float(tidal_decay_time_circular_Hof(Ms, Rs, Mp, a0, Qs, a_end=a_st))
    for e0 in (0.0, 1e-6):
        r = integrate_tidal_Hof(Ms, Rs, Mp, Rp, 1e5, Qs, a0, e0, (0.0, 10 * t_cf), a_stop=a_st)
        dev = abs(r["t_event"] / t_cf - 1)
        ok = dev < 1e-5
        ok_all &= ok
        print(f"    e0={e0:g}: t_num={r['t_event']:.5e} yr, t_closed={t_cf:.5e} yr, "
              f"rel. diff {dev:.1e}  -> {'PASS' if ok else 'FAIL'}")
    # Q*_crit consistency: decay time at Q*_crit equals t_obs - t_start.
    t_obs, t_start = 5e9, 5e6
    Qc = float(Qstar_crit_Hof(Ms, Mp, a0, t_obs, Rs, t_start=t_start, a_end=a_st))
    t_at_Qc = float(tidal_decay_time_circular_Hof(Ms, Rs, Mp, a0, Qc, a_end=a_st))
    dev = abs(t_at_Qc / (t_obs - t_start) - 1)
    ok = dev < 1e-12
    ok_all &= ok
    print(f"    Q*_crit = {Qc:.3e}; t_decay(Q*_crit) / (t_obs - t_start) - 1 = {dev:.1e}"
          f"  -> {'PASS' if ok else 'FAIL'}")
    # Callable R*(t) = constant must give the same Q*_crit as the float path.
    Qc_call = float(Qstar_crit_Hof(Ms, Mp, a0, t_obs, lambda t: Rs + 0 * t, t_start=t_start, a_end=a_st))
    dev = abs(Qc_call / Qc - 1)
    ok = dev < 1e-10
    ok_all &= ok
    print(f"    callable-R* path vs constant: rel. diff {dev:.1e}  -> {'PASS' if ok else 'FAIL'}")

    # ---- Roche limit sanity: Jupiter around the Sun ~ 2.1 Rsun ~ 0.0099 au -----------------------
    aR = float(roche_limit_au_Hof(1.0, 1.0, 1.0))
    ok = abs(aR / 0.0099 - 1) < 0.03
    ok_all &= ok
    print(f"Roche limit, Jupiter-Sun: {aR:.4f} au = {aR * AU / Rsun:.2f} Rsun -> {'PASS' if ok else 'FAIL'}")

    print("ALL CHECKS PASS" if ok_all else "SOME CHECKS NEED ATTENTION")
    return ok_all


if __name__ == "__main__":
    import sys
    _validate_Hof(sys.argv[1] if len(sys.argv) > 1 else ".")
