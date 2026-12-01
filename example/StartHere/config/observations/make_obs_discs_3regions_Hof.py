"""
make_obs_discs_3regions_Hof.py  (Hof Co-op project, 2026-12-01)

Builds TWO SEPARATE tables of observed protoplanetary discs in Ophiuchus, Lupus and Upper Sco,
to compare with the time evolution of the synthetic population (goal: fit which model age best
matches each region). The two tables use DIFFERENT disc-mass tracers and must not be mixed.

  (A) obs_discs_agepro_gas_Hof.csv   GAS masses, AGE-PRO survey only (30 discs, 10 per region)
  (B) obs_discs_dust_Hof.csv         DUST-based masses (100 x Mdust), large non-AGE-PRO samples

Revision history (all 2026-12-01, user requests):
  rev 1: one table, Malanga Lupus + AGE-PRO USco/Oph, disc mass = 100 x dust mass.
  rev 2: disc mass switched to the Trapman et al. (2025) GAS mass, following Tabone et al. (2025,
         ApJ 989, 7) Fig. 3 (p. 6, "Gas mass" panel) and Sec. 2.2.1 (p. 7).
  rev 3 (this version): split into (A) a gas-mass-only AGE-PRO table and (B) a separate dust-mass
         table for all three regions drawn from surveys OTHER than AGE-PRO. The old single file
         obs_discs_3regions_Hof.csv is no longer written.

Run:  /home/imontesd/DiscEvolution/.venv/bin/python make_obs_discs_3regions_Hof.py
(from any directory; paths are relative to this file). Re-running overwrites both CSVs.
Read the outputs with pd.read_csv(path, comment="#").

==========================================================================================
TABLE (A): AGE-PRO GAS MASSES  ->  obs_discs_agepro_gas_Hof.csv
==========================================================================================
Rows: the 30 AGE-PRO discs (10 per region). Every value comes from an AGE-PRO paper:
    disc mass  Trapman et al. (2025, ApJ 989, 5) Table 2 p. 15: thermochemical (DALI) GAS mass,
               log10(Mgas/Msun), posterior median with 16th/84th percentile offsets. These are the
               masses Tabone et al. (2025) plot in Fig. 3 (p. 6) and Fig. 7 (p. 10).
               Lupus and Upper Sco: from N2H+ + CO isotopologue fluxes + CO size; Oph: CO
               isotopologues only, ISM CO abundance (Tabone Sec. 2.2.1 p. 7; Trapman Table 2 note).
    Lupus      Deng et al. (2025, ApJ 989, 3) Table 1 p. 3: M* (68 % interval), log Mdot
               (Manara+2023 compilation rescaled to Gaia DR3 distances), isochronal age.
    Upper Sco  Agurto-Gangas et al. (2025, ApJ 989, 4) Table 1 p. 2: M*, log Mdot, age.
    Ophiuchus  Ruiz-Rodriguez et al. (2025, ApJ 989, 2) Table 1 p. 4: M* (derived ASSUMING 1 Myr,
               RR Sec. 2 p. 4); Mdot only for Oph 1 and Oph 7 (RR text p. 14). NO AGES (below).
Decisions:
  A1. No dust masses in this table (user request, rev 3): disc mass = gas mass only.
  A2. Oph 1 and Oph 7 gas masses flagged "ul": their "cold model" posteriors peak at the upper
      edge of the DALI grid, so they "should be viewed as upper limits" (Trapman p. 14). All Oph
      masses use the "cold" models, the upper side of Trapman's range (warmer discs give 2-3x
      lower masses, p. 14).
  A3. Uncertainty: the 16/84 % offsets are per-disc posterior widths; Tabone adopt a lognormal
      error of 0.7 dex on the gas mass when comparing distributions (Sec. 4.1.2 p. 14).
  A4. Ages: Lupus (Deng Table 1) and Upper Sco (Agurto-Gangas Table 1) per-disc isochronal ages
      (ysoisochrone, Baraffe+2015 / Feiden 2016 tracks) are REFERENCE columns only. Ophiuchus:
      EMPTY by design (user request): its age is to be FITTED. (Tabone instead adopt median ages
      of 2 Myr for Lupus and 4 Myr for the AGE-PRO Upper Sco sample, p. 7; not stored.)
  A5. Lupus Mdot from Deng Table 1, not Malanga, so that table (A) is AGE-PRO-only. Note: for
      Sz65 (Lupus 1) Deng prints -9.480 as a value whereas Malanga Table A.1 lists "<-9.48" (an
      upper limit); the Deng value is kept here as printed.

==========================================================================================
TABLE (B): DUST-BASED DISC MASSES  ->  obs_discs_dust_Hof.csv
==========================================================================================
Rows from surveys that are NOT AGE-PRO (user request, rev 3):
  sample = "Testi+2022"  (PRIMARY, homogeneous across the three regions)
      Testi et al. (2022, A&A 663, A98), VizieR catalogue J/A+A/663/A98, Appendix tables
      B.1 (L1688 = Ophiuchus, 105 discs), C.1 (Lupus, 64 rows), D.1 (Upper Sco, 74 discs).
      Downloaded 2026-12-01 from the VizieR mirror vizier.cfa.harvard.edu (asu-tsv, all columns)
      and stored UNCHANGED next to this script as testi2022_table{B1_L1688,C1_Lupus,D1_UpperSco}_Hof.tsv.
      Why this source: Testi et al. re-derived stars AND discs for all regions "in a consistent
      manner" (abstract; Sec. 4.1): Class II / flat-spectrum (F) discs only, Gaia membership
      (L1688: Esplin & Luhman 2020; Lupus: Luhman 2020; Upper Sco: Luhman & Esplin 2020), Gaia DR2
      distances, M* from Baraffe+2015 tracks (Siess+2000 above 1.4 Msun; Sec. 2.3), and
          Mdust = F_mm d^2 / (kappa_nu B_nu(T_dust)),  kappa = 2.3 cm^2/g at 1.3 mm, T_dust = 20 K
      (Testi Eq. 1, Sec. 2.3; "as in Ansdell+2017"), i.e. Mdust/Msun ~ 9e-11 d[pc]^2 F_1.3mm[mJy].
      Fluxes: L1688 1.3 mm from ODISEA (Cieza+2019, Williams+2019; 0.89 mm x 0.44 for 7 brown
      dwarfs, App. A); Lupus 1.3 mm (Ansdell+2016, 2018); Upper Sco 0.88 mm (Barenfeld+2016)
      converted to 1.3 mm with the ratio 0.4 (spectral index 2.4, Sec. 4.1.2).
      Testi define Mdisk = 100 x Mdust (Sec. 2.3), the same convention as Malanga.
      Lupus: the paper text says 63 objects (Sec. 4.1.1); the VizieR table has 64 rows. All 64
      are kept as distributed.
  sample = "Malanga+2026"  (ALTERNATIVE Lupus sample; DO NOT combine with the Testi Lupus rows)
      Malanga et al. (2026, A&A, DEMOS II) Table A.1 pp. 15-16: 89 single-star Lupus discs,
      log M = log10(100 Mdust) from Ansdell+2016/2018, Sanchis+2020 (Malanga Sec. 2.1 p. 3), same
      20 K / 2.3 cm^2 g^-1 convention. Kept because it is the sample Malanga fit (and the user's
      earlier Lupus choice); it overlaps heavily with Testi's Lupus rows.
Decisions:
  B1. Disc mass column log_M100dust = log10(100 * Mdust / Msun), gas-to-dust 100 (Malanga Sec. 2.1
      p. 3; Testi Sec. 2.3). Adopted uncertainty 0.5 dex (Malanga Sec. 2.4 p. 3). To compare with
      the model, use 100 x the MODEL dust mass (not disk_Mass).
  B2. Ophiuchus = L1688 Class II/F only (Testi Sec. 2). This is NOT the same evolutionary stage as
      the AGE-PRO Oph discs (Class I / flat spectrum, RR Sec. 2 p. 3), which Tabone treat as t = 0.
  B3. Ages: no per-disc ages exist in these samples. Testi Table 2 (Sec. 4.2) gives the median and
      quartiles of the stellar ages of each sample (Baraffe+2015 tracks, stars with 0.15-1.0 Msun
      only): Lupus 2.0 [1.3, 3.6] Myr, Upper Sco 4.3 [2.7, 7.6] Myr; stored as REFERENCE columns on
      the Testi Lupus / Upper Sco rows. The L1688 value is DELIBERATELY NOT STORED (user request:
      no Ophiuchus ages; it is to be fitted).
  B4. Limits: Testi's "<=" flux flags -> Mdust and log_M100dust flagged "ul" (Mdust is then the
      limit value printed by Testi); "<=" on log Mdot -> "ul"; empty -> no information.

COMMON CONVENTION FOR FLAGS (both tables): "det" measured; "ul" upper limit (value = the limit);
"" (empty) no information (value also empty). Malanga's NON-INFORMATIVE placeholders (Sec. 2.1 p. 3,
Table A.1 note) log M* "<0.50", log Mdot "<-7.00" are stored as EMPTY (no information), not limits.
"""
import io
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_GAS = os.path.join(HERE, "obs_discs_agepro_gas_Hof.csv")     # table (A)
OUT_DUST = os.path.join(HERE, "obs_discs_dust_Hof.csv")          # table (B)
# raw VizieR downloads of Testi et al. (2022) (stored unchanged; see docstring, table B)
TESTI_FILES = {"Ophiuchus": os.path.join(HERE, "testi2022_tableB1_L1688_Hof.tsv"),
               "Lupus": os.path.join(HERE, "testi2022_tableC1_Lupus_Hof.tsv"),
               "UpperSco": os.path.join(HERE, "testi2022_tableD1_UpperSco_Hof.tsv")}
TESTI_TABLE = {"Ophiuchus": "B.1", "Lupus": "C.1", "UpperSco": "D.1"}
# existing Lupus file (65 rows with measured M*), used ONLY as a cross-check of the Malanga rows
OLD_LUPUS_CSV = os.path.join(HERE, "..", "malanga", "lupus_TableA1_Mstar_Hof.csv")

# Mearth / Msun from DiscEvolution/constants.py (both in grams): 5.972e27 / 1.989e33
MEARTH_G = 5.972e27       # g
MSUN_G = 1.989e33         # g
MEARTH_IN_MSUN = MEARTH_G / MSUN_G   # = 3.0025e-6 [Msun per Mearth]
GAS_TO_DUST = 100.0       # Malanga Sec. 2.1 p. 3; Testi Sec. 2.3


def _log_m100dust(mdust_mearth):
    """log10(100 * Mdust / Msun) with Mdust in Mearth (Malanga Sec. 2.1 p. 3; Testi Sec. 2.3)."""
    return np.log10(GAS_TO_DUST * np.asarray(mdust_mearth, float) * MEARTH_IN_MSUN)


# ######################################################################################
# TABLE (A): AGE-PRO GAS MASSES
# ######################################################################################
# Trapman et al. (2025, ApJ 989, 5; arXiv draft "AGE-PRO V") Table 2 p. 15: log10(Mgas/Msun),
# printed as "median +hi -lo"; stored here as (median, lo, hi) [dex].
TRAPMAN_LOGMGAS = {
    "Oph 1": (-0.63, 0.33, 0.23), "Oph 2": (-2.12, 0.39, 0.53), "Oph 3": (-2.43, 0.26, 0.45),
    "Oph 4": (-3.39, 0.24, 0.26), "Oph 5": (-3.46, 0.20, 0.29), "Oph 6": (-0.96, 0.40, 0.37),
    "Oph 7": (-0.39, 0.10, 0.06), "Oph 8": (-3.21, 0.53, 0.64), "Oph 9": (-1.99, 0.26, 0.20),
    "Oph 10": (-2.24, 0.30, 0.43),
    "Lupus 1": (-2.72, 0.17, 0.20), "Lupus 2": (-2.04, 0.26, 0.25), "Lupus 3": (-2.83, 0.24, 0.22),
    "Lupus 4": (-3.72, 0.28, 0.42), "Lupus 5": (-4.35, 0.35, 0.68), "Lupus 6": (-3.27, 0.29, 0.43),
    "Lupus 7": (-3.79, 0.38, 0.71), "Lupus 8": (-3.12, 0.33, 0.40), "Lupus 9": (-3.42, 0.71, 0.90),
    "Lupus 10": (-1.19, 0.13, 0.11),
    "UppSco 1": (-2.49, 0.11, 0.15), "UppSco 2": (-3.90, 0.24, 0.38), "UppSco 3": (-3.19, 0.43, 0.24),
    "UppSco 4": (-3.69, 1.33, 0.92), "UppSco 5": (-5.36, 0.20, 0.27), "UppSco 6": (-4.16, 0.33, 0.30),
    "UppSco 7": (-3.38, 0.23, 0.29), "UppSco 8": (-2.41, 0.35, 0.27), "UppSco 9": (-1.28, 0.38, 0.20),
    "UppSco 10": (-2.14, 0.45, 0.43),
}
TRAPMAN_UL = {"Oph 1", "Oph 7"}      # decision A2 (Trapman p. 14)

# Lupus: Deng et al. (2025) Table 1 p. 3.
# tuple: (AGE-PRO ID, source, M* [Msun], M* -err, M* +err, log Mdot [Msun/yr], age [Myr], age -err, age +err)
LUPUS_AGEPRO = [
    ("Lupus 1",  "Sz65",              0.68, 0.14, 0.20, -9.480,  1.17, 0.60, 1.06),
    ("Lupus 2",  "Sz71",              0.42, 0.10, 0.12, -9.033,  1.74, 0.94, 1.98),
    ("Lupus 3",  "J16124373-3815031", 0.49, 0.11, 0.14, -9.084,  1.74, 1.08, 2.83),
    ("Lupus 4",  "Sz72",              0.39, 0.09, 0.12, -8.601,  1.78, 0.98, 2.02),
    ("Lupus 5",  "Sz77",              0.73, 0.15, 0.19, -8.690,  2.29, 1.22, 2.50),
    ("Lupus 6",  "J16085324-3914401", 0.31, 0.05, 0.05, -10.030, 1.78, 1.19, 3.01),
    ("Lupus 7",  "Sz131",             0.31, 0.05, 0.05, -9.171,  2.75, 1.37, 2.49),
    ("Lupus 8",  "Sz66",              0.30, 0.04, 0.05, -8.508,  1.58, 0.77, 1.37),
    ("Lupus 9",  "Sz95",              0.30, 0.04, 0.05, -9.381,  1.20, 0.69, 1.49),
    ("Lupus 10", "V1094Sco",          0.82, 0.15, 0.21, -7.880,  0.89, 0.38, 1.01),
]
# Upper Sco: Agurto-Gangas et al. (2025) Table 1 p. 2 (Mdot from Fang+2023; None = "..." in the table).
# NOTE: for UppSco 7 and 9 the printed LOWER M* error exceeds the value (0.47 > 0.34, 0.63 > 0.56);
# kept as printed (probable typesetting issue in the paper).
# tuple: (AGE-PRO ID, 2MASS name, M*, M* -err, M* +err, log Mdot, age, age -err, age +err)
USCO_AGEPRO = [
    ("UppSco 1",  "J16120668-3010270", 0.51, 0.39, 0.69, -9.40,  4.5, 2.3, 0.9),
    ("UppSco 2",  "J16054540-2023088", 0.13, 0.05, 0.14, -9.36,  2.0, 1.1, 0.9),
    ("UppSco 3",  "J16020757-2257467", 0.37, 0.28, 0.54, -10.98, 3.6, 1.8, 0.7),
    ("UppSco 4",  "J16111742-1918285", 0.50, 0.38, 0.65, None,   2.1, 1.1, 0.4),
    ("UppSco 5",  "J16145026-2332397", 0.29, 0.19, 0.41, None,   3.8, 1.9, 0.9),
    ("UppSco 6",  "J16163345-2521505", 0.52, 0.39, 0.67, -10.91, 5.8, 3.0, 1.1),
    ("UppSco 7",  "J16202863-2442087", 0.34, 0.47, 0.25, None,   1.8, 0.9, 0.3),
    ("UppSco 8",  "J16221532-2511349", 0.29, 0.20, 0.42, None,   2.1, 0.8, 0.4),
    ("UppSco 9",  "J16082324-1930009", 0.56, 0.63, 1.01, -9.14,  6.6, 3.7, 1.2),
    ("UppSco 10", "J16090075-1908526", 0.53, 0.31, 0.54, -8.81,  1.5, 0.9, 0.3),
]
# Ophiuchus: Ruiz-Rodriguez et al. (2025) Table 1 p. 4 (M*, no uncertainties printed; assumes 1 Myr)
# and text p. 14 (Mdot for Oph 1: 3e-9, Oph 7: 5e-8 Msun/yr). NO AGES (decision A4).
# tuple: (AGE-PRO ID, 2MASS name, M* [Msun], Mdot [Msun/yr] or None)
OPH_AGEPRO = [
    ("Oph 1",  "J16262357-2424394", 0.61, 3e-9), ("Oph 2",  "J16270359-2420054", 0.36, None),
    ("Oph 3",  "J16271921-2428438", 0.61, None), ("Oph 4",  "J16272844-2427210", 0.63, None),
    ("Oph 5",  "J16273724-2442380", 0.55, None), ("Oph 6",  "J16273894-2440206", 0.30, None),
    ("Oph 7",  "J16313565-2401294", 0.65, 5e-8), ("Oph 8",  "J16230544-2302566", 0.40, None),
    ("Oph 9",  "J16262753-2441535", 0.33, None), ("Oph 10", "J16271838-2439146", 0.48, None),
]


def _gas_row(region, ap, source, ref, ms, ms_lo=np.nan, ms_hi=np.nan, lmdot=None,
             age=np.nan, age_lo=np.nan, age_hi=np.nan, age_ref=""):
    lg, lo, hi = TRAPMAN_LOGMGAS[ap]
    return {"region": region, "agepro_id": ap, "source": source, "ref": ref,
            "Mstar_Msun": ms, "Mstar_err_lo": ms_lo, "Mstar_err_hi": ms_hi, "log_Mstar": np.log10(ms),
            "log_Mgas": lg, "log_Mgas_err_lo": lo, "log_Mgas_err_hi": hi,
            "log_Mgas_flag": "ul" if ap in TRAPMAN_UL else "det",
            "log_Mdot": np.nan if lmdot is None else lmdot, "log_Mdot_flag": "" if lmdot is None else "det",
            "age_Myr": age, "age_err_lo_Myr": age_lo, "age_err_hi_Myr": age_hi, "age_ref": age_ref}


_TRAP_REF = "Trapman+2025 Tab 2 (p. 15)"
gas_rows = []
for ap, nm, ms, lo, hi, lmd, age, alo, ahi in LUPUS_AGEPRO:
    gas_rows.append(_gas_row("Lupus", ap, nm, f"Deng+2025 Tab 1 (p. 3); {_TRAP_REF}", ms, lo, hi, lmd,
                             age, alo, ahi, "Deng+2025 Tab 1 p. 3"))
for ap, nm, ms, lo, hi, lmd, age, alo, ahi in USCO_AGEPRO:
    gas_rows.append(_gas_row("UpperSco", ap, nm, f"Agurto-Gangas+2025 Tab 1 (p. 2); {_TRAP_REF}", ms, lo, hi,
                             lmd, age, alo, ahi, "Agurto-Gangas+2025 Tab 1 p. 2"))
for ap, nm, ms, mdot in OPH_AGEPRO:                                    # no ages (decision A4)
    gas_rows.append(_gas_row("Ophiuchus", ap, nm, f"Ruiz-Rodriguez+2025 Tab 1 (p. 4), text p. 14; {_TRAP_REF}",
                             ms, lmdot=None if mdot is None else float(np.log10(mdot))))
gas = pd.DataFrame(gas_rows)

# ---- checks (A) ----
assert len(gas) == 30 and (gas.groupby("region").size() == 10).all()
assert gas.log_Mgas.notna().all() and set(gas.agepro_id[gas.log_Mgas_flag == "ul"]) == TRAPMAN_UL
_oph = gas[gas.region == "Ophiuchus"]
assert _oph[["age_Myr", "age_err_lo_Myr", "age_err_hi_Myr"]].isna().all().all() and (_oph.age_ref == "").all()
assert (gas.log_Mdot.notna() == (gas.log_Mdot_flag != "")).all()

# ######################################################################################
# TABLE (B): DUST-BASED DISC MASSES (non-AGE-PRO surveys)
# ######################################################################################
# Testi et al. (2022) Table 2 (Sec. 4.2): median and quartiles of the stellar ages of each sample
# [Myr]. Lupus and Upper Sco only; L1688 deliberately omitted (decision B3).
TESTI_AGE = {"Lupus": (2.0, 1.3, 3.6), "UpperSco": (4.3, 2.7, 7.6)}
# flux column / observing frequency of each Testi table (VizieR column names)
TESTI_FLUX = {"Ophiuchus": ("F225GHz", 225.0), "Lupus": ("F225GHz", 225.0), "UpperSco": ("F345GHz", 345.0)}


def _read_vizier_tsv(path):
    """VizieR asu-tsv file -> DataFrame of strings. Format: '#' comment lines, then a header line,
    a units line, a dashes line, then the data (tab separated, space padded)."""
    lines = [ln for ln in open(path) if not ln.startswith("#") and ln.strip()]
    df = pd.read_csv(io.StringIO(lines[0] + "".join(lines[3:])), sep="\t", dtype=str, keep_default_na=False)
    return df.apply(lambda c: c.str.strip())


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _dust_row(region, sample, source, ref):
    return {"region": region, "sample": sample, "source": source, "ref": ref,
            "d_pc": np.nan, "log_Mstar": np.nan, "log_Mstar_flag": "",
            "F_mm_mJy": np.nan, "nu_obs_GHz": np.nan, "F_mm_flag": "",
            "Mdust_Mearth": np.nan, "log_M100dust": np.nan, "log_M100dust_flag": "",
            "log_Mdot": np.nan, "log_Mdot_flag": "",
            "sample_age_med_Myr": np.nan, "sample_age_q25_Myr": np.nan, "sample_age_q75_Myr": np.nan}


dust_rows = []
# ---- Testi et al. (2022): all three regions ----
for region, path in TESTI_FILES.items():
    t = _read_vizier_tsv(path)
    fcol, nu = TESTI_FLUX[region]
    for _, s in t.iterrows():
        r = _dust_row(region, "Testi+2022", s["2MASS"],
                      f"Testi+2022 Tab {TESTI_TABLE[region]} (VizieR J/A+A/663/A98) recno {s['recno']}")
        r["d_pc"] = _num(s["d"])
        r["log_Mstar"], r["log_Mstar_flag"] = np.log10(_num(s["Mstar"])), "det"
        ul = s["l_" + fcol] == "<="                                     # decision B4
        r["F_mm_mJy"], r["nu_obs_GHz"], r["F_mm_flag"] = _num(s[fcol]), nu, "ul" if ul else "det"
        r["Mdust_Mearth"] = _num(s["Mdust"])                            # Testi Eq. 1 [Mearth]
        r["log_M100dust"] = float(_log_m100dust(r["Mdust_Mearth"]))
        r["log_M100dust_flag"] = "ul" if ul else "det"
        md = _num(s.get("log(dMacc/dt)", ""))
        if np.isfinite(md):
            r["log_Mdot"] = md
            r["log_Mdot_flag"] = "ul" if s["l_log(dMacc/dt)"] == "<=" else "det"
        if region in TESTI_AGE:                                         # decision B3 (no Oph age)
            r["sample_age_med_Myr"], r["sample_age_q25_Myr"], r["sample_age_q75_Myr"] = TESTI_AGE[region]
        dust_rows.append(r)

# ---- Malanga et al. (2026) Table A.1: ALTERNATIVE Lupus sample (89 rows) ----
# Columns as printed: index | source | log M* [Msun] | log M [Msun] (= 100 Mdust) | log Mdot | log R_CO,90 |
# R ref. Parsed from the PDF text (pypdf), all 89 indices present; NOT hand-typed. R_CO is not used here.
MALANGA_TABLE_A1 = """\
1|Sz65|-0.21|-2.20|<-9.48|2.22|3
2|Sz66|-0.54|-2.85|-8.51|1.88|3
3|J15430131-3409153|<0.50|<-4.22|<-7.00|<1.86|4
4|J15430227-3444059|<0.50|<-4.22|<-7.00|<1.65|4
5|J15445789-3423392|-1.06|<-4.25|-10.68|<1.65|4
6|J15450634-3417378|<0.50|-2.86|<-7.00|<4.00|
7|J15450887-3417333|-1.04|-2.35|-8.16|<4.00|
8|Sz69|-0.82|-2.77|-9.34|2.09|1
9|Sz71|-0.38|-1.83|-9.03|2.50|3
10|Sz72|-0.43|-2.91|-8.60|1.47|3
11|Sz73|-0.15|-2.62|-8.05|2.03|1
12|Sz76|-0.73|-2.99|-9.11|2.15|1
13|Sz81A|-0.73|-3.02|-8.89|<1.66|4
14|J15560210-3655282|<0.50|-2.28|<-7.00|2.08|1
15|Sz82 / IM Lup|-0.14|-1.39|-7.85|2.93|1
16|Sz83 / RU Lup|-0.26|-1.43|-7.00|2.51|1
17|Sz84|-0.83|-2.55|-9.08|2.29|1
18|Sz129|-0.14|-1.76|-8.27|2.24|1
19|J15592523-4235066|-1.07|-3.98|-11.02|<1.65|4
20|RYLup|0.10|-1.71|-8.05|2.41|1
21|J16000060-4221567|-0.83|-3.66|-9.58|<1.32|2
22|J16000236-4222145|-0.72|-1.94|-9.48|2.42|1
23|J16002612-4153553|-0.97|-3.99|-9.62|1.68|2
24|Sz130|-0.40|-3.35|-9.10|2.08|1
25|MYLup|0.08|-1.82|-8.00|2.26|1
26|Sz131|-0.52|-3.11|-9.17|1.86|3
27|J16011549-4152351|<0.50|-2.31|<-7.00|<4.00|
28|EXLup|-0.24|-2.38|-7.81|<2.20|1
29|Sz133|<0.50|-2.22|<-7.00|2.31|1
30|J16070384-3911113|<0.50|-3.66|<-7.00|2.37|1
31|J16070854-3914075|<0.50|-2.04|<-7.00|2.53|1
32|Sz90|-0.14|-2.69|-8.93|1.88|1
33|Sz91|-0.28|-2.66|-9.08|2.49|1
34|J16073773-3921388|-1.17|-3.88|-10.19|<1.69|4
35|Sz95|-0.54|-3.38|-9.38|<1.64|4
36|J16075475-3915446|<0.50|-3.96|<-7.00|<1.63|4
37|J16080017-3902595|-1.11|-3.54|-10.27|<1.65|4
38|J16080175-3912316|<0.50|<-4.22|<-7.00|<1.64|4
39|Sz96|-0.33|-3.51|-9.39|1.52|1
40|J16081497-3857145|-1.19|-3.16|-10.28|1.80|2
41|Sz97|-0.71|-3.36|-9.77|1.26|2
42|Sz98|-0.26|-1.64|-7.44|<4.00|
43|Sz99|-0.74|<-4.22|-9.61|<1.65|4
44|Sz100|-0.89|-2.31|-9.61|2.11|1
45|J160828.1-391310|-1.15|<-4.16|<-11.32|<1.65|4
46|Sz102|<0.50|-2.86|<-7.00|1.87|1
47|Sz103|-0.71|-2.98|-9.25|1.35|2
48|J16083070-3828268|0.10|-2.06|<-9.20|2.49|1
49|Sz104|-0.97|-3.61|-9.84|<1.30|2
50|J160831.1-385600|<0.50|<-4.22|<-7.00|<1.65|4
51|V1094Sco|-0.19|-1.39|-7.88|2.92|3
52|Sz106|-0.26|-3.79|-10.09|<1.45|2
53|Sz108B|-0.91|-2.56|-9.51|<1.68|4
54|V1192Sco|<0.50|-4.16|<-7.00|<2.32|1
55|Sz110|-0.72|-2.79|-8.75|1.25|2
56|J16085324-3914401|-0.54|-2.72|-10.03|1.74|3
57|J16085373-3914367|-1.17|-3.69|-10.81|<1.65|4
58|Sz111|-0.28|-1.87|-9.47|2.67|1
59|J16085529-3848481|-1.15|-3.81|-10.60|<1.44|2
60|Sz112|-0.87|-3.48|-9.82|1.60|2
61|Sz113|-0.87|-2.62|-8.99|1.44|2
62|J16085828-3907355|<0.50|<-4.22|<-7.00|<1.65|4
63|J16085834-3907491|<0.50|<-4.22|<-7.00|<1.65|4
64|J16090141-3925119|-0.70|-2.90|-9.89|2.29|1
65|Sz114|-0.80|-2.04|-9.10|2.23|1
66|Sz115|-0.82|<-4.22|-9.45|<1.64|4
67|J16091644-3904438|<0.50|<-4.16|<-7.00|<1.66|4
68|J16092032-3904015|<0.50|<-4.22|<-7.00|<1.38|4
69|J16092317-3904074|<0.50|<-4.22|<-7.00|<1.65|4
70|J16092697-3836269|-0.83|-3.40|-8.11|2.05|1
71|J160934.2-391513|<0.50|<-4.22|<-7.00|<1.65|4
72|J16093928-3904316|<0.50|<-4.22|<-7.00|<1.65|4
73|Sz117|-0.63|-3.03|-8.88|1.43|2
74|Sz118|-0.08|-2.26|-9.11|2.17|1
75|J16100133-3906449|-1.00|<-4.08|-9.62|<1.73|4
76|J16101307-3846165|<0.50|<-4.29|<-7.00|<1.64|4
77|J16101857-3836125|-1.02|<-4.20|-10.49|<1.65|4
78|J16101984-3836065|-1.21|<-4.22|-10.35|<1.64|4
79|J16102741-3902299|<0.50|<-4.22|<-7.00|<1.65|4
80|J16102955-3922144|-0.82|-3.17|-9.92|2.13|1
81|J16115979-3823383|<0.50|<-4.20|<-7.00|<1.65|4
82|J16120445-3809589|<0.50|<-4.22|<-7.00|<1.65|4
83|J16124373-3815031|-0.33|-2.57|-9.08|2.04|3
84|J16134410-3736462|-1.02|-3.81|-9.01|<1.37|2
85|AKC2006-18|-1.36|<-4.75|-10.99|<1.65|4
86|J154518.5-342125|-1.21|-3.39|-10.54|1.56|1
87|Lup706|-1.37|-4.14|-11.63|<1.94|1
88|SONYC-Lup3-7|-1.64|-4.41|-10.88|<1.56|1
89|SONYC-Lup3-10|-1.64|<-4.75|-10.53|<1.65|4
"""
PLACEHOLDER = {"log_Mstar": "<0.50", "log_Mdot": "<-7.00"}   # Malanga non-informative values


def _parse_malanga(cell, key):
    """Malanga Table A.1 cell -> (value, flag); '<x' = upper limit unless x is the placeholder."""
    cell = cell.strip()
    if key in PLACEHOLDER and cell == PLACEHOLDER[key]:
        return np.nan, ""
    if cell.startswith("<"):
        return float(cell[1:]), "ul"
    return float(cell), "det"


for line in MALANGA_TABLE_A1.strip().splitlines():
    idx, name, ms, md, mdot, _r90, _rref = line.split("|")
    r = _dust_row("Lupus", "Malanga+2026", name, f"Malanga+2026 Tab A.1 (pp. 15-16) idx {idx}")
    r["log_Mstar"], r["log_Mstar_flag"] = _parse_malanga(ms, "log_Mstar")
    r["log_M100dust"], r["log_M100dust_flag"] = _parse_malanga(md, "log_M100dust")
    r["Mdust_Mearth"] = 10 ** r["log_M100dust"] / GAS_TO_DUST / MEARTH_IN_MSUN   # back-computed
    r["log_Mdot"], r["log_Mdot_flag"] = _parse_malanga(mdot, "log_Mdot")
    dust_rows.append(r)
dust = pd.DataFrame(dust_rows)

# ---- checks (B) ----
_n = dust.groupby(["sample", "region"]).size()
assert _n[("Testi+2022", "Ophiuchus")] == 105 and _n[("Testi+2022", "Lupus")] == 64 \
    and _n[("Testi+2022", "UpperSco")] == 74 and _n[("Malanga+2026", "Lupus")] == 89, _n
for q in ["log_Mstar", "log_M100dust", "log_Mdot"]:
    assert (dust[q].notna() == (dust[q + "_flag"] != "")).all(), q
assert dust.loc[dust.region == "Ophiuchus", ["sample_age_med_Myr", "sample_age_q25_Myr",
                                             "sample_age_q75_Myr"]].isna().all().all()   # B3
# Testi Eq. 1 check: Mdust/Msun ~ 9e-11 d^2 F_1.3mm (Sec. 2.3), with F_1.3mm = 0.4 F_0.88mm for Upper Sco
# (Sec. 4.1.2). Testi's 9e-11 is rounded, so a ~20 % agreement on the detections is what to expect.
_t = dust[(dust["sample"] == "Testi+2022") & (dust.F_mm_flag == "det") & (dust.F_mm_mJy > 0)].copy()
_f13 = np.where(_t.nu_obs_GHz == 345.0, 0.4 * _t.F_mm_mJy, _t.F_mm_mJy)
_ratio = _t.Mdust_Mearth * MEARTH_IN_MSUN / (9e-11 * _t.d_pc ** 2 * _f13)
_bad = (_ratio < 0.75) | (_ratio > 1.33)
print(f"Testi Eq. 1 check: Mdust / (9e-11 d^2 F_1.3mm) median {_ratio.median():.3f}, "
      f"{int(_bad.sum())} of {len(_ratio)} detections outside 0.75-1.33 "
      f"(the window also absorbs Testi's rounded 9e-11 and the 0.44 vs 0.4 flux ratio of the 7 L1688 BDs)")
assert _bad.sum() <= 10, _t[_bad][["region", "source", "F_mm_mJy", "d_pc", "Mdust_Mearth"]]
# Sz65 (= AGE-PRO Lupus 1) in three independent sources: Testi (J15392776-3446171), Malanga, Trapman 21.2
_sz65_t = float(dust.loc[dust.source == "J15392776-3446171", "Mdust_Mearth"].iloc[0])
_sz65_m = float(dust.loc[(dust["sample"] == "Malanga+2026") & (dust.source == "Sz65"), "Mdust_Mearth"].iloc[0])
assert abs(_sz65_t / 21.2 - 1) < 0.10 and abs(_sz65_m / 21.2 - 1) < 0.10, (_sz65_t, _sz65_m)
print(f"Sz65 dust mass: Testi {_sz65_t:.1f}, Malanga {_sz65_m:.1f}, Trapman 21.2 Mearth (agree within 10 %)")
# Malanga rows agree with the existing 65-row Lupus file (lupus_TableA1_Mstar_Hof.csv)
if os.path.exists(OLD_LUPUS_CSV):
    _old = pd.read_csv(OLD_LUPUS_CSV, comment="#")
    _mal = dust[dust["sample"] == "Malanga+2026"].reset_index(drop=True)
    _mal["index_A1"] = np.arange(1, 90)
    _m = _old.merge(_mal, on="index_A1", suffixes=("_old", ""))
    assert len(_m) == len(_old) == 65 and (_m.source_old == _m.source).all()
    assert np.allclose(_m.log_Mstar_old, _m.log_Mstar)
    _d = _m.log_Mdisc.notna()                     # old-file column name (no clash -> no _old suffix)
    assert np.allclose(_m.log_Mdisc[_d], _m.log_M100dust[_d]) and (_m.log_M100dust_flag[_d] == "det").all()
    print(f"cross-check vs {os.path.basename(OLD_LUPUS_CSV)}: 65 Malanga rows agree (M*, detected masses)")

# ######################################################################################
# WRITE (comment header + table)
# ######################################################################################
HEADER_GAS = """\
# obs_discs_agepro_gas_Hof.csv  (Hof Co-op project, 2026-12-01, rev 3). GENERATED by make_obs_discs_3regions_Hof.py
# in this folder: do not edit by hand. Read with pd.read_csv(path, comment="#"). Full sources/decisions: script docstring.
# TABLE (A): the 30 AGE-PRO discs (10 per region) with THERMOCHEMICAL GAS MASSES (Trapman+2025, ApJ 989, 5, Tab 2 p. 15),
#   as plotted by Tabone+2025 (ApJ 989, 7) Fig. 3 p. 6. Compare with the model gas mass (disk_Mass). No dust masses here.
# Columns:
#   region, agepro_id, source, ref   region | AGE-PRO ID | name in the source table | tables + pages used
#   Mstar_Msun, Mstar_err_lo, Mstar_err_hi   M* [Msun] and 68 % interval offsets (Lupus: Deng+2025 Tab 1 p. 3; Upper Sco:
#                   Agurto-Gangas+2025 Tab 1 p. 2; Oph: Ruiz-Rodriguez+2025 Tab 1 p. 4, no errors, derived ASSUMING 1 Myr)
#   log_Mstar       log10(M*/Msun)
#   log_Mgas        log10(Mgas/Msun), DALI posterior median; log_Mgas_err_lo/_hi = offsets to 16th/84th percentiles [dex].
#                   log_Mgas_flag: det, or ul for Oph 1 / Oph 7 (posterior at the grid's upper edge, Trapman p. 14).
#                   All Oph values: "cold" models + ISM CO abundance (upper side, Trapman p. 14).
#                   Tabone+2025 use a 0.7 dex lognormal error on gas mass for distributions (p. 14).
#   log_Mdot        log10(Mdot/(Msun/yr)) (Lupus: Deng Tab 1; Upper Sco: Agurto-Gangas Tab 1; Oph 1, Oph 7: RR text p. 14)
#   age_Myr, age_err_lo_Myr, age_err_hi_Myr, age_ref   REFERENCE ONLY: per-disc isochronal age, 68 % interval.
#                   OPHIUCHUS: DELIBERATELY EMPTY (user request): its age is to be FITTED.
#   *_flag          det = measured; ul = upper limit (value = the limit); empty = no information.
# Selection: AGE-PRO M3-K6 stars (~0.3-0.8 Msun); Upper Sco "full discs"; Oph Class I / flat spectrum. Tabone+2025 restrict
#   accretion rates to M* = 0.3-0.7 Msun (p. 7) and count model discs as dispersed when Mdot* < 1e-12 Msun/yr (p. 4).
"""
HEADER_DUST = """\
# obs_discs_dust_Hof.csv  (Hof Co-op project, 2026-12-01, rev 3). GENERATED by make_obs_discs_3regions_Hof.py
# in this folder: do not edit by hand. Read with pd.read_csv(path, comment="#"). Full sources/decisions: script docstring.
# TABLE (B): DUST-BASED disc masses (100 x Mdust) from surveys that are NOT AGE-PRO. Compare with 100 x the MODEL dust
#   mass, not disk_Mass. Do not mix with the gas masses of obs_discs_agepro_gas_Hof.csv.
# sample:
#   Testi+2022    PRIMARY, one homogeneous re-analysis of all three regions (A&A 663, A98; VizieR J/A+A/663/A98,
#                 Tab B.1 L1688 = Ophiuchus 105, Tab C.1 Lupus 64, Tab D.1 Upper Sco 74): Class II / flat-spectrum
#                 discs, Gaia members and distances, M* from Baraffe+2015 tracks, Mdust from Eq. 1 with kappa = 2.3
#                 cm^2/g at 1.3 mm and T_dust = 20 K (Sec. 2.3). Upper Sco 0.88 mm fluxes x 0.4 (Sec. 4.1.2).
#   Malanga+2026  ALTERNATIVE Lupus sample (Tab A.1, 89 single-star discs, same convention). Overlaps the Testi Lupus
#                 rows: use ONE Lupus sample, never both.
# Columns:
#   region, sample, source, ref   region | sample | name (2MASS J-name for Testi) | table + row used
#   d_pc            distance [pc] (Testi only)
#   log_Mstar       log10(M*/Msun) (Malanga placeholder "<0.50" -> empty)
#   F_mm_mJy, nu_obs_GHz, F_mm_flag   observed flux [mJy] at nu_obs [GHz] (Testi only); ul = Testi "<=" limit
#   Mdust_Mearth    dust mass [Mearth]: Testi Eq. 1 value; Malanga: back-computed from log M. A LIMIT where flagged ul
#   log_M100dust    log10(100 * Mdust / Msun) = Testi Mdisk = Malanga M (gas-to-dust 100). Adopted uncertainty 0.5 dex
#                   (Malanga Sec. 2.4 p. 3). log_M100dust_flag: det / ul
#   log_Mdot        log10(Mdot/(Msun/yr)); flag det / ul / empty (Malanga placeholder "<-7.00" -> empty)
#   sample_age_med_Myr, sample_age_q25_Myr, sample_age_q75_Myr   REFERENCE ONLY: median and quartiles of the stellar ages
#                   of the whole Testi sample of that region (Testi Tab 2, Sec. 4.2; stars 0.15-1.0 Msun). Testi Lupus
#                   and Upper Sco rows only. OPHIUCHUS (L1688): DELIBERATELY EMPTY (user request): age to be FITTED.
#                   No per-disc ages exist in these samples.
# Note: Testi's Ophiuchus sample is L1688 Class II/F, NOT the Class I/flat-spectrum stage of the AGE-PRO Oph discs.
"""
for path, header, df in [(OUT_GAS, HEADER_GAS, gas), (OUT_DUST, HEADER_DUST, dust)]:
    with open(path, "w") as f:
        f.write(header)
        df.to_csv(f, index=False, float_format="%.4g")
    print(f"wrote {path}: {len(df)} rows")
print(gas.groupby("region").agg(n=("source", "size"), n_Mgas_ul=("log_Mgas_flag", lambda s: (s == "ul").sum()),
                                n_Mdot=("log_Mdot", "count"), n_age=("age_Myr", "count"),
                                median_logMgas=("log_Mgas", "median")))
print(dust.groupby(["sample", "region"]).agg(
    n=("source", "size"), n_det=("log_M100dust_flag", lambda s: (s == "det").sum()),
    n_ul=("log_M100dust_flag", lambda s: (s == "ul").sum()), n_Mstar=("log_Mstar", "count"),
    n_Mdot=("log_Mdot", "count"),
    median_logM100dust_det=("log_M100dust", lambda s: s[dust.loc[s.index, "log_M100dust_flag"] == "det"].median())))
