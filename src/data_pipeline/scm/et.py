"""Vectorised numpy port of PCSE's reference evapotranspiration (`pcse.util.astro`, `penman`, `penman_monteith`), the
functions that made the cached E0/ES0/ET0 (`gee_weather._pcse_records`). Used only by the weather perturbation
(SPEC.md §2.2): a perturbed day gets cached value + (ET(perturbed) - ET(original)), so the unperturbed weather is
reproduced exactly whatever the Angstrom coefficients. Inputs are arrays of any shape (broadcast); mm/day out.
`tests/test_prior_scm.py` checks the port against PCSE.
"""

import numpy as np

DEFAULT_ANGSTROM_A, DEFAULT_ANGSTROM_B = 0.29, 0.49  # gee_weather defaults


def astro(doy, lat, irrad):
    """(ANGOT J/m2/d, ATMTR) as `pcse.util.astro`."""
    rad = np.pi / 180.0
    doy = np.asarray(doy, float)
    dec = -np.arcsin(np.sin(23.45 * rad) * np.cos(2.0 * np.pi * (doy + 10.0) / 365.0))
    sc = 1370.0 * (1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0))
    sinld = np.sin(rad * lat) * np.sin(dec)
    cosld = np.cos(rad * lat) * np.cos(dec)
    aob = sinld / cosld
    inside = np.abs(aob) <= 1.0
    aob_c = np.clip(aob, -1.0, 1.0)
    dayl = np.where(inside, 12.0 * (1.0 + 2.0 * np.arcsin(aob_c) / np.pi), np.where(aob > 1.0, 24.0, 0.0))
    dsinb = np.where(inside, 3600.0 * (dayl * sinld + 24.0 * cosld * np.sqrt(1.0 - aob_c ** 2) / np.pi),
                     3600.0 * dayl * sinld)
    angot = sc * dsinb
    with np.errstate(divide="ignore", invalid="ignore"):
        atmtr = np.where(dayl > 0.0, irrad / angot, 0.0)
    return angot, atmtr


def sat_vap_kpa(t):
    """`pcse.util.SatVapourPressure` (kPa)."""
    return 0.6108 * np.exp((17.27 * t) / (237.3 + t))


def penman(doy, lat, elev, tmin, tmax, irrad, vap, wind2, angsta=DEFAULT_ANGSTROM_A, angstb=DEFAULT_ANGSTROM_B):
    """(E0, ES0, ET0) mm/day, `pcse.util.penman`."""
    psycon, refcfw, refcfs, refcfc, lhvap = 0.67, 0.05, 0.15, 0.25, 2.45e6
    stbc = 5.670373e-8 * 24 * 60 * 60
    tmpa = (tmin + tmax) / 2.0
    bu = 0.54 + 0.35 * np.clip((tmax - tmin - 12.0) / 4.0, 0.0, 1.0)
    pbar = 1013.0 * np.exp(-0.034 * elev / (tmpa + 273.0))
    gamma = psycon * pbar / 1013.0
    svap = 6.10588 * np.exp(17.32491 * tmpa / (tmpa + 238.102))
    delta = 238.102 * 17.32491 * svap / (tmpa + 238.102) ** 2
    vap = np.minimum(vap, svap)
    _, atmtr = astro(doy, lat, irrad)
    relssd = np.clip((atmtr - abs(angsta)) / abs(angstb), 0.0, 1.0)
    rb = stbc * (tmpa + 273.0) ** 4 * (0.56 - 0.079 * np.sqrt(vap)) * (0.1 + 0.9 * relssd)
    rnw, rns, rnc = ((irrad * (1.0 - c) - rb) / lhvap for c in (refcfw, refcfs, refcfc))
    ea = 0.26 * np.maximum(0.0, svap - vap) * (0.5 + bu * wind2)
    eac = 0.26 * np.maximum(0.0, svap - vap) * (1.0 + bu * wind2)
    e0 = np.maximum(0.0, (delta * rnw + gamma * ea) / (delta + gamma))
    es0 = np.maximum(0.0, (delta * rns + gamma * ea) / (delta + gamma))
    et0 = np.maximum(0.0, (delta * rnc + gamma * eac) / (delta + gamma))
    return e0, es0, et0


def penman_monteith(doy, lat, elev, tmin, tmax, irrad, vap, wind2):
    """ET0 mm/day, `pcse.util.penman_monteith` (FAO-56)."""
    psycon, refcfc, cres, lhvap, stbc = 0.665, 0.23, 70.0, 2.45e6, 4.903e-3
    tmpa = (tmin + tmax) / 2.0
    vap = vap / 10.0  # hPa -> kPa
    patm = 101.3 * ((293.0 - 0.0065 * elev) / 293.0) ** 5.26
    gamma = psycon * patm * 1.0e-3
    svap_tmpa = sat_vap_kpa(tmpa)
    delta = (4098.0 * svap_tmpa) / (tmpa + 237.3) ** 2
    svap = (sat_vap_kpa(tmax) + sat_vap_kpa(tmin)) / 2.0
    vap = np.minimum(vap, svap)
    rnl_tmp = ((stbc * (tmax + 273.16) ** 4 + stbc * (tmin + 273.16) ** 4) / 2.0) * (0.34 - 0.14 * np.sqrt(vap))
    angot, _ = astro(doy, lat, irrad)
    cskyrad = (0.75 + 2e-05 * elev) * angot
    with np.errstate(divide="ignore", invalid="ignore"):
        rnl = rnl_tmp * (1.35 * (irrad / cskyrad) - 0.35)
        rn = ((1 - refcfc) * irrad - rnl) / lhvap
        ea = (900.0 / (tmpa + 273)) * wind2 * (svap - vap)
        mgamma = gamma * (1.0 + (cres / 208.0 * wind2))
        et0 = (delta * rn) / (delta + mgamma) + (gamma * ea) / (delta + mgamma)
    return np.where(cskyrad > 0, np.maximum(0.0, et0), 0.0)
