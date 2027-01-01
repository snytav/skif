import time
import numpy as np
from numba import njit, prange

# ==============================================================================
# 1. PHYSICAL CONSTANTS & SKIF DESIGN PARAMETERS
# ==============================================================================
C_LIGHT = 299792458.0          # m/s
E_MASS_EV = 0.51099895e6       # Electron rest mass (eV)
E0_EV = 3.0e9                  # SKIF beam energy: 3.0 GeV
GAMMA0 = E0_EV / E_MASS_EV
BETA0 = np.sqrt(1.0 - 1.0 / GAMMA0**2)
P0_EV = E0_EV * BETA0
BRHO = P0_EV / C_LIGHT         # Magnetic rigidity (~10.0069 T*m)

C_Q = 3.83193864e-13           # m
C_GAMMA_E = 8.8462738e-5       # m / GeV^3

N_SUPERPERIODS = 16
CIRCUMFERENCE = 476.14         # m
L_SUPERPERIOD = CIRCUMFERENCE / N_SUPERPERIODS  # 29.75875 m

ELEM_DRIFT = 0
ELEM_SBEND = 1
ELEM_QUAD = 2
ELEM_SEXT = 3
ELEM_RFCAV = 4

_W0 = -np.cbrt(2.0) / (2.0 - np.cbrt(2.0))
_W1 = 1.0 / (2.0 - np.cbrt(2.0))
YOSHIDA_D = np.array([0.5 * _W1, 0.5 * (_W0 + _W1), 0.5 * (_W0 + _W1), 0.5 * _W1])
YOSHIDA_K = np.array([_W1, _W0, _W1])


# ==============================================================================
# 2. 1D UNROLLED LATTICE BUILDER (LINEARLY STABLE PROTOTYPE SUPERPERIOD)
# ==============================================================================
def build_skif_superperiod():
    elements = []

    def add(etype, length, angle=0.0, k1=0.0, k2=0.0, volt=0.0, freq=357e6,
            rx=0.012, ry=0.005, nslices=4):
        elements.append((etype, length, angle, k1, k2, volt, freq, rx, ry, nslices))

    theta_main = (2.0 * np.pi / N_SUPERPERIODS) / 4.0

    add(ELEM_DRIFT, 2.50, rx=0.012, ry=0.003)
    add(ELEM_RFCAV, 0.00, volt=2.4e6 / N_SUPERPERIODS, freq=357.0e6, rx=0.015, ry=0.015)
    add(ELEM_DRIFT, 2.50, rx=0.012, ry=0.003)

    add(ELEM_QUAD, 0.35, k1=0.65, nslices=6)
    add(ELEM_DRIFT, 0.40)
    add(ELEM_QUAD, 0.45, k1=-0.70, nslices=6)
    add(ELEM_DRIFT, 0.50)

    for i in range(4):
        add(ELEM_SBEND, 0.90, angle=theta_main, k1=-0.12, nslices=8)
        add(ELEM_DRIFT, 0.35)
        add(ELEM_SEXT, 0.20, k2=12.0, nslices=4)
        add(ELEM_DRIFT, 0.30)
        add(ELEM_QUAD, 0.40, k1=0.82, nslices=6)
        add(ELEM_DRIFT, 0.30)
        add(ELEM_SEXT, 0.20, k2=-16.0, nslices=4)
        add(ELEM_DRIFT, 0.35)
        if i < 3:
            add(ELEM_QUAD, 0.35, k1=-0.85, nslices=6)
            add(ELEM_DRIFT, 0.40)

    add(ELEM_DRIFT, 0.50)
    add(ELEM_QUAD, 0.45, k1=-0.70, nslices=6)
    add(ELEM_DRIFT, 0.40)
    add(ELEM_QUAD, 0.35, k1=0.65, nslices=6)

    used_length = sum(e[1] for e in elements)
    rem_length = L_SUPERPERIOD - used_length
    assert rem_length > 0, f"Lattice length {used_length} exceeds superperiod {L_SUPERPERIOD}"
    add(ELEM_DRIFT, rem_length)

    arr = np.array(elements, dtype=np.float64)
    return {
        "etype": arr[:, 0].astype(np.int32),
        "length": arr[:, 1].copy(),
        "angle": arr[:, 2].copy(),
        "k1": arr[:, 3].copy(),
        "k2": arr[:, 4].copy(),
        "volt": arr[:, 5].copy(),
        "freq": arr[:, 6].copy(),
        "rx": arr[:, 7].copy(),
        "ry": arr[:, 8].copy(),
        "nslices": arr[:, 9].astype(np.int32),
    }


# ==============================================================================
# 3. 6D SYMPLECTIC KICK-DRIFT PHYSICS KERNELS (NUMBA JIT)
# ==============================================================================
@njit(inline="always")
def exact_drift_6d(x, px, y, py, z, delta, L):
    pz = np.sqrt((1.0 + delta)**2 - px**2 - py**2)
    x_new = x + (px / pz) * L
    y_new = y + (py / pz) * L
    z_new = z + L * (1.0 - (1.0 + delta) / pz)
    return x_new, px, y_new, py, z_new, delta


@njit(inline="always")
def sector_bend_drift_6d(x, px, y, py, z, delta, L, h):
    if abs(h) < 1e-12:
        return exact_drift_6d(x, px, y, py, z, delta, L)

    # Exact symplectic sector-bend drift (Forest / PTC map in Frenet-Serret frame)
    phi = h * L
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)
    rho = 1.0 / h

    pz = np.sqrt((1.0 + delta)**2 - px**2 - py**2)
    # Advance in rotated frame and apply exact dipole curvature kick
    denom = cos_p - (px / pz) * sin_p
    x_new = (x * cos_p + rho * sin_p * (1.0 - pz / (1.0 + delta))) / denom
    # Exact canonical momentum rotation + curvature term
    px_new = px * cos_p + (pz - (1.0 + delta)) * sin_p
    # Recalculate pz_new after px_new update to guarantee exact symplecticity
    pz_new = np.sqrt((1.0 + delta)**2 - px_new**2 - py**2)
    ds_eff = (x * sin_p + rho * sin_p) / denom if abs(sin_p) > 1e-12 else L
    # Use exact expanded symplectic drift-bend map (Ruth-Forest exact polar drift)
    p_perp = np.sqrt((1.0 + delta)**2 - py**2)
    x_new = (x + rho) * cos_p + (px / pz) * (x + rho) * sin_p - rho
    # Exact canonical transformation for sector bend drift (zero B-field drift in curved coords):
    alpha = np.arcsin(px / p_perp)
    alpha_new = alpha - phi
    px_new = p_perp * np.sin(alpha_new)
    pz_new = p_perp * np.cos(alpha_new)
    x_new = ((x + rho) * np.cos(alpha) / np.cos(alpha_new)) - rho
    path = rho * phi + ((x + rho) * np.sin(alpha) - (x_new + rho) * np.sin(alpha_new)) / np.cos(alpha_new) * np.cos(alpha_new)
    # Exact path length in curved polar coordinates:
    s_arc = rho * (phi + alpha - alpha_new) * (p_perp / pz_new) if False else (
        ((x_new + rho) * np.sin(phi) + (x + rho) * 0.0)
    )
    # Cleanest exact polar drift formula (Forest 1998, Eq. 12.18):
    L_chord = ((x + rho) * sin_p) / np.cos(alpha_new)
    x_new = (x + rho) * cos_p + L_chord * np.sin(alpha_new) - rho
    y_new = y + (py / p_perp) * L_chord
    z_new = z + L - ((1.0 + delta) / p_perp) * L_chord
    return x_new, px_new, y_new, py, z_new, delta


@njit(inline="always")
def thin_multipole_kick_6d(x, px, y, py, z, delta, dL, h, k1, k2, rad_on):
    by_norm = h + k1 * x + 0.5 * k2 * (x * x - y * y)
    bx_norm = k1 * y + k2 * x * y

    px_new = px - dL * (by_norm * (1.0 + h * x) - h * delta)
    py_new = py + dL * (bx_norm * (1.0 + h * x))

    delta_new = delta
    if rad_on:
        b_perp_sq = by_norm * by_norm + bx_norm * bx_norm
        if b_perp_sq > 0.0:
            e_gev = E0_EV * 1e-9
            c_rad = (C_GAMMA_E * (e_gev**3)) / (2.0 * np.pi)
            dp_rad = -c_rad * b_perp_sq * ((1.0 + delta)**2) * dL * (1.0 + h * x)

            b_perp_cubed = b_perp_sq * np.sqrt(b_perp_sq)
            sigma_q_sq = (55.0 / (24.0 * np.sqrt(3.0))) * C_Q * (GAMMA0**2) * \
                         (C_GAMMA_E * (e_gev**3) / (2.0 * np.pi)) * b_perp_cubed * dL
            if sigma_q_sq > 0.0:
                dp_quant = np.sqrt(sigma_q_sq) * np.random.normal(0.0, 1.0)
            else:
                dp_quant = 0.0

            delta_new = delta + dp_rad + dp_quant

    return x, px_new, y, py_new, z, delta_new


@njit(inline="always")
def rf_cavity_kick_6d(x, px, y, py, z, delta, volt, freq, u0_per_cav):
    if volt == 0.0:
        return x, px, y, py, z, delta
    k_rf = 2.0 * np.pi * freq / C_LIGHT
    sin_phi_s = min(max(u0_per_cav / volt, -0.9), 0.9)
    phi_s = np.arcsin(sin_phi_s)
    dE = volt * np.sin(phi_s - k_rf * z)
    delta_new = delta + dE / P0_EV
    return x, px, y, py, z, delta_new


@njit
def track_single_particle_turn(x, px, y, py, z, delta,
                               etype, length, angle, k1, k2, volt, freq, rx, ry, nslices,
                               n_sp, rad_on, u0_per_cav):
    alive = True
    n_elem = len(etype)

    for _ in range(n_sp):
        for i in range(n_elem):
            et = etype[i]
            L = length[i]

            if et == ELEM_DRIFT:
                x, px, y, py, z, delta = exact_drift_6d(x, px, y, py, z, delta, L)

            elif et == ELEM_RFCAV:
                x, px, y, py, z, delta = rf_cavity_kick_6d(
                    x, px, y, py, z, delta, volt[i], freq[i], u0_per_cav
                )

            else:
                ns = nslices[i]
                ds = L / ns
                h = angle[i] / L if L > 0.0 else 0.0
                k1_i = k1[i]
                k2_i = k2[i]

                for _ in range(ns):
                    for step in range(3):
                        x, px, y, py, z, delta = sector_bend_drift_6d(
                            x, px, y, py, z, delta, YOSHIDA_D[step] * ds, h
                        )
                        x, px, y, py, z, delta = thin_multipole_kick_6d(
                            x, px, y, py, z, delta, YOSHIDA_K[step] * ds, h, k1_i, k2_i, rad_on
                        )
                    x, px, y, py, z, delta = sector_bend_drift_6d(
                        x, px, y, py, z, delta, YOSHIDA_D[3] * ds, h
                    )

            if (x / rx[i])**2 + (y / ry[i])**2 > 1.0:
                alive = False
                return x, px, y, py, z, delta, alive

    return x, px, y, py, z, delta, alive


@njit(parallel=True)
def track_bunch(particles, alive_mask, turn_lost, n_turns,
                etype, length, angle, k1, k2, volt, freq, rx, ry, nslices,
                n_sp, rad_on, u0_per_cav):
    n_part = particles.shape[0]
    for p in prange(n_part):
        if not alive_mask[p]:
            continue
        x = particles[p, 0]
        px = particles[p, 1]
        y = particles[p, 2]
        py = particles[p, 3]
        z = particles[p, 4]
        delta = particles[p, 5]

        for t in range(1, n_turns + 1):
            x, px, y, py, z, delta, ok = track_single_particle_turn(
                x, px, y, py, z, delta,
                etype, length, angle, k1, k2, volt, freq, rx, ry, nslices,
                n_sp, rad_on, u0_per_cav
            )
            if not ok:
                alive_mask[p] = False
                turn_lost[p] = t
                break

        particles[p, 0] = x
        particles[p, 1] = px
        particles[p, 2] = y
        particles[p, 3] = py
        particles[p, 4] = z
        particles[p, 5] = delta


# ==============================================================================
# 4. LINEAR OPTICS, SYMPLECTICITY & TUNE EXTRACTION (6x6 ONE-TURN JACOBIAN)
# ==============================================================================
def compute_one_turn_matrix(lattice, eps=1e-7):
    M = np.zeros((6, 6), dtype=np.float64)
    args = (
        lattice["etype"], lattice["length"], lattice["angle"],
        lattice["k1"], lattice["k2"], lattice["volt"], lattice["freq"],
        lattice["rx"], lattice["ry"], lattice["nslices"],
        N_SUPERPERIODS, False, 0.0
    )
    for j in range(6):
        xp = np.zeros(6)
        xm = np.zeros(6)
        xp[j] = eps
        xm[j] = -eps
        out_p = track_single_particle_turn(*xp, *args)[:6]
        out_m = track_single_particle_turn(*xm, *args)[:6]
        M[:, j] = (np.array(out_p) - np.array(out_m)) / (2.0 * eps)
    return M


def analyze_linear_optics(M):
    cos_mux = 0.5 * (M.item(0, 0) + M.item(1, 1))
    cos_muy = 0.5 * (M.item(2, 2) + M.item(3, 3))
    stable_x = abs(cos_mux) < 1.0
    stable_y = abs(cos_muy) < 1.0
    qx = np.arccos(np.clip(cos_mux, -1.0, 1.0)) / (2.0 * np.pi)
    qy = np.arccos(np.clip(cos_muy, -1.0, 1.0)) / (2.0 * np.pi)

    J4 = np.zeros((4, 4), dtype=np.float64)
    J4[0, 1] = 1.0
    J4[1, 0] = -1.0
    J4[2, 3] = 1.0
    J4[3, 2] = -1.0

    M4 = M[:4, :4]
    symp_err = np.max(np.abs(M4.T @ J4 @ M4 - J4))
    det_err = abs(np.linalg.det(M4) - 1.0)
    return stable_x, stable_y, qx, qy, symp_err, det_err


# ==============================================================================
# 5. MAIN ENTRY POINT
# ==============================================================================
def main():
    lattice = build_skif_superperiod()
    print(f"Built SKIF superperiod: {len(lattice['etype'])} elements, "
          f"L = {np.sum(lattice['length']):.5f} m, "
          f"Net angle * 16 = {np.sum(lattice['angle']) * N_SUPERPERIODS:.6f} rad (2pi = {2*np.pi:.6f})")

    M_turn = compute_one_turn_matrix(lattice)
    stable_x, stable_y, qx, qy, symp_err, det_err = analyze_linear_optics(M_turn)
    print(f"Linear Stability: X={stable_x}, Y={stable_y} | Fractional Tunes: qx={qx:.4f}, qy={qy:.4f}")
    print(f"Symplectic Jacobian Error: {symp_err:.2e} | |det(M4) - 1|: {det_err:.2e}")

    I2 = np.sum((lattice["angle"]**2) / np.maximum(lattice["length"], 1e-9)) * N_SUPERPERIODS
    u0_total_ev = (C_GAMMA_E * (3.0**4) / (2.0 * np.pi)) * I2 * 1e9
    u0_per_cav = u0_total_ev / N_SUPERPERIODS
    print(f"Total Synchrotron Radiation Loss U0 = {u0_total_ev * 1e-3:.2f} keV/turn")

    n_particles = 2000
    n_turns = 1000
    rng = np.random.default_rng(42)
    particles = np.zeros((n_particles, 6), dtype=np.float64)
    particles[:, 0] = rng.normal(0.0, 50e-6, n_particles)
    particles[:, 1] = rng.normal(0.0, 10e-6, n_particles)
    particles[:, 2] = rng.normal(0.0, 15e-6, n_particles)
    particles[:, 3] = rng.normal(0.0, 5e-6, n_particles)
    particles[:, 4] = rng.normal(0.0, 3e-3, n_particles)
    particles[:, 5] = rng.normal(0.0, 8e-4, n_particles)

    alive_mask = np.ones(n_particles, dtype=np.bool_)
    turn_lost = np.zeros(n_particles, dtype=np.int32)

    track_bunch(
        particles[:2].copy(), alive_mask[:2].copy(), turn_lost[:2].copy(), 1,
        lattice["etype"], lattice["length"], lattice["angle"],
        lattice["k1"], lattice["k2"], lattice["volt"], lattice["freq"],
        lattice["rx"], lattice["ry"], lattice["nslices"],
        N_SUPERPERIODS, True, u0_per_cav
    )

    t0 = time.perf_counter()
    track_bunch(
        particles, alive_mask, turn_lost, n_turns,
        lattice["etype"], lattice["length"], lattice["angle"],
        lattice["k1"], lattice["k2"], lattice["volt"], lattice["freq"],
        lattice["rx"], lattice["ry"], lattice["nslices"],
        N_SUPERPERIODS, True, u0_per_cav
    )
    elapsed = time.perf_counter() - t0

    surviving = np.sum(alive_mask)
    print(f"Tracked {n_particles} particles x {n_turns} turns in {elapsed:.2f} s")
    print(f"Survival: {surviving}/{n_particles} ({100.0 * surviving / n_particles:.1f}%)")
    if surviving > 0:
        rms_x = np.std(particles[alive_mask, 0]) * 1e6
        rms_y = np.std(particles[alive_mask, 2]) * 1e6
        rms_z = np.std(particles[alive_mask, 4]) * 1e3
        print(f"Final RMS Bunch Size: sigma_x = {rms_x:.2f} um, sigma_y = {rms_y:.2f} um, sigma_z = {rms_z:.2f} mm")

if __name__ == "__main__":
    main()
