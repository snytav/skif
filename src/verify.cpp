#include "skif.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <tuple>
#include <omp.h>

using namespace skif;

namespace {

Mat6 fd_jacobian(const Lattice& lat, int slices) {
    const double step[6] = {1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-7};
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = false;
    opt.slices = slices; opt.nthreads = 1;
    Mat6 M = mat_identity();
    for (int j = 0; j < 6; ++j) {
        Particle pp, pm;
        double* cp = &pp.x; // Particle layout: x,px,y,py,z,delta are contiguous
        double* cm = &pm.x;
        cp[j] = step[j];
        cm[j] = -step[j];
        Rng r1(1), r2(2);
        bool ok1 = track_turn(lat, pp, r1, opt);
        bool ok2 = track_turn(lat, pm, r2, opt);
        if (!ok1 || !ok2) {
            for (int i = 0; i < 6; ++i) M.a[i][j] = std::nan("");
            continue;
        }
        const double* fp = &pp.x;
        const double* fm = &pm.x;
        for (int i = 0; i < 6; ++i)
            M.a[i][j] = (fp[i] - fm[i]) / (2.0 * step[j]);
    }
    return M;
}

double symplectic_residual(const Mat6& M) {
    double J[6][6] = {};
    J[0][1] = 1.0; J[1][0] = -1.0;
    J[2][3] = 1.0; J[3][2] = -1.0;
    J[4][5] = 1.0; J[5][4] = -1.0;
    double maxerr = 0.0;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k)
                for (int l = 0; l < 6; ++l)
                    s += M.a[k][i] * J[k][l] * M.a[l][j];
            maxerr = std::max(maxerr, std::abs(s - J[i][j]));
        }
    return maxerr;
}

double determinant6(const Mat6& M) {
    double a[6][6];
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) a[i][j] = M.a[i][j];
    double det = 1.0;
    for (int i = 0; i < 6; ++i) {
        int piv = i;
        for (int k = i + 1; k < 6; ++k)
            if (std::abs(a[k][i]) > std::abs(a[piv][i])) piv = k;
        if (std::abs(a[piv][i]) < 1e-300) return 0.0;
        if (piv != i) {
            for (int j = 0; j < 6; ++j) std::swap(a[i][j], a[piv][j]);
            det = -det;
        }
        det *= a[i][i];
        for (int k = i + 1; k < 6; ++k) {
            double f = a[k][i] / a[i][i];
            for (int j = i; j < 6; ++j) a[k][j] -= f * a[i][j];
        }
    }
    return det;
}

Mat6 fd_jacobian_at(const Lattice& lat, int slices, const Particle& center) {
    const double step[6] = {1e-7, 1e-7, 1e-7, 1e-7, 1e-6, 1e-7};
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = false;
    opt.slices = slices; opt.nthreads = 1;
    Mat6 M = mat_identity();
    for (int j = 0; j < 6; ++j) {
        Particle pp = center, pm = center;
        double* cp = &pp.x;
        double* cm = &pm.x;
        cp[j] += step[j];
        cm[j] -= step[j];
        Rng r1(1), r2(2);
        bool ok1 = track_turn(lat, pp, r1, opt);
        bool ok2 = track_turn(lat, pm, r2, opt);
        const double* fp = &pp.x;
        const double* fm = &pm.x;
        for (int i = 0; i < 6; ++i) {
            if (!ok1 || !ok2) M.a[i][j] = std::nan("");
            else M.a[i][j] = (fp[i] - fm[i]) / (2.0 * step[j]);
        }
    }
    return M;
}

double mat_maxdiff(const Mat6& A, const Mat6& B) {
    double m = 0.0;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            m = std::max(m, std::abs(A.a[i][j] - B.a[i][j]));
    return m;
}

double mat_maxdiff_transverse(const Mat6& A, const Mat6& B) {
    double m = 0.0;
    for (int i = 0; i < 6; ++i) {
        if (i == 4) continue;
        for (int j = 0; j < 6; ++j) {
            if (j == 4) continue;
            m = std::max(m, std::abs(A.a[i][j] - B.a[i][j]));
        }
    }
    return m;
}

double tune_from_trace(double tr) {
    double c = tr / 2.0;
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return std::acos(c) / TWOPI;
}

double frac_part(double x) { return x - std::floor(x); }

double tune_distance(double a, double b) {
    double d = frac_part(a) - frac_part(b);
    d -= std::round(d);
    return std::abs(d);
}

bool solve_linear6(double A[6][7], double x[6]) {
    for (int c = 0; c < 6; ++c) {
        int piv = c;
        for (int r = c + 1; r < 6; ++r)
            if (std::abs(A[r][c]) > std::abs(A[piv][c])) piv = r;
        if (std::abs(A[piv][c]) < 1e-18) return false;
        if (piv != c)
            for (int k = c; k < 7; ++k) std::swap(A[c][k], A[piv][k]);
        double d = A[c][c];
        for (int k = c; k < 7; ++k) A[c][k] /= d;
        for (int r = 0; r < 6; ++r) {
            if (r == c) continue;
            double f = A[r][c];
            if (f == 0.0) continue;
            for (int k = c; k < 7; ++k) A[r][k] -= f * A[c][k];
        }
    }
    for (int i = 0; i < 6; ++i) x[i] = A[i][6];
    return true;
}

// Periodic closed orbit of the deterministic radiation + RF system.  The
// residual betatron distortion (a few microns) must be included when the
// equilibrium distribution is initialized, otherwise a coherent transient
// contaminates the emittance measurement.
bool periodic_radiation_orbit(const Lattice& lat, const TrackOptions& opt_in, double X[6]) {
    for (int i = 0; i < 6; ++i) X[i] = 0.0;
    TrackOptions opt = opt_in;
    opt.radiation = true; opt.rf = true; opt.apertures = false;
    auto map = [&](const double in[6], double F[6]) {
        Particle p;
        p.x = in[0]; p.px = in[1]; p.y = in[2]; p.py = in[3];
        p.delta = in[4]; p.z = in[5];
        Rng rng(1);
        track_turn(lat, p, rng, opt);
        F[0] = p.x - in[0]; F[1] = p.px - in[1];
        F[2] = p.y - in[2]; F[3] = p.py - in[3];
        F[4] = p.delta - in[4]; F[5] = p.z - in[5];
    };
    double F[6];
    map(X, F);
    double norm = 0.0;
    for (double f : F) norm += f * f;
    norm = std::sqrt(norm);
    const double eps[6] = {1e-8, 1e-10, 1e-8, 1e-10, 1e-9, 1e-9};
    for (int it = 0; it < 25 && norm > 1e-13; ++it) {
        double J[6][6];
        for (int j = 0; j < 6; ++j) {
            double Xp[6];
            for (int i = 0; i < 6; ++i) Xp[i] = X[i];
            Xp[j] += eps[j];
            double Fp[6];
            map(Xp, Fp);
            for (int i = 0; i < 6; ++i) J[i][j] = (Fp[i] - F[i]) / eps[j];
        }
        double A[6][7];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) A[i][j] = J[i][j];
            A[i][6] = -F[i];
        }
        double dx[6];
        if (!solve_linear6(A, dx)) return false;
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 30; ++ls) {
            double Xn[6], Fn[6];
            for (int i = 0; i < 6; ++i) Xn[i] = X[i] + alpha * dx[i];
            map(Xn, Fn);
            double nn = 0.0;
            for (double f : Fn) nn += f * f;
            nn = std::sqrt(nn);
            if (nn < norm) {
                for (int i = 0; i < 6; ++i) { X[i] = Xn[i]; F[i] = Fn[i]; }
                norm = nn; accepted = true; break;
            }
            alpha *= 0.5;
        }
        if (!accepted) return false;
    }
    return norm < 1e-10;
}

struct RfAttach {
    double phase = 0.0;
    double sinph = 0.0;
};

RfAttach attach_rad(Lattice& lat, const OpticsResult& o, double sigma_delta) {
    lat.rad.valid = true;
    lat.rad.U0 = o.U0;
    lat.rad.U0_over_E0 = (lat.E0 > 0) ? o.U0 / lat.E0 : 0.0;
    lat.rad.sigma_delta = sigma_delta;
    lat.rad.I3_total = o.I3;
    lat.rad.I2_total = o.I2;
    lat.rad.eta0 = o.eta;
    lat.rad.etap0 = o.etap;
    lat.rad.Js = o.Js;
    lat.rad.h_damp_extra = 0.0;

    bool hasRF = false;
    for (const auto& e : lat.elems) if (e.type == EType::RF) hasRF = true;
    RfAttach out;
    out.sinph = std::min(0.98, std::max(0.05, o.U0 / std::max(1e-12, 1.05 * o.U0)));
    out.phase = (o.alpha_c < 0.0) ? std::asin(out.sinph) : (PI - std::asin(out.sinph));
    if (!hasRF) {
        std::vector<double> eta_elem;
        compute_local_dispersion(lat, eta_elem);
        size_t imin = 0;
        double emin = 1e300;
        for (size_t i = 0; i < eta_elem.size(); ++i) {
            if (std::abs(eta_elem[i]) < emin) { emin = std::abs(eta_elem[i]); imin = i; }
        }
        Element rf; rf.type = EType::RF;
        rf.freq = 357.0e6;
        rf.volt = 1.05 * std::max(o.U0, 1e-9) * 1.0e9;
        rf.phase = out.phase;
        lat.elems.insert(lat.elems.begin() + (long)imin, rf);
        compute_positions(lat);
    }
    return out;
}

double matched_sigma_z(const Lattice& lat, const OpticsResult& o, const RfAttach& rf) {
    double k_rf = TWOPI * 357.0e6 / CLIGHT;
    double b_rf = (1.05 * o.U0 / std::max(1e-12, lat.E0)) * k_rf * std::abs(std::cos(rf.phase));
    double a_long = std::abs(o.I1);
    return (b_rf > 0.0) ? std::sqrt(a_long / b_rf) * o.sigma_delta : 0.0;
}

double fit_decay_rate(const std::vector<double>& blocks, double block_len, double floor_frac = 0.0) {
    int n = (int)blocks.size();
    if (n < 4) return 0.0;
    double C = 0.0;
    if (floor_frac > 0.0) {
        double mn = blocks[n - 1];
        for (int i = std::max(0, n - 3); i < n; ++i) mn = std::min(mn, blocks[i]);
        C = std::max(0.0, mn) * floor_frac;
    }
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int cnt = 0;
    for (int i = 1; i < n; ++i) {
        double val = blocks[i] - C;
        if (val <= 0.0) continue;
        double t = (i + 1) * block_len;
        double y = std::log(val);
        sx += t; sy += y; sxx += t * t; sxy += t * y; ++cnt;
    }
    if (cnt < 3) return 0.0;
    double slope = (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx);
    return -slope;
}

// Independent second-order split-step reference for a single thick magnet.
// It is deliberately implemented here rather than calling tracker internals.
bool ref_drift(Particle& p, double L) {
    double d1 = 1.0 + p.delta;
    double pt2 = p.px * p.px + p.py * p.py;
    double pz2 = d1 * d1 - pt2;
    if (pz2 <= 1e-12) return false;
    double pz = std::sqrt(pz2);
    p.x += L * p.px / pz;
    p.y += L * p.py / pz;
    p.z += L * (1.0 - d1 / pz);
    return true;
}

void ref_kick(Particle& p, double ds, double h, double k1,
              double xoff, double yoff) {
    double x = p.x - xoff, y = p.y - yoff;
    double fac = 1.0 / (1.0 + p.delta);
    double kx = h * h + k1;
    p.px += (h * p.delta - kx * fac * x) * ds;
    p.py += (k1 * fac * y) * ds;
    p.z += (-h * x - 0.5 * (kx * x * x - k1 * y * y) * fac * fac) * ds;
}

bool ref_split_element(const Element& e, Particle& p, int nsub) {
    if (e.L == 0.0 || nsub <= 0) return true;
    double h = e.angle / e.L;
    double ds = e.L / nsub;
    for (int s = 0; s < nsub; ++s) {
        if (!ref_drift(p, 0.5 * ds)) return false;
        ref_kick(p, ds, h, e.K1, e.dx, e.dy);
        if (!ref_drift(p, 0.5 * ds)) return false;
    }
    return true;
}

} // namespace

namespace skif {

std::string run_verification(const Lattice& lat0, const OpticsResult& o, int nthreads) {
    Lattice base = lat0;
    base.elems.erase(std::remove_if(base.elems.begin(), base.elems.end(),
        [](const Element& e) { return e.type == EType::RF; }), base.elems.end());
    compute_positions(base);
    std::ostringstream s;
    s << std::fixed << std::setprecision(6);
    s << "\n================ VERIFICATION SUITE ================\n";
    int npass = 0, nfail = 0;
    auto report = [&](const char* name, bool ok, const std::string& detail) {
        if (ok) ++npass; else ++nfail;
        s << "[" << (ok ? "PASS" : "FAIL") << "] " << name << " : " << detail << "\n";
    };

    // ---- 1. 6x6 Jacobian: symplecticity and determinant ----
    {
        Mat6 M = fd_jacobian(base, 16);
        double symp = symplectic_residual(M);
        double det = determinant6(M);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "max|M^T J M - J| = " << symp << ", |det(M)-1| = " << std::abs(det - 1.0);
        report("symplectic 6D Jacobian", std::isfinite(symp) && symp < 1e-6 && std::abs(det - 1.0) < 1e-6, d.str());
    }

    // ---- 2. Courant-Snyder invariant conservation (radiation/RF off) ----
    {
        TrackOptions opt;
        opt.radiation = false; opt.rf = false; opt.apertures = false;
        opt.slices = 16; opt.nthreads = 1;
        Particle p;
        p.x = std::sqrt(o.emittance * o.tx.beta);
        Rng rng(77);
        double J0 = o.tx.gamma * p.x * p.x;
        double maxdev = 0.0;
        int NT = 2000;
        for (int t = 0; t < NT; ++t) {
            if (!track_turn(base, p, rng, opt)) { maxdev = 1e9; break; }
            double xb = p.x - o.eta * p.delta;
            double pxb = p.px - o.etap * p.delta;
            double J = o.tx.gamma * xb * xb + 2.0 * o.tx.alpha * xb * pxb + o.tx.beta * pxb * pxb;
            maxdev = std::max(maxdev, std::abs(J / J0 - 1.0));
        }
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "max |Jx/Jx0 - 1| over " << NT << " turns = " << maxdev;
        report("Courant-Snyder invariant", maxdev < 5e-3, d.str());
    }

    // ---- 3. slice convergence ----
    {
        std::vector<int> slices = {2, 4, 8, 16, 32, 64};
        struct SliceRes { int ns; double nux, nuy, symp; };
        std::vector<SliceRes> res;
        for (int ns : slices) {
            Mat6 M = fd_jacobian(base, ns);
            SliceRes r;
            r.ns = ns;
            r.nux = tune_from_trace(M.a[0][0] + M.a[1][1]);
            r.nuy = tune_from_trace(M.a[2][2] + M.a[3][3]);
            r.symp = symplectic_residual(M);
            res.push_back(r);
        }
        double refx = res.back().nux, refy = res.back().nuy;
        auto du = [&](double a, double b) {
            double d = a - b;
            if (d > 0.5) d -= 1.0;
            if (d < -0.5) d += 1.0;
            return std::abs(d);
        };
        std::ostringstream d;
        d << std::setprecision(8);
        d << "tunes vs slices: ";
        for (size_t i = 0; i < res.size(); ++i) {
            d << "ns=" << res[i].ns << " (dx=" << std::scientific << std::setprecision(2)
              << du(res[i].nux, refx) << ", dy=" << du(res[i].nuy, refy) << ")" << std::fixed << std::setprecision(8) << " ";
        }
        bool ok = du(res[2].nux, refx) < du(res[1].nux, refx)
               && du(res[2].nuy, refy) < du(res[1].nuy, refy)
               && du(res[3].nux, refx) < 1e-3 && du(res[3].nuy, refy) < 1e-3
               && du(res[4].nux, refx) < 1e-4 && du(res[4].nuy, refy) < 1e-4;
        report("slice convergence", ok, d.str());
    }

    // ---- 4. U0 energy loss per turn from tracking ----
    {
        Lattice l = base;
        RfAttach rf = attach_rad(l, o, 0.0);
        (void)rf;
        Particle p;
        Rng rng(1);
        TrackOptions opt;
        opt.radiation = true; opt.rf = false; opt.apertures = false;
        opt.slices = 16; opt.nthreads = 1;
        track_turn(l, p, rng, opt);
        double U0_tr = -p.delta * l.E0;
        double rel = (o.U0 > 0) ? std::abs(U0_tr / o.U0 - 1.0) : 0.0;
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "U0(tracking) = " << U0_tr * 1e3 << " MeV, U0(integrals) = " << o.U0 * 1e3
          << " MeV, rel.err = " << rel;
        report("U0 from tracking", rel < 1e-3, d.str());
    }

    // ---- 5. damping partition from deterministic tracking ----
    {
        Lattice l = base;
        double Sf = 0.0, Sd = 0.0;
        correct_chromaticity(l, 1.5, 1.5, Sf, Sd);
        RfAttach rf = attach_rad(l, o, 0.0); // sigma_delta=0 -> no quantum noise
        double a_long = std::abs(o.I1);
        double k_rf = TWOPI * 357.0e6 / CLIGHT;
        double b_rf = (1.05 * o.U0 / std::max(1e-12, l.E0)) * k_rf * std::abs(std::cos(rf.phase));
        double z_over_d = (b_rf > 0.0) ? std::sqrt(a_long / b_rf) : 0.0;
        double sz = z_over_d * o.sigma_delta;
        TrackOptions opt;
        opt.radiation = true; opt.rf = true; opt.apertures = false;
        opt.slices = 16; opt.nthreads = 1;
        const int NT = 8000, BL = 500;
        double rate_x = 0, rate_y = 0, rate_s = 0;
        for (int kind = 0; kind < 3; ++kind) {
            Particle p;
            Rng rng(11);
            if (kind == 0) p.x = 1e-4; // large enough to be well above the RF/dispersion floor
            else if (kind == 1) p.y = 5e-6;
            else { p.delta = o.sigma_delta; p.z = sz; }
            std::vector<double> blocks;
            double acc = 0.0; int cnt = 0;
            for (int t = 1; t <= NT; ++t) {
                if (!track_turn(l, p, rng, opt)) break;
                double J = 0.0;
                if (kind == 0) {
                    double xb = p.x - o.eta * p.delta, pxb = p.px - o.etap * p.delta;
                    J = o.tx.gamma * xb * xb + 2.0 * o.tx.alpha * xb * pxb + o.tx.beta * pxb * pxb;
                } else if (kind == 1) {
                    J = o.ty.gamma * p.y * p.y + 2.0 * o.ty.alpha * p.y * p.py + o.ty.beta * p.py * p.py;
                } else {
                    J = p.delta * p.delta + p.z * p.z / std::max(1e-30, z_over_d * z_over_d);
                }
                if (t > BL) { acc += J; ++cnt; }
                if (cnt == BL) { blocks.push_back(acc / cnt); acc = 0.0; cnt = 0; }
            }
            double rate = fit_decay_rate(blocks, (double)BL, 0.0);
            if (kind == 0) rate_x = rate;
            else if (kind == 1) rate_y = rate;
            else rate_s = rate;
        }
        double ex = o.Jx * o.U0 / l.E0;
        double ey = 1.0 * o.U0 / l.E0;
        double es = o.Js * o.U0 / l.E0;
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "lambda_x=" << rate_x << " (exp " << ex << "), lambda_y=" << rate_y
          << " (exp " << ey << "), lambda_s=" << rate_s << " (exp " << es << ")";
        bool ok = std::abs(rate_x / ex - 1.0) < 0.30
               && std::abs(rate_y / ey - 1.0) < 0.10
               && std::abs(rate_s / es - 1.0) < 0.20;
        report("damping partition", ok, d.str());
    }

    // ---- 6. equilibrium emittance and energy spread from tracking ----
    {
        Lattice l = base;
        double Sf = 0.0, Sd = 0.0;
        correct_chromaticity(l, 1.5, 1.5, Sf, Sd);
        // Validate the linear radiation-integrals equilibrium in a scaled
        // (weak-excitation) regime where sextupole/chromatic nonlinearity is
        // negligible.  Expected emittance scales as c^2, sigma_delta as c.
        const double c = 0.3;
        const double sdt = c * o.sigma_delta;
        const double eps_ref = c * c * o.emittance;
        RfAttach rf = attach_rad(l, o, sdt);
        double a_long = std::abs(o.I1);
        double k_rf = TWOPI * 357.0e6 / CLIGHT;
        double b_rf = (1.05 * o.U0 / std::max(1e-12, l.E0)) * k_rf * std::abs(std::cos(rf.phase));
        double sz = (b_rf > 0.0) ? std::sqrt(a_long / b_rf) * sdt : 0.0;
        const int NP = 96, NT = 1500, NSAMP = 3;
        double pref[6] = {0, 0, 0, 0, 0, 0};
        {
            Lattice ldet = l;
            ldet.rad.sigma_delta = 0.0; // deterministic (no quantum noise)
            TrackOptions popt;
            popt.radiation = true; popt.rf = true; popt.apertures = false;
            popt.slices = 16; popt.nthreads = 1;
            periodic_radiation_orbit(ldet, popt, pref);
        }
        Rng grng(999);
        std::vector<Particle> parts(NP);
        std::vector<double> xbs((size_t)NP * NSAMP, std::nan(""));
        std::vector<double> pbs((size_t)NP * NSAMP, std::nan(""));
        double eps = eps_ref;
        double epsy = std::max(1e-13, 0.01 * eps);
        for (int i = 0; i < NP; ++i) {
            double u = grng.gauss(), v = grng.gauss();
            double uy = grng.gauss(), vy = grng.gauss();
            double dz = grng.gauss(), zz = grng.gauss();
            double ddel = sdt * dz;
            Particle p;
            p.x = pref[0] + std::sqrt(eps * o.tx.beta) * u + o.eta * ddel;
            p.px = pref[1] + std::sqrt(eps / o.tx.beta) * (v - o.tx.alpha * u) + o.etap * ddel;
            p.y = pref[2] + std::sqrt(epsy * o.ty.beta) * uy;
            p.py = pref[3] + std::sqrt(epsy / o.ty.beta) * (vy - o.ty.alpha * uy);
            p.delta = pref[4] + ddel;
            p.z = pref[5] + sz * zz;
            parts[i] = p;
        }
        TrackOptions opt;
        opt.radiation = true; opt.rf = true; opt.apertures = true;
        opt.slices = 16; opt.seed = 4242;
        std::vector<Particle> finalp(NP);
        std::vector<char> alive_flag(NP, 1);
        #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
        for (int i = 0; i < NP; ++i) {
            Rng rng(opt.seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1));
            Particle p = parts[i];
            bool alive = true;
            for (int t = 1; t <= NT; ++t) {
                if (!track_turn(l, p, rng, opt)) { alive = false; break; }
                if (t >= 500 && (t % 500) == 0) {
                    int is = t / 500 - 1;
                    if (is >= 0 && is < NSAMP) {
                        xbs[(size_t)i * NSAMP + is] = p.x - o.eta * p.delta;
                        pbs[(size_t)i * NSAMP + is] = p.px - o.etap * p.delta;
                    }
                }
            }
            alive_flag[i] = alive ? 1 : 0;
            finalp[i] = p;
        }
        int alive = 0;
        double sx2 = 0, spx2 = 0, sxpx = 0, sdel2 = 0, sdmean = 0, mxb = 0, mpxb = 0;
        for (int i = 0; i < NP; ++i) {
            if (!alive_flag[i]) continue;
            ++alive;
            const Particle& p = finalp[i];
            double xb = p.x - o.eta * p.delta, pxb = p.px - o.etap * p.delta;
            sx2 += xb * xb; spx2 += pxb * pxb; sxpx += xb * pxb;
            sdel2 += p.delta * p.delta; sdmean += p.delta;
            mxb += xb; mpxb += pxb;
        }
        // robust core emittance: average over the betatron centroid (coherent offset)
        // and over samples; ln(J) is insensitive to rare high-action tails.
        double sumLogJ = 0.0; int nLog = 0;
        double meanJcentered = 0.0; int nJc = 0;
        std::vector<double> jsamples;
        for (int is = 0; is < NSAMP; ++is) {
            double mx = 0.0, mp = 0.0; int na = 0;
            for (int i = 0; i < NP; ++i) {
                double xb = xbs[(size_t)i * NSAMP + is];
                double pb = pbs[(size_t)i * NSAMP + is];
                if (!std::isfinite(xb) || !std::isfinite(pb)) continue;
                mx += xb; mp += pb; ++na;
            }
            if (na < 2) continue;
            mx /= na; mp /= na;
            for (int i = 0; i < NP; ++i) {
                double xb = xbs[(size_t)i * NSAMP + is];
                double pb = pbs[(size_t)i * NSAMP + is];
                if (!std::isfinite(xb) || !std::isfinite(pb)) continue;
                double xc = xb - mx, pc = pb - mp;
                double J = o.tx.gamma * xc * xc + 2.0 * o.tx.alpha * xc * pc + o.tx.beta * pc * pc;
                if (J > 0.0) { sumLogJ += std::log(J); ++nLog; meanJcentered += J; ++nJc; jsamples.push_back(J); }
            }
        }
        double em = 0.0, sdm = 0.0, em_core = 0.0;
        if (alive > 0) {
            sx2 /= alive; spx2 /= alive; sxpx /= alive; sdel2 /= alive; sdmean /= alive;
            mxb /= alive; mpxb /= alive;
            double vx = sx2 - mxb * mxb, vp = spx2 - mpxb * mpxb, cv = sxpx - mxb * mpxb;
            double det = vx * vp - cv * cv;
            em = (det > 0.0) ? std::sqrt(det) : 0.0;
            sdm = std::sqrt(std::max(0.0, sdel2 - sdmean * sdmean));
            if (nLog > 0) {
                // For a 2D Gaussian beam the action J is exponential with <J> = 2*eps;
                // <ln J> = ln(<J>) - gamma_E, which is insensitive to rare high-action tails.
                const double EULER_GAMMA = 0.5772156649015329;
                em_core = 0.5 * std::exp(sumLogJ / nLog + EULER_GAMMA);
            }
        }
        double em_mean = (nJc > 0) ? 0.5 * meanJcentered / nJc : 0.0;
        double em_med = 0.0;
        if (!jsamples.empty()) {
            std::sort(jsamples.begin(), jsamples.end());
            double med = jsamples[jsamples.size() / 2];
            em_med = med / (2.0 * std::log(2.0));
        }
        double rel_e = (eps_ref > 0) ? std::abs(em / eps_ref - 1.0) : 0.0;
        double rel_core = (eps_ref > 0) ? std::abs(em_core / eps_ref - 1.0) : 0.0;
        double rel_med = (eps_ref > 0) ? std::abs(em_med / eps_ref - 1.0) : 0.0;
        double rel_s = (sdt > 0) ? std::abs(sdm / sdt - 1.0) : 0.0;
        std::ostringstream d;
        d << std::setprecision(4)
          << "NP=" << NP << " NT=" << NT << " survived=" << alive << "/" << NP
          << ", core(log)=" << em_core * 1e12 << " pm (err " << rel_core * 100.0
          << "%), core(median)=" << em_med * 1e12 << " pm (err " << rel_med * 100.0
          << "%), ref(0.3x) " << eps_ref * 1e12
          << " pm, mean-action/2=" << em_mean * 1e12
          << " pm, rms=" << em * 1e12
          << " pm, sigma_delta=" << sdm
          << " (ref " << sdt << ", err " << rel_s * 100.0 << "%)";
        report("radiation equilibrium vs integrals",
               alive >= (int)(0.9 * NP) && rel_med < 0.25 && rel_s < 0.15, d.str());
    }

    // ---- 7. nonlinear symplectic Jacobian at finite amplitude/off-momentum ----
    {
        Particle c;
        c.x = 1e-3; c.px = 1e-4; c.y = 5e-4; c.py = -5e-5;
        c.z = 0.0; c.delta = 1e-3;
        Mat6 M = fd_jacobian_at(base, 16, c);
        double symp = symplectic_residual(M);
        double det = determinant6(M);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "at x=1 mm, y=0.5 mm, delta=1e-3: max|M^T J M-J|=" << symp
          << ", |det-1|=" << std::abs(det - 1.0);
        report("nonlinear symplectic Jacobian", std::isfinite(symp) && symp < 1e-4 &&
               std::abs(det - 1.0) < 1e-4, d.str());
    }

    // ---- 8. forward/inverse time-reversal check ----
    {
        Particle p, p0;
        p.x = 5e-4; p.px = 2e-4; p.y = 2e-4; p.py = -1e-4;
        p.delta = 1e-3; p.z = 1e-4;
        p0 = p;
        TrackOptions opt;
        opt.radiation = false; opt.rf = false; opt.apertures = false;
        opt.slices = 16; opt.nthreads = 1;
        Rng rng(808);
        bool ok = true;
        for (int t = 0; t < 10; ++t) if (!track_turn(base, p, rng, opt)) { ok = false; break; }
        for (int t = 0; ok && t < 10; ++t)
            if (!track_turn_inverse(base, p, rng, opt)) { ok = false; break; }
        double err = 0.0;
        if (ok) {
            err = std::max({std::abs(p.x - p0.x), std::abs(p.px - p0.px),
                            std::abs(p.y - p0.y), std::abs(p.py - p0.py),
                            std::abs(p.z - p0.z), std::abs(p.delta - p0.delta)});
        }
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "10 turns forward + 10 inverse, max coordinate return error = " << err;
        report("time-reversal inverse map", ok && err < 1e-7, d.str());
    }

    // ---- 9. analytic thick-element transfer matrices ----
    {
        Lattice lq;
        Element q; q.type = EType::Quad; q.L = 1.0; q.K1 = 0.2;
        lq.elems.push_back(q);
        lq.circumference = 1.0; lq.E0 = base.E0; lq.gamma = base.gamma;
        Mat6 Mq = fd_jacobian_at(lq, 64, Particle());
        Mat6 Aq = quad_matrix(1.0, 0.2);
        double dq = mat_maxdiff(Mq, Aq);

        Lattice ld;
        Element b; b.type = EType::Dipole; b.L = 2.0; b.angle = 0.05; b.K1 = 0.0;
        ld.elems.push_back(b);
        ld.circumference = 2.0; ld.E0 = base.E0; ld.gamma = base.gamma;
        Mat6 Md = fd_jacobian_at(ld, 64, Particle());
        Mat6 Ad = dipole_matrix(2.0, 0.05);
        double dd = mat_maxdiff_transverse(Md, Ad);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "quad max|M_track-M_analytic|=" << dq
          << ", bend max|M_track-M_analytic|=" << dd;
        report("analytic thick-element matrix", dq < 1e-5 && dd < 1e-5, d.str());
    }

    // ---- 10. linear optics from tracked Jacobian ----
    {
        Mat6 M = fd_jacobian_at(base, 64, Particle());
        auto tw = [&](int i1, int i2) {
            double tr = M.a[i1][i1] + M.a[i2][i2];
            double c = std::max(-1.0, std::min(1.0, 0.5 * tr));
            double mu = std::acos(c);
            if (M.a[i1][i2] < 0.0) mu = -mu;
            double s = std::sin(mu);
            double beta = (std::abs(s) > 1e-14) ? M.a[i1][i2] / s : 0.0;
            double alpha = (std::abs(s) > 1e-14)
                         ? (M.a[i1][i1] - M.a[i2][i2]) / (2.0 * s) : 0.0;
            return std::tuple<double,double,double>(mu / TWOPI, beta, alpha);
        };
        auto [tx, bx, ax] = tw(0, 1);
        auto [ty, by, ay] = tw(2, 3);
        double e_tx = tune_distance(tx, o.nux);
        double e_ty = tune_distance(ty, o.nuy);
        double e_bx = std::abs(bx - o.tx.beta) / std::max(1e-12, std::abs(o.tx.beta));
        double e_by = std::abs(by - o.ty.beta) / std::max(1e-12, std::abs(o.ty.beta));
        double e_ax = std::abs(ax - o.tx.alpha);
        double e_ay = std::abs(ay - o.ty.alpha);
        double a11 = 1.0 - M.a[0][0], a12 = -M.a[0][1];
        double a21 = -M.a[1][0], a22 = 1.0 - M.a[1][1];
        double det = a11 * a22 - a12 * a21;
        double eta = (a22 * M.a[0][5] - a12 * M.a[1][5]) / det;
        double etap = (a11 * M.a[1][5] - a21 * M.a[0][5]) / det;
        double e_eta = std::abs(eta - o.eta) / std::max(1e-12, std::abs(o.eta));
        double e_etap = std::abs(etap - o.etap);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "|dnu_x|=" << e_tx << ", |dnu_y|=" << e_ty
          << ", rel.beta x/y=" << e_bx << "/" << e_by
          << ", |dalpha|=" << e_ax << "/" << e_ay
          << ", rel.eta=" << e_eta << ", |deta'|=" << e_etap;
        bool ok = e_tx < 1e-4 && e_ty < 1e-4 && e_bx < 1e-3 && e_by < 1e-3
               && e_ax < 1e-3 && e_ay < 1e-3 && e_eta < 2e-3 && e_etap < 1e-4;
        report("linear optics cross-check", ok, d.str());
    }

    // ---- 11. off-momentum path length and energy conservation ----
    {
        double delta = 1e-5;
        Particle p;
        p.delta = delta;
        p.x = o.eta * delta;
        p.px = o.etap * delta;
        TrackOptions opt;
        opt.radiation = false; opt.rf = false; opt.apertures = false;
        opt.slices = 64; opt.nthreads = 1;
        Rng rng(111);
        bool ok = track_turn(base, p, rng, opt);
        double ddelta = std::abs(p.delta - delta);
        double expected = -o.I1 * delta;
        double rel = (std::abs(expected) > 1e-30)
                   ? std::abs(p.z - expected) / std::abs(expected) : 0.0;
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "|d delta|=" << ddelta << ", z(turn)=" << p.z
          << ", expected -I1*delta=" << expected << ", rel.err=" << rel;
        report("off-momentum path length / energy conservation",
               ok && ddelta < 1e-12 && rel < 0.05, d.str());
    }

    // ---- 12. RF kick, synchronous balance, synchrotron tune and bucket ----
    {
        Lattice lrf = base;
        RfAttach rfa = attach_rad(lrf, o, 0.0);
        int rfidx = -1;
        for (int i = 0; i < (int)lrf.elems.size(); ++i)
            if (lrf.elems[i].type == EType::RF) { rfidx = i; break; }
        bool okk = false;
        double dk = 1e30;
        if (rfidx >= 0) {
            const Element& e = lrf.elems[rfidx];
            Particle p;
            TrackOptions ropt;
            ropt.radiation = false; ropt.rf = true; ropt.apertures = false;
            ropt.slices = 16; ropt.nthreads = 1;
            Rng rng(12);
            bool tr = track_turn(lrf, p, rng, ropt);
            double expected = e.volt / (lrf.E0 * 1e9) * std::sin(e.phase);
            dk = std::abs(p.delta - expected);
            okk = tr && dk < 1e-12;
        }
        std::ostringstream dkstr;
        dkstr << std::scientific << std::setprecision(3)
              << "one-turn RF kick error=" << dk;

        Lattice lb = base;
        attach_rad(lb, o, 0.0);
        TrackOptions bopt;
        bopt.radiation = true; bopt.rf = true; bopt.apertures = false;
        bopt.slices = 16; bopt.nthreads = 1;
        double pref[6] = {0, 0, 0, 0, 0, 0};
        bool okper = periodic_radiation_orbit(lb, bopt, pref);
        Particle pbal;
        pbal.x = pref[0]; pbal.px = pref[1]; pbal.y = pref[2]; pbal.py = pref[3];
        pbal.delta = pref[4]; pbal.z = pref[5];
        Rng rngb(13);
        bool okb = okper && track_turn(lb, pbal, rngb, bopt);
        double bal = 0.0;
        if (okb) {
            bal = std::max({std::abs(pbal.x - pref[0]), std::abs(pbal.px - pref[1]),
                            std::abs(pbal.y - pref[2]), std::abs(pbal.py - pref[3]),
                            std::abs(pbal.delta - pref[4]), std::abs(pbal.z - pref[5])});
        }
        std::ostringstream db;
        db << std::scientific << std::setprecision(3)
           << "periodic(rad+RF) orbit residual=" << bal << ", RF kick: " << dkstr.str();
        report("RF kick and synchronous energy balance", okk && okb && bal < 1e-9, db.str());

        // High-voltage small-amplitude synchrotron oscillation for a faster tune measurement.
        Lattice lt = base;
        attach_rad(lt, o, 0.0);
        double vnorm_hi = 20.0 * o.U0 / std::max(1e-12, lt.E0);
        double sinph = std::min(0.98, std::max(0.05, o.U0 / (20.0 * o.U0)));
        double phase = (o.alpha_c < 0.0) ? std::asin(sinph) : (PI - std::asin(sinph));
        int rt = -1;
        for (int i = 0; i < (int)lt.elems.size(); ++i)
            if (lt.elems[i].type == EType::RF) { rt = i; break; }
        double tune_est = 0.0, tune_exp = 0.0, bucket = 0.0;
        int ncross = 0;
        if (rt >= 0) {
            Element& er = lt.elems[rt];
            er.volt = 20.0 * o.U0 * 1e9;
            er.phase = phase;
            lt.rad.sigma_delta = 0.0;
            double pref2[6] = {0, 0, 0, 0, 0, 0};
            bool okp2 = periodic_radiation_orbit(lt, bopt, pref2);
            Particle pt;
            pt.x = pref2[0]; pt.px = pref2[1]; pt.y = pref2[2]; pt.py = pref2[3];
            pt.delta = pref2[4]; pt.z = pref2[5] + 1e-5;
            Rng rngt(14);
            const int NT = 2500;
            std::vector<double> zs;
            zs.reserve(NT + 1);
            zs.push_back(pt.z);
            bool okt = okp2;
            for (int t = 0; t < NT && okt; ++t) {
                okt = track_turn(lt, pt, rngt, bopt);
                if (okt) zs.push_back(pt.z);
            }
            if (okt) {
                std::vector<double> crossings;
                for (int t = 0; t + 1 < (int)zs.size(); ++t) {
                    if (zs[t] == 0.0 || zs[t] * zs[t + 1] < 0.0) {
                        double frac = zs[t] / (zs[t] - zs[t + 1]);
                        crossings.push_back(t + frac);
                    }
                }
                ncross = (int)crossings.size();
                if (ncross >= 3) {
                    double dt = crossings.back() - crossings.front();
                    tune_est = (dt > 0.0) ? (ncross - 1) / (2.0 * dt) : 0.0;
                }
            }
        }
        double h = std::max(1.0, std::round(357.0e6 * base.circumference / CLIGHT));
        double a = std::abs(o.alpha_c);
        double cosph = std::sqrt(std::max(0.0, 1.0 - sinph * sinph));
        tune_exp = std::sqrt(std::max(0.0, h * a * vnorm_hi / TWOPI * cosph));
        double sinph_b = std::min(0.98, std::max(0.05, 1.0 / 1.05));
        double ph_b = (o.alpha_c < 0.0) ? std::asin(sinph_b) : (PI - std::asin(sinph_b));
        double vnorm_b = 1.05 * o.U0 / std::max(1e-12, base.E0);
        double fac = std::cos(ph_b) + (ph_b - 0.5 * PI) * sinph_b;
        bucket = std::sqrt(std::max(0.0, 2.0 * vnorm_b * fac / (PI * h * a)));
        double trel = (tune_exp > 0.0) ? std::abs(tune_est - tune_exp) / tune_exp : 0.0;
        std::ostringstream dt;
        dt << std::setprecision(5)
           << "nu_s tracked=" << tune_est << " (exp " << tune_exp
           << ", rel.err " << trel << ", crossings " << ncross
           << "), analytic bucket height=" << bucket * 100.0 << "%";
        report("RF synchrotron tune / bucket", ncross >= 3 && trel < 0.05 && bucket > 0.0,
               dt.str());
    }

    // ---- 13. deterministic radiation loss and quantum-excitation statistics ----
    {
        Lattice rl;
        Element dip; dip.type = EType::Dipole; dip.L = 1.0; dip.angle = 0.05;
        rl.elems.push_back(dip);
        rl.circumference = 1.0; rl.E0 = 3.0; rl.gamma = 3.0 / ME_GEV;
        double h = dip.angle / dip.L;
        rl.rad.valid = true;
        rl.rad.I2_total = 1.0;
        rl.rad.I3_total = dip.L * std::pow(std::abs(h), 3);
        rl.rad.U0 = 1e-6;
        rl.rad.U0_over_E0 = 1.0;
        rl.rad.sigma_delta = 0.0;
        rl.rad.Js = 1.0;
        TrackOptions ropt;
        ropt.radiation = true; ropt.rf = false; ropt.apertures = false;
        ropt.slices = 16; ropt.nthreads = 1;

        Particle p;
        Rng rng(1313);
        bool okdet = track_turn(rl, p, rng, ropt);
        double loss_expected = CGAMMA * std::pow(rl.E0, 3) / TWOPI * h * h * dip.L;
        double loss_tr = -p.delta;
        double rel_loss = (loss_expected > 0.0)
                        ? std::abs(loss_tr / loss_expected - 1.0) : 0.0;

        // Gaussian quantum part: sum of slice variances = 2*Js*U0_over_E0*sigma_delta^2.
        // Use a small sigma so the test bunch stays in the physical delta > -1 region.
        rl.rad.sigma_delta = 0.01;
        rl.rad.U0_over_E0 = 1.0;
        rl.rad.Js = 1.0;
        const int NQ = 3000;
        double mean = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
        for (int i = 0; i < NQ; ++i) {
            Particle q;
            Rng rq(5000ULL + (uint64_t)i);
            if (!track_turn(rl, q, rq, ropt)) { mean = std::nan(""); break; }
            mean += q.delta;
        }
        mean /= NQ;
        for (int i = 0; i < NQ; ++i) {
            Particle q;
            Rng rq(9000ULL + (uint64_t)i);
            if (!track_turn(rl, q, rq, ropt)) break;
            double z = q.delta - mean;
            m2 += z * z; m3 += z * z * z; m4 += z * z * z * z;
        }
        double var = m2 / NQ;
        double skew = (var > 0.0) ? (m3 / NQ) / std::pow(var, 1.5) : 0.0;
        double exkurt = (var > 0.0) ? (m4 / NQ) / (var * var) - 3.0 : 0.0;
        double var_expected = 2.0 * 1.0 * 1.0 * 0.01 * 0.01;
        double rel_var = std::abs(var / var_expected - 1.0);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "det.loss rel.err=" << rel_loss << ", quantum var=" << var
          << " (expected " << var_expected << ", rel.err=" << rel_var
          << "), skew=" << skew << ", excess kurtosis=" << exkurt;
        report("radiation loss / quantum statistics",
               okdet && rel_loss < 1e-5 && rel_var < 0.15 &&
               std::abs(skew) < 0.25 && std::abs(exkurt) < 0.5, d.str());
    }

    // ---- 14. ensemble bunch-envelope damping ----
    {
        Lattice l = base;
        double Sf = 0.0, Sd = 0.0;
        correct_chromaticity(l, 1.5, 1.5, Sf, Sd);
        attach_rad(l, o, 0.0);
        TrackOptions opt;
        opt.radiation = true; opt.rf = true; opt.apertures = false;
        opt.slices = 4; opt.nthreads = 1;
        const int NP = 4, NT = 1600, BL = 160;
        int NB = NT / BL;
        std::vector<double> bxsum(NB, 0.0), bysum(NB, 0.0);
        bool oke = true;
        for (int i = 0; i < NP; ++i) {
            Particle p;
            p.x = 1e-4 * (1.0 + 0.1 * i);
            p.y = 5e-6 * (1.0 + 0.1 * i);
            Rng rng(1400 + i);
            int cnt = 0;
            double bxa = 0.0, bya = 0.0;
            for (int t = 1; t <= NT; ++t) {
                if (!track_turn(l, p, rng, opt)) { oke = false; break; }
                double xb = p.x - o.eta * p.delta;
                double pxb = p.px - o.etap * p.delta;
                double Jx = o.tx.gamma * xb * xb + 2.0 * o.tx.alpha * xb * pxb
                          + o.tx.beta * pxb * pxb;
                double Jy = o.ty.gamma * p.y * p.y + 2.0 * o.ty.alpha * p.y * p.py
                          + o.ty.beta * p.py * p.py;
                bxa += Jx; bya += Jy; ++cnt;
                if (cnt == BL) {
                    int ib = t / BL - 1;
                    bxsum[ib] += bxa / BL;
                    bysum[ib] += bya / BL;
                    bxa = 0.0; bya = 0.0; cnt = 0;
                }
            }
            if (!oke) break;
        }
        for (int i = 0; i < NB; ++i) { bxsum[i] /= NP; bysum[i] /= NP; }
        double rx = fit_decay_rate(bxsum, (double)BL, 0.0);
        double ry = fit_decay_rate(bysum, (double)BL, 0.0);
        double ex = o.Jx * o.U0 / l.E0;
        double ey = o.U0 / l.E0;
        double erx = std::abs(rx / ex - 1.0);
        double ery = std::abs(ry / ey - 1.0);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "lambda_x(envelope)=" << rx << " (exp " << ex << ", err " << erx
          << "), lambda_y=" << ry << " (exp " << ey << ", err " << ery << ")";
        report("bunch envelope damping", oke && erx < 0.35 && ery < 0.25, d.str());
    }

    // ---- 15. SVD solver unit test ----
    {
        int m = 48, n = 24;
        std::vector<double> A((size_t)m * n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                A[(size_t)i * n + j] = std::sin(0.17 * (i + 1) * (j + 1))
                                     + ((i == j) ? 2.0 : 0.0);
        std::vector<double> xt(n), b(m);
        for (int j = 0; j < n; ++j) xt[j] = std::cos(0.31 * (j + 1));
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += A[(size_t)i * n + j] * xt[j];
            b[i] = s;
        }
        std::vector<double> x;
        int rank = 0; double cond = 0.0;
        bool ok = svd_solve_public(m, n, A, b, 1e-10, x, rank, cond);
        double xerr = 0.0;
        if (ok) for (int j = 0; j < n; ++j) xerr = std::max(xerr, std::abs(x[j] - xt[j]));
        std::vector<double> b2(m);
        for (int i = 0; i < m; ++i) b2[i] = std::sin(0.23 * (i + 1)) + 0.1 * std::cos(0.11 * i);
        std::vector<double> x2;
        bool ok2 = svd_solve_public(m, n, A, b2, 1e-10, x2, rank, cond);
        double r0 = 0.0, r1 = 0.0;
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += A[(size_t)i * n + j] * x2[j];
            r0 += b2[i] * b2[i];
            r1 += (s - b2[i]) * (s - b2[i]);
        }
        r0 = std::sqrt(r0); r1 = std::sqrt(r1);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "recovery max|dx|=" << xerr << ", rank=" << rank << "/" << n
          << ", cond=" << cond << ", synthetic residual ratio=" << r1 / std::max(1e-30, r0);
        report("SVD solver unit test",
               ok && ok2 && xerr < 1e-6 && rank == n && cond > 0.0 &&
               r1 < 0.99 * r0, d.str());
    }

    // ---- 16. ORM consistency and linearity on the benchmark system ----
    {
        OrbitResponseCheck chk;
        bool ok = orbit_response_self_test(base, chk);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "BPMs/correctors=" << chk.nbpm << "/" << chk.ncorr
          << ", response rel.RMS error=" << chk.rel_rms_error
          << ", 2x-kick linearity error=" << chk.linearity_error
          << ", max/rms response=" << chk.max_response << "/" << chk.response_rms;
        report("ORM consistency / linearity",
               ok && chk.nbpm == 224 && chk.ncorr == 128 &&
               chk.rel_rms_error < 1e-5 && chk.linearity_error < 1e-5 &&
               chk.max_response > 0.0 && chk.response_rms > 0.0, d.str());
    }

    // ---- 17. closed-orbit solver, multi-start and off-momentum dispersion ----
    {
        Particle p0;
        bool ok0 = closed_orbit(base, p0, 60, 1e-11);
        double maxdiff = 0.0, maxres = 0.0;
        TrackOptions opt;
        opt.radiation = false; opt.rf = false; opt.apertures = false;
        opt.slices = 16; opt.nthreads = 1;
        for (int k = 0; k < 3; ++k) {
            Particle p;
            p.x = (k == 0 ? 1e-3 : (k == 1 ? -5e-4 : 2e-4));
            p.px = (k == 0 ? 1e-4 : (k == 1 ? -2e-4 : 5e-5));
            p.y = (k == 0 ? 5e-4 : (k == 1 ? -3e-4 : 1e-4));
            p.py = (k == 0 ? -5e-5 : (k == 1 ? 1e-4 : -3e-5));
            bool ok = closed_orbit(base, p, 60, 1e-11) && ok0;
            if (!ok) { maxres = 1e30; maxdiff = 1e30; break; }
            maxdiff = std::max({maxdiff, std::abs(p.x - p0.x), std::abs(p.px - p0.px),
                                std::abs(p.y - p0.y), std::abs(p.py - p0.py)});
            Particle q = p;
            Rng rng(170 + k);
            if (!track_turn(base, q, rng, opt)) { maxres = 1e30; break; }
            double r = std::sqrt((q.x - p.x) * (q.x - p.x) + (q.px - p.px) * (q.px - p.px)
                               + (q.y - p.y) * (q.y - p.y) + (q.py - p.py) * (q.py - p.py));
            maxres = std::max(maxres, r);
        }
        double delta = 1e-4;
        Particle pom;
        bool okom = benchmark_off_momentum_orbit(base, delta, o, pom, 50);
        double ex = o.eta * delta, ep = o.etap * delta;
        double dx = std::abs(pom.x - ex), dpx = std::abs(pom.px - ep);
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "multi-start max COD spread=" << maxdiff << ", one-turn residual=" << maxres
          << ", off-momentum |dx|=" << dx << ", |dpx|=" << dpx;
        report("closed-orbit solver / off-momentum dispersion",
               ok0 && maxdiff < 1e-7 && maxres < 2e-8 && okom &&
               dx < 2e-8 && dpx < 2e-9, d.str());
    }

    // ---- 18. benchmark DA/MA convergence ----
    {
        Lattice lc = base;
        double Sf = 0.0, Sd = 0.0;
        correct_chromaticity(lc, 1.5, 1.5, Sf, Sd);
        BenchmarkDAResult dc = benchmark_axis_da(lc, 200, 0.012, 0.005, 0.001, 0.0005, nthreads);
        BenchmarkDAResult df = benchmark_axis_da(lc, 200, 0.012, 0.005, 0.0005, 0.00025, nthreads);
        double ddx = std::abs(dc.da_x - df.da_x);
        double ddy = std::abs(dc.da_y - df.da_y);
        double ma1 = benchmark_local_momentum_acceptance(lc, o, 100, 0.10);
        double ma2 = benchmark_local_momentum_acceptance(lc, o, 200, 0.10);
        double rma = std::abs(ma1 - ma2) / std::max(1e-12, std::max(std::abs(ma1), std::abs(ma2)));
        std::ostringstream d;
        d << std::setprecision(4)
          << "DA coarse/fine x=" << dc.da_x * 1000.0 << "/" << df.da_x * 1000.0
          << " mm (diff " << ddx * 1000.0 << "), y=" << dc.da_y * 1000.0
          << "/" << df.da_y * 1000.0 << " mm (diff " << ddy * 1000.0
          << "), MA(100/200 turns)=" << ma1 * 100.0 << "/" << ma2 * 100.0
          << "%, rel.diff=" << rma;
        report("benchmark DA/MA convergence",
               df.da_x > 0.0 && df.da_y > 0.0 && ddx <= 0.001 && ddy <= 0.0005 &&
               rma < 0.15, d.str());
    }

    // ---- 19. OpenMP determinism / reproducibility ----
    {
        Lattice ldet = base;
        attach_rad(ldet, o, 0.3 * o.sigma_delta);
        TrackOptions opt;
        opt.radiation = true; opt.rf = true; opt.apertures = true;
        opt.slices = 8; opt.seed = 2025;
        const int NP = 8;
        std::vector<Particle> parts1(NP), parts2(NP);
        Rng rng(1919);
        for (int i = 0; i < NP; ++i) {
            Particle p;
            p.x = 2e-5 * rng.gauss();
            p.px = 2e-6 * rng.gauss();
            p.y = 2e-5 * rng.gauss();
            p.py = 2e-6 * rng.gauss();
            p.z = 1e-4 * rng.gauss();
            p.delta = 1e-4 * rng.gauss();
            parts1[i] = p; parts2[i] = p;
        }
        std::vector<int> lost1, lost2;
        opt.nthreads = 1;
        track_turns(ldet, parts1, 100, lost1, opt);
        opt.nthreads = 4;
        track_turns(ldet, parts2, 100, lost2, opt);
        double maxd = 0.0;
        bool same_lost = (lost1 == lost2);
        for (int i = 0; i < NP; ++i) {
            const double* a = &parts1[i].x;
            const double* b = &parts2[i].x;
            for (int k = 0; k < 6; ++k) maxd = std::max(maxd, std::abs(a[k] - b[k]));
        }
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "1 vs 4 threads over 100 turns: max coordinate difference=" << maxd
          << ", loss patterns equal=" << (same_lost ? "yes" : "no");
        report("OpenMP determinism", same_lost && maxd < 1e-12, d.str());
    }

    // ---- 20. golden regression values for the synthetic lattice ----
    {
        auto rel = [](double a, double b) {
            return std::abs(a - b) / std::max(1e-30, std::abs(b));
        };
        double maxrel = 0.0;
        maxrel = std::max(maxrel, rel(o.nux, 50.8200));
        maxrel = std::max(maxrel, rel(o.nuy, 21.3400));
        maxrel = std::max(maxrel, rel(o.tx.beta, 4.5760));
        maxrel = std::max(maxrel, rel(o.ty.beta, 2.2197));
        maxrel = std::max(maxrel, rel(o.I1, -0.009552));
        maxrel = std::max(maxrel, rel(o.I2, 0.543309));
        maxrel = std::max(maxrel, rel(o.I3, 0.0300017));
        maxrel = std::max(maxrel, rel(o.I4, -0.482284));
        maxrel = std::max(maxrel, rel(o.I5, 5.73114e-6));
        maxrel = std::max(maxrel, rel(o.Jx, 1.8877));
        maxrel = std::max(maxrel, rel(o.Js, 1.1123));
        maxrel = std::max(maxrel, rel(o.U0, 0.6196e-3));
        maxrel = std::max(maxrel, rel(o.emittance, 73.8045e-12));
        maxrel = std::max(maxrel, rel(o.sigma_delta, 8.097e-4));
        maxrel = std::max(maxrel, rel(o.alpha_c, -2.006e-5));
        maxrel = std::max(maxrel, rel(o.chroma_x, -67.6832));
        maxrel = std::max(maxrel, rel(o.chroma_y, -59.0743));
        std::ostringstream d;
        d << std::scientific << std::setprecision(3)
          << "max relative drift from golden synthetic-lattice values=" << maxrel;
        report("golden regression values", maxrel < 0.02, d.str());
    }

    // ---- 21. independent split-step cross-check on nonlinear single-element maps ----
    {
        auto check_one = [&](const Element& e, double& err) {
            Lattice l;
            l.elems.push_back(e);
            l.circumference = e.L; l.E0 = base.E0; l.gamma = base.gamma;
            Particle a;
            a.x = 1e-3; a.px = 1e-4; a.y = 5e-4; a.py = -5e-5;
            a.delta = 1e-3; a.z = 1e-4;
            Particle b = a;
            TrackOptions opt;
            opt.radiation = false; opt.rf = false; opt.apertures = false;
            opt.slices = 16; opt.nthreads = 1;
            Rng rng(21);
            bool ok1 = track_turn(l, a, rng, opt);
            bool ok2 = ref_split_element(e, b, 4096);
            err = 1e30;
            if (ok1 && ok2) {
                const double* pa = &a.x;
                const double* pb = &b.x;
                err = 0.0;
                for (int k = 0; k < 6; ++k) err = std::max(err, std::abs(pa[k] - pb[k]));
            }
            return ok1 && ok2;
        };
        Element q; q.type = EType::Quad; q.L = 1.0; q.K1 = 0.2;
        Element d; d.type = EType::Dipole; d.L = 2.0; d.angle = 0.05; d.K1 = 0.02;
        double eq = 0.0, ed = 0.0;
        bool okq = check_one(q, eq);
        bool okd = check_one(d, ed);
        std::ostringstream db;
        db << std::scientific << std::setprecision(3)
           << "quad max|tracker-reference|=" << eq
           << ", combined bend max|tracker-reference|=" << ed;
        report("independent split-step cross-check",
               okq && okd && eq < 1e-6 && ed < 1e-6, db.str());
    }

    s << "====================================================\n";
    s << "verification summary: " << npass << " passed, " << nfail << " failed\n";
    return s.str();
}

} // namespace skif



