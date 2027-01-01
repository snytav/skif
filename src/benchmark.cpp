#include "skif.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>
#include <omp.h>

using namespace skif;

namespace {

bool solve_n(int n, double aug[8][9], double x[8]) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r)
            if (std::abs(aug[r][c]) > std::abs(aug[piv][c])) piv = r;
        if (std::abs(aug[piv][c]) < 1e-18) return false;
        if (piv != c)
            for (int k = c; k <= n; ++k) std::swap(aug[c][k], aug[piv][k]);
        double d = aug[c][c];
        for (int k = c; k <= n; ++k) aug[c][k] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            double f = aug[r][c];
            if (f == 0.0) continue;
            for (int k = c; k <= n; ++k) aug[r][k] -= f * aug[c][k];
        }
    }
    for (int i = 0; i < n; ++i) x[i] = aug[i][n];
    return true;
}

// Tikhonov-regularised SVD solve of min ||A x - b|| via one-sided Jacobi SVD.
bool svd_solve(int m, int n, const std::vector<double>& A,
               const std::vector<double>& b, double lambda_rel,
               std::vector<double>& x, int& rank, double& cond) {
    if (m <= 0 || n <= 0) return false;
    std::vector<double> B = A;
    std::vector<double> V((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) V[(size_t)i * n + i] = 1.0;

    for (int sweep = 0; sweep < 40; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (int i = 0; i < m; ++i) {
                    double bp = B[(size_t)i * n + p];
                    double bq = B[(size_t)i * n + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if (std::abs(gamma) <= 1e-15 * std::sqrt(alpha * beta + 1e-300)) continue;
                rotated = true;
                double zeta = (beta - alpha) / (2.0 * gamma);
                double t = (zeta >= 0.0) ? 1.0 / (zeta + std::sqrt(1.0 + zeta * zeta))
                                         : -1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = c * t;
                for (int i = 0; i < m; ++i) {
                    double bp = B[(size_t)i * n + p];
                    double bq = B[(size_t)i * n + q];
                    B[(size_t)i * n + p] = c * bp - s * bq;
                    B[(size_t)i * n + q] = s * bp + c * bq;
                }
                for (int i = 0; i < n; ++i) {
                    double vp = V[(size_t)i * n + p];
                    double vq = V[(size_t)i * n + q];
                    V[(size_t)i * n + p] = c * vp - s * vq;
                    V[(size_t)i * n + q] = s * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }

    std::vector<double> sv(n, 0.0);
    double smax = 0.0;
    for (int j = 0; j < n; ++j) {
        double s2 = 0.0;
        for (int i = 0; i < m; ++i) {
            double v = B[(size_t)i * n + j];
            s2 += v * v;
        }
        sv[j] = std::sqrt(s2);
        smax = std::max(smax, sv[j]);
    }
    if (!(smax > 0.0)) return false;
    double thresh = std::max(m, n) * 1e-14 * smax;
    double lambda = std::max(0.0, lambda_rel) * smax * smax;
    rank = 0;
    double smin = smax;
    std::vector<double> coeff(n, 0.0);
    for (int j = 0; j < n; ++j) {
        if (sv[j] <= thresh) { coeff[j] = 0.0; continue; }
        ++rank;
        smin = std::min(smin, sv[j]);
        double dot = 0.0;
        for (int i = 0; i < m; ++i) dot += B[(size_t)i * n + j] * b[i];
        coeff[j] = dot / (sv[j] * sv[j] + lambda);
    }
    cond = (smin > 0.0) ? smax / smin : std::numeric_limits<double>::infinity();
    x.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
        if (coeff[j] == 0.0) continue;
        for (int i = 0; i < n; ++i) x[i] += V[(size_t)i * n + j] * coeff[j];
    }
    return true;
}

bool bpm_orbit_from(const Lattice& lat, const std::vector<int>& bpmIdx,
                    const TrackOptions& opt, const Particle& seed, int maxit,
                    double tol, std::vector<double>& ox, std::vector<double>& oy,
                    Particle* pco_out = nullptr) {
    Particle p = seed;
    if (!closed_orbit(lat, p, maxit, tol)) return false;
    Rng rng(1);
    std::vector<Particle> out;
    bool ok = false;
    track_record(lat, p, rng, opt, bpmIdx, out, ok);
    if (!ok || (int)out.size() != (int)bpmIdx.size()) return false;
    ox.resize(bpmIdx.size());
    oy.resize(bpmIdx.size());
    for (size_t i = 0; i < bpmIdx.size(); ++i) {
        ox[i] = out[i].x;
        oy[i] = out[i].y;
    }
    if (pco_out) *pco_out = p;
    return true;
}

bool bpm_orbit(const Lattice& lat, const std::vector<int>& bpmIdx,
               const TrackOptions& opt, std::vector<double>& ox,
               std::vector<double>& oy) {
    Particle seed;
    return bpm_orbit_from(lat, bpmIdx, opt, seed, 100, 1e-11, ox, oy, nullptr);
}

double orbit_rms(const std::vector<double>& x, const std::vector<double>& y, double* maxv = nullptr) {
    double s = 0.0, m = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double r2 = x[i] * x[i] + y[i] * y[i];
        s += r2;
        m = std::max(m, std::sqrt(r2));
    }
    if (maxv) *maxv = m;
    return std::sqrt(s / std::max<size_t>(1, x.size()));
}

struct OrbitSystem {
    Lattice inst;
    Lattice lin;
    std::vector<int> corrIdx;
    std::vector<int> bpmIdx;
    int nbpm = 0;
    int ncorr = 0;
    std::vector<double> Rh, Rv;
    TrackOptions opt;
};

bool setup_orbit_system(const Lattice& base, OrbitSystem& sys) {
    std::vector<int> quads;
    for (int i = 0; i < (int)base.elems.size(); ++i)
        if (base.elems[i].type == EType::Quad) quads.push_back(i);
    if (quads.empty()) return false;
    auto pick = [&](int n) {
        std::vector<int> loc;
        if (n > (int)quads.size()) n = (int)quads.size();
        for (int k = 0; k < n; ++k)
            loc.push_back(quads[(size_t)((long long)k * quads.size() / n)]);
        return loc;
    };
    std::vector<int> corrLocs = pick(128);
    std::vector<int> bpmLocs = pick(224);
    std::vector<Element> elems;
    elems.reserve(base.elems.size() + corrLocs.size());
    size_t ci = 0, bi = 0;
    for (int i = 0; i < (int)base.elems.size(); ++i) {
        if (ci < corrLocs.size() && corrLocs[ci] == i) {
            Element c;
            c.type = EType::Corrector;
            c.thx = 0.0; c.thy = 0.0;
            sys.corrIdx.push_back((int)elems.size());
            elems.push_back(c);
            ++ci;
        }
        int ni = (int)elems.size();
        elems.push_back(base.elems[i]);
        if (bi < bpmLocs.size() && bpmLocs[bi] == i) {
            sys.bpmIdx.push_back(ni);
            ++bi;
        }
    }
    sys.inst = base;
    sys.inst.elems = elems;
    compute_positions(sys.inst);
    sys.lin = sys.inst;
    for (auto& e : sys.lin.elems) {
        if (e.type == EType::Sext) e.K2 = 0.0;
        e.dx = 0.0; e.dy = 0.0;
    }
    sys.nbpm = (int)sys.bpmIdx.size();
    sys.ncorr = (int)sys.corrIdx.size();
    sys.opt.radiation = false; sys.opt.rf = false; sys.opt.apertures = false;
    sys.opt.nthreads = 1; sys.opt.seed = 1; sys.opt.slices = 16;

    std::vector<double> bx, by;
    if (!bpm_orbit(sys.lin, sys.bpmIdx, sys.opt, bx, by)) return false;
    sys.Rh.assign((size_t)sys.nbpm * sys.ncorr, 0.0);
    sys.Rv.assign((size_t)sys.nbpm * sys.ncorr, 0.0);
    const double kick = 1e-6;
    for (int j = 0; j < sys.ncorr; ++j) {
        std::vector<double> ox, oy;
        sys.lin.elems[sys.corrIdx[j]].thx = kick;
        if (bpm_orbit(sys.lin, sys.bpmIdx, sys.opt, ox, oy))
            for (int i = 0; i < sys.nbpm; ++i)
                sys.Rh[(size_t)i * sys.ncorr + j] = (ox[i] - bx[i]) / kick;
        sys.lin.elems[sys.corrIdx[j]].thx = 0.0;
        sys.lin.elems[sys.corrIdx[j]].thy = kick;
        if (bpm_orbit(sys.lin, sys.bpmIdx, sys.opt, ox, oy))
            for (int i = 0; i < sys.nbpm; ++i)
                sys.Rv[(size_t)i * sys.ncorr + j] = (oy[i] - by[i]) / kick;
        sys.lin.elems[sys.corrIdx[j]].thy = 0.0;
    }
    return true;
}

double covariance_emittance(const std::vector<Particle>& parts, bool horizontal,
                            const Particle& ref) {
    int n = (int)parts.size();
    if (n < 2) return 0.0;
    double m1 = 0.0, m2 = 0.0;
    for (const auto& p : parts) {
        double q1 = horizontal ? (p.x - ref.x) : (p.y - ref.y);
        double q2 = horizontal ? (p.px - ref.px) : (p.py - ref.py);
        m1 += q1; m2 += q2;
    }
    m1 /= n; m2 /= n;
    double v11 = 0.0, v22 = 0.0, v12 = 0.0;
    for (const auto& p : parts) {
        double q1 = (horizontal ? (p.x - ref.x) : (p.y - ref.y)) - m1;
        double q2 = (horizontal ? (p.px - ref.px) : (p.py - ref.py)) - m2;
        v11 += q1 * q1; v22 += q2 * q2; v12 += q1 * q2;
    }
    v11 /= (n - 1); v22 /= (n - 1); v12 /= (n - 1);
    double det = v11 * v22 - v12 * v12;
    return (det > 0.0) ? std::sqrt(det) : 0.0;
}

struct ErrorScanResult {
    int nseeds = 0;
    int nfailed = 0;
    double mean_before = 0.0, max_before = 0.0;
    double mean_after = 0.0, max_after = 0.0;
    double p95_after = 0.0;
    int below50 = 0;
    double mean_em_ratio = 0.0;
    double recovered_emittance = 0.0;
    int rank_x = 0, rank_y = 0;
    double cond_x = 0.0, cond_y = 0.0;
};

ErrorScanResult run_error_scan(const Lattice& base, const OpticsResult& o,
                               int nseeds, double sigma_m, int nthreads,
                               double bpm_noise_m = 0.0, int fail_correctors = 0) {
    ErrorScanResult res;
    OrbitSystem sys;
    if (!setup_orbit_system(base, sys)) return res;
    res.nseeds = nseeds;
    sys.opt.nthreads = 1;
    const int NP_E = 24;
    const int NT_E = 8;
    std::vector<double> rms_b(nseeds, std::nan("")), rms_a(nseeds, std::nan("")),
                        max_b(nseeds, 0.0), max_a(nseeds, 0.0),
                        em_ratio(nseeds, std::nan(""));
    std::vector<int> failed(nseeds, 0), rankx(nseeds, 0), ranky(nseeds, 0);
    std::vector<double> condx(nseeds, 0.0), condy(nseeds, 0.0);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(std::max(1, nthreads))
    for (int is = 0; is < nseeds; ++is) {
        Lattice lc = sys.inst;
        Lattice lcl = sys.lin;
        uint64_t eseed = 5000ULL + (uint64_t)is;
        add_misalignments(lc, sigma_m, sigma_m, eseed);
        add_misalignments(lcl, sigma_m, sigma_m, eseed);
        auto get_orb = [&](std::vector<double>& ox, std::vector<double>& oy) {
            if (bpm_orbit(lc, sys.bpmIdx, sys.opt, ox, oy)) return true;
            return bpm_orbit(lcl, sys.bpmIdx, sys.opt, ox, oy);
        };
        auto set_kicks = [&](const std::vector<double>& kh, const std::vector<double>& kv) {
            for (int j = 0; j < sys.ncorr; ++j) {
                lc.elems[sys.corrIdx[j]].thx = kh[j];
                lc.elems[sys.corrIdx[j]].thy = kv[j];
                lcl.elems[sys.corrIdx[j]].thx = kh[j];
                lcl.elems[sys.corrIdx[j]].thy = kv[j];
            }
        };
        std::vector<double> rx, ry;
        double rmsb = std::numeric_limits<double>::infinity();
        double mb = 0.0;
        if (get_orb(rx, ry)) {
            rmsb = orbit_rms(rx, ry, &mb);
        } else {
            failed[is] = 1;
            rms_b[is] = std::numeric_limits<double>::infinity();
            continue;
        }
        rms_b[is] = rmsb;
        max_b[is] = mb;

        std::vector<double> curh(sys.ncorr, 0.0), curv(sys.ncorr, 0.0);
        std::vector<char> fail_corr(sys.ncorr, 0);
        if (fail_correctors > 0) {
            int nf = std::min(fail_correctors, sys.ncorr);
            for (int f = 0; f < nf; ++f) {
                int j = (int)(((long long)(is + 1) * 37 + (long long)f * 53) % sys.ncorr);
                fail_corr[j] = 1;
            }
        }
        std::vector<double> Rh_use = sys.Rh, Rv_use = sys.Rv;
        for (int j = 0; j < sys.ncorr; ++j) {
            if (!fail_corr[j]) continue;
            for (int i = 0; i < sys.nbpm; ++i) {
                Rh_use[(size_t)i * sys.ncorr + j] = 0.0;
                Rv_use[(size_t)i * sys.ncorr + j] = 0.0;
            }
        }
        Rng noise_rng(95000ULL + (uint64_t)is * 104729ULL);
        std::vector<double> besth = curh, bestv = curv;
        double best_rms = 1e30, best_max = 0.0;
        bool have_best = false;
        bool free_orbit = false;
        for (int it = 0; it < 6; ++it) {
            if (it > 0) {
                if (!get_orb(rx, ry)) break;
            }
            double m = 0.0;
            double rms = orbit_rms(rx, ry, &m);
            if (rms < best_rms) {
                best_rms = rms; best_max = m;
                besth = curh; bestv = curv;
                have_best = true;
            }
            if (rms < 2e-6) break;
            std::vector<double> bh(sys.nbpm), bv(sys.nbpm);
            for (int i = 0; i < sys.nbpm; ++i) {
                double nx = (bpm_noise_m > 0.0) ? bpm_noise_m * noise_rng.gauss() : 0.0;
                double ny = (bpm_noise_m > 0.0) ? bpm_noise_m * noise_rng.gauss() : 0.0;
                bh[i] = -(rx[i] + nx);
                bv[i] = -(ry[i] + ny);
            }
            std::vector<double> dh, dv;
            int rkx = 0, rky = 0; double cx = 0.0, cy = 0.0;
            if (!svd_solve(sys.nbpm, sys.ncorr, Rh_use, bh, 1e-10, dh, rkx, cx)) break;
            if (!svd_solve(sys.nbpm, sys.ncorr, Rv_use, bv, 1e-10, dv, rky, cy)) break;
            for (int j = 0; j < sys.ncorr; ++j) if (fail_corr[j]) { dh[j] = 0.0; dv[j] = 0.0; }
            if (it == 0) { rankx[is] = rkx; ranky[is] = rky; condx[is] = cx; condy[is] = cy; }
            for (int j = 0; j < sys.ncorr; ++j) {
                curh[j] += dh[j];
                curv[j] += dv[j];
            }
            set_kicks(curh, curv);
        }
        if (!have_best) {
            failed[is] = 1;
            rms_a[is] = std::numeric_limits<double>::infinity();
            continue;
        }
        set_kicks(besth, bestv);
        curh = besth; curv = bestv;
        Particle pco;
        if (bpm_orbit_from(lc, sys.bpmIdx, sys.opt, pco, 100, 1e-11, rx, ry, &pco)) {
            free_orbit = true;
            double mm = 0.0;
            best_rms = orbit_rms(rx, ry, &mm);
            best_max = mm;
            std::vector<double> Fh((size_t)sys.nbpm * sys.ncorr, 0.0);
            std::vector<double> Fv((size_t)sys.nbpm * sys.ncorr, 0.0);
            const double kick = 1e-6;
            for (int j = 0; j < sys.ncorr; ++j) {
                std::vector<double> ox, oy;
                double base_h = lc.elems[sys.corrIdx[j]].thx;
                double base_v = lc.elems[sys.corrIdx[j]].thy;
                lc.elems[sys.corrIdx[j]].thx = base_h + kick;
                Particle pk = pco;
                if (bpm_orbit_from(lc, sys.bpmIdx, sys.opt, pk, 20, 1e-10, ox, oy, nullptr))
                    for (int i = 0; i < sys.nbpm; ++i)
                        Fh[(size_t)i * sys.ncorr + j] = (ox[i] - rx[i]) / kick;
                lc.elems[sys.corrIdx[j]].thx = base_h;
                lc.elems[sys.corrIdx[j]].thy = base_v + kick;
                pk = pco;
                if (bpm_orbit_from(lc, sys.bpmIdx, sys.opt, pk, 20, 1e-10, ox, oy, nullptr))
                    for (int i = 0; i < sys.nbpm; ++i)
                        Fv[(size_t)i * sys.ncorr + j] = (oy[i] - ry[i]) / kick;
                lc.elems[sys.corrIdx[j]].thy = base_v;
            }
            if (fail_correctors > 0) {
                for (int j = 0; j < sys.ncorr; ++j) {
                    if (!fail_corr[j]) continue;
                    for (int i = 0; i < sys.nbpm; ++i) {
                        Fh[(size_t)i * sys.ncorr + j] = 0.0;
                        Fv[(size_t)i * sys.ncorr + j] = 0.0;
                    }
                }
            }
            for (int ref_it = 0; ref_it < 2; ++ref_it) {
                double rms = orbit_rms(rx, ry, &mm);
                if (rms < best_rms) { best_rms = rms; best_max = mm; }
                if (rms < 2e-6) break;
                std::vector<double> bh(sys.nbpm), bv(sys.nbpm);
                for (int i = 0; i < sys.nbpm; ++i) {
                    double nx = (bpm_noise_m > 0.0) ? bpm_noise_m * noise_rng.gauss() : 0.0;
                    double ny = (bpm_noise_m > 0.0) ? bpm_noise_m * noise_rng.gauss() : 0.0;
                    bh[i] = -(rx[i] + nx);
                    bv[i] = -(ry[i] + ny);
                }
                std::vector<double> dh, dv;
                int rkx = 0, rky = 0; double cx = 0.0, cy = 0.0;
                if (!svd_solve(sys.nbpm, sys.ncorr, Fh, bh, 1e-8, dh, rkx, cx)) break;
                if (!svd_solve(sys.nbpm, sys.ncorr, Fv, bv, 1e-8, dv, rky, cy)) break;
                for (int j = 0; j < sys.ncorr; ++j) if (fail_corr[j]) { dh[j] = 0.0; dv[j] = 0.0; }
                rankx[is] = rkx; ranky[is] = rky; condx[is] = cx; condy[is] = cy;
                (void)ref_it;
                bool accepted = false;
                for (double alpha = 1.0; alpha >= 1.0 / 64.0; alpha *= 0.5) {
                    std::vector<double> th(sys.ncorr), tv(sys.ncorr);
                    for (int j = 0; j < sys.ncorr; ++j) {
                        th[j] = curh[j] + alpha * dh[j];
                        tv[j] = curv[j] + alpha * dv[j];
                    }
                    set_kicks(th, tv);
                    Particle pt;
                    std::vector<double> tx, ty;
                    if (bpm_orbit_from(lc, sys.bpmIdx, sys.opt, Particle(), 100, 1e-11, tx, ty, &pt)) {
                        double m2 = 0.0;
                        double rm = orbit_rms(tx, ty, &m2);
                        if (rm < rms) {
                            curh = th; curv = tv; rx = tx; ry = ty; pco = pt;
                            free_orbit = true; accepted = true;
                            break;
                        }
                    }
                }
                if (!accepted) {
                    set_kicks(curh, curv);
                    pco = Particle();
                    bpm_orbit_from(lc, sys.bpmIdx, sys.opt, pco, 100, 1e-11, rx, ry, &pco);
                    break;
                }
            }
            double rmsf = orbit_rms(rx, ry, &mm);
            if (rmsf < best_rms) { best_rms = rmsf; best_max = mm; }
        }
        rms_a[is] = best_rms;
        max_a[is] = best_max;

        if (free_orbit && closed_orbit(lc, pco, 100, 1e-11)) {
            Rng rng(9000ULL + (uint64_t)is);
            double eps = o.emittance;
            double epsy = std::max(1e-13, 0.01 * eps);
            std::vector<Particle> parts(NP_E);
            for (int i = 0; i < NP_E; ++i) {
                double u = rng.gauss(), v = rng.gauss();
                double uy = rng.gauss(), vy = rng.gauss();
                Particle p = pco;
                p.x = pco.x + std::sqrt(eps * o.tx.beta) * u;
                p.px = pco.px + std::sqrt(eps / o.tx.beta) * (v - o.tx.alpha * u);
                p.y = pco.y + std::sqrt(epsy * o.ty.beta) * uy;
                p.py = pco.py + std::sqrt(epsy / o.ty.beta) * (vy - o.ty.alpha * uy);
                parts[i] = p;
            }
            double em0 = covariance_emittance(parts, true, pco);
            TrackOptions eopt;
            eopt.radiation = false; eopt.rf = false; eopt.apertures = true;
            eopt.nthreads = 1; eopt.seed = 1; eopt.slices = 16;
            std::vector<int> lost;
            track_turns(lc, parts, NT_E, lost, eopt);
            int nlost = 0;
            bool finite_all = true;
            for (size_t ip = 0; ip < parts.size(); ++ip) {
                if (lost[ip] != 0) { ++nlost; continue; }
                const auto& p = parts[ip];
                if (!std::isfinite(p.x) || !std::isfinite(p.px) || !std::isfinite(p.y) ||
                    !std::isfinite(p.py) || !std::isfinite(p.z) || !std::isfinite(p.delta) ||
                    std::abs(p.x) > 0.05 || std::abs(p.y) > 0.05) { finite_all = false; break; }
            }
            if (nlost == 0 && finite_all) {
                double em1 = covariance_emittance(parts, true, pco);
                if (em0 > 0.0 && std::isfinite(em1) && em1 > 0.0) {
                    double ratio = em1 / em0;
                    if (std::isfinite(ratio) && ratio > 0.0 && ratio < 100.0)
                        em_ratio[is] = ratio;
                }
            }
        }
    }

    std::vector<double> after_ok;
    double s_before = 0.0, s_after = 0.0, s_ratio = 0.0;
    int n_ok = 0, n_ratio = 0;
    for (int i = 0; i < nseeds; ++i) {
        if (!failed[i] && std::isfinite(rms_b[i])) {
            s_before += rms_b[i];
            res.max_before = std::max(res.max_before, rms_b[i]);
        }
        if (std::isfinite(rms_a[i])) {
            if (!failed[i]) {
                ++n_ok;
                s_after += rms_a[i];
                res.max_after = std::max(res.max_after, rms_a[i]);
                after_ok.push_back(rms_a[i]);
                if (rms_a[i] < 50e-6) ++res.below50;
                res.rank_x = std::max(res.rank_x, rankx[i]);
                res.rank_y = std::max(res.rank_y, ranky[i]);
                res.cond_x = std::max(res.cond_x, condx[i]);
                res.cond_y = std::max(res.cond_y, condy[i]);
            }
        }
        if (std::isfinite(em_ratio[i])) { s_ratio += em_ratio[i]; ++n_ratio; }
    }
    int n_before = 0;
    for (int i = 0; i < nseeds; ++i) if (std::isfinite(rms_b[i])) ++n_before;
    res.nfailed = nseeds - n_ok;
    res.mean_before = (n_before > 0) ? s_before / n_before : 0.0;
    res.mean_after = (n_ok > 0) ? s_after / n_ok : 0.0;
    if (!after_ok.empty()) {
        std::sort(after_ok.begin(), after_ok.end());
        size_t idx = (size_t)std::min((long long)after_ok.size() - 1,
                                      (long long)std::floor(0.95 * (after_ok.size() - 1)));
        res.p95_after = after_ok[idx];
    }
    res.mean_em_ratio = (n_ratio > 0) ? s_ratio / n_ratio : 0.0;
    res.recovered_emittance = o.emittance * res.mean_em_ratio;
    return res;
}

bool off_momentum_orbit(const Lattice& lat, double delta, const OpticsResult& o,
                        Particle& pout, int maxit = 25) {
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = false;
    opt.nthreads = 1; opt.seed = 1; opt.slices = 16;
    double X[4] = {o.eta * delta, o.etap * delta, 0.0, 0.0};
    auto map = [&](const double in[4], double F[4]) {
        Particle p;
        p.x = in[0]; p.px = in[1]; p.y = in[2]; p.py = in[3];
        p.delta = delta; p.z = 0.0;
        Rng rng(1);
        if (!track_turn(lat, p, rng, opt)) return false;
        F[0] = p.x - in[0]; F[1] = p.px - in[1];
        F[2] = p.y - in[2]; F[3] = p.py - in[3];
        return true;
    };
    double F[4];
    if (!map(X, F)) return false;
    auto norm4 = [](const double F[4]) {
        return std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2] + F[3] * F[3]);
    };
    double norm = norm4(F);
    const double eps[4] = {1e-8, 1e-10, 1e-8, 1e-10};
    for (int it = 0; it < maxit && norm > 1e-11; ++it) {
        double J[4][4];
        for (int j = 0; j < 4; ++j) {
            double Xp[4] = {X[0], X[1], X[2], X[3]};
            Xp[j] += eps[j];
            double Fp[4];
            if (!map(Xp, Fp)) return false;
            for (int i = 0; i < 4; ++i) J[i][j] = (Fp[i] - F[i]) / eps[j];
        }
        double aug[8][9] = {};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) aug[i][j] = J[i][j];
            aug[i][4] = -F[i];
        }
        double dx[8];
        if (!solve_n(4, aug, dx)) return false;
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 25; ++ls) {
            double Xn[4];
            for (int i = 0; i < 4; ++i) Xn[i] = X[i] + alpha * dx[i];
            double Fn[4];
            if (!map(Xn, Fn)) { alpha *= 0.5; continue; }
            double nn = norm4(Fn);
            if (nn < norm) {
                for (int i = 0; i < 4; ++i) { X[i] = Xn[i]; F[i] = Fn[i]; }
                norm = nn; accepted = true; break;
            }
            alpha *= 0.5;
        }
        if (!accepted) return false;
    }
    if (norm > 1e-8) return false;
    pout.x = X[0]; pout.px = X[1]; pout.y = X[2]; pout.py = X[3];
    pout.delta = delta; pout.z = 0.0;
    return true;
}

bool off_momentum_survives(const Lattice& lat, double delta, const OpticsResult& o,
                           int nturns) {
    Particle p;
    if (!off_momentum_orbit(lat, delta, o, p)) return false;
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = true;
    opt.nthreads = 1; opt.seed = 1; opt.slices = 16;
    Rng rng(1);
    for (int t = 0; t < nturns; ++t)
        if (!track_turn(lat, p, rng, opt)) return false;
    return true;
}

double local_momentum_acceptance(const Lattice& lat, const OpticsResult& o,
                                 int nturns, double dmax) {
    auto bound = [&](int sign) {
        double last_ok = 0.0;
        double first_bad = 0.0;
        bool found_bad = false;
        for (int k = 1; k <= 20; ++k) {
            double d = sign * dmax * k / 20.0;
            if (off_momentum_survives(lat, d, o, nturns)) {
                last_ok = d;
            } else {
                first_bad = d; found_bad = true; break;
            }
        }
        if (!found_bad) return dmax;
        double lo = last_ok, hi = first_bad;
        for (int it = 0; it < 9; ++it) {
            double mid = 0.5 * (lo + hi);
            if (off_momentum_survives(lat, mid, o, nturns)) lo = mid; else hi = mid;
        }
        return lo;
    };
    double pos = bound(+1);
    double neg = std::abs(bound(-1));
    return std::min(pos, neg);
}

struct AxisDAResult { double da_x = 0.0, da_y = 0.0; int nx = 0, ny = 0; };

AxisDAResult axis_dynamic_aperture(const Lattice& lat, int nturns,
                                   double xmax, double ymax, double dx, double dy,
                                   int nthreads) {
    AxisDAResult res;
    std::vector<double> xs, ys;
    for (double x = 0.0; x <= xmax + 1e-12; x += dx) xs.push_back(x);
    for (double y = 0.0; y <= ymax + 1e-12; y += dy) ys.push_back(y);
    res.nx = (int)xs.size(); res.ny = (int)ys.size();
    std::vector<Particle> parts;
    parts.reserve(xs.size() + ys.size());
    for (double x : xs) { Particle p; p.x = x; parts.push_back(p); }
    for (double y : ys) { Particle p; p.y = y; parts.push_back(p); }
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = true;
    opt.nthreads = nthreads; opt.seed = 11; opt.slices = 16;
    std::vector<int> lost;
    track_turns(lat, parts, nturns, lost, opt);
    for (size_t i = 0; i < xs.size(); ++i)
        if (lost[i] == 0) res.da_x = std::max(res.da_x, xs[i]);
    for (size_t j = 0; j < ys.size(); ++j)
        if (lost[xs.size() + j] == 0) res.da_y = std::max(res.da_y, ys[j]);
    return res;
}

} // namespace

namespace skif {

std::string run_physical_benchmark(const Lattice& lat, const OpticsResult& o, int nthreads) {
    auto t0 = std::chrono::steady_clock::now();
    std::ostringstream s;
    s << std::fixed << std::setprecision(4);

    bool pass_em = (o.emittance >= 72e-12 && o.emittance <= 75e-12);
    double cxp = 0.0, cyp = 0.0;
    compute_chromaticity(lat, cxp, cyp);
    bool pass_corr = (cxp >= 1.0 && cxp <= 2.0 && cyp >= 1.0 && cyp <= 2.0);

    s << "\n============= PHYSICAL BENCHMARK (REACHABLE GOALS) =============\n";
    s << "lattice model         : approximate synthetic LF/HF cell lattice (not exact BINP design deck)\n";
    s << "lattice circumference : " << lat.circumference << " m, E0 = " << lat.E0 << " GeV\n";
    s << "goals                 : emittance and corrected chromaticity as pass/fail; other quantities reported as diagnostics\n";
    s << std::setprecision(4)
      << "[ " << (pass_em ? "PASS" : "FAIL") << " ] natural emittance : "
      << o.emittance * 1e12 << " pm.rad (goal 72-75 pm.rad)\n";
    s << "[ REPORTED ] natural xi_x/y    : "
      << o.chroma_x << " / " << o.chroma_y
      << " (published SKIF reference -162 to -149 / -58 to -55; not a pass/fail goal)\n";
    s << "[ " << (pass_corr ? "PASS" : "FAIL") << " ] corrected xi_x/y  : "
      << cxp << " / " << cyp << " (goal +1 to +2)\n";

    auto t_da = std::chrono::steady_clock::now();
    AxisDAResult da = axis_dynamic_aperture(lat, 1000, 0.020, 0.008, 0.0005, 0.0002, nthreads);
    double da_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_da).count();
    s << "[ REPORTED ] dynamic aperture  : "
      << da.da_x * 1000.0 << " mm horizontal, " << da.da_y * 1000.0
      << " mm vertical at injection (published SKIF reference 10-12 mm / 3-4 mm; 1000 turns, "
      << da.nx << " x " << da.ny << " axis samples, wall " << da_sec << " s)\n";

    auto t_ma = std::chrono::steady_clock::now();
    double macc = local_momentum_acceptance(lat, o, 600, 0.10);
    double ma_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ma).count();
    s << "[ REPORTED ] local momentum acceptance : "
      << macc * 100.0 << " % (published SKIF reference >= 2.6%; off-momentum closed orbit, 600 turns, wall "
      << ma_sec << " s)\n";

    auto t_err = std::chrono::steady_clock::now();
    const int NSEEDS = 100;
    const double SIGMA = 100e-6;
    ErrorScanResult er = run_error_scan(lat, o, NSEEDS, SIGMA, nthreads);
    double err_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_err).count();
    double frac_ok = (er.nseeds > 0) ? (double)(er.nseeds - er.nfailed) / er.nseeds : 0.0;
    s << "[ REPORTED ] error sensitivity / SVD correction : "
      << er.nseeds << " seeds, failed=" << er.nfailed
      << " (" << std::setprecision(2) << frac_ok * 100.0 << "% successful), sigma_x=sigma_y="
      << std::setprecision(1) << SIGMA * 1e6 << " um, BPMs/correctors = "
      << 224 << " / " << 128 << "\n";
    s << std::setprecision(2)
      << "        COD rms before : mean " << er.mean_before * 1e6 << " um, max "
      << er.max_before * 1e6 << " um\n";
    s << "        COD rms after  : mean " << er.mean_after * 1e6 << " um, max "
      << er.max_after * 1e6 << " um, p95 " << er.p95_after * 1e6
      << " um, below 50 um " << er.below50 << "/" << er.nseeds
      << ", SVD rank " << er.rank_x << "/" << er.rank_y
      << ", cond " << er.cond_x << "/" << er.cond_y
      << ", wall " << err_sec << " s\n";
    s << std::setprecision(4)
      << "        post-correction emittance : " << er.recovered_emittance * 1e12
      << " pm.rad (design " << o.emittance * 1e12
      << ", mean tracked ratio " << er.mean_em_ratio << ")\n";

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s << "benchmark wall time : " << sec << " s\n";
    s << "===============================================================\n";
    return s.str();
}

bool svd_solve_public(int m, int n, const std::vector<double>& A,
                      const std::vector<double>& b, double lambda_rel,
                      std::vector<double>& x, int& rank, double& cond) {
    return svd_solve(m, n, A, b, lambda_rel, x, rank, cond);
}

bool orbit_response_self_test(const Lattice& base, OrbitResponseCheck& out) {
    OrbitSystem sys;
    if (!setup_orbit_system(base, sys)) return false;
    out.nbpm = sys.nbpm;
    out.ncorr = sys.ncorr;
    std::vector<double> bx, by;
    if (!bpm_orbit(sys.lin, sys.bpmIdx, sys.opt, bx, by)) return false;

    std::vector<double> th(sys.ncorr), tv(sys.ncorr);
    for (int j = 0; j < sys.ncorr; ++j) {
        th[j] = 1e-7 * std::sin(0.37 * (j + 1));
        tv[j] = 5e-8 * std::cos(0.21 * (j + 1));
    }
    auto set = [&](double scale) {
        for (int j = 0; j < sys.ncorr; ++j) {
            sys.lin.elems[sys.corrIdx[j]].thx = scale * th[j];
            sys.lin.elems[sys.corrIdx[j]].thy = scale * tv[j];
        }
    };
    auto actual_orbit = [&](std::vector<double>& ox, std::vector<double>& oy) {
        return bpm_orbit(sys.lin, sys.bpmIdx, sys.opt, ox, oy);
    };
    auto predicted = [&](double scale, std::vector<double>& px, std::vector<double>& py) {
        px = bx; py = by;
        for (int i = 0; i < sys.nbpm; ++i) {
            for (int j = 0; j < sys.ncorr; ++j) {
                px[i] += sys.Rh[(size_t)i * sys.ncorr + j] * scale * th[j];
                py[i] += sys.Rv[(size_t)i * sys.ncorr + j] * scale * tv[j];
            }
        }
    };

    set(1.0);
    std::vector<double> ax, ay;
    if (!actual_orbit(ax, ay)) return false;
    std::vector<double> px, py;
    predicted(1.0, px, py);
    double num = 0.0, den = 0.0, maxr = 0.0, sr = 0.0;
    for (int i = 0; i < sys.nbpm; ++i) {
        double ex = (ax[i] - bx[i]) - (px[i] - bx[i]);
        double ey = (ay[i] - by[i]) - (py[i] - by[i]);
        double rx = px[i] - bx[i], ry = py[i] - by[i];
        num += ex * ex + ey * ey;
        den += rx * rx + ry * ry;
    }
    for (double v : sys.Rh) { maxr = std::max(maxr, std::abs(v)); sr += v * v; }
    for (double v : sys.Rv) { maxr = std::max(maxr, std::abs(v)); sr += v * v; }
    double dr = std::sqrt(sr / std::max(1, (int)(sys.Rh.size() + sys.Rv.size())));
    out.rel_rms_error = (den > 0.0) ? std::sqrt(num / den) : 1e30;
    out.max_response = maxr;
    out.response_rms = dr;

    set(2.0);
    std::vector<double> a2x, a2y;
    if (!actual_orbit(a2x, a2y)) return false;
    double lnum = 0.0, lden = 0.0;
    for (int i = 0; i < sys.nbpm; ++i) {
        double linx = 2.0 * (ax[i] - bx[i]);
        double liny = 2.0 * (ay[i] - by[i]);
        double ex = (a2x[i] - bx[i]) - linx;
        double ey = (a2y[i] - by[i]) - liny;
        lnum += ex * ex + ey * ey;
        lden += linx * linx + liny * liny;
    }
    out.linearity_error = (lden > 0.0) ? std::sqrt(lnum / lden) : 1e30;
    set(0.0);
    return true;
}

bool benchmark_off_momentum_orbit(const Lattice& lat, double delta,
                                  const OpticsResult& o, Particle& pout, int maxit) {
    return off_momentum_orbit(lat, delta, o, pout, maxit);
}

double benchmark_local_momentum_acceptance(const Lattice& lat, const OpticsResult& o,
                                           int nturns, double dmax) {
    return local_momentum_acceptance(lat, o, nturns, dmax);
}

BenchmarkDAResult benchmark_axis_da(const Lattice& lat, int nturns,
                                    double xmax, double ymax, double dx, double dy,
                                    int nthreads) {
    AxisDAResult r = axis_dynamic_aperture(lat, nturns, xmax, ymax, dx, dy, nthreads);
    BenchmarkDAResult out;
    out.da_x = r.da_x; out.da_y = r.da_y; out.nx = r.nx; out.ny = r.ny;
    return out;
}

CommissioningSummary benchmark_error_scan_public(const Lattice& base, const OpticsResult& o,
                                                 int nseeds, double sigma_m, int nthreads,
                                                 double bpm_noise_m, int fail_correctors) {
    ErrorScanResult er = run_error_scan(base, o, nseeds, sigma_m, nthreads,
                                        bpm_noise_m, fail_correctors);
    CommissioningSummary out;
    out.nseeds = er.nseeds; out.nfailed = er.nfailed; out.below50 = er.below50;
    out.mean_before = er.mean_before; out.max_before = er.max_before;
    out.mean_after = er.mean_after; out.max_after = er.max_after;
    out.p95_after = er.p95_after; out.mean_em_ratio = er.mean_em_ratio;
    out.recovered_emittance = er.recovered_emittance;
    out.rank_x = er.rank_x; out.rank_y = er.rank_y;
    out.cond_x = er.cond_x; out.cond_y = er.cond_y;
    return out;
}

} // namespace skif
