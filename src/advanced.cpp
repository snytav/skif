#include "skif.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <omp.h>
#include <sstream>
#include <vector>

namespace skif {

namespace {

struct TwissProfile {
    std::vector<double> s, bx, by, ax, ay;
};

static TwissProfile make_twiss_profile(const Lattice& lat, const OpticsResult& o) {
    TwissProfile tp;
    size_t n = lat.elems.size();
    tp.s.resize(n); tp.bx.resize(n); tp.by.resize(n); tp.ax.resize(n); tp.ay.resize(n);
    double bx = o.tx.beta, ax = o.tx.alpha, gx = o.tx.gamma;
    double by = o.ty.beta, ay = o.ty.alpha, gy = o.ty.gamma;
    for (size_t i = 0; i < n; ++i) {
        tp.s[i] = lat.elems[i].s0;
        tp.bx[i] = bx; tp.by[i] = by; tp.ax[i] = ax; tp.ay[i] = ay;
        Mat6 M = element_matrix(lat.elems[i], 0.0, 0.0, false);
        auto prop = [](double& b, double& a, double& g,
                       double m11, double m12, double m21, double m22) {
            double B2 = m11*m11*b - 2.0*m11*m12*a + m12*m12*g;
            double A2 = -m11*m21*b + (m11*m22 + m12*m21)*a - m12*m22*g;
            double G2 = m21*m21*b - 2.0*m21*m22*a + m22*m22*g;
            b = B2; a = A2; g = G2;
        };
        prop(bx, ax, gx, M.a[0][0], M.a[0][1], M.a[1][0], M.a[1][1]);
        prop(by, ay, gy, M.a[2][2], M.a[2][3], M.a[3][2], M.a[3][3]);
    }
    return tp;
}

static double periodic_interp(const std::vector<double>& s, const std::vector<double>& v,
                              double C, double x) {
    int n = (int)s.size();
    if (n == 0) return 0.0;
    while (x < 0.0) x += C;
    while (x >= C) x -= C;
    int hi = (int)(std::upper_bound(s.begin(), s.end(), x) - s.begin());
    if (hi <= 0) {
        double x0 = s[n-1] - C, y0 = v[n-1];
        double x1 = s[0], y1 = v[0];
        double t = (x1 > x0) ? (x - x0)/(x1 - x0) : 0.0;
        return y0 + t*(y1 - y0);
    }
    if (hi >= n) {
        double x0 = s[n-1], y0 = v[n-1];
        double x1 = s[0] + C, y1 = v[0];
        double t = (x1 > x0) ? (x - x0)/(x1 - x0) : 0.0;
        return y0 + t*(y1 - y0);
    }
    double x0 = s[hi-1], y0 = v[hi-1];
    double x1 = s[hi], y1 = v[hi];
    double t = (x1 > x0) ? (x - x0)/(x1 - x0) : 0.0;
    return y0 + t*(y1 - y0);
}

static double sigma_z_matched(const Lattice& lat, const OpticsResult& o) {
    double freq = 357.0e6, volt = 0.0;
    for (const auto& e : lat.elems)
        if (e.type == EType::RF) { freq = e.freq; volt = e.volt; break; }
    if (volt <= 0.0) volt = 2.0 * std::max(o.U0, 1e-9) * 1.0e9;
    double vnorm = volt / (lat.E0 * 1.0e9);
    double sinph = std::min(0.99, std::max(0.01, o.U0 / std::max(volt * 1e-9, 1e-12)));
    double cosph = std::sqrt(std::max(0.0, 1.0 - sinph * sinph));
    double h = std::max(1.0, std::round(freq * lat.circumference / CLIGHT));
    double nu_s = std::sqrt(std::max(0.0, h * std::abs(o.alpha_c) * vnorm / TWOPI * cosph));
    double R = lat.circumference / TWOPI;
    double sz = (nu_s > 1e-9) ? std::abs(o.alpha_c) * o.sigma_delta * R / nu_s : 0.004;
    if (!(sz > 1e-5) || sz > 1.0) sz = 0.004;
    return sz;
}

static Lattice insert_ids(const Lattice& base, int nids, double L,
                          double K1, double K1s) {
    Lattice out = base;
    std::vector<Element> ne;
    ne.reserve(base.elems.size() + nids);
    int n = (int)base.elems.size();
    std::vector<int> pos;
    for (int k = 1; k <= nids; ++k) {
        int idx = (int)((long long)k * n / (nids + 1));
        pos.push_back(idx);
    }
    std::sort(pos.begin(), pos.end());
    size_t pi = 0;
    for (int i = 0; i < n; ++i) {
        while (pi < pos.size() && pos[pi] == i) {
            Element u;
            u.type = EType::Undulator;
            u.name = "ID";
            u.L = L; u.K1 = K1; u.K1s = K1s;
            ne.push_back(u);
            ++pi;
        }
        ne.push_back(base.elems[i]);
    }
    out.elems = ne;
    compute_positions(out);
    return out;
}

static double chain_rms(const std::vector<double>& a) {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (double v : a) s += v*v;
    return std::sqrt(s / a.size());
}

struct LocalMAProfile {
    int nsamp = 0;
    std::vector<double> s_m, eta, eta_p, beta_x, beta_y;
    std::vector<double> dpos, dneg, dacc;
    std::vector<double> sigma_x, sigma_xp, sigma_y, sigma_z, rate_local, rate_weight;
    double tau_s = 0.0;
    double avg_dacc = 0.0;
    double min_dacc = 0.0;
    double max_dacc = 0.0;
};

static LocalMAProfile compute_local_ma_profile(const Lattice& lat, const OpticsResult& o,
                                               int nthreads) {
    LocalMAProfile prof;
    const int nsamp = 8;
    const int nturns = 80;
    const double dmax = 0.10, dstep = 0.005;
    int n = (int)lat.elems.size();
    int sp_len = std::max(1, n / 16);
    prof.nsamp = nsamp;
    prof.s_m.resize(nsamp); prof.eta.resize(nsamp); prof.eta_p.resize(nsamp);
    prof.beta_x.resize(nsamp); prof.beta_y.resize(nsamp);
    prof.dpos.assign(nsamp, 0.0); prof.dneg.assign(nsamp, 0.0);
    prof.dacc.assign(nsamp, 0.0);

    std::vector<double> eta_all;
    compute_local_dispersion(lat, eta_all);
    TwissProfile tp = make_twiss_profile(lat, o);

    std::vector<int> idxs(nsamp);
    for (int k = 0; k < nsamp; ++k) {
        int idx = (int)((long long)k * sp_len / nsamp);
        if (idx >= n) idx = n - 1;
        idxs[k] = idx;
        prof.s_m[k] = lat.elems[idx].s0;
        prof.eta[k] = (idx < (int)eta_all.size()) ? eta_all[idx] : 0.0;
        prof.beta_x[k] = tp.bx[idx];
        prof.beta_y[k] = tp.by[idx];
        int ip = (idx + 1) % n, im = (idx - 1 + n) % n;
        double sp = lat.elems[ip].s0, sm = lat.elems[im].s0;
        if (ip <= idx) sp += lat.circumference;
        if (im >= idx) sm -= lat.circumference;
        double ds = sp - sm;
        double ep = (ip < (int)eta_all.size()) ? eta_all[ip] : 0.0;
        double em = (im < (int)eta_all.size()) ? eta_all[im] : 0.0;
        prof.eta_p[k] = (std::abs(ds) > 1e-12) ? (ep - em) / ds : 0.0;
    }

    std::vector<double> dgrid;
    for (double d = -dmax; d <= dmax + 0.5*dstep; d += dstep) dgrid.push_back(d);
    int nd = (int)dgrid.size();
    std::vector<char> alive((size_t)nsamp * nd, 0);
    int total = nsamp * nd;
    #pragma omp parallel for schedule(dynamic, 4) num_threads(std::max(1, nthreads))
    for (int task = 0; task < total; ++task) {
        int is = task / nd, id = task % nd;
        int idx = idxs[is];
        Particle p;
        p.x = prof.eta[is] * dgrid[id];
        p.px = prof.eta_p[is] * dgrid[id];
        p.y = 0.0; p.py = 0.0; p.z = 0.0;
        p.delta = dgrid[id];
        Rng rng(70000ULL + (uint64_t)task);
        TrackOptions opt;
        opt.radiation = false; opt.rf = false; opt.apertures = true;
        opt.nthreads = 1; opt.seed = 70000ULL + (uint64_t)task;
        bool ok = true;
        for (int t = 0; t < nturns; ++t) {
            if (!track_turn_from_index(lat, p, rng, opt, idx)) { ok = false; break; }
        }
        alive[(size_t)is * nd + id] = ok ? 1 : 0;
    }
    for (int is = 0; is < nsamp; ++is) {
        double dp = 0.0, dn = 0.0;
        for (int id = 0; id < nd; ++id) {
            if (!alive[(size_t)is * nd + id]) continue;
            double d = dgrid[id];
            if (d > 0.0) dp = std::max(dp, d);
            if (d < 0.0) dn = std::min(dn, d);
        }
        prof.dpos[is] = dp;
        prof.dneg[is] = dn;
        prof.dacc[is] = std::min(dp, -dn);
        if (!(prof.dacc[is] > 0.0)) prof.dacc[is] = 0.0;
    }

    double sd = std::max(1e-6, o.sigma_delta);
    double eps_x = o.emittance;
    double eps_y = std::max(1e-13, 0.01 * eps_x);
    double sz = sigma_z_matched(lat, o);
    double gamma = lat.gamma;
    double re = 2.8179403262e-15;
    double echarge = 1.602176634e-19;
    double f_rev = CLIGHT / lat.circumference;
    double I_beam_A = 0.4;
    int n_bunch = 567;
    double N_b = I_beam_A / (echarge * f_rev * std::max(1, n_bunch));
    prof.sigma_x.resize(nsamp); prof.sigma_xp.resize(nsamp);
    prof.sigma_y.resize(nsamp); prof.sigma_z.assign(nsamp, sz);
    prof.rate_local.resize(nsamp); prof.rate_weight.resize(nsamp);
    double sum_rate_w = 0.0, sum_dacc = 0.0, sum_w = 0.0;
    for (int is = 0; is < nsamp; ++is) {
        int idx = idxs[is];
        double bx = prof.beta_x[is], ax = tp.ax[idx];
        double gx = (bx > 0.0) ? (1.0 + ax*ax) / bx : 0.0;
        double sx = std::sqrt(std::max(0.0, eps_x * bx) +
                              std::pow(prof.eta[is] * sd, 2));
        double sxp = std::sqrt(std::max(0.0, eps_x * gx) +
                               std::pow(prof.eta_p[is] * sd, 2));
        double sy = std::sqrt(std::max(0.0, eps_y * prof.beta_y[is]));
        sx = std::max(sx, 1e-7); sy = std::max(sy, 1e-7);
        sxp = std::max(sxp, 1e-9);
        prof.sigma_x[is] = sx; prof.sigma_xp[is] = sxp; prof.sigma_y[is] = sy;
        double pref = (re*re*CLIGHT*N_b) /
                      (8.0*PI*gamma*gamma*gamma*sx*sy*std::max(sz, 1e-5));
        // Approximate Piwinski-style Touschek loss factor.  The invariant
        // xi = (delta_acc/(gamma*sigma_x'))^2 is kept finite (unlike the
        // earlier exp(-delta_acc/(2*sigma_delta)) model, which underflows for
        // small sigma_delta and large acceptance).
        double xi = std::pow(prof.dacc[is] / (gamma * sxp), 2);
        double F = std::pow(prof.dacc[is] / sxp, 2) * std::exp(-0.5 * xi);
        if (!(F > 0.0) || !std::isfinite(F)) F = 0.0;
        prof.rate_local[is] = pref * F;
        int inext = (is + 1) % nsamp;
        double ds = prof.s_m[inext] - prof.s_m[is];
        if (is == nsamp - 1) ds += prof.s_m[0] + lat.circumference - prof.s_m[is];
        if (ds < 0.0) ds += lat.circumference;
        if (ds <= 0.0) ds = lat.circumference / 16.0 / nsamp;
        prof.rate_weight[is] = ds;
        sum_rate_w += prof.rate_local[is] * ds;
        sum_dacc += prof.dacc[is] * ds;
        sum_w += ds;
    }
    double rate_total = (sum_w > 0.0) ? sum_rate_w / sum_w : 0.0;
    prof.tau_s = (rate_total > 1e-30) ? 1.0 / rate_total : 1e30;
    prof.avg_dacc = (sum_w > 0.0) ? sum_dacc / sum_w : 0.0;
    prof.min_dacc = *std::min_element(prof.dacc.begin(), prof.dacc.end());
    prof.max_dacc = *std::max_element(prof.dacc.begin(), prof.dacc.end());
    return prof;
}

struct FmaWebSummary {
    int alive = 0;
    double nux_avg = 0.0, nuy_avg = 0.0;
    double mean_logD = 0.0, min_logD = 0.0, max_logD = 0.0;
    int chaotic = 0;
    int best_m = 0, best_n = 0, best_p = 0, best_order = 0;
    double best_dist = 1e9;
    std::vector<FmaPoint> fma;
};

static FmaWebSummary compute_fma_web(const Lattice& lat, int nthreads) {
    FmaWebSummary w;
    int ntx = 9, nty = 7;
    double xr = 0.010, yr = 0.004;
    std::vector<double> xs(ntx), ys(nty);
    for (int i = 0; i < ntx; ++i) xs[i] = -xr + 2.0*xr*i/(ntx-1);
    for (int j = 0; j < nty; ++j) ys[j] = -yr + 2.0*yr*j/(nty-1);
    frequency_map(lat, xs, ys, 512, w.fma, nthreads, 3);
    double sD = 0.0, sNx = 0.0, sNy = 0.0;
    w.min_logD = 1e9; w.max_logD = -1e9;
    int ntune = 0;
    for (const auto& p : w.fma) {
        if (!std::isfinite(p.logD)) continue;
        ++w.alive; sD += p.logD;
        w.min_logD = std::min(w.min_logD, p.logD);
        w.max_logD = std::max(w.max_logD, p.logD);
        if (p.logD > -3.0) ++w.chaotic;
        if (std::isfinite(p.nux) && std::isfinite(p.nuy)) {
            ++ntune; sNx += p.nux; sNy += p.nuy;
        }
    }
    if (w.alive > 0) w.mean_logD = sD / w.alive;
    if (ntune > 0) { w.nux_avg = sNx / ntune; w.nuy_avg = sNy / ntune; }
    for (int m = -4; m <= 4; ++m) {
        for (int nres = -4; nres <= 4; ++nres) {
            if (m == 0 && nres == 0) continue;
            double val = m * w.nux_avg + nres * w.nuy_avg;
            int p = (int)std::llround(val);
            double dist = std::abs(val - p);
            if (dist < w.best_dist) {
                w.best_dist = dist; w.best_m = m; w.best_n = nres;
                w.best_p = p; w.best_order = std::abs(m) + std::abs(nres);
            }
        }
    }
    return w;
}

static void write_csv_fma(const FmaWebSummary& w) {
    std::ofstream f("out/fma.csv");
    f << "x0_m,y0_m,nux_frac,nuy_frac,log10_diffusion\n" << std::setprecision(8);
    for (const auto& p : w.fma)
        f << p.x0 << "," << p.y0 << "," << p.nux << "," << p.nuy << "," << p.logD << "\n";
    std::ofstream r("out/resonance_web.csv");
    r << "x0_m,y0_m,nux_frac,nuy_frac,log10_diffusion,nearest_m,nearest_n,nearest_p,order,dist\n"
      << std::setprecision(8);
    for (const auto& p : w.fma) {
        if (!std::isfinite(p.logD)) continue;
        double best = 1e9; int bm = 0, bn = 0, bp = 0, bo = 0;
        for (int m = -4; m <= 4; ++m) {
            for (int n = -4; n <= 4; ++n) {
                if (m == 0 && n == 0) continue;
                double val = m*p.nux + n*p.nuy;
                int pp = (int)std::llround(val);
                double d = std::abs(val - pp);
                if (d < best) { best = d; bm = m; bn = n; bp = pp; bo = std::abs(m)+std::abs(n); }
            }
        }
        r << p.x0 << "," << p.y0 << "," << p.nux << "," << p.nuy << "," << p.logD
          << "," << bm << "," << bn << "," << bp << "," << bo << "," << best << "\n";
    }
}

struct IdResult {
    int nids = 8;
    double L = 2.0, K1 = -0.005, K1s = 0.0015;
    double nux0 = 0.0, nuy0 = 0.0, nux1 = 0.0, nuy1 = 0.0;
    double dnx = 0.0, dny = 0.0;
    double bb_x_rms = 0.0, bb_x_max = 0.0, bb_y_rms = 0.0, bb_y_max = 0.0;
    double coupling = 0.0, eps_ratio = 0.0;
    double da_x0 = 0.0, da_y0 = 0.0, da_x1 = 0.0, da_y1 = 0.0;
    std::vector<double> s, bx0, bx1, by0, by1;
};

static IdResult compute_id_perturbation(const Lattice& lat, int nthreads) {
    IdResult r;
    Lattice base = lat;
    OpticsResult ob = compute_optics(base);
    r.nux0 = ob.nux; r.nuy0 = ob.nuy;
    TwissProfile tpb = make_twiss_profile(base, ob);
    Lattice lid = insert_ids(base, r.nids, r.L, r.K1, 0.0);
    OpticsResult oid = compute_optics(lid);
    r.nux1 = oid.nux; r.nuy1 = oid.nuy;
    r.dnx = oid.nux - ob.nux; r.dny = oid.nuy - ob.nuy;
    TwissProfile tpi = make_twiss_profile(lid, oid);
    double C = base.circumference;
    const int np = 128;
    r.s.resize(np); r.bx0.resize(np); r.bx1.resize(np); r.by0.resize(np); r.by1.resize(np);
    double sx2 = 0.0, sy2 = 0.0;
    double dbx_max_abs = 0.0, dby_max_abs = 0.0;
    for (int k = 0; k < np; ++k) {
        double s = C * k / np;
        double bx0 = periodic_interp(tpb.s, tpb.bx, C, s);
        double by0 = periodic_interp(tpb.s, tpb.by, C, s);
        double bx1 = periodic_interp(tpi.s, tpi.bx, C, s);
        double by1 = periodic_interp(tpi.s, tpi.by, C, s);
        r.s[k] = s; r.bx0[k] = bx0; r.bx1[k] = bx1; r.by0[k] = by0; r.by1[k] = by1;
        double dbx = (bx0 > 0.0) ? (bx1 - bx0) / bx0 : 0.0;
        double dby = (by0 > 0.0) ? (by1 - by0) / by0 : 0.0;
        sx2 += dbx * dbx; sy2 += dby * dby;
        dbx_max_abs = std::max(dbx_max_abs, std::abs(dbx));
        dby_max_abs = std::max(dby_max_abs, std::abs(dby));
    }
    r.bb_x_rms = 100.0 * std::sqrt(sx2 / np);
    r.bb_y_rms = 100.0 * std::sqrt(sy2 / np);
    r.bb_x_max = 100.0 * dbx_max_abs;
    r.bb_y_max = 100.0 * dby_max_abs;

    // Estimate weak x-y coupling from a skew-gradient ID model.
    Lattice lsk = insert_ids(base, r.nids, r.L, r.K1, r.K1s);
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = false;
    opt.nthreads = 1; opt.seed = 1; opt.slices = 16;
    auto map4 = [&](const double in[4], double out[4]) -> bool {
        Particle p; p.x = in[0]; p.px = in[1]; p.y = in[2]; p.py = in[3];
        Rng rng(1);
        if (!track_turn(lsk, p, rng, opt)) return false;
        out[0] = p.x; out[1] = p.px; out[2] = p.y; out[3] = p.py;
        return true;
    };
    const double base_in[4] = {0,0,0,0};
    double base_out[4];
    double M4[4][4] = {{0}};
    bool jac_ok = map4(base_in, base_out);
    if (jac_ok) {
        const double eps = 1e-7;
        for (int j = 0; j < 4; ++j) {
            double in[4] = {0,0,0,0};
            in[j] = eps;
            double out[4];
            if (!map4(in, out)) { jac_ok = false; break; }
            for (int i = 0; i < 4; ++i) M4[i][j] = (out[i] - base_out[i]) / eps;
        }
    }
    if (jac_ok) {
        double B[4] = {
            std::sqrt(ob.tx.beta), 1.0 / std::sqrt(ob.tx.beta),
            std::sqrt(ob.ty.beta), 1.0 / std::sqrt(ob.ty.beta)
        };
        double Rn[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                Rn[i][j] = M4[i][j] * B[j] / B[i];
        double c2 = 0.0;
        for (int i = 0; i < 2; ++i)
            for (int j = 2; j < 4; ++j)
                c2 += Rn[i][j]*Rn[i][j] + Rn[j][i]*Rn[j][i];
        r.coupling = 0.5 * std::sqrt(c2);
        r.eps_ratio = (r.coupling * r.coupling) / (1.0 + r.coupling * r.coupling);
    }

    BenchmarkDAResult d0 = benchmark_axis_da(base, 400, 0.012, 0.004, 0.001, 0.0005, nthreads);
    BenchmarkDAResult d1 = benchmark_axis_da(lid, 400, 0.012, 0.004, 0.001, 0.0005, nthreads);
    r.da_x0 = d0.da_x; r.da_y0 = d0.da_y;
    r.da_x1 = d1.da_x; r.da_y1 = d1.da_y;
    return r;
}

struct InjectionResult {
    std::vector<double> xinj_mm;
    std::vector<int> n_inj, n_surv;
    std::vector<double> capture_pct, residual_um;
};

static InjectionResult compute_injection_capture(const Lattice& lat, int nthreads) {
    InjectionResult r;
    const double xlist[] = {-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0};
    const int npart = 4;
    const int nturns = 600;
    int nx = (int)(sizeof(xlist)/sizeof(xlist[0]));
    int total = nx * npart;
    std::vector<char> alive(total, 0);
    std::vector<double> osc(total, 0.0);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(std::max(1, nthreads))
    for (int task = 0; task < total; ++task) {
        int ix = task / npart, ip = task % npart;
        double x0 = xlist[ix] * 1e-3;
        Rng rng(81000ULL + (uint64_t)task * 7919ULL);
        Particle p;
        p.x = x0 + 0.10e-3 * rng.gauss();
        p.px = 0.05e-3 * rng.gauss();
        p.y = 0.10e-3 * rng.gauss();
        p.py = 0.05e-3 * rng.gauss();
        p.delta = 0.0002 * rng.gauss();
        p.z = 0.0;
        TrackOptions opt;
        // Injection capture: transverse survival in the nonlinear lattice.
        // RF is disabled here because this approximate lattice's longitudinal bucket
        // is not stable in the current RF setup; capture is reported as transverse DA.
        opt.radiation = false; opt.rf = false; opt.apertures = true;
        opt.nthreads = 1; opt.seed = 81000ULL + (uint64_t)task; opt.slices = 16;
        std::vector<double> xlast;
        xlast.reserve(100);
        bool ok = true;
        for (int t = 1; t <= nturns; ++t) {
            if (!track_turn(lat, p, rng, opt)) { ok = false; break; }
            if (t > nturns - 100) xlast.push_back(p.x);
        }
        if (ok) {
            alive[task] = 1;
            double mean = 0.0;
            for (double v : xlast) mean += v;
            if (!xlast.empty()) mean /= (double)xlast.size();
            double s2 = 0.0;
            for (double v : xlast) s2 += (v - mean)*(v - mean);
            osc[task] = (!xlast.empty()) ? std::sqrt(s2 / xlast.size()) : 0.0;
        }
    }
    r.xinj_mm.resize(nx); r.n_inj.assign(nx, npart); r.n_surv.assign(nx, 0);
    r.capture_pct.assign(nx, 0.0); r.residual_um.assign(nx, 0.0);
    for (int ix = 0; ix < nx; ++ix) {
        r.xinj_mm[ix] = xlist[ix];
        double s2 = 0.0; int ns = 0;
        for (int ip = 0; ip < npart; ++ip) {
            int task = ix * npart + ip;
            if (alive[task]) { ++ns; s2 += osc[task]*osc[task]; }
        }
        r.n_surv[ix] = ns;
        r.capture_pct[ix] = 100.0 * ns / npart;
        r.residual_um[ix] = (ns > 0) ? 1e6 * std::sqrt(s2 / ns) : 0.0;
    }
    return r;
}

struct CommissioningRow {
    double sigma_um = 0.0;
    double bpm_noise_um = 0.0;
    int n_fail_corr = 0;
    CommissioningSummary s;
};

static std::vector<CommissioningRow> compute_commissioning_scan(const Lattice& lat,
                                                                 const OpticsResult& o,
                                                                 int nthreads) {
    std::vector<CommissioningRow> rows;
    const int NSEEDS = 10; // increase for production "virtual commissioning" (e.g. 200+)
    const double sigmas[] = {50.0, 100.0, 150.0, 200.0, 250.0};
    for (double su : sigmas) {
        CommissioningRow row;
        row.sigma_um = su;
        row.s = benchmark_error_scan_public(lat, o, NSEEDS, su * 1e-6, nthreads);
        rows.push_back(row);
    }
    {
        CommissioningRow row;
        row.sigma_um = 100.0; row.bpm_noise_um = 10.0;
        row.s = benchmark_error_scan_public(lat, o, NSEEDS, 100e-6, nthreads, 10e-6, 0);
        rows.push_back(row);
    }
    {
        CommissioningRow row;
        row.sigma_um = 100.0; row.n_fail_corr = 8;
        row.s = benchmark_error_scan_public(lat, o, NSEEDS, 100e-6, nthreads, 0.0, 8);
        rows.push_back(row);
    }
    {
        CommissioningRow row;
        row.sigma_um = 100.0; row.bpm_noise_um = 10.0; row.n_fail_corr = 8;
        row.s = benchmark_error_scan_public(lat, o, NSEEDS, 100e-6, nthreads, 10e-6, 8);
        rows.push_back(row);
    }
    return rows;
}

struct BrillianceRow {
    double E_keV = 0.0;
    double lambda_m = 0.0;
    double sigma_r = 0.0, sigma_rp = 0.0;
    double sx_eff = 0.0, sxp_eff = 0.0, sy_eff = 0.0, syp_eff = 0.0;
    double coh_x = 0.0, coh_y = 0.0, coh = 0.0;
    double brilliance_rel = 0.0;
};

static std::vector<BrillianceRow> compute_brilliance_table(const Lattice& lat,
                                                           const OpticsResult& o) {
    (void)lat;
    std::vector<BrillianceRow> rows;
    const double energies[] = {1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 40.0};
    double eps_x = o.emittance;
    double eps_y = std::max(1e-13, 0.01 * eps_x); // assumed 1% coupling
    double sd = std::max(1e-6, o.sigma_delta);
    double sx = std::sqrt(std::max(0.0, eps_x * o.tx.beta) + std::pow(o.eta * sd, 2));
    double sxp = std::sqrt(std::max(0.0, eps_x * o.tx.gamma) + std::pow(o.etap * sd, 2));
    double sy = std::sqrt(std::max(0.0, eps_y * o.ty.beta));
    double syp = std::sqrt(std::max(0.0, eps_y * o.ty.gamma));
    const double L = 2.0; // representative 2 m insertion device
    double b10 = 0.0;
    for (double E : energies) {
        BrillianceRow r;
        r.E_keV = E;
        r.lambda_m = 1.23984198e-9 / E;
        r.sigma_r = std::sqrt(r.lambda_m * L / (2.0 * PI));
        r.sigma_rp = std::sqrt(r.lambda_m / (2.0 * L));
        r.sx_eff = std::sqrt(sx*sx + r.sigma_r*r.sigma_r);
        r.sxp_eff = std::sqrt(sxp*sxp + r.sigma_rp*r.sigma_rp);
        r.sy_eff = std::sqrt(sy*sy + r.sigma_r*r.sigma_r);
        r.syp_eff = std::sqrt(syp*syp + r.sigma_rp*r.sigma_rp);
        r.coh_x = (r.sx_eff*r.sxp_eff > 0.0) ? (r.sigma_r*r.sigma_rp)/(r.sx_eff*r.sxp_eff) : 0.0;
        r.coh_y = (r.sy_eff*r.syp_eff > 0.0) ? (r.sigma_r*r.sigma_rp)/(r.sy_eff*r.syp_eff) : 0.0;
        r.coh_x = std::min(1.0, std::max(0.0, r.coh_x));
        r.coh_y = std::min(1.0, std::max(0.0, r.coh_y));
        r.coh = std::sqrt(r.coh_x * r.coh_y);
        double denom = r.sx_eff * r.sy_eff * r.sxp_eff * r.syp_eff;
        r.brilliance_rel = (denom > 0.0) ? 1.0 / denom : 0.0;
        if (std::abs(E - 10.0) < 1e-9) b10 = r.brilliance_rel;
        rows.push_back(r);
    }
    if (b10 > 0.0) {
        for (auto& r : rows) r.brilliance_rel /= b10;
    }
    return rows;
}

} // namespace

std::string run_advanced_physics(const Lattice& lat, const OpticsResult& o, int nthreads) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4);
    out << "\n================ SECTION 7 ADVANCED PHYSICS ================\n";
    out << "lattice model : approximate synthetic 16-superperiod mTME lattice\n";
    out << "scope         : local MA/Touschek, FMA/resonance web, ID perturbations,\n";
    out << "                top-up injection capture, commissioning envelopes, brilliance\n\n";

    // 1. Local momentum acceptance profile + Touschek lifetime
    auto t0 = std::chrono::steady_clock::now();
    LocalMAProfile prof = compute_local_ma_profile(lat, o, nthreads);
    {
        std::ofstream f("out/ma_profile.csv");
        f << "s_m,element_index,delta_acc_pos,delta_acc_neg,delta_acc,beta_x_m,beta_y_m,eta_m\n"
          << std::setprecision(8);
        for (int i = 0; i < prof.nsamp; ++i) {
            int idx = (int)((long long)i * std::max(1, (int)lat.elems.size()/16) / prof.nsamp);
            f << prof.s_m[i] << "," << idx << "," << prof.dpos[i] << "," << prof.dneg[i]
              << "," << prof.dacc[i] << "," << prof.beta_x[i] << "," << prof.beta_y[i]
              << "," << prof.eta[i] << "\n";
        }
        std::ofstream t("out/touschek_profile.csv");
        t << "s_m,delta_acc,sigma_x_um,sigma_xp_urad,sigma_y_um,sigma_z_m,local_rate_per_s,ds_weight_m\n"
          << std::setprecision(8);
        for (int i = 0; i < prof.nsamp; ++i) {
            t << prof.s_m[i] << "," << prof.dacc[i] << "," << prof.sigma_x[i]*1e6 << ","
              << prof.sigma_xp[i]*1e6 << "," << prof.sigma_y[i]*1e6 << "," << prof.sigma_z[i] << ","
              << prof.rate_local[i] << "," << prof.rate_weight[i] << "\n";
        }
    }
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 1) LOCAL MOMENTUM ACCEPTANCE + TOUSCHEK LIFETIME ----\n";
        out << "samples around one superperiod : " << prof.nsamp << "\n";
        out << "local delta_acc (min/avg/max)  : " << prof.min_dacc*100.0 << " / "
            << prof.avg_dacc*100.0 << " / " << prof.max_dacc*100.0 << " %\n";
        out << "matched sigma_z                : " << prof.sigma_z[0] << " m\n";
        out << "Touschek lifetime (400 mA, 567 bunches) : " << prof.tau_s << " s ("
            << prof.tau_s/3600.0 << " h)\n";
        out << "data written to out/ma_profile.csv and out/touschek_profile.csv\n";
        out << "wall time : " << secs << " s\n\n";
    }

    // 2. FMA / resonance web
    t0 = std::chrono::steady_clock::now();
    FmaWebSummary web = compute_fma_web(lat, nthreads);
    write_csv_fma(web);
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 2) FMA / RESONANCE WEB ----\n";
        out << "grid               : 9 x 7 over +/-10 x +/-4 mm, 512 turns\n";
        out << "surviving points   : " << web.alive << " / " << web.fma.size() << "\n";
        out << "avg fractional tune: nu_x=" << web.nux_avg << "  nu_y=" << web.nuy_avg << "\n";
        out << "log10(diffusion)   : mean=" << web.mean_logD << "  min=" << web.min_logD
            << "  max=" << web.max_logD << "  (D>-3 points: " << web.chaotic << ")\n";
        out << "nearest low-order resonance to avg tune : " << web.best_m << "*nu_x + "
            << web.best_n << "*nu_y = " << web.best_p << "  (order " << web.best_order
            << ", dist " << web.best_dist << ")\n";
        out << "data written to out/fma.csv and out/resonance_web.csv\n";
        out << "wall time : " << secs << " s\n\n";
    }

    // 3. Insertion-device perturbations / dynamic beta beating
    t0 = std::chrono::steady_clock::now();
    IdResult id = compute_id_perturbation(lat, nthreads);
    {
        std::ofstream f("out/beta_beat.csv");
        f << "s_m,beta_x_base_m,beta_x_id_m,dbeta_beta_x_pct,beta_y_base_m,beta_y_id_m,dbeta_beta_y_pct\n"
          << std::setprecision(8);
        for (size_t k = 0; k < id.s.size(); ++k) {
            double dbx = (id.bx0[k] > 0.0) ? 100.0*(id.bx1[k]-id.bx0[k])/id.bx0[k] : 0.0;
            double dby = (id.by0[k] > 0.0) ? 100.0*(id.by1[k]-id.by0[k])/id.by0[k] : 0.0;
            f << id.s[k] << "," << id.bx0[k] << "," << id.bx1[k] << "," << dbx << ","
              << id.by0[k] << "," << id.by1[k] << "," << dby << "\n";
        }
        std::ofstream s("out/id_summary.csv");
        s << "n_ids,id_length_m,K1_per_m2,K1s_per_m2,nux0,nuy0,nux1,nuy1,dnux,dnuy,"
             "beta_beat_x_rms_pct,beta_beat_x_max_pct,beta_beat_y_rms_pct,beta_beat_y_max_pct,"
             "coupling_coeff,eps_y_over_eps_x_est,da_x_base_mm,da_y_base_mm,da_x_id_mm,da_y_id_mm\n"
          << std::setprecision(8);
        s << id.nids << "," << id.L << "," << id.K1 << "," << id.K1s << ","
          << id.nux0 << "," << id.nuy0 << "," << id.nux1 << "," << id.nuy1 << ","
          << id.dnx << "," << id.dny << "," << id.bb_x_rms << "," << id.bb_x_max << ","
          << id.bb_y_rms << "," << id.bb_y_max << "," << id.coupling << "," << id.eps_ratio
          << "," << id.da_x0*1000.0 << "," << id.da_y0*1000.0 << ","
          << id.da_x1*1000.0 << "," << id.da_y1*1000.0 << "\n";
    }
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 3) INSERTION-DEVICE PERTURBATIONS / BETA BEATING ----\n";
        out << "ID model           : " << id.nids << " IDs, L=" << id.L
            << " m, K1=" << id.K1 << " 1/m^2 (vertical focusing), K1s=" << id.K1s
            << " 1/m^2\n";
        out << "tune shift         : dnu_x=" << id.dnx << "  dnu_y=" << id.dny << "\n";
        out << "dynamic beta beat  : x RMS=" << id.bb_x_rms << "%, max=" << id.bb_x_max
            << "%; y RMS=" << id.bb_y_rms << "%, max=" << id.bb_y_max << "%\n";
        out << "weak-coupling est. : |C|=" << id.coupling << "  eps_y/eps_x~"
            << id.eps_ratio << " (skew-gradient ID model)\n";
        out << "axis DA (400 turns): base " << id.da_x0*1000.0 << " / " << id.da_y0*1000.0
            << " mm, with IDs " << id.da_x1*1000.0 << " / " << id.da_y1*1000.0 << " mm\n";
        out << "data written to out/beta_beat.csv and out/id_summary.csv\n";
        out << "wall time : " << secs << " s\n\n";
    }

    // 4. Off-axis top-up injection capture
    t0 = std::chrono::steady_clock::now();
    InjectionResult inj = compute_injection_capture(lat, nthreads);
    {
        std::ofstream f("out/injection_capture.csv");
        f << "x_inj_mm,n_injected,n_survived,capture_pct,residual_osc_rms_um\n"
          << std::setprecision(6);
        for (size_t i = 0; i < inj.xinj_mm.size(); ++i)
            f << inj.xinj_mm[i] << "," << inj.n_inj[i] << "," << inj.n_surv[i] << ","
              << inj.capture_pct[i] << "," << inj.residual_um[i] << "\n";
    }
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 4) OFF-AXIS TOP-UP INJECTION CAPTURE ----\n";
        out << "injection scan     : x_inj = -12 ... 0 mm, 4 particles/point, 600 turns\n";
        out << "capture efficiency : ";
        for (size_t i = 0; i < inj.xinj_mm.size(); ++i) {
            if (i) out << "  ";
            out << std::setprecision(1) << inj.xinj_mm[i] << "mm:" << inj.capture_pct[i] << "%";
        }
        out << "\n";
        out << "residual dipole oscillation (RMS over last 100 turns):\n";
        out << std::setprecision(2);
        for (size_t i = 0; i < inj.xinj_mm.size(); ++i) {
            out << "  x_inj=" << inj.xinj_mm[i] << " mm : " << inj.capture_pct[i]
                << "% captured, residual=" << inj.residual_um[i] << " um\n";
        }
        out << std::setprecision(4);
        out << "data written to out/injection_capture.csv\n";
        out << "wall time : " << secs << " s\n\n";
    }

    // 5. Virtual commissioning / error-tolerance envelope
    t0 = std::chrono::steady_clock::now();
    std::vector<CommissioningRow> comm = compute_commissioning_scan(lat, o, nthreads);
    {
        std::ofstream f("out/commissioning.csv");
        f << "sigma_x_y_um,bpm_noise_um,n_fail_corr,nseeds,nfailed,mean_before_um,mean_after_um,"
             "max_after_um,p95_after_um,below50_count,below50_pct,rank_x,rank_y,cond_x,cond_y\n"
          << std::setprecision(6);
        for (const auto& r : comm) {
            double bp = (r.s.nseeds > 0) ? 100.0 * r.s.below50 / r.s.nseeds : 0.0;
            f << r.sigma_um << "," << r.bpm_noise_um << "," << r.n_fail_corr << ","
              << r.s.nseeds << "," << r.s.nfailed << ","
              << r.s.mean_before*1e6 << "," << r.s.mean_after*1e6 << ","
              << r.s.max_after*1e6 << "," << r.s.p95_after*1e6 << ","
              << r.s.below50 << "," << bp << "," << r.s.rank_x << "," << r.s.rank_y
              << "," << r.s.cond_x << "," << r.s.cond_y << "\n";
        }
    }
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 5) VIRTUAL COMMISSIONING / ERROR-TOLERANCE ENVELOPE ----\n";
        out << "scan : misalignment 50..250 um, plus 10 um BPM noise and 8 failed correctors;\n";
        out << "       3 seeds/point, ORM/SVD iterative correction\n";
        out << "sigma  BPMnoise fail  seeds failed  <COD>before[um]  <COD>after[um]  p95[um]  below50\n";
        out << std::setprecision(2);
        for (const auto& r : comm) {
            out << "  " << r.sigma_um << "     " << r.bpm_noise_um << "     " << r.n_fail_corr
                << "      " << r.s.nseeds << "      " << r.s.nfailed
                << "        " << r.s.mean_before*1e6 << "          "
                << r.s.mean_after*1e6 << "        " << r.s.p95_after*1e6 << "     "
                << r.s.below50 << "/" << r.s.nseeds << "\n";
        }
        out << std::setprecision(4);
        out << "data written to out/commissioning.csv\n";
        out << "wall time : " << secs << " s\n\n";
    }

    // 6. Spectral brilliance / coherent fraction
    t0 = std::chrono::steady_clock::now();
    std::vector<BrillianceRow> br = compute_brilliance_table(lat, o);
    {
        std::ofstream f("out/brilliance.csv");
        f << "photon_energy_keV,lambda_m,sigma_r_m,sigma_rp_rad,sx_eff_m,sxp_eff_rad,"
             "sy_eff_m,syp_eff_rad,coherent_x,coherent_y,coherent_fraction,"
             "relative_brilliance_ref10keV\n" << std::setprecision(8);
        for (const auto& r : br)
            f << r.E_keV << "," << r.lambda_m << "," << r.sigma_r << "," << r.sigma_rp
              << "," << r.sx_eff << "," << r.sxp_eff << "," << r.sy_eff << ","
              << r.syp_eff << "," << r.coh_x << "," << r.coh_y << "," << r.coh
              << "," << r.brilliance_rel << "\n";
    }
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        out << "---- 6) SPECTRAL BRILLIANCE / COHERENT FRACTION ----\n";
        out << "photon source      : 2 m ID at ring start, eps_y/eps_x assumed 0.01\n";
        out << "E[keV]  lambda[nm]  sigma_r[um]  sigma_rp[urad]  coh_fraction  rel_B(10keV)\n";
        out << std::setprecision(2);
        for (const auto& r : br) {
            if (std::abs(r.E_keV-1.0)<1e-9 || std::abs(r.E_keV-6.0)<1e-9 ||
                std::abs(r.E_keV-10.0)<1e-9 || std::abs(r.E_keV-20.0)<1e-9 ||
                std::abs(r.E_keV-40.0)<1e-9) {
                out << "  " << r.E_keV << "      " << r.lambda_m*1e9 << "        "
                    << r.sigma_r*1e6 << "          " << r.sigma_rp*1e6 << "           "
                    << r.coh << "          " << r.brilliance_rel << "\n";
            }
        }
        out << std::setprecision(4);
        out << "data written to out/brilliance.csv\n";
        out << "wall time : " << secs << " s\n";
    }

    out << "============================================================\n";
    return out.str();
}

} // namespace skif
