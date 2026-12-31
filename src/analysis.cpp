#include "skif.hpp"
#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>
#include <omp.h>
#include <cstdio>

namespace skif {

// ---------------- dense linear solver ----------------
static bool solve_dense(int n, std::vector<double> A, std::vector<double> b,
                        std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int col=0; col<n; ++col) {
        int piv = col; double best = std::abs(A[col*n+col]);
        for (int r=col+1; r<n; ++r)
            if (std::abs(A[r*n+col]) > best) { best = std::abs(A[r*n+col]); piv = r; }
        if (best < 1e-18) return false;
        if (piv != col) {
            for (int c=col; c<n; ++c) std::swap(A[col*n+c], A[piv*n+c]);
            std::swap(b[col], b[piv]);
        }
        double d = A[col*n+col];
        for (int c=col; c<n; ++c) A[col*n+c] /= d;
        b[col] /= d;
        for (int r=0; r<n; ++r) {
            if (r==col) continue;
            double f = A[r*n+col];
            if (f == 0.0) continue;
            for (int c=col; c<n; ++c) A[r*n+c] -= f*A[col*n+c];
            b[r] -= f*b[col];
        }
    }
    x = b;
    return true;
}

// Tikhonov-regularised least squares via Householder QR on [R; sqrt(lambda) I]
static bool solve_ls_qr(int m, int n, const std::vector<double>& A_in,
                        const std::vector<double>& b_in, double lambda,
                        std::vector<double>& x) {
    int m2 = m + n;
    std::vector<double> A((size_t)m2*n, 0.0), b(m2, 0.0);
    for (int i=0;i<m;++i)
        for (int j=0;j<n;++j) A[(size_t)i*n+j] = A_in[(size_t)i*n+j];
    double slam = std::sqrt(std::max(0.0, lambda));
    for (int j=0;j<n;++j) A[(size_t)(m+j)*n+j] = slam;
    for (int i=0;i<m;++i) b[i] = b_in[i];

    std::vector<double> v;
    for (int k=0;k<n;++k) {
        double norm = 0.0;
        for (int i=k;i<m2;++i) { double a=A[(size_t)i*n+k]; norm += a*a; }
        norm = std::sqrt(norm);
        if (norm < 1e-300) continue;
        double alpha = (A[(size_t)k*n+k] >= 0.0) ? -norm : norm;
        v.assign(m2-k, 0.0);
        for (int i=k;i<m2;++i) v[i-k] = A[(size_t)i*n+k];
        v[0] -= alpha;
        double vn2 = 0.0;
        for (double vv : v) vn2 += vv*vv;
        if (vn2 < 1e-300) continue;
        for (int j=k;j<n;++j) {
            double dot = 0.0;
            for (int i=k;i<m2;++i) dot += v[i-k]*A[(size_t)i*n+j];
            double f = 2.0*dot/vn2;
            for (int i=k;i<m2;++i) A[(size_t)i*n+j] -= f*v[i-k];
        }
        double dotb = 0.0;
        for (int i=k;i<m2;++i) dotb += v[i-k]*b[i];
        double fb = 2.0*dotb/vn2;
        for (int i=k;i<m2;++i) b[i] -= fb*v[i-k];
    }
    x.assign(n, 0.0);
    for (int i=n-1;i>=0;--i) {
        double s = b[i];
        for (int j=i+1;j<n;++j) s -= A[(size_t)i*n+j]*x[j];
        double diag = A[(size_t)i*n+i];
        x[i] = (std::abs(diag) > 1e-300) ? s/diag : 0.0;
    }
    return true;
}

// ---------------- dynamic aperture ----------------
DAResult dynamic_aperture(const Lattice& lat, int nturns, double xmax, double ymax,
                          int nx, int ny, int nthreads, uint64_t seed) {
    DAResult res;
    if (nx < 3) nx = 3;
    if (ny < 3) ny = 3;
    std::vector<Particle> parts;
    std::vector<double> xs(nx), ys(ny);
    for (int i=0;i<nx;++i) xs[i] = -xmax + 2.0*xmax*i/(nx-1);
    for (int j=0;j<ny;++j) ys[j] = -ymax + 2.0*ymax*j/(ny-1);
    parts.reserve(nx*ny);
    for (int j=0;j<ny;++j)
        for (int i=0;i<nx;++i) {
            Particle p; p.x = xs[i]; p.y = ys[j];
            parts.push_back(p);
        }
    TrackOptions opt;
    opt.radiation = false; opt.rf = false; opt.apertures = true;
    opt.nthreads = nthreads; opt.seed = seed;
    std::vector<int> lost;
    track_turns(lat, parts, nturns, lost, opt);
    res.nparticles = nx*ny;
    int nsurv = 0;
    for (int k=0;k<nx*ny;++k) if (lost[k]==0) ++nsurv;
    res.area = (double)nsurv * (2.0*xmax/(nx-1)) * (2.0*ymax/(ny-1));
    int cy = ny/2, cx = nx/2;
    res.da_x = 0; res.da_y = 0;
    for (int i=0;i<nx;++i) {
        int k = cy*nx + i;
        if (lost[k]==0) res.da_x = std::max(res.da_x, std::abs(xs[i]));
    }
    for (int j=0;j<ny;++j) {
        int k = j*nx + cx;
        if (lost[k]==0) res.da_y = std::max(res.da_y, std::abs(ys[j]));
    }
    return res;
}

// ---------------- FFT tune estimation (NAFF-like, zero-padded) ----------------
static void fft(std::vector<std::complex<double>>& a) {
    int n = (int)a.size();
    for (int i=1,j=0;i<n;i++) {
        int bit = n>>1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len=2; len<=n; len<<=1) {
        double ang = -2.0*PI/len;
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (int i=0;i<n;i+=len) {
            std::complex<double> w(1.0, 0.0);
            for (int j=0;j<len/2;j++) {
                auto u = a[i+j];
                auto v = a[i+j+len/2]*w;
                a[i+j] = u+v;
                a[i+j+len/2] = u-v;
                w *= wlen;
            }
        }
    }
}

static double estimate_tune(const std::vector<double>& sig, int nPad) {
    int N = (int)sig.size();
    if (N < 4) return std::numeric_limits<double>::quiet_NaN();
    double mean = 0.0;
    for (double v : sig) mean += v;
    mean /= N;
    double var = 0.0;
    for (double v : sig) var += (v-mean)*(v-mean);
    var /= N;
    if (var < 1e-24) return std::numeric_limits<double>::quiet_NaN();
    std::vector<std::complex<double>> a(nPad, std::complex<double>(0.0,0.0));
    for (int i=0;i<N;++i) {
        double w = 0.5*(1.0 - std::cos(TWOPI*i/(N-1))); // Hann
        a[i] = std::complex<double>((sig[i]-mean)*w, 0.0);
    }
    fft(a);
    int kmax = 1; double amax = -1.0;
    int nhalf = nPad/2;
    for (int k=1;k<nhalf;++k) {
        double m = std::abs(a[k]);
        if (m > amax) { amax = m; kmax = k; }
    }
    double y0 = std::abs(a[kmax-1]);
    double y1 = std::abs(a[kmax]);
    double y2 = std::abs(a[kmax+1]);
    double den = (y0 - 2.0*y1 + y2);
    double d = (std::abs(den) > 1e-30) ? 0.5*(y0-y2)/den : 0.0;
    if (d > 0.5) d = 0.5; if (d < -0.5) d = -0.5;
    return (kmax + d)/nPad;
}

void frequency_map(const Lattice& lat, const std::vector<double>& xs,
                   const std::vector<double>& ys, int nturns,
                   std::vector<FmaPoint>& out, int nthreads, uint64_t seed) {
    int nx = (int)xs.size(), ny = (int)ys.size();
    out.assign(nx*ny, FmaPoint{0,0,0,0,0});
    int half = nturns/2;
    if (half < 8) return;
    // choose nPad as next power of two >= 4*half
    int nPad = 1;
    while (nPad < 4*half) nPad <<= 1;

    #pragma omp parallel for schedule(dynamic, 4) num_threads(std::max(1,nthreads))
    for (int idx=0; idx<nx*ny; ++idx) {
        int iy = idx / nx, ix = idx % nx;
        Particle p; p.x = xs[ix]; p.y = ys[iy];
        // Tiny seed on zero axes so the free betatron tunes remain observable
        if (p.x == 0.0) p.x = 1e-6;
        if (p.y == 0.0) p.y = 1e-6;
        Rng rng(seed + 0x9e3779b97f4a7c15ULL*(uint64_t)(idx+1));
        TrackOptions opt;
        opt.radiation=false; opt.rf=false; opt.apertures=true;
        opt.nthreads=1; opt.seed=seed;
        std::vector<double> xt(nturns), yt(nturns);
        bool alive = true;
        for (int t=0;t<nturns;++t) {
            if (!track_turn(lat, p, rng, opt)) { alive=false; break; }
            xt[t]=p.x; yt[t]=p.y;
        }
        FmaPoint fp;
        fp.x0 = xs[ix]; fp.y0 = ys[iy];
        if (!alive) {
            fp.nux = std::numeric_limits<double>::quiet_NaN();
            fp.nuy = std::numeric_limits<double>::quiet_NaN();
            fp.logD = std::numeric_limits<double>::quiet_NaN();
        } else {
            std::vector<double> x1(xt.begin(), xt.begin()+half);
            std::vector<double> x2(xt.begin()+half, xt.end());
            std::vector<double> y1(yt.begin(), yt.begin()+half);
            std::vector<double> y2(yt.begin()+half, yt.end());
            double nx1=estimate_tune(x1,nPad), nx2=estimate_tune(x2,nPad);
            double ny1=estimate_tune(y1,nPad), ny2=estimate_tune(y2,nPad);
            double D = std::sqrt((nx1-nx2)*(nx1-nx2) + (ny1-ny2)*(ny1-ny2));
            fp.nux = 0.5*(nx1+nx2);
            fp.nuy = 0.5*(ny1+ny2);
            fp.logD = std::log10(D + 1e-12);
        }
        out[idx] = fp;
    }
}

// ---------------- momentum acceptance ----------------
double momentum_acceptance(const Lattice& lat, int nturns, double dmin, double dmax,
                           double dstep, int nthreads) {
    std::vector<double> ds;
    for (double d=dmin; d<=dmax+0.5*dstep; d+=dstep) ds.push_back(d);
    std::vector<Particle> parts;
    for (double d : ds) { Particle p; p.delta = d; parts.push_back(p); }
    TrackOptions opt;
    opt.radiation=false; opt.rf=false; opt.apertures=true;
    opt.nthreads=nthreads; opt.seed=1;
    std::vector<int> lost;
    track_turns(lat, parts, nturns, lost, opt);
    double dpos = 0.0, dneg = 0.0;
    for (size_t k=0;k<ds.size();++k) {
        if (lost[k] != 0) continue;
        if (ds[k] > 0) dpos = std::max(dpos, ds[k]);
        if (ds[k] < 0) dneg = std::min(dneg, ds[k]);
    }
    return std::min(dpos, -dneg);
}

// ---------------- lifetime (approximate, tracked acceptance) ----------------
LifetimeResult lifetime_estimate(const Lattice& lat, const OpticsResult& o,
                                 double I_beam_A, int n_bunch, int nturns, int nthreads) {
    LifetimeResult r;
    r.delta_acc = momentum_acceptance(lat, nturns, -0.25, 0.25, 0.005, nthreads);
    double echarge = 1.602176634e-19;
    double re = 2.8179403262e-15;
    double f_rev = CLIGHT/lat.circumference;
    double N_b = I_beam_A / (echarge * f_rev * std::max(1, n_bunch));

    double freq = 357e6, volt = 0.0;
    for (const auto& e : lat.elems)
        if (e.type == EType::RF) { freq = e.freq; volt = e.volt; break; }
    double gamma = lat.gamma;
    double eps_x = o.emittance;
    double eps_y = std::max(1e-13, 0.01*eps_x);
    double sd = std::max(1e-6, o.sigma_delta);
    double bx = o.tx.beta, by = o.ty.beta;
    r.sigma_x = std::sqrt(eps_x*bx + (o.eta*sd)*(o.eta*sd));
    r.sigma_y = std::sqrt(eps_y*by);
    r.sigma_delta = sd;

    if (volt <= 0.0) volt = 2.0 * std::max(o.U0, 1e-9) * 1.0e9;
    double vnorm = volt/(lat.E0*1.0e9);
    double sinph = std::min(0.99, std::max(0.01, o.U0/std::max(volt*1e-9, 1e-12)));
    double cosph = std::sqrt(std::max(0.0, 1.0 - sinph*sinph));
    double h = std::max(1.0, std::round(freq*lat.circumference/CLIGHT));
    double nu_s = std::sqrt(std::max(0.0, h*std::abs(o.alpha_c)*vnorm/(TWOPI)*cosph));
    double R = lat.circumference/TWOPI;
    r.sigma_z = (nu_s > 1e-9) ? std::abs(o.alpha_c)*sd*R/nu_s : 0.004;
    if (!(r.sigma_z > 1e-5) || r.sigma_z > 1.0) r.sigma_z = 0.004;

    double sigx = std::max(r.sigma_x, 1e-7);
    double sigy = std::max(r.sigma_y, 1e-7);
    double sigz = std::max(r.sigma_z, 1e-5);
    double pref = (re*re*CLIGHT*N_b)/(8.0*PI*gamma*gamma*gamma*sigx*sigy*sigz);
    double xi = (sd > 0) ? r.delta_acc/sd : 0.0;
    // order-of-magnitude Touschek tail factor (see README: replace with full
    // Bjorken-Mtingwa / Piwinski integration for production numbers)
    double F = std::exp(-0.5*xi);
    double rate = pref*F;
    r.tau_touschek = (rate > 1e-30) ? 1.0/rate : 1e30;
    return r;
}

// ---------------- brilliance / coherence estimate ----------------
BrillianceResult brilliance_estimate(double E_photon_keV, double eps_x, double eps_y,
                                     const Twiss& tx, const Twiss& ty,
                                     double sigma_delta, double und_length_m,
                                     double period_m) {
    (void)period_m; (void)sigma_delta;
    BrillianceResult b;
    b.photon_energy_keV = E_photon_keV;
    double lambda = 1.23984198e-9/std::max(1e-6, E_photon_keV); // m
    double eps_diff = lambda/(4.0*PI);
    double beta_ph = und_length_m/(TWOPI);
    b.diffraction_sigma_r  = std::sqrt(eps_diff*beta_ph);
    b.diffraction_sigma_rp = std::sqrt(eps_diff/beta_ph);
    b.eps_x = eps_x;
    b.sigma_x  = std::sqrt(eps_x*tx.beta);
    b.sigma_xp = std::sqrt(eps_x*tx.gamma);
    b.sigma_y  = std::sqrt(eps_y*ty.beta);
    b.sigma_yp = std::sqrt(eps_y*ty.gamma);
    double eps_eff = std::sqrt((eps_x + eps_diff)*(eps_y + eps_diff));
    b.coherent_fraction = (eps_eff > 0) ? eps_diff/eps_eff : 0.0;
    if (b.coherent_fraction > 1.0) b.coherent_fraction = 1.0;
    return b;
}

// ---------------- ORM + Tikhonov/SVD-like orbit correction ----------------
OrbitCorrResult orbit_correction(Lattice& lat, double kick_test, int ncorr_per_cell) {
    OrbitCorrResult res;
    std::vector<int> quads;
    for (int i=0;i<(int)lat.elems.size();++i)
        if (lat.elems[i].type == EType::Quad) quads.push_back(i);
    if (quads.empty()) return res;

    auto pick_locations = [&](int n) {
        std::vector<int> loc;
        if (n <= 0) return loc;
        if (n > (int)quads.size()) n = (int)quads.size();
        for (int k = 0; k < n; ++k) {
            size_t idx = (size_t)((long long)k * quads.size() / n);
            loc.push_back(quads[idx]);
        }
        return loc;
    };
    // SKIF correction system: 128 steering correctors (16 superperiods x 8)
    // and 224 BPMs, matching the reference layout.
    int ncorr_target = 16 * std::max(1, ncorr_per_cell);
    std::vector<int> corrLocs = pick_locations(ncorr_target);
    std::vector<int> bpmLocs  = pick_locations(224);

    // rebuild element list: insert a Corrector before each corrLoc
    std::vector<Element> newElems;
    newElems.reserve(lat.elems.size() + corrLocs.size());
    std::vector<int> corrIdx, bpmIdx;
    size_t ci=0, bi=0;
    for (int i=0;i<(int)lat.elems.size();++i) {
        if (ci < corrLocs.size() && corrLocs[ci] == i) {
            Element c; c.type = EType::Corrector; c.thx=0.0; c.thy=0.0;
            corrIdx.push_back((int)newElems.size());
            newElems.push_back(c);
            ++ci;
        }
        int ni = (int)newElems.size();
        newElems.push_back(lat.elems[i]);
        if (bi < bpmLocs.size() && bpmLocs[bi] == i) {
            bpmIdx.push_back(ni);
            ++bi;
        }
    }
    lat.elems = newElems;
    compute_positions(lat);

    int ncorr = (int)corrIdx.size();
    int nbpm  = (int)bpmIdx.size();
    res.nbpm = nbpm;
    res.ncorr = ncorr;       // steering magnets
    res.nknobs = 2*ncorr;    // horizontal + vertical kicks

    TrackOptions opt;
    opt.radiation=false; opt.rf=false; opt.apertures=false;
    opt.nthreads=1; opt.seed=1;

    // Linearized lattice (sextupoles off) for reference orbit / initial ORM design
    Lattice lin = lat;
    for (auto& e : lin.elems) if (e.type == EType::Sext) e.K2 = 0.0;

    auto get_orb = [&](const Lattice& L, std::vector<double>& ox,
                       std::vector<double>& oy) -> bool {
        Particle p;
        if (!closed_orbit(L, p, 100, 1e-11)) return false;
        Rng rng(1);
        std::vector<Particle> out;
        bool ok=false;
        track_record(L, p, rng, opt, bpmIdx, out, ok);
        if (!ok || (int)out.size() != nbpm) return false;
        ox.resize(nbpm); oy.resize(nbpm);
        for (int i=0;i<nbpm;++i) { ox[i]=out[i].x; oy[i]=out[i].y; }
        return true;
    };

    std::vector<double> bx, by;
    if (!get_orb(lin, bx, by)) return res;
    double sb=0, mb=0;
    for (int i=0;i<nbpm;++i) {
        double r = std::sqrt(bx[i]*bx[i]+by[i]*by[i]);
        sb += bx[i]*bx[i]+by[i]*by[i]; mb = std::max(mb, r);
    }
    res.rms_before = std::sqrt(sb/nbpm);
    res.max_before = mb;

    // ORM: nbpm rows x ncorr columns
    std::vector<double> Rh((size_t)nbpm*ncorr, 0.0), Rv((size_t)nbpm*ncorr, 0.0);
    for (int j=0;j<ncorr;++j) {
        lin.elems[corrIdx[j]].thx = kick_test;
        std::vector<double> ox, oy;
        if (get_orb(lin, ox, oy))
            for (int i=0;i<nbpm;++i) Rh[(size_t)i*ncorr+j] = (ox[i]-bx[i])/kick_test;
        lin.elems[corrIdx[j]].thx = 0.0;
        lin.elems[corrIdx[j]].thy = kick_test;
        if (get_orb(lin, ox, oy))
            for (int i=0;i<nbpm;++i) Rv[(size_t)i*ncorr+j] = (oy[i]-by[i])/kick_test;
        lin.elems[corrIdx[j]].thy = 0.0;
    }

    auto solve_kicks = [&](const std::vector<double>& R,
                           const std::vector<double>& base,
                           std::vector<double>& theta) {
        // Stable quasi-SVD (Tikhonov + Householder QR): min ||R theta + base||
        std::vector<double> b(nbpm, 0.0);
        double sumR2 = 0.0;
        for (int i=0;i<nbpm;++i) {
            b[i] = -base[i];
            for (int j=0;j<ncorr;++j) {
                double r = R[(size_t)i*ncorr+j];
                sumR2 += r*r;
            }
        }
        double scale = sumR2/std::max(1, ncorr*nbpm);
        double lam = 1e-12 * (scale + 1e-12) * nbpm;
        solve_ls_qr(nbpm, ncorr, R, b, lam, theta);
    };

    auto set_kicks = [&](const std::vector<double>& th_h,
                         const std::vector<double>& th_v) {
        for (int j=0;j<ncorr;++j) {
            lat.elems[corrIdx[j]].thx = th_h[j];
            lat.elems[corrIdx[j]].thy = th_v[j];
            lin.elems[corrIdx[j]].thx = th_h[j];
            lin.elems[corrIdx[j]].thy = th_v[j];
        }
    };

    // Initial linear response-matrix correction
    std::vector<double> cur_h(ncorr, 0.0), cur_v(ncorr, 0.0), dh, dv;
    solve_kicks(Rh, bx, dh);
    solve_kicks(Rv, by, dv);
    for (int j=0;j<ncorr;++j) { cur_h[j] += dh[j]; cur_v[j] += dv[j]; }
    set_kicks(cur_h, cur_v);

    // Iterative correction on the full (sextupole-on) lattice. With 100 um
    // misalignments the uncorrected orbit reaches ~20 mm / ~20 mrad, so the
    // cubic term of the exact drift map makes the response weakly nonlinear
    // and a single linear shot leaves a few-percent residual. Re-measure and
    // re-solve until converged.
    std::vector<double> best_h = cur_h, best_v = cur_v;
    double best_rms = 1e30, best_max = 0.0;
    for (int it=0; it<8; ++it) {
        std::vector<double> rx, ry;
        bool ok = get_orb(lat, rx, ry);
        if (!ok) ok = get_orb(lin, rx, ry);
        if (!ok) break;
        double s=0, m=0;
        for (int i=0;i<nbpm;++i) {
            double r = std::sqrt(rx[i]*rx[i]+ry[i]*ry[i]);
            s += rx[i]*rx[i]+ry[i]*ry[i];
            m = std::max(m, r);
        }
        double rms = std::sqrt(s/nbpm);
        if (rms < best_rms) {
            best_rms = rms; best_max = m;
            best_h = cur_h; best_v = cur_v;
        }
        if (rms < 2e-6) break; // below 2 um, far under the 50 um target
        solve_kicks(Rh, rx, dh);
        solve_kicks(Rv, ry, dv);
        for (int j=0;j<ncorr;++j) { cur_h[j] += dh[j]; cur_v[j] += dv[j]; }
        set_kicks(cur_h, cur_v);
    }
    set_kicks(best_h, best_v);
    res.rms_after = best_rms;
    res.max_after = best_max;
    return res;
}

} // namespace skif



