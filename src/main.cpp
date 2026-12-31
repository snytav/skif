#include "skif.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <omp.h>

using namespace skif;

static std::ostringstream g_log;
static void say(const std::string& s) { std::cout << s; g_log << s; }

static void attach_rad(Lattice& lat, const OpticsResult& o) {
    lat.rad.valid = true;
    lat.rad.U0 = o.U0;
    lat.rad.U0_over_E0 = (lat.E0 > 0) ? o.U0/lat.E0 : 0.0;
    lat.rad.sigma_delta = o.sigma_delta;
    lat.rad.I3_total = o.I3;
    lat.rad.I2_total = o.I2;
    lat.rad.eta0 = o.eta;
    lat.rad.etap0 = o.etap;
    lat.rad.Js = o.Js;
    lat.rad.h_damp_extra = 0.0;
    // add an RF cavity if none is present (357 MHz, 567 buckets)
    bool hasRF = false;
    for (const auto& e : lat.elems) if (e.type == EType::RF) hasRF = true;
    if (!hasRF) {
        Element rf; rf.type = EType::RF;
        rf.freq = 357.0e6;
        double voltGeV = 1.05*std::max(o.U0, 1e-9); // 1.05x U0
        rf.volt = voltGeV*1.0e9;
        double sinph = std::min(0.98, std::max(0.05, o.U0/voltGeV));
        // stable synchronous phase requires alpha_c*cos(phi_s) < 0
        rf.phase = (o.alpha_c < 0.0) ? std::asin(sinph) : (PI - std::asin(sinph));
        // place the cavity where the dispersion is smallest to limit
        // synchrotron-betatron coupling
        std::vector<double> eta_elem;
        compute_local_dispersion(lat, eta_elem);
        size_t imin = 0; double emin = 1e300;
        for (size_t i = 0; i < eta_elem.size(); ++i)
            if (std::abs(eta_elem[i]) < emin) { emin = std::abs(eta_elem[i]); imin = i; }
        lat.elems.insert(lat.elems.begin() + (long)imin, rf);
        compute_positions(lat);
    }
}

static void print_optics(const OpticsResult& o) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(4);
    s << "================ LINEAR OPTICS ================\n";
    s << "circumference          : " << o.circumference << " m\n";
    s << "betatron tunes         : nu_x = " << o.nux << "   nu_y = " << o.nuy << "\n";
    s << "Twiss at ring start    : beta_x = " << o.tx.beta << " m  alpha_x = " << o.tx.alpha
      << "   beta_y = " << o.ty.beta << " m  alpha_y = " << o.ty.alpha << "\n";
    s << "dispersion (start)     : eta = " << o.eta << " m  eta' = " << o.etap
      << "   range in dipoles [" << o.eta_min << ", " << o.eta_max << "] m\n";
    s << "I1..I5                 : I1=" << o.I1 << " I2=" << o.I2 << " I3=" << o.I3
      << " I4=" << o.I4 << " I5=" << o.I5 << "\n";
    s << "damping partition Jx   : " << o.Jx << "   Js = " << o.Js << "\n";
    s << "momentum compaction    : alpha_c = " << o.alpha_c << "\n";
    s << "energy loss / turn U0  : " << o.U0*1000.0 << " MeV\n";
    s << "natural emittance eps_x: " << o.emittance*1e12 << " pm.rad  ("
      << o.emittance << " m.rad)\n";
    s << "equil. energy spread   : sigma_delta = " << o.sigma_delta << "\n";
    s << "damping times          : tau_x = " << o.tau_x << " s  tau_y = " << o.tau_y
      << " s  tau_z = " << o.tau_z << " s\n";
    s << "chromaticity           : xi_x = " << o.chroma_x << "   xi_y = " << o.chroma_y << "\n";
    s << "==============================================\n";
    say(s.str());
}

int main(int argc, char** argv) {
    std::string latfile = "lattice/skif_demo.lat";
    std::string mode = "all";
    int nthreads = 4;
    if (argc > 1) latfile = argv[1];
    if (argc > 2) mode = argv[2];
    if (argc > 3) nthreads = std::stoi(argv[3]);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 4) nthreads = 4;
    omp_set_num_threads(nthreads);

    auto t0 = std::chrono::steady_clock::now();
    say("SKIF custom 6D symplectic simulation (C++17 + OpenMP)\n");
    say("lattice: " + latfile + "\n");
    say("mode   : " + mode + "   OpenMP threads (capped at 4) = " + std::to_string(nthreads) + "\n\n");

    Lattice lat;
    try { lat = parse_lattice(latfile); }
    catch (const std::exception& ex) { std::cerr << "ERROR: " << ex.what() << "\n"; return 1; }
    say("loaded " + std::to_string(lat.elems.size()) + " elements, circumference = "
        + std::to_string(lat.circumference) + " m\n\n");

    OpticsResult o = compute_optics(lat);
    attach_rad(lat, o);

    bool do_all = (mode == "all");
    bool do_opt = do_all || mode == "optics" || mode == "verify";
    bool do_chr = do_all || mode == "chroma";
    bool do_da  = do_all || mode == "da";
    bool do_fma = do_all || mode == "fma";
    bool do_ma  = do_all || mode == "ma";
    bool do_cod = do_all || mode == "cod";
    bool do_eq  = do_all || mode == "eq";
    bool do_ver = (mode == "verify");
    bool do_bench = (mode == "benchmark");
    bool do_adv = (mode == "advanced");

    if (do_opt) print_optics(o);

    double Sf = 0.0, Sd = 0.0;
    bool apply_chr = !(mode == "optics" || mode == "verify");
    if (apply_chr) correct_chromaticity(lat, 1.5, 1.5, Sf, Sd);
    if (do_chr) {
        double cxp, cyp;
        compute_chromaticity(lat, cxp, cyp);
        std::ostringstream s;
        s << std::fixed << std::setprecision(4);
        s << "\n================ CHROMATICITY =================\n";
        s << "uncorrected : xi_x = " << o.chroma_x << "   xi_y = " << o.chroma_y << "\n";
        s << "sextupole integrated strengths (K2*L):\n";
        s << "   SF = " << Sf << " 1/m^2    SD = " << Sd << " 1/m^2\n";
        s << "corrected   : xi_x = " << cxp << "   xi_y = " << cyp << "\n";
        s << "==============================================\n";
        say(s.str());
    }

    if (do_ma) {
        double macc = momentum_acceptance(lat, 2000, -0.10, 0.10, 0.002, nthreads);
        std::ostringstream s;
        s << std::fixed << std::setprecision(3);
        s << "\n============= MOMENTUM ACCEPTANCE =============\n";
        s << "local momentum acceptance (symmetric) : " << macc*100.0 << " %\n";
        s << "scan range             : delta in [-10%, +10%], 2000 turns\n";
        s << "===============================================\n";
        say(s.str());
    }

    if (do_da) {
        auto s0 = std::chrono::steady_clock::now();
        int nx = do_all ? 25 : 33;
        int ny = do_all ? 17 : 21;
        DAResult da = dynamic_aperture(lat, 2000, 0.020, 0.008, nx, ny, nthreads, 11);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        std::ostringstream s;
        s << std::fixed << std::setprecision(3);
        s << "\n=============== DYNAMIC APERTURE ==============\n";
        s << "DA (horizontal, y=0) : " << da.da_x*1000.0 << " mm\n";
        s << "DA (vertical,  x=0)  : " << da.da_y*1000.0 << " mm\n";
        s << "stable area          : " << da.area*1e6 << " mm^2 ("
          << da.nparticles << " initial particles, 2000 turns, grid +/-20 x +/-8 mm)\n";
        s << "wall time            : " << secs << " s\n";
        s << "===============================================\n";
        say(s.str());
    }

    if (do_fma) {
        auto s0 = std::chrono::steady_clock::now();
        int ntx = do_all ? 9 : 13;
        int nty = do_all ? 7 : 11;
        double xr = 0.010, yr = 0.004;
        std::vector<double> xs(ntx), ys(nty);
        for (int i=0;i<ntx;++i) xs[i] = -xr + 2.0*xr*i/(ntx-1);
        for (int j=0;j<nty;++j) ys[j] = -yr + 2.0*yr*j/(nty-1);
        std::vector<FmaPoint> fma;
        frequency_map(lat, xs, ys, 512, fma, nthreads, 3);
        int alive=0, ntune=0; double sumD=0, minD=1e9, maxD=-1e9;
        double sum_nux=0, sum_nuy=0;
        for (const auto& p : fma) {
            if (!std::isfinite(p.logD)) continue;
            ++alive; sumD += p.logD; minD=std::min(minD,p.logD); maxD=std::max(maxD,p.logD);
            if (std::isfinite(p.nux) && std::isfinite(p.nuy)) {
                ++ntune; sum_nux += p.nux; sum_nuy += p.nuy;
            }
        }
        double nux_avg = (ntune>0) ? sum_nux/ntune : 0.0;
        double nuy_avg = (ntune>0) ? sum_nuy/ntune : 0.0;
        // write csv
        std::ofstream f("out/fma.csv");
        f << "x0_m,y0_m,nux_frac,nuy_frac,log10_diffusion\n";
        f << std::setprecision(8);
        for (const auto& p : fma)
            f << p.x0 << "," << p.y0 << "," << p.nux << "," << p.nuy << "," << p.logD << "\n";
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        std::ostringstream s;
        s << std::fixed << std::setprecision(5);
        s << "\n=========== FREQUENCY MAP (NAFF/FFT) ==========\n";
        s << "grid                   : " << ntx << " x " << nty
          << " over +/-" << xr*1000 << " mm x +/-" << yr*1000 << " mm, 512 turns\n";
        s << "surviving points       : " << alive << " / " << fma.size() << "\n";
        if (alive > 0) {
            s << "fractional tunes (avg) : nu_x=" << nux_avg << "  nu_y=" << nuy_avg << "\n";
            s << "log10(diffusion)       : mean=" << sumD/alive
              << "  min=" << minD << "  max=" << maxD << "\n";
        }
        s << "data written to out/fma.csv\n";
        s << "wall time              : " << secs << " s\n";
        s << "===============================================\n";
        say(s.str());
    }

    if (do_cod) {
        Lattice lc = lat;
        add_misalignments(lc, 1.0e-4, 1.0e-4, 2024); // 100 um rms transverse errors
        OrbitCorrResult corr = orbit_correction(lc, 1.0e-6, 8); // 16*8 = 128 correctors
        std::ostringstream s;
        s << std::fixed << std::setprecision(2);
        s << "\n=== CLOSED ORBIT: ORM + QR/TIKHONOV + ITERATIVE CORRECTION ===\n";
        s << "misalignment rms       : 100 um (x,y), random seed 2024\n";
        s << "BPMs / correctors / knobs : " << corr.nbpm << " / " << corr.ncorr
          << " / " << corr.nknobs << "\n";
        s << "COD rms before corr.   : " << corr.rms_before*1e6 << " um   max = "
          << corr.max_before*1e6 << " um\n";
        s << "COD rms after corr.    : " << corr.rms_after*1e6 << " um   max = "
          << corr.max_after*1e6 << " um\n";
        s << "===============================================\n";
        say(s.str());
    }

    if (do_ver) {
        auto s0 = std::chrono::steady_clock::now();
        say(run_verification(lat, o, nthreads));
        std::ofstream vf("out/verification.txt");
        vf << g_log.str();
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        say("verification wall time: " + std::to_string(secs) + " s\n");
    }

    if (do_bench) {
        auto s0 = std::chrono::steady_clock::now();
        say(run_physical_benchmark(lat, o, nthreads));
        std::ofstream bf("out/benchmark.txt");
        bf << g_log.str();
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        say("benchmark wall time: " + std::to_string(secs) + " s\n");
    }

    if (do_adv) {
        auto s0 = std::chrono::steady_clock::now();
        say(run_advanced_physics(lat, o, nthreads));
        std::ofstream af("out/advanced.txt");
        af << g_log.str();
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        say("advanced wall time: " + std::to_string(secs) + " s\n");
    }

    if (do_eq) {
        auto s0 = std::chrono::steady_clock::now();
        int NP = do_all ? 32 : 64;
        int NT = do_all ? 15000 : 25000;
        double eps = o.emittance;
        double eps_y = std::max(1e-13, 0.01*eps);
        double sd = o.sigma_delta;
        // longitudinal matched (stationary) bunch length of the linear bucket:
        // sigma_z / sigma_delta = sqrt(|I1| / ((V/E0) k_rf |cos phi_s|))
        double sinph = std::min(0.98, std::max(0.05, o.U0/std::max(1e-12, 1.05*o.U0)));
        double ph_s = (o.alpha_c < 0.0) ? std::asin(sinph) : (PI - std::asin(sinph));
        double k_rf = TWOPI*357.0e6/CLIGHT;
        double b_rf = (1.05*o.U0/std::max(1e-12, lat.E0))*k_rf*std::abs(std::cos(ph_s));
        double a_long = std::abs(o.I1);
        double sz = (b_rf > 0.0) ? std::sqrt(a_long/b_rf)*sd : 0.0;
        Rng grng(999);
        std::vector<Particle> parts(NP);
        for (int i=0;i<NP;++i) {
            double u=grng.gauss(), v=grng.gauss(), w=grng.gauss(), w2=grng.gauss();
            double uy=grng.gauss(), vy=grng.gauss(), dz=grng.gauss(), zz=grng.gauss();
            Particle p;
            p.x  = std::sqrt(eps*o.tx.beta)*u;
            p.px = std::sqrt(eps/o.tx.beta)*(v - o.tx.alpha*u);
            p.y  = std::sqrt(eps_y*o.ty.beta)*uy;
            p.py = std::sqrt(eps_y/o.ty.beta)*(vy - o.ty.alpha*uy);
            p.delta = sd*dz;
            p.x  += o.eta*p.delta;
            p.px += o.etap*p.delta;
            p.z = sz*zz;
            parts[i]=p;
        }
        TrackOptions opt;
        opt.radiation=true; opt.rf=true; opt.apertures=true;
        opt.nthreads=nthreads; opt.seed=4242;
        std::vector<int> lost;
        track_turns(lat, parts, NT, lost, opt);
        int alive=0;
        double sx2=0, spx2=0, sxpx=0, sdel2=0, sdmean=0, mxb=0, mpxb=0;
        for (int i=0;i<NP;++i) {
            if (lost[i]!=0) continue;
            ++alive;
            const auto& p=parts[i];
            double xb = p.x - o.eta*p.delta;
            double pxb = p.px - o.etap*p.delta;
            sx2 += xb*xb; spx2 += pxb*pxb; sxpx += xb*pxb;
            sdel2 += p.delta*p.delta; sdmean += p.delta;
            mxb += xb; mpxb += pxb;
        }
        double emeas = 0, sdm = 0, mdx = 0, mdpx = 0;
        if (alive>0) {
            sx2/=alive; spx2/=alive; sxpx/=alive; sdel2/=alive; sdmean/=alive;
            mxb/=alive; mpxb/=alive;
            double vx = sx2 - mxb*mxb, vp = spx2 - mpxb*mpxb, cv = sxpx - mxb*mpxb;
            double det = vx*vp - cv*cv;
            emeas = (det>0) ? std::sqrt(det) : 0.0;
            sdm = std::sqrt(std::max(0.0, sdel2 - sdmean*sdmean));
            mdx = mxb; mdpx = mpxb;
        }
        (void)mdx; (void)mdpx;
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-s0).count();
        std::ostringstream s;
        s << std::fixed << std::setprecision(4);
        s << "\n===== RADIATION DAMPING / QUANTUM EXCITATION =====\n";
        s << "particles / turns      : " << NP << " / " << NT << " (survived " << alive << ")\n";
        s << "tracked emittance      : " << emeas*1e12 << " pm.rad   (radiation integral "
          << o.emittance*1e12 << " pm.rad)\n";
        s << "tracked sigma_delta    : " << sdm << "   (radiation integral "
          << o.sigma_delta << ")\n";
        s << "wall time              : " << secs << " s\n";
        s << "===================================================\n";
        say(s.str());
    }

    double total = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    say("\ntotal wall time: " + std::to_string(total) + " s\n");

    std::ofstream of("out/results.txt");
    of << g_log.str();
    return 0;
}










