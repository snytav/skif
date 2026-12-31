// SKIF-like 6D symplectic storage-ring simulation engine (C++17 + OpenMP)
#pragma once
#include <string>
#include <vector>
#include <complex>
#include <cmath>
#include <cstdint>

namespace skif {

constexpr double PI     = 3.14159265358979323846;
constexpr double TWOPI  = 6.28318530717958647692;
constexpr double CLIGHT = 299792458.0;
constexpr double ME_GEV = 0.51099895e-3;
constexpr double E0_DEF = 3.0;       // GeV
constexpr double CQ     = 3.8319e-13; // m
constexpr double CGAMMA = 8.846e-5;   // m / GeV^3

enum class EType { Drift, Quad, Sext, Dipole, Corrector, RF, Undulator };

struct Element {
    EType  type = EType::Drift;
    double L = 0.0;        // length [m]
    double K1 = 0.0;       // quadrupole strength [1/m^2]
    double K2 = 0.0;       // sextupole strength [1/m^3]
    double K1s = 0.0;      // skew-gradient strength for ID coupling models [1/m^2]
    double angle = 0.0;    // dipole bend angle [rad]
    double thx = 0.0, thy = 0.0;      // corrector angles [rad]
    double volt = 0.0, freq = 0.0, phase = 0.0; // RF: V [V], f [Hz], phase [rad]
    std::string name;      // family label for sextupoles ("SF","SD")
    int    family = 0;     // 1=SF, 2=SD
    double dx = 0.0, dy = 0.0; // misalignment [m]
    double rx = 0.0, ry = 0.0; // optional local aperture half-widths [m]
    double s0 = 0.0;       // longitudinal start position [m]
};

struct RadParams {
    bool   valid = false;
    double U0_over_E0 = 0.0;     // energy loss per turn / E0
    double sigma_delta = 0.0;    // equilibrium rms energy spread
    double I3_total = 0.0;       // ring I3
    double I2_total = 0.0;       // ring I2
    double U0 = 0.0;             // GeV
    double eta0 = 0.0, etap0 = 0.0; // periodic dispersion at ring start
    double Js = 2.0;             // longitudinal damping partition (from optics)
    double h_damp_extra = 0.0;   // optional lumped horizontal betatron damping per turn
};

struct Lattice {
    std::vector<Element> elems;
    double circumference = 0.0;
    double E0 = E0_DEF;               // GeV
    double gamma = E0_DEF / ME_GEV;
    double rx = 0.015, ry = 0.008;    // aperture half-widths [m]
    RadParams rad;
};

// ---------------- lattice ----------------
Lattice parse_lattice(const std::string& path);
void compute_positions(Lattice& lat);
void set_sextupole_strength(Lattice& lat, int family, double S); // S = K2*L [1/m^2]
void add_misalignments(Lattice& lat, double sx, double sy, uint64_t seed);
void set_apertures(Lattice& lat, double rx, double ry);

// ---------------- 6x6 linear maps ----------------
struct Mat6 { double a[6][6]; };
Mat6 mat_identity();
Mat6 mat_mul(const Mat6& A, const Mat6& B);       // A*B
Mat6 drift_matrix(double L);
Mat6 quad_matrix(double L, double k1);
Mat6 dipole_matrix(double L, double theta);
Mat6 combined_matrix(double L, double theta, double k1, double delta);
Mat6 element_matrix(const Element& e, double delta, double eta_local, bool feeddown);
Mat6 lattice_matrix(const Lattice& lat, double delta);
Mat6 lattice_matrix_upto(const Lattice& lat, int upto, double delta);

// ---------------- optics ----------------
struct Twiss { double beta=0, alpha=0, gamma=0, phi=0; };
struct OpticsResult {
    double nux=0, nuy=0;
    Twiss  tx, ty;
    double eta=0, etap=0;
    double I1=0, I2=0, I3=0, I4=0, I5=0;
    double Jx=1, Js=2;
    double emittance=0;       // m*rad
    double U0=0;              // GeV
    double alpha_c=0;
    double sigma_delta=0;
    double tau_x=0, tau_y=0, tau_z=0; // [s]
    double chroma_x=0, chroma_y=0;
    double circumference=0;
    double eta_min=0, eta_max=0, H_max=0;
};

OpticsResult compute_optics(const Lattice& lat);
void compute_local_dispersion(const Lattice& lat, std::vector<double>& eta_elem);
double tune_at_delta(const Lattice& lat, double delta, double& nux, double& nuy);
void compute_chromaticity(const Lattice& lat, double& xix, double& xiy);
void correct_chromaticity(Lattice& lat, double target_x, double target_y,
                          double& Sf_out, double& Sd_out);
double phase_advance_from_twiss(const Mat6& M, double beta, double alpha);
void prop_twiss(double& beta, double& alpha, double& gamma, const Mat6& M);

// ---------------- tracking ----------------
struct Particle { double x=0, px=0, y=0, py=0, z=0, delta=0; };
struct Rng {
    uint64_t s0, s1;
    explicit Rng(uint64_t seed=1) {
        // splitmix64 seeding
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s0 = z ^ (z >> 31);
        z = seed + 0x123456789abcdefULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s1 = z ^ (z >> 31);
        if (!s0 && !s1) s0 = 1;
    }
    inline uint64_t next() { // xorshift128+
        uint64_t x = s0, y = s1;
        s0 = y; x ^= x << 23; s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        return s1 + y;
    }
    inline double uniform() { return (next() >> 11) * (1.0/9007199254740992.0); }
    double gauss(); // Box-Muller
};

struct TrackOptions {
    bool radiation = false;
    bool rf = false;
    bool apertures = true;
    int  nthreads = 1;
    uint64_t seed = 12345;
    int  slices = 16;                     // slices per combined-function magnet
    double sext_sf = 0.0, sext_sd = 0.0; // optional override (integrated)
};

bool track_turn(const Lattice& lat, Particle& p, Rng& rng, const TrackOptions& opt);
bool track_turn_inverse(const Lattice& lat, Particle& p, Rng& rng, const TrackOptions& opt);
bool track_turn_from_index(const Lattice& lat, Particle& p, Rng& rng,
                           const TrackOptions& opt, int start_idx);
void track_turns(const Lattice& lat, std::vector<Particle>& parts,
                 int nturns, std::vector<int>& lost, const TrackOptions& opt);
// propagate one particle and record its state after elements whose indices are in
// record_idx (must be sorted ascending)
void track_record(const Lattice& lat, Particle p, Rng& rng, const TrackOptions& opt,
                  const std::vector<int>& record_idx, std::vector<Particle>& out, bool& ok);

// closed orbit (4D Newton-Raphson)
bool closed_orbit(const Lattice& lat, Particle& p, int maxit=25, double tol=1e-11);

// ---------------- analyses ----------------
struct DAResult {
    double da_x = 0, da_y = 0;     // stable amplitude [m]
    double area = 0;               // stable phase-space area in x-y [m^2]
    int nparticles = 0;
};
DAResult dynamic_aperture(const Lattice& lat, int nturns, double xmax, double ymax,
                          int nx, int ny, int nthreads, uint64_t seed);

struct FmaPoint { double x0, y0, nux, nuy, logD; };
void frequency_map(const Lattice& lat, const std::vector<double>& xs,
                   const std::vector<double>& ys, int nturns,
                   std::vector<FmaPoint>& out, int nthreads, uint64_t seed);

double momentum_acceptance(const Lattice& lat, int nturns, double dmin, double dmax,
                           double dstep, int nthreads);

struct LifetimeResult {
    double delta_acc = 0.0;
    double tau_touschek = 0.0; // seconds
    double sigma_x = 0, sigma_y = 0, sigma_z = 0, sigma_delta = 0;
};
LifetimeResult lifetime_estimate(const Lattice& lat, const OpticsResult& o,
                                 double I_beam_A, int n_bunch, int nturns, int nthreads);

struct BrillianceResult {
    double photon_energy_keV = 0;
    double eps_x = 0, sigma_x = 0, sigma_xp = 0, sigma_y = 0, sigma_yp = 0;
    double diffraction_sigma_r = 0, diffraction_sigma_rp = 0;
    double coherent_fraction = 0;
};
BrillianceResult brilliance_estimate(double E_photon_keV, double eps_x, double eps_y,
                                     const Twiss& tx, const Twiss& ty,
                                     double sigma_delta, double und_length_m,
                                     double period_m);

struct OrbitCorrResult {
    int nbpm=0, ncorr=0, nknobs=0;
    double rms_before=0, rms_after=0; // [m]
    double max_before=0, max_after=0;
};
OrbitCorrResult orbit_correction(Lattice& lat, double kick_test, int ncorr_per_cell);

// ---------------- verification suite (automated proof tests) ----------------
std::string run_verification(const Lattice& lat, const OpticsResult& o, int nthreads);
std::string run_physical_benchmark(const Lattice& lat, const OpticsResult& o, int nthreads);

// Helpers exposed so the verification suite can exercise the exact benchmark
// implementation (SVD solver, response matrix, closed-orbit and scan routines).
bool svd_solve_public(int m, int n, const std::vector<double>& A,
                      const std::vector<double>& b, double lambda_rel,
                      std::vector<double>& x, int& rank, double& cond);
struct OrbitResponseCheck {
    int nbpm = 0, ncorr = 0;
    double rel_rms_error = 0.0;
    double linearity_error = 0.0;
    double max_response = 0.0;
    double response_rms = 0.0;
};
bool orbit_response_self_test(const Lattice& base, OrbitResponseCheck& out);
bool benchmark_off_momentum_orbit(const Lattice& lat, double delta,
                                  const OpticsResult& o, Particle& pout, int maxit = 25);
double benchmark_local_momentum_acceptance(const Lattice& lat, const OpticsResult& o,
                                           int nturns, double dmax);
struct BenchmarkDAResult { double da_x = 0.0, da_y = 0.0; int nx = 0, ny = 0; };
BenchmarkDAResult benchmark_axis_da(const Lattice& lat, int nturns,
                                    double xmax, double ymax, double dx, double dy,
                                    int nthreads);

struct CommissioningSummary {
    int nseeds = 0, nfailed = 0, below50 = 0;
    double mean_before = 0.0, max_before = 0.0;
    double mean_after = 0.0, max_after = 0.0, p95_after = 0.0;
    double mean_em_ratio = 0.0, recovered_emittance = 0.0;
    int rank_x = 0, rank_y = 0;
    double cond_x = 0.0, cond_y = 0.0;
};
CommissioningSummary benchmark_error_scan_public(const Lattice& base, const OpticsResult& o,
                                                 int nseeds, double sigma_m, int nthreads,
                                                 double bpm_noise_m = 0.0,
                                                 int fail_correctors = 0);

// Section 7 advanced-physics workflow (local MA/Touschek, FMA/resonances,
// ID perturbations, top-up injection, commissioning envelopes, brilliance).
std::string run_advanced_physics(const Lattice& lat, const OpticsResult& o, int nthreads);

} // namespace skif
