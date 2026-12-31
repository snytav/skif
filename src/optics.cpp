#include "skif.hpp"
#include <algorithm>
#include <stdexcept>

namespace skif {

// ---------------- Mat6 ----------------
Mat6 mat_identity() {
    Mat6 M{};
    for (int i=0;i<6;++i) M.a[i][i] = 1.0;
    return M;
}

Mat6 mat_mul(const Mat6& A, const Mat6& B) {
    Mat6 C{};
    for (int i=0;i<6;++i)
        for (int k=0;k<6;++k) {
            double aik = A.a[i][k];
            if (aik == 0.0) continue;
            for (int j=0;j<6;++j) C.a[i][j] += aik * B.a[k][j];
        }
    return C;
}

Mat6 drift_matrix(double L) {
    Mat6 M = mat_identity();
    M.a[0][1] = L;
    M.a[2][3] = L;
    return M;
}

Mat6 quad_matrix(double L, double k1) {
    return combined_matrix(L, 0.0, k1, 0.0);
}

Mat6 dipole_matrix(double L, double theta) {
    return combined_matrix(L, theta, 0.0, 0.0);
}

// Exact linear map for a sector bend with optional gradient K1.
// Weak focusing h^2 and gradient K1 act as horizontal k_x = h^2 + K1
// and vertical k_y = -K1.  K1 is scaled by 1/(1+delta) for off-momentum
// particles, giving natural chromaticity from the linear optics.
Mat6 combined_matrix(double L, double theta, double k1, double delta) {
    Mat6 M = mat_identity();
    if (L <= 0.0) return M;
    double h = theta / L;
    double fac = 1.0 / (1.0 + delta);
    double kx = (h*h + k1) * fac;
    double ky = -k1 * fac;
    double hf = h * fac;

    // Horizontal plane (with dispersion term proportional to delta)
    if (kx > 1e-12) {
        double s = std::sqrt(kx), ph = s*L;
        double c = std::cos(ph), sn = std::sin(ph);
        M.a[0][0]=c;       M.a[0][1]=sn/s;
        M.a[1][0]=-s*sn;   M.a[1][1]=c;
        M.a[0][5]=hf/kx*(1.0-c);
        M.a[1][5]=hf/s*sn;
    } else if (kx < -1e-12) {
        double s = std::sqrt(-kx), ph = s*L;
        double c = std::cosh(ph), sn = std::sinh(ph);
        M.a[0][0]=c;       M.a[0][1]=sn/s;
        M.a[1][0]=s*sn;    M.a[1][1]=c;
        M.a[0][5]=hf/kx*(1.0-c);
        M.a[1][5]=hf/s*sn;
    } else {
        M.a[0][1]=L;
        M.a[0][5]=0.5*hf*L*L;
        M.a[1][5]=hf*L;
    }

    // Vertical plane
    if (ky > 1e-12) {
        double s = std::sqrt(ky), ph = s*L;
        double c = std::cos(ph), sn = std::sin(ph);
        M.a[2][2]=c;       M.a[2][3]=sn/s;
        M.a[3][2]=-s*sn;   M.a[3][3]=c;
    } else if (ky < -1e-12) {
        double s = std::sqrt(-ky), ph = s*L;
        double c = std::cosh(ph), sn = std::sinh(ph);
        M.a[2][2]=c;       M.a[2][3]=sn/s;
        M.a[3][2]=s*sn;    M.a[3][3]=c;
    } else {
        M.a[2][3]=L;
    }
    return M;
}

Mat6 element_matrix(const Element& e, double delta, double eta_local, bool feeddown) {
    switch (e.type) {
        case EType::Drift:  return drift_matrix(e.L);
        case EType::Quad:   return combined_matrix(e.L, e.angle, e.K1, delta);
        case EType::Dipole: return combined_matrix(e.L, e.angle, e.K1, delta);
        case EType::Undulator: {
            Mat6 M = mat_identity();
            double K = e.K1 * e.L;
            M.a[1][0] = -K;
            M.a[3][2] =  K;
            return M;
        }
        case EType::Corrector:
        case EType::RF:
            return mat_identity();
        case EType::Sext: {
            if (!feeddown || delta == 0.0 || eta_local == 0.0 || e.K2 == 0.0)
                return drift_matrix(e.L);
            double S = e.K2 * e.L;           // integrated strength [1/m^2]
            double kf = S * eta_local * delta; // effective focusing
            Mat6 K = mat_identity();
            K.a[1][0] = -kf;   // px += -kf * x
            K.a[3][2] = +kf;   // py += +kf * y
            Mat6 Dh = drift_matrix(e.L * 0.5);
            return mat_mul(Dh, mat_mul(K, Dh));
        }
    }
    return mat_identity();
}

Mat6 lattice_matrix(const Lattice& lat, double delta) {
    Mat6 M = mat_identity();
    for (const auto& e : lat.elems)
        M = mat_mul(element_matrix(e, delta, 0.0, false), M);
    return M;
}

Mat6 lattice_matrix_upto(const Lattice& lat, int upto, double delta) {
    Mat6 M = mat_identity();
    for (int i=0;i<upto && i<(int)lat.elems.size();++i)
        M = mat_mul(element_matrix(lat.elems[i], delta, 0.0, false), M);
    return M;
}

// ---------------- Twiss helpers ----------------
static Twiss twiss_from_block(double m11, double m12, double m21, double m22) {
    Twiss t;
    double c = 0.5*(m11+m22);
    double mu = std::acos(std::max(-1.0, std::min(1.0, c)));
    if (m12 < 0) mu = -mu;
    double s = std::sin(mu);
    if (std::abs(s) < 1e-14) { t.beta = 0; t.alpha = 0; t.gamma = 0; t.phi = 0; return t; }
    t.beta  = m12/s;
    t.alpha = (m11 - m22)/(2.0*s);
    if (t.beta <= 0) { t.beta = 0; t.alpha = 0; t.gamma = 0; return t; }
    t.gamma = (1.0 + t.alpha*t.alpha)/t.beta;
    t.phi = mu;
    return t;
}

void prop_twiss(double& beta, double& alpha, double& gamma,
                double m11, double m12, double m21, double m22) {
    double B2 = m11*m11*beta - 2.0*m11*m12*alpha + m12*m12*gamma;
    double A2 = -m11*m21*beta + (m11*m22 + m12*m21)*alpha - m12*m22*gamma;
    double G2 = m21*m21*beta - 2.0*m21*m22*alpha + m22*m22*gamma;
    beta = B2; alpha = A2; gamma = G2;
}

static double phase_adv(double m11, double m12, double m21, double m22,
                        double beta, double alpha) {
    double sb = std::sqrt(beta), isb = 1.0/sb;
    double r00 = isb,          r01 = 0.0;
    double r10 = alpha*isb,    r11 = sb;
    double ri00 = sb,          ri01 = 0.0;
    double ri10 = -alpha*isb,  ri11 = isb;
    // T = M * Rinv
    double t00 = m11*ri00 + m12*ri10;
    double t01 = m11*ri01 + m12*ri11;
    double t10 = m21*ri00 + m22*ri10;
    double t11 = m21*ri01 + m22*ri11;
    // Mn = R * T
    double n00 = r00*t00 + r01*t10;
    double n01 = r00*t01 + r01*t11;
    return std::atan2(n01, n00);
}

double phase_advance_from_twiss(const Mat6& M, double beta, double alpha) {
    return phase_adv(M.a[0][0], M.a[0][1], M.a[1][0], M.a[1][1], beta, alpha);
}

// ---------------- local dispersion ----------------
void compute_local_dispersion(const Lattice& lat, std::vector<double>& eta_elem) {
    Mat6 Mfull = lattice_matrix(lat, 0.0);
    double a = Mfull.a[0][0], b = Mfull.a[0][1], c = Mfull.a[1][0], d = Mfull.a[1][1];
    double det = a*d - b*c;
    double d1 = Mfull.a[0][5], d2 = Mfull.a[1][5];
    // solve (I - A) eta = d
    double p = 1.0 - a, q = -b, r = -c, s = 1.0 - d;
    double det2 = p*s - q*r;
    double eta  = ( s*d1 - q*d2)/det2;
    double etap = (-r*d1 + p*d2)/det2;
    eta_elem.assign(lat.elems.size(), 0.0);
    for (size_t i=0;i<lat.elems.size();++i) {
        const auto& e = lat.elems[i];
        eta_elem[i] = eta; // value at element entrance
        Mat6 M = element_matrix(e, 0.0, 0.0, false);
        double ne = M.a[0][0]*eta + M.a[0][1]*etap + M.a[0][5];
        double nep = M.a[1][0]*eta + M.a[1][1]*etap + M.a[1][5];
        eta = ne; etap = nep;
    }
    (void)det;
}

// ---------------- tune at momentum offset (with sextupole feeddown) ----------------
static void tune_full(const Lattice& lat, double delta,
                      const std::vector<double>* eta_elem, bool feeddown,
                      double& nux, double& nuy) {
    // full one-turn matrix at delta (with feeddown if requested)
    Mat6 M = mat_identity();
    for (size_t i=0;i<lat.elems.size();++i) {
        double eta = (eta_elem ? (*eta_elem)[i] : 0.0);
        M = mat_mul(element_matrix(lat.elems[i], delta, eta, feeddown), M);
    }
    Twiss tx0 = twiss_from_block(M.a[0][0], M.a[0][1], M.a[1][0], M.a[1][1]);
    Twiss ty0 = twiss_from_block(M.a[2][2], M.a[2][3], M.a[3][2], M.a[3][3]);
    if (tx0.beta <= 0 || ty0.beta <= 0) { nux = 0; nuy = 0; return; }
    double bx=tx0.beta, ax=tx0.alpha, gx=tx0.gamma;
    double by=ty0.beta, ay=ty0.alpha, gy=ty0.gamma;
    double mux=0.0, muy=0.0;
    for (size_t i=0;i<lat.elems.size();++i) {
        double eta = (eta_elem ? (*eta_elem)[i] : 0.0);
        Mat6 Me = element_matrix(lat.elems[i], delta, eta, feeddown);
        mux += phase_adv(Me.a[0][0], Me.a[0][1], Me.a[1][0], Me.a[1][1], bx, ax);
        muy += phase_adv(Me.a[2][2], Me.a[2][3], Me.a[3][2], Me.a[3][3], by, ay);
        prop_twiss(bx, ax, gx, Me.a[0][0], Me.a[0][1], Me.a[1][0], Me.a[1][1]);
        prop_twiss(by, ay, gy, Me.a[2][2], Me.a[2][3], Me.a[3][2], Me.a[3][3]);
    }
    nux = mux/TWOPI;
    nuy = muy/TWOPI;
}

double tune_at_delta(const Lattice& lat, double delta, double& nux, double& nuy) {
    std::vector<double> eta_elem;
    compute_local_dispersion(lat, eta_elem);
    tune_full(lat, delta, &eta_elem, true, nux, nuy);
    return nux;
}

void compute_chromaticity(const Lattice& lat, double& xix, double& xiy) {
    std::vector<double> eta_elem;
    compute_local_dispersion(lat, eta_elem);
    double d = 1e-4;
    double xp, yp, xm, ym;
    tune_full(lat, +d, &eta_elem, true, xp, yp);
    tune_full(lat, -d, &eta_elem, true, xm, ym);
    xix = (xp - xm)/(2.0*d);
    xiy = (yp - ym)/(2.0*d);
}

// ---------------- optics ----------------
OpticsResult compute_optics(const Lattice& lat) {
    OpticsResult o;
    o.circumference = lat.circumference;
    Mat6 Mfull = lattice_matrix(lat, 0.0);
    o.tx = twiss_from_block(Mfull.a[0][0], Mfull.a[0][1], Mfull.a[1][0], Mfull.a[1][1]);
    o.ty = twiss_from_block(Mfull.a[2][2], Mfull.a[2][3], Mfull.a[3][2], Mfull.a[3][3]);

    // periodic dispersion
    {
        double a=Mfull.a[0][0], b=Mfull.a[0][1], c=Mfull.a[1][0], d=Mfull.a[1][1];
        double p=1.0-a, q=-b, r=-c, s=1.0-d;
        double det2 = p*s - q*r;
        double d1=Mfull.a[0][5], d2=Mfull.a[1][5];
        o.eta  = ( s*d1 - q*d2)/det2;
        o.etap = (-r*d1 + p*d2)/det2;
    }

    if (o.tx.beta <= 0 || o.ty.beta <= 0) return o; // unstable

    double bx=o.tx.beta, ax=o.tx.alpha, gx=o.tx.gamma;
    double by=o.ty.beta, ay=o.ty.alpha, gy=o.ty.gamma;
    double ex=o.eta, epx=o.etap;
    double mux=0, muy=0;
    o.I1=o.I2=o.I3=o.I4=o.I5=0.0;
    o.eta_min= 1e9; o.eta_max=-1e9; o.H_max=0.0;

    for (const auto& e : lat.elems) {
        bool bend = (e.L > 0.0 && std::abs(e.angle) > 1e-14 &&
                     (e.type == EType::Dipole || e.type == EType::Quad));
        if (bend) {
            int nseg = (e.type == EType::Dipole) ? 16 : 8;
            double L=e.L, th=e.angle, k1=e.K1;
            double h=th/L;
            for (int k=0;k<nseg;++k) {
                double Ls=L/nseg, ths=th/nseg;
                Mat6 Mh = combined_matrix(Ls*0.5, ths*0.5, k1, 0.0);
                // midpoint twiss and dispersion
                double bmx=bx, amx=ax, gmx=gx, bmy=by, amy=ay, gmy=gy;
                prop_twiss(bmx, amx, gmx, Mh.a[0][0], Mh.a[0][1], Mh.a[1][0], Mh.a[1][1]);
                prop_twiss(bmy, amy, gmy, Mh.a[2][2], Mh.a[2][3], Mh.a[3][2], Mh.a[3][3]);
                double exm  = Mh.a[0][0]*ex + Mh.a[0][1]*epx + Mh.a[0][5];
                double epxm = Mh.a[1][0]*ex + Mh.a[1][1]*epx + Mh.a[1][5];
                double H = gmx*exm*exm + 2.0*amx*exm*epxm + bmx*epxm*epxm;
                double absh = std::abs(h);
                o.I1 += exm*h*Ls;
                o.I2 += h*h*Ls;
                o.I3 += absh*absh*absh*Ls;
                o.I4 += exm*h*(h*h + 2.0*k1)*Ls;
                o.I5 += H*absh*absh*absh*Ls;
                o.eta_min = std::min(o.eta_min, exm);
                o.eta_max = std::max(o.eta_max, exm);
                o.H_max   = std::max(o.H_max, H);
                // advance full slice
                Mat6 Ms = combined_matrix(Ls, ths, k1, 0.0);
                mux += phase_adv(Ms.a[0][0], Ms.a[0][1], Ms.a[1][0], Ms.a[1][1], bx, ax);
                muy += phase_adv(Ms.a[2][2], Ms.a[2][3], Ms.a[3][2], Ms.a[3][3], by, ay);
                prop_twiss(bx, ax, gx, Ms.a[0][0], Ms.a[0][1], Ms.a[1][0], Ms.a[1][1]);
                prop_twiss(by, ay, gy, Ms.a[2][2], Ms.a[2][3], Ms.a[3][2], Ms.a[3][3]);
                double nex  = Ms.a[0][0]*ex + Ms.a[0][1]*epx + Ms.a[0][5];
                double nep  = Ms.a[1][0]*ex + Ms.a[1][1]*epx + Ms.a[1][5];
                ex=nex; epx=nep;
            }
        } else {
            Mat6 Me = element_matrix(e, 0.0, 0.0, false);
            mux += phase_adv(Me.a[0][0], Me.a[0][1], Me.a[1][0], Me.a[1][1], bx, ax);
            muy += phase_adv(Me.a[2][2], Me.a[2][3], Me.a[3][2], Me.a[3][3], by, ay);
            prop_twiss(bx, ax, gx, Me.a[0][0], Me.a[0][1], Me.a[1][0], Me.a[1][1]);
            prop_twiss(by, ay, gy, Me.a[2][2], Me.a[2][3], Me.a[3][2], Me.a[3][3]);
            double nex = Me.a[0][0]*ex + Me.a[0][1]*epx + Me.a[0][5];
            double nep = Me.a[1][0]*ex + Me.a[1][1]*epx + Me.a[1][5];
            ex=nex; epx=nep;
        }
    }
    o.nux = mux/TWOPI;
    o.nuy = muy/TWOPI;

    double gamma = lat.gamma;
    double I2 = std::abs(o.I2), I3 = std::abs(o.I3), I5 = std::abs(o.I5);
    o.Jx = (I2 > 1e-15) ? (1.0 - o.I4/o.I2) : 1.0;
    if (!std::isfinite(o.Jx) || std::abs(o.Jx) < 0.05) o.Jx = 1.0;
    o.Js = 2.0 + o.I4/o.I2;
    o.emittance = CQ*gamma*gamma*I5/(std::abs(o.Jx)*I2);
    o.U0 = CGAMMA*std::pow(lat.E0,4)*I2/(TWOPI);
    o.alpha_c = (lat.circumference>0) ? o.I1/lat.circumference : 0.0;
    double Js_abs = std::abs(o.Js) < 1e-3 ? 2.0 : o.Js;
    double sd2 = CQ*gamma*gamma*I3/(std::abs(Js_abs)*I2);
    o.sigma_delta = std::sqrt(std::max(0.0, sd2));
    double T0 = lat.circumference / CLIGHT;
    double U0 = std::max(o.U0, 1e-12);
    o.tau_x = 2.0*lat.E0*T0/(std::abs(o.Jx)*U0);
    o.tau_y = 2.0*lat.E0*T0/(1.0*U0);
    o.tau_z = 2.0*lat.E0*T0/(std::abs(Js_abs)*U0);

    compute_chromaticity(lat, o.chroma_x, o.chroma_y);
    return o;
}

void correct_chromaticity(Lattice& lat, double target_x, double target_y,
                          double& Sf_out, double& Sd_out) {
    // base (zero sextupoles)
    set_sextupole_strength(lat, 1, 0.0);
    set_sextupole_strength(lat, 2, 0.0);
    double x0, y0;
    compute_chromaticity(lat, x0, y0);

    const double probe = 1.0; // integrated strength probe [1/m^2]
    set_sextupole_strength(lat, 1, probe); set_sextupole_strength(lat, 2, 0.0);
    double xf, yf; compute_chromaticity(lat, xf, yf);
    set_sextupole_strength(lat, 1, 0.0); set_sextupole_strength(lat, 2, probe);
    double xd, yd; compute_chromaticity(lat, xd, yd);

    double a11 = (xf-x0)/probe, a12 = (xd-x0)/probe;
    double a21 = (yf-y0)/probe, a22 = (yd-y0)/probe;
    double det = a11*a22 - a12*a21;

    double Sf = 0, Sd = 0;
    if (std::abs(det) > 1e-12) {
        double b1 = target_x - x0, b2 = target_y - y0;
        Sf = ( b1*a22 - a12*b2)/det;
        Sd = ( a11*b2 - b1*a21)/det;
    }
    set_sextupole_strength(lat, 1, Sf);
    set_sextupole_strength(lat, 2, Sd);
    Sf_out = Sf; Sd_out = Sd;
}

} // namespace skif
