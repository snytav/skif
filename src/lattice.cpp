#include "skif.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace skif {

static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b-1])) --b;
    return s.substr(a, b-a);
}

static bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

// parse "KEY=VALUE" tokens into a map; positional tokens returned too
struct Tok {
    std::string key;   // empty if positional
    std::string val;
};

static std::vector<Tok> tokenize(const std::string& line) {
    std::vector<Tok> out;
    std::istringstream ss(line);
    std::string w;
    while (ss >> w) {
        auto eq = w.find('=');
        if (eq == std::string::npos) out.push_back({"", w});
        else out.push_back({w.substr(0, eq), w.substr(eq+1)});
    }
    return out;
}

Lattice parse_lattice(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open lattice file: " + path);

    struct Frame { int count; std::vector<Element> elems; bool isRepeat; };
    std::vector<Frame> stack;
    stack.push_back({1, {}, false});

    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;

        std::string upper = line;
        for (auto& c : upper) c = (char)std::toupper((unsigned char)c);

        if (starts_with(upper, "TITLE") || starts_with(upper, "CIRCUMFERENCE"))
            continue;

        auto tk = tokenize(line);
        if (tk.empty()) continue;
        std::string kw = tk[0].val;
        for (auto& c : kw) c = (char)std::toupper((unsigned char)c);

        if (kw == "REPEAT") {
            int n = (tk.size() > 1) ? std::stoi(tk[1].val) : 1;
            stack.push_back({n, {}, true});
            continue;
        }
        if (kw == "END") {
            if (stack.size() <= 1) throw std::runtime_error("unmatched END");
            Frame f = stack.back(); stack.pop_back();
            for (int r = 0; r < f.count; ++r)
                stack.back().elems.insert(stack.back().elems.end(), f.elems.begin(), f.elems.end());
            continue;
        }

        Element e;
        if (kw == "DRIFT") {
            e.type = EType::Drift;
            if (tk.size() < 2) throw std::runtime_error("DRIFT needs length");
            e.L = std::stod(tk[1].val);
        } else if (kw == "QUAD") {
            e.type = EType::Quad;
            if (tk.size() < 2) throw std::runtime_error("QUAD needs length");
            e.L = std::stod(tk[1].val);
            for (size_t i=2;i<tk.size();++i) {
                if (tk[i].key=="K1") e.K1 = std::stod(tk[i].val);
                else if (tk[i].key=="ANGLE") e.angle = std::stod(tk[i].val);
            }
        } else if (kw == "SEXT") {
            e.type = EType::Sext;
            if (tk.size() < 2) throw std::runtime_error("SEXT needs length");
            e.L = std::stod(tk[1].val);
            for (size_t i=2;i<tk.size();++i) {
                if (tk[i].key=="K2") e.K2 = std::stod(tk[i].val);
                else if (tk[i].key=="NAME") {
                    e.name = tk[i].val;
                    std::string nm = e.name;
                    for (auto& c : nm) c = (char)std::toupper((unsigned char)c);
                    if (nm=="SF" || nm=="F") e.family = 1;
                    else if (nm=="SD" || nm=="D") e.family = 2;
                }
            }
        } else if (kw == "DIPOLE") {
            e.type = EType::Dipole;
            if (tk.size() < 2) throw std::runtime_error("DIPOLE needs length");
            e.L = std::stod(tk[1].val);
            for (size_t i=2;i<tk.size();++i) {
                if (tk[i].key=="ANGLE") e.angle = std::stod(tk[i].val);
                else if (tk[i].key=="K1") e.K1 = std::stod(tk[i].val);
            }
        } else if (kw == "CORRECTOR" || kw == "CORR") {
            e.type = EType::Corrector;
            for (size_t i=1;i<tk.size();++i) {
                if (tk[i].key=="THX") e.thx = std::stod(tk[i].val);
                else if (tk[i].key=="THY") e.thy = std::stod(tk[i].val);
            }
        } else if (kw == "RF") {
            e.type = EType::RF;
            for (size_t i=1;i<tk.size();++i) {
                if (tk[i].key=="VOLT") e.volt = std::stod(tk[i].val);
                else if (tk[i].key=="FREQ") e.freq = std::stod(tk[i].val);
                else if (tk[i].key=="PHASE") e.phase = std::stod(tk[i].val);
            }
        } else {
            // ignore unknown directive
            continue;
        }
        for (const auto& t : tk) {
            if (t.key=="RX") e.rx = std::stod(t.val);
            else if (t.key=="RY") e.ry = std::stod(t.val);
        }
        stack.back().elems.push_back(e);
    }
    if (stack.size() != 1) throw std::runtime_error("unclosed REPEAT block");

    Lattice lat;
    lat.elems = stack.back().elems;
    compute_positions(lat);
    return lat;
}

void compute_positions(Lattice& lat) {
    double s = 0.0;
    for (auto& e : lat.elems) {
        e.s0 = s;
        if (e.type != EType::Corrector && e.type != EType::RF && e.type != EType::Undulator)
            s += e.L;
    }
    lat.circumference = s;
}

void set_sextupole_strength(Lattice& lat, int family, double S) {
    for (auto& e : lat.elems) {
        if (e.type == EType::Sext && e.family == family) {
            e.K2 = (e.L > 0.0) ? S / e.L : 0.0;
        }
    }
}

void add_misalignments(Lattice& lat, double sx, double sy, uint64_t seed) {
    Rng rng(seed);
    for (auto& e : lat.elems) {
        if (e.type == EType::Drift || e.type == EType::Corrector || e.type == EType::RF) {
            e.dx = 0.0; e.dy = 0.0;
        } else {
            e.dx = sx > 0 ? rng.gauss() * sx : 0.0;
            e.dy = sy > 0 ? rng.gauss() * sy : 0.0;
        }
    }
}

void set_apertures(Lattice& lat, double rx, double ry) {
    lat.rx = rx; lat.ry = ry;
}

} // namespace skif
