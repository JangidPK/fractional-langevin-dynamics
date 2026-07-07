#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct SimParams {

    // ---------------- Physical ----------------
    double kBT = 1.0;
    double k   = 0.01;
    double v   = 1.0;

    // Active translational
    double alpha_A = 0.8;
    double gamma_A = 1.0;

    // Passive translational
    double alpha_P = 0.4;
    double gamma_P = 1.0;

    // Active rotational
    double alpha_R = 0.5;
    double gamma_R = 4.0;

    double eps  = 0.0;
    double eps2 = 0.0;

    double dt = 0.01;

    int n_steps = 200000;
    int n_traj  = 800;

    uint64_t seed = 123456;

    std::string run_type = "MSD";

    std::string msd_file =
        "../data/abp_coupled_msd1.csv";

    std::string traj_file =
        "../data/traj_abp_coupled_msd_case_3_long1.csv";

    SimParams(const std::string& filename = "param.dat")
    {
        load(filename);
    }

    void load(const std::string& filename)
    {
        std::ifstream file(filename);

        if (!file)
            throw std::runtime_error("Cannot open parameter file: " + filename);

        std::string line;

        while (std::getline(file, line))
        {
            // Remove comments
            auto comment = line.find('#');
            if (comment != std::string::npos)
                line.erase(comment);

            if (line.empty())
                continue;

            std::istringstream iss(line);

            std::string key;
            if (!std::getline(iss, key, '='))
                continue;

            std::string value;
            if (!std::getline(iss, value))
                continue;

            // trim whitespace
            auto trim = [](std::string &s)
            {
                s.erase(0, s.find_first_not_of(" \t"));
                s.erase(s.find_last_not_of(" \t")+1);
            };

            trim(key);
            trim(value);

            if      (key=="kBT")      kBT = std::stod(value);
            else if (key=="k")        k = std::stod(value);
            else if (key=="v")        v = std::stod(value);

            else if (key=="alpha_A")  alpha_A = std::stod(value);
            else if (key=="gamma_A")  gamma_A = std::stod(value);

            else if (key=="alpha_P")  alpha_P = std::stod(value);
            else if (key=="gamma_P")  gamma_P = std::stod(value);

            else if (key=="alpha_R")  alpha_R = std::stod(value);
            else if (key=="gamma_R")  gamma_R = std::stod(value);

            else if (key=="eps")      eps = std::stod(value);

            else if (key=="dt")       dt = std::stod(value);

            else if (key=="n_steps")  n_steps = std::stoi(value);
            else if (key=="n_traj")   n_traj = std::stoi(value);

            else if (key=="seed")     seed = std::stoull(value);

            else if (key=="run_type") run_type = value;

            else if (key=="msd_file")  msd_file = value;
            else if (key=="traj_file") traj_file = value;

            else
                std::cerr << "Unknown parameter: " << key << '\n';
        }

        eps2 = eps * eps;
    }

    // ---------------- Derived ----------------

    double H_A() const { return 1.0 - alpha_A / 2.0; }
    double H_R() const { return 1.0 - alpha_R / 2.0; }
    double H_P() const { return 1.0 - alpha_P / 2.0; }

    double eta_A() const {return gamma_A * std::tgamma(3.0 - alpha_A);}

    double eta_R() const {return gamma_R * std::tgamma(3.0 - alpha_R);
    }

    double eta_P() const {return gamma_P * std::tgamma(3.0 - alpha_P);
    }

    double l1_pref_A() const {return std::tgamma(2.0 - alpha_A) *
               std::pow(dt, alpha_A) / eta_A();
    }

    double l1_pref_R() const {return std::tgamma(2.0 - alpha_R) *
               std::pow(dt, alpha_R) / eta_R();
    }

    double l1_pref_P() const {return std::tgamma(2.0 - alpha_P) *
               std::pow(dt, alpha_P) / eta_P();
    }

    double noise_pref_A() const {return std::sqrt(2.0 * gamma_A * kBT) *
               std::pow(dt, -alpha_A / 2.0);
    }

    double noise_pref_R() const {return std::sqrt(2.0 * gamma_R * kBT) *
               std::pow(dt, -alpha_R / 2.0);
    }

    double noise_pref_P() const {return std::sqrt(2.0 * gamma_P * kBT) *
               std::pow(dt, -alpha_P / 2.0);
    }
};