#pragma once

#include<stdexcept>
#include<random>

class HoskingFGN {
public:
    HoskingFGN(long n, double H, uint64_t seed = 0u)
        : n_(n), H_(H), seed_(seed),
          phi_(n, 0.0), psi_(n, 0.0), cov_(n, 0.0)
    {
        if (H <= 0.0 || H >= 1.0)
            throw std::invalid_argument("H must be in (0,1).");
        if (n < 1)
            throw std::invalid_argument("n must be >= 1.");
        precompute_covariance();
    }

    void reseed(uint64_t s) { seed_ = s; }

    std::vector<double> generate()
    {
        std::mt19937_64 rng(seed_);
        std::normal_distribution<double> normal(0.0, 1.0);

        std::vector<double> out(n_);
        std::fill(phi_.begin(), phi_.end(), 0.0);
        std::fill(psi_.begin(), psi_.end(), 0.0);

        out[0] = normal(rng);
        double v = 1.0;

        for (long i = 1; i < n_; ++i){
            phi_[i-1] = cov_[i];
            for (long j = 0; j < i-1; ++j){
                psi_[j]    = phi_[j];
                phi_[i-1] -= psi_[j] * cov_[i-j-1];
            }
            phi_[i-1] /= v;

            for (long j = 0; j < i-1; ++j)
                phi_[j] = psi_[j] - phi_[i-1] * psi_[i-j-2];

            v *= (1.0 - phi_[i-1] * phi_[i-1]);

            out[i] = 0.0;
            for (long j = 0; j < i; ++j)
                out[i] += phi_[j] * out[i-j-1];
            out[i] += std::sqrt(v) * normal(rng);
        }
        return out;
    }

private:
    long     n_;
    double   H_;
    uint64_t seed_;
    std::vector<double> phi_, psi_, cov_;

    static double covariance(long k, double H)
    {
        if (k == 0) return 1.0;
        return 0.5*(std::pow(k-1,2.0*H) - 2.0*std::pow(k,2.0*H)
                                         + std::pow(k+1,2.0*H));
    }
    void precompute_covariance(){
        for (long k = 0; k < n_; ++k)
            cov_[k] = covariance(k, H_);
    }
};