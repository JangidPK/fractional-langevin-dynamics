#pragma once

#include<vector>
#include<cmath>

void generate_lag_time(
    std::vector<long>& nlist,
    long               m,
    int                num_points)
{
    nlist.clear();
    double log_start = 0.0;
    double log_end   = std::log10((double)m);
    double delta     = (log_end - log_start) / (num_points - 1);

    long previous = -1;
    for (int i = 0; i < num_points; ++i){
        double exponent = log_start + i * delta;
        long lag = (long)std::round(std::pow(10.0, exponent));
        if (lag < 1)  lag = 1;
        if (lag >= m) lag = m - 1;
        if (lag != previous){
            nlist.push_back(lag);
            previous = lag;
        }
    }
}


struct L1Weights {
    std::vector<double> w_A, w_R, w_P;

    L1Weights(int n_steps, double alpha_A, double alpha_R, double alpha_P)
        : w_A(n_steps + 1, 0.0),
          w_R(n_steps + 1, 0.0),
          w_P(n_steps + 1, 0.0)
    {
        for (int k = 0; k <= n_steps; ++k){
            double kd = static_cast<double>(k);
            w_A[k] = std::pow(kd+1.0, 1.0-alpha_A) 
                    - std::pow(kd, 1.0-alpha_A);
            w_R[k] = std::pow(kd+1.0, 1.0-alpha_R) 
                    - std::pow(kd, 1.0-alpha_R);
            w_P[k] = std::pow(kd+1.0, 1.0-alpha_P) 
                    - std::pow(kd, 1.0-alpha_P);
        }
    }
};
