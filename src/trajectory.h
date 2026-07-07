#pragma once


#include<hosking.h>
#include<params.h>
#include<utility.h>


struct Trajectory {
    std::vector<double> xA, yA, phi;
    std::vector<double> xP, yP;
};

Trajectory simulate_trajectory_l1(
    const SimParams&  p,
    uint64_t          seed,
    HoskingFGN&       fgn_A,
    HoskingFGN&       fgn_R,
    HoskingFGN&       fgn_P,
    const L1Weights&  weights)
{
    const int    N  = p.n_steps;
    const double v  = p.v;
    const double dt = p.dt;
    const double k  = p.k;
    
    const double eps2 = p.eps2;


    const double lp_A = p.l1_pref_A();
    const double lp_R = p.l1_pref_R();
    const double lp_P = p.l1_pref_P();
    const double np_A = p.noise_pref_A();
    const double np_R = p.noise_pref_R();
    const double np_P = p.noise_pref_P();

    // ── Noise streams ─────────────────────────────────────────────────────
    fgn_A.reseed(seed);
    auto xi_xA = fgn_A.generate();

    fgn_A.reseed(seed + 2000000u);
    auto xi_yA = fgn_A.generate();

    auto xi_R = fgn_R.generate();          // fgn_R reseeded by caller

    fgn_P.reseed(seed + 4000000u);
    auto xi_xP = fgn_P.generate();

    fgn_P.reseed(seed + 6000000u);
    auto xi_yP = fgn_P.generate();

    // ── Initial conditions ────────────────────────────────────────────────
    std::mt19937_64 rng(seed + 5000000u);
    std::normal_distribution<double>       normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, M_PI);

    Trajectory traj;
    traj.xA.resize(N+1, 0.0);  traj.yA.resize(N+1, 0.0);
    traj.phi.resize(N+1, 0.0);
    traj.xP.resize(N+1, 0.0);  traj.yP.resize(N+1, 0.0);

    double init_distance_x = (k > 0.0)
                         ? normal(rng) * std::sqrt(p.kBT / k)
                         : 0.0;
    double init_distance_y = (k > 0.0)
                         ? normal(rng) * std::sqrt(p.kBT / k)
                         : 0.0;

    traj.xA[0] = 0.0;  traj.yA[0] = 0.0;
    traj.phi[0] = uniform(rng);
    traj.xP[0] = init_distance_x;  
    traj.yP[0] = init_distance_y;

    // ── Increment histories ───────────────────────────────────────────────
    std::vector<double> dxA (N, 0.0), dyA (N, 0.0);
    std::vector<double> dxP (N, 0.0), dyP (N, 0.0);
    std::vector<double> dphi(N, 0.0);
    std::vector<double> dNx (N, 0.0), dNy (N, 0.0);

    // // Raw force history: stores the corrected averaged force F at each
    // // past step. Used in memory sum as lp * FxA_raw[j] * dt.
    // std::vector<double> FxA_raw(N, 0.0), FyA_raw(N, 0.0);
    // std::vector<double> FxP_raw(N, 0.0), FyP_raw(N, 0.0);

    // ── Time integration ──────────────────────────────────────────────────
    for (int n = 1; n <= N; ++n){

        // ══════════════════════════════════════════════════════════════════
        // STEP 1: Rotation  (identical to single-particle code)
        // ══════════════════════════════════════════════════════════════════
        double mem_R = 0.0;
        for (int j = 1; j < n; ++j)
            mem_R += weights.w_R[n-j] * dphi[j-1];

        traj.phi[n] = traj.phi[n-1]
                    - mem_R
                    + lp_R * np_R * xi_R[n];

        dphi[n-1] = traj.phi[n] - traj.phi[n-1];

        double scale = 1 / std::sqrt(1 - eps2 * cos(traj.phi[n]) * cos(traj.phi[n]));

        dNx[n-1]  = dt * std::cos(traj.phi[n]) * scale;   // right-endpoint
        dNy[n-1]  = dt * std::sin(traj.phi[n]) * scale;

        // ══════════════════════════════════════════════════════════════════
        // STEPS 2 & 3: Translation — predictor-corrector
        //
        // MEMORY SUM CONVENTION matches single-particle code exactly:
        //
        //   Single particle (k=0):
        //     mem_x = sum w[n-j] * (v*dNx[j-1] - dx[j-1])
        //     x(n)  = x(n-1) + v*dNx[n-1] + mem_x + noise
        //
        //   Active with force:
        //     mem_xA = sum w[n-j] * (v*dNx[j-1] + lp_A*FxA_raw[j-1]*dt - dxA[j-1])
        //     xA(n)  = xA(n-1) + v*dNx[n-1] + lp_A*F_xA*dt + mem_xA + noise
        //
        //   Passive (no propulsion):
        //     mem_xP = sum w[n-j] * (lp_P*FxP_raw[j-1]*dt - dxP[j-1])
        //     xP(n)  = xP(n-1) + lp_P*F_xP*dt + mem_xP + noise
        //
        // Key: residual = (all driving terms at step j) - (actual increment)
        //      Update  = previous + current driving + memory + noise
        //      Memory sum is ADDED (positive), matching single-particle code.
        // ══════════════════════════════════════════════════════════════════

        double mem_xA = 0.0, mem_yA = 0.0;
        double mem_xP = 0.0, mem_yP = 0.0;

        for (int j = 1; j < n; ++j){
            double wA = weights.w_A[n-j];
            double wP = weights.w_P[n-j];

            // Active: residual = (propulsion + force_contribution) - actual_increment
            mem_xA += wA * (v*dNx[j-1] - dxA[j-1]);
            mem_yA += wA * (v*dNy[j-1] - dyA[j-1]);

            // Passive: residual = force_contribution - actual_increment
            mem_xP += wP * (0.0        - dxP[j-1]);
            mem_yP += wP * (0.0        - dyP[j-1]);
        }

        // Force at t_{n-1} (old positions, for predictor)
        double fxA_old = -k * (traj.xA[n-1] - traj.xP[n-1]);
        double fyA_old = -k * (traj.yA[n-1] - traj.yP[n-1]);
        double fxP_old = -fxA_old;   // Equal force
        double fyP_old = -fyA_old;   // In opposite direction

        // ── PREDICTOR (force at t_{n-1}) ──────────────────────────────────
        // Identical structure to the single-particle update, plus force term
        double xA_pred = traj.xA[n-1] 
                        + v*dNx[n-1] 
                        + lp_A*fxA_old
                        + mem_xA 
                        + lp_A*np_A*xi_xA[n];
        double yA_pred = traj.yA[n-1] 
                        + v*dNy[n-1] 
                        + lp_A*fyA_old
                        + mem_yA 
                        + lp_A*np_A*xi_yA[n];

        double xP_pred = traj.xP[n-1] 
                        + lp_P*fxP_old
                        + mem_xP 
                        + lp_P*np_P*xi_xP[n];
        double yP_pred = traj.yP[n-1] 
                        + lp_P*fyP_old
                        + mem_yP 
                        + lp_P*np_P*xi_yP[n];

        // // ── CORRECTOR (averaged force) ─────────────────────────────────────
        double fxA_pred = -k * (xA_pred - xP_pred);
        double fyA_pred = -k * (yA_pred - yP_pred);
        double fxP_pred = -fxA_pred;
        double fyP_pred = -fyA_pred;

        double fxA_avg = 0.5 * (fxA_old + fxA_pred);
        double fyA_avg = 0.5 * (fyA_old + fyA_pred);
        double fxP_avg = 0.5 * (fxP_old + fxP_pred);
        double fyP_avg = 0.5 * (fyP_old + fyP_pred);

        // Final corrected positions — same structure as predictor, averaged force
        traj.xA[n] = traj.xA[n-1] 
                    + v*dNx[n-1] 
                    + lp_A*fxA_avg
                    + mem_xA 
                    + lp_A*np_A*xi_xA[n];

        traj.yA[n] = traj.yA[n-1] 
                    + v*dNy[n-1] 
                    + lp_A*fyA_avg
                    + mem_yA 
                    + lp_A*np_A*xi_yA[n];

        traj.xP[n] = traj.xP[n-1] 
                    + lp_P*fxP_avg
                    + mem_xP 
                    + lp_P*np_P*xi_xP[n];

        traj.yP[n] = traj.yP[n-1] 
                    + lp_P*fyP_avg
                    + mem_yP 
                    + lp_P*np_P*xi_yP[n];

        // ── Store increments ──────────────────────────────────────────────
        dxA[n-1] = traj.xA[n] - traj.xA[n-1];
        dyA[n-1] = traj.yA[n] - traj.yA[n-1];
        dxP[n-1] = traj.xP[n] - traj.xP[n-1];
        dyP[n-1] = traj.yP[n] - traj.yP[n-1];

        // Store averaged raw force for future memory residuals
        // FxA_raw[n-1] = fxA_avg;
        // FyA_raw[n-1] = fyA_avg;
        // FxP_raw[n-1] = fxP_avg;
        // FyP_raw[n-1] = fyP_avg;
    }

    return traj;
}