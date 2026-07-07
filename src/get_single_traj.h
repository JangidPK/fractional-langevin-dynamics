#pragma once

#include<hosking.h>
#include<utility.h>
#include<params.h>
#include<trajectory.h>



void single_trajectory(int rank, int nprocs)
{
    SimParams p;

    const int    N     = p.n_steps;
    const int    Ntraj = p.n_traj;
    const double dt    = p.dt;

    if (rank == 0){
        std::cout << "════════════════════════════════════════\n"
                  << " ABP + Passive Particle Simulation\n"
                  << " (Predictor-Corrector harmonic force)\n"
                  << " Author: Pankaj Kumar Jangid\n"
                  << " Date  : March 5, 2026\n"
                  << "════════════════════════════════════════\n"
                  << " Steps per traj:   " << N         << "\n"
                  << " dt:               " << dt        << "\n"
                  << " alpha_A:          " << p.alpha_A << "\n"
                  << " gamma_A:          " << p.gamma_A << "\n"
                  << " alpha_R:          " << p.alpha_R << "\n"
                  << " gamma_R:          " << p.gamma_R << "\n"
                  << " alpha_P:          " << p.alpha_P << "\n"
                  << " gamma_P:          " << p.gamma_P << "\n"
                  << " v:                " << p.v       << "\n"
                  << " k (spring):       " << p.k       << "\n"
                  << " kBT:              " << p.kBT     << "\n"
                  << "════════════════════════════════════════\n\n";
    

        L1Weights  weights(N, p.alpha_A, p.alpha_R, p.alpha_P);
        HoskingFGN fgn_A(N+1, p.H_A(), 0u);
        HoskingFGN fgn_R(N+1, p.H_R(), 0u);
        HoskingFGN fgn_P(N+1, p.H_P(), 0u);



        uint64_t traj_seed = static_cast<uint64_t>(p.seed)*1u;

        fgn_R.reseed(traj_seed + 3000000u);

        auto traj = simulate_trajectory_l1(p, traj_seed,
                                            fgn_A, fgn_R, fgn_P, weights);

            
        std::ofstream file(p.traj_file, std::ios::out);
        if (!file.is_open()){
            std::cerr << "Error: cannot open output file.\n";
            return;
        }

        for (int i = 0; i < traj.xA.size(); ++i){
            double t = i * dt;
            file << t          << ","
                    << traj.xA[i] << ","
                    << traj.yA[i] << ","
                    << traj.xP[i] << ","
                    << traj.yP[i] << "\n";
        }

        std::cout << "Output written to .. "<< p.traj_file <<"\n";
    }
}
