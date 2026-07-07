#pragma once
#include <params.h>
#include <hosking.h>
#include <utility.h>
#include <trajectory.h>
#include <mpi.h>



void simulate(int rank, int nprocs)
{
    SimParams p;

    const int    N     = p.n_steps;
    const int    Ntraj = p.n_traj;
    const double dt    = p.dt;

    int base         = Ntraj / nprocs;
    int remainder    = Ntraj % nprocs;
    int local_n      = base + (rank < remainder ? 1 : 0);
    int global_start = rank * base + std::min(rank, remainder);

    if (rank == 0){
        std::cout << "════════════════════════════════════════\n"
                  << " ABP + Passive Particle Simulation\n"
                  << " (Predictor-Corrector harmonic force)\n"
                  << " Author: Pankaj Kumar Jangid\n"
                  << " Date  : March 5, 2026\n"
                  << "════════════════════════════════════════\n"
                  << " MPI ranks:        " << nprocs    << "\n"
                  << " Trajectories:     " << Ntraj     << "\n"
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
    }

    L1Weights  weights(N, p.alpha_A, p.alpha_R, p.alpha_P);
    HoskingFGN fgn_A(N+1, p.H_A(), 0u);
    HoskingFGN fgn_R(N+1, p.H_R(), 0u);
    HoskingFGN fgn_P(N+1, p.H_P(), 0u);

    std::vector<double> local_msd_rA   (N+1, 0.0);
    std::vector<double> local_msd_rP   (N+1, 0.0);
    std::vector<double> local_msd_phi  (N+1, 0.0);
    std::vector<double> local_msd_inter(N+1, 0.0);

    for (int i = 0; i < local_n; ++i){

        int      global_i  = global_start + i;
        uint64_t traj_seed = static_cast<uint64_t>(p.seed)
                           + static_cast<uint64_t>(global_i) * 7u;

        fgn_R.reseed(traj_seed + 3000000u);

        auto traj = simulate_trajectory_l1(p, traj_seed,
                                           fgn_A, fgn_R, fgn_P, weights);

        double sep_x0 = traj.xA[0] - traj.xP[0];
        double sep_y0 = traj.yA[0] - traj.yP[0];

        for (int n = 0; n <= N; ++n){

            double dxA_ = traj.xA[n] - traj.xA[0];
            double dyA_ = traj.yA[n] - traj.yA[0];
            local_msd_rA[n] += dxA_*dxA_ + dyA_*dyA_;

            double dxP_ = traj.xP[n] - traj.xP[0];
            double dyP_ = traj.yP[n] - traj.yP[0];
            local_msd_rP[n] += dxP_*dxP_ + dyP_*dyP_;

            
            double dphi_ = traj.phi[n] - traj.phi[0];
            local_msd_phi[n] += dphi_*dphi_;
            
            double dxA1_ = traj.xA[n] - traj.xA[n-1];
            double dyA1_ = traj.yA[n] - traj.yA[n-1];
            double norm = std::sqrt(dxA1_ * dxA1_ + dyA1_ * dyA1_);
            
            double sep_x = (traj.xA[n] - traj.xP[n]) - sep_x0;
            double sep_y = (traj.yA[n] - traj.yP[n]) - sep_y0;
            local_msd_inter[n] += sep_x*sep_x + sep_y*sep_y;

        }
    }

    std::vector<double> global_msd_rA   (N+1, 0.0);
    std::vector<double> global_msd_rP   (N+1, 0.0);
    std::vector<double> global_msd_phi  (N+1, 0.0);
    std::vector<double> global_msd_inter(N+1, 0.0);

    MPI_Reduce(local_msd_rA.data(),    global_msd_rA.data(),
               N+1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_msd_rP.data(),    global_msd_rP.data(),
               N+1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_msd_phi.data(),   global_msd_phi.data(),
               N+1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_msd_inter.data(), global_msd_inter.data(),
               N+1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0){
        std::ofstream file(p.msd_file, std::ios::out);
        if (!file.is_open()){
            std::cerr << "Error: cannot open output file.\n";
            return;
        }

        // file << "# t, MSD_rA, MSD_rP, MSD_phi, MSD_inter\n"
        //      << "# MSD_rA    = <|r_A(t) - r_A(0)|^2>\n"
        //      << "# MSD_rP    = <|r_P(t) - r_P(0)|^2>\n"
        //      << "# MSD_phi   = <|phi(t) - phi(0)|^2>\n"
        //      << "# MSD_inter = <|[r_A(t)-r_P(t)] - [r_A(0)-r_P(0)]|^2>\n";

        std::vector<long> log_steps;
        generate_lag_time(log_steps, N, 100);

        for (long idx : log_steps){
            double t = idx * dt;
            file << t                              << ","
                 << global_msd_rA[idx]    / Ntraj  << ","
                 << global_msd_rP[idx]    / Ntraj  << ","
                 << global_msd_phi[idx]   / Ntraj  << ","
                 << global_msd_inter[idx] / Ntraj  << "\n";
        }

        std::cout << "Output written to ../Data/abp_coupled_msd_v0.csv\n";
    }
}
