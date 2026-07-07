#pragma once

#include<hosking.h>
#include<utility.h>
#include<params.h>
#include<trajectory.h>
#include <iomanip>
// #include <sstream>
void generate_trajectories(int rank, int nprocs)
{
    SimParams p;

    const int N     = p.n_steps;
    const int Ntraj = 500;      // total trajectories
    const double dt = p.dt;

    if(rank == 0)
    {
        std::cout << "Generating "
                  << Ntraj
                  << " trajectories using "
                  << nprocs
                  << " processors\n\n";
    }

    L1Weights weights(N, p.alpha_A, p.alpha_R, p.alpha_P);

    for(int traj_id = rank; traj_id < Ntraj; traj_id += nprocs)
    {

        // unique seed per trajectory
        uint64_t traj_seed =
            static_cast<uint64_t>(p.seed) + traj_id * 1000u;

        HoskingFGN fgn_A(N+1, p.H_A(), traj_seed + 1000u);
        HoskingFGN fgn_R(N+1, p.H_R(), traj_seed + 2000u);
        HoskingFGN fgn_P(N+1, p.H_P(), traj_seed + 3000u);

        auto traj =
            simulate_trajectory_l1(p,
                                   traj_seed,
                                   fgn_A,
                                   fgn_R,
                                   fgn_P,
                                   weights);


        // generate filename trajectory_name_001.csv
        std::stringstream filename;
        
        filename
            // << "../data/traj_abp_coupled_msd_high_k_case4_"
            << "../data/traj_abp_coupled_msd_case_4_long1_"
            << std::setw(3)
            << std::setfill('0')
            << traj_id + 1
            << ".csv";


        std::ofstream file(filename.str());

        if(!file.is_open())
        {
            std::cerr << "Error writing file\n";
            continue;
        }

        for(int i = 0; i < traj.xA.size(); ++i)
        {
            double t = i * dt;

            file << t << ","
                 << traj.xA[i] << ","
                 << traj.yA[i] << ","
                 << traj.xP[i] << ","
                 << traj.yP[i] << "\n";
        }

        file.close();

        std::cout
            << "Rank "
            << rank
            << " wrote "
            << filename.str()
            << "\n";
    }
}