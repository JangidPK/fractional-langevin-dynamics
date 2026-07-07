
#include <cmath>
#include <fstream>
#include <iostream>
// #include <stdexcept>
// #include <string>
#include <mpi.h>
#include <params.h>
#include <simulate.h>
#include <get_many_traj.h>
#include <get_single_traj.h>


int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    double t0 = MPI_Wtime();

    SimParams  params("input.dat");

    if (params.run_type == "MSD"){
        simulate(rank, nprocs);
    }
    else if(params.run_type == "single_traj"){
        single_trajectory(rank, nprocs);
    }
    else if (params.run_type == "many_traj"){
      generate_trajectories(rank, nprocs);
    }
    else{
      std::cout << "choose valid simulation type"<<std::endl;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0)
        std::cout << "Wall time: " << MPI_Wtime() - t0 << " s\n";

    MPI_Finalize();
    return 0;
}
