# Active Particle Simulation in Viscoelastic Media

## Overview

This project contains a C++ implementation for simulating the dynamics of an active particle in a viscoelastic medium. The particle dynamics are driven by **fractional Gaussian noise (fGn)**, which is generated using the **Hosking method**. The simulator can compute ensemble statistics as well as generate particle trajectories for further analysis.

## Features

* Generation of fractional Gaussian noise (fGn) using the Hosking algorithm.
* Simulation of active particle dynamics in a viscoelastic environment.
* Calculation of the **Mean Squared Displacement (MSD)**.
* Generation of a **single particle trajectory**.
* Generation of **multiple independent trajectories** for ensemble averaging.
* Runtime configuration through an external `input.dat` parameter file.
* Automatic writing of simulation results to output data files.

## Input Parameters

All simulation parameters are read from the `input.dat` file. Typical parameters include:

* Physical parameters (temperature, activity, etc.)
* Fractional exponents and friction coefficients
* Numerical parameters (time step, number of steps, number of trajectories)
* Random number seed
* Simulation mode (MSD or trajectory)
* Output file names


## Output

Depending on the selected simulation mode, the program writes:

* Mean Squared Displacement (MSD) data
* A single particle trajectory
* Multiple particle trajectories

The output is written as text/CSV files that can be readily analyzed or visualized using Python, MATLAB, Origin, or other data analysis software.
