# Linear Shallow-Water Model

Run the complete set of simulations and generate all figures by executing main.py

A one-dimensional numerical study of the linear shallow-water equations on a periodic domain. The project compares explicit colocated-grid and staggered-grid finite-difference schemes with a semi-implicit staggered-grid method.

The scripts investigate numerical accuracy, convergence, stability, and the behaviour of a deliberately spurious alternating initial condition.

The script runs the convergence, method-comparison, and stability tests for both standard and spurious initial conditions. It then generates solution plots for the explicit methods.

All figures are written to the Figures/ directory.

# Scripts:

helpers.py: Contains helper functions for running simulations
linear_sw.py: Runs the standard solvers for 1 revolution
semi_implicit.py: Runs the semi implicit solver for 1 revolution
tests.py: Contains functions to run all relevant tests on each method
main.py: Runs tests over each method and initial condition