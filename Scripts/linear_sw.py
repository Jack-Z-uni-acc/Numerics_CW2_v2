###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Time integration and plotting routines for the linear
#              one-dimensional shallow-water equations.
###############################################################################

# Import NumPy for array operations.
import numpy as np

# Import the finite-difference grid, initial-condition, and stepping routines.
import helpers

# Import operating-system utilities for creating the output directory.
import os

# Import Matplotlib for plotting numerical solutions.
import matplotlib.pyplot as plt


# Simulate the linear shallow-water model for a specified number of time steps.
#
# Inputs:
#     initial (str): Initial condition name, either 'standard' or 'spurious'.
#     step (callable): One-step finite-difference update function.
#     Nt (int): Number of time steps.
#     dt (float): Time-step size.
#     dx (float): Grid spacing.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     L (float): Periodic domain length.
# Outputs:
#     h_grid (1darray): Coordinates of the height points.
#     h_levels (list): Height fields at the initial and every subsequent time level.
#
def simulate(initial='standard', step=helpers.colocated_step, Nt=5, dt=6, dx=2e5, g=10, H=1e4, L=8e6):

	# Select the grid locations associated with the requested stepping scheme.
	if step == helpers.colocated_step:
		u_grid, h_grid = helpers.make_grid('colocated', L=L, dx=dx)

	elif step == helpers.staggered_step:
		u_grid, h_grid = helpers.make_grid('staggered', L=L, dx=dx)

	# Evaluate the default smooth initial condition on the velocity grid.
	u_levels = [0 * u_grid]

	# Select the requested initial condition for the height field.
	if initial == 'standard':
		h0 = helpers.initial(h_grid, L=L)
		h_levels = [h0]

	elif initial == 'spurious':
		h0 = helpers.spurious_initial(h_grid, L=L)
		h_levels = [h0]

	# Advance the model and retain every solution level.
	for _ in range(Nt):

		# Retrieve the most recently calculated velocity and height fields.
		u_current = u_levels[-1]
		h_current = h_levels[-1]

		# Apply one time step of the selected finite-difference scheme.
		h, u = step(u_current, h_current, dt=dt, dx=dx, g=g, H=H)

		# Store the newly calculated fields for later analysis.
		u_levels.append(u)
		h_levels.append(h)

	# Return the height-grid coordinates and all stored height fields.
	return h_grid, h_levels


# Plot final solutions for the standard and spurious initial conditions.
#
# Inputs:
#     None.
# Outputs:
#     None: Saves standard and spurious solution plots to the Figures directory.
#
def plot():

	# Create the output directory if it does not already exist.
	if not os.path.exists('Figures'):
		os.makedirs('Figures')

	# Simulate the standard condition on colocated and staggered grids.
	colocated_grid, colocated_h = simulate()
	staggered_grid, staggered_h = simulate(step=helpers.staggered_step)

	# Plot and save the final standard-condition solutions.
	plt.plot(colocated_grid, colocated_h[-1], label='Colocated grid')
	plt.plot(staggered_grid, staggered_h[-1], label='Staggered grid')
	plt.plot(colocated_grid, colocated_h[0], label='Initial condition')
	plt.legend()
	plt.savefig('Figures/standard_solutions.pdf')
	plt.clf()

	# Simulate the alternating, spurious condition on both grids.
	_, colocated_h_spurious = simulate(initial='spurious')
	_, staggered_h_spurious = simulate(initial='spurious', step=helpers.staggered_step)

	# Plot and save the final spurious-condition solutions.
	#plt.plot(colocated_grid, colocated_h_spurious[-1], label='Colocated grid')
	plt.plot(staggered_grid, staggered_h_spurious[-1], label='Staggered grid')
	#plt.plot(colocated_grid, colocated_h_spurious[0], label='Initial condition')
	plt.legend()
	plt.savefig('Figures/spurious_solutions.pdf')
	plt.clf()

	# The plotting routine writes figures to disk and returns no data.
	return None
