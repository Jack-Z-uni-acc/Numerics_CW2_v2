###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Convergence, grid-comparison, and stability tests for the
#              linear shallow-water model.
###############################################################################

# Import operating-system utilities for creating figure directories.
import os

# Import the model stepping and simulation routines.
import helpers
import linear_sw

# Import NumPy for resolution and CFL-number arrays.
import numpy as np

# Import the semi-implicit solver module.
import semi_implicit

# Import Matplotlib for producing test figures.
import matplotlib.pyplot as plt


# Calculate the error after one wave revolution for a chosen method.
#
# Inputs:
#     Nx (int): Number of grid points.
#     type (str): Grid or solver type: 'colocated', 'staggered', or 'semi implicit'.
#     initial (str): Initial condition name, either 'standard' or 'spurious'.
#     L (float): Periodic domain length.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     CFL (float): Courant number used to choose the time step.
# Outputs:
#     error (float): Relative L2 height error after one wave revolution.
#
def revolution(Nx, type, initial='standard', L=8e6, g=10, H=1e4, CFL=0.5):

	# Calculate the grid spacing, wave speed, revolution time, and time step.
	Nx = int(Nx)
	dx = L / Nx
	c = np.sqrt(g * H)
	T = L / c

	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	# Use the separate semi-implicit implementation when requested.
	if type == 'semi implicit':

		return semi_implicit.revolution(Nx, initial=initial, L=L, g=g, H=H, CFL=CFL)

	# Select the explicit finite-difference scheme.
	elif type != 'semi implicit':

		if type == 'colocated':
			step = helpers.colocated_step

		elif type == 'staggered':
			step = helpers.staggered_step

		# Integrate the selected scheme for one complete revolution.
		_, h_levels = linear_sw.simulate(initial=initial, step=step, Nt=Nt, dt=dt, dx=dx, g=g, H=H, L=L)

	else:
		raise ValueError("type must be 'semi implicit', 'colocated' or 'staggered'")

	# Return the relative L2 error between the initial and final height fields.
	return helpers.l2_error(h_levels[0], h_levels[-1])


# Plot error against resolution for one grid or time-stepping formulation.
#
# Inputs:
#     filename (str): Base name of the output figure.
#     type (str): Grid or solver type to test.
#     initial (str): Initial condition name.
#     directory (str): Directory for the output figure.
#     ext (str): Output file extension.
#     L (float): Periodic domain length.
# Outputs:
#     None: Saves an error-versus-resolution figure to disk.
#
def plot_revolutions(filename, type, initial='standard', directory='Figures/', ext='.pdf', L=8e6):

	# Create the output directory if required.
	if not os.path.exists(directory):
		os.makedirs(directory)

	# Construct the output filename and resolution array.
	filepath = directory + filename + ext
	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	# Calculate the error at each resolution.
	errs = [np.array(revolution(int(Nx), type, initial=initial, L=L)) for Nx in Nx_steps]

	# Select the horizontal plotting variable for the expected convergence scaling.
	if type == 'colocated' or type == 'semi implicit':
		dx_plot = dx_steps.copy()
		dx_type = ''

	elif type == 'staggered':
		dx_plot = dx_steps.copy()**2
		dx_type = '**2'

	else:
		raise ValueError("grid_type must be 'colocated' or 'staggered'")

	# Plot and save the error-resolution relationship.
	plt.plot(dx_plot, errs)
	plt.title('l2 Error Scaling with ' + type + ' grid')
	plt.xlabel('dx' + dx_type)
	plt.ylabel('l2 Error')
	plt.grid()
	plt.savefig(filepath)
	plt.clf()

	# The figure is saved to disk and no value is returned.
	return None


# Compare errors from colocated, staggered, and optionally semi-implicit methods.
#
# Inputs:
#     filename (str): Base name of the output comparison figure.
#     test_semi_implicit (bool): Include the semi-implicit solver if True.
#     initial (str): Initial condition name.
#     directory (str): Directory for the output figure.
#     ext (str): Output file extension.
#     L (float): Periodic domain length.
# Outputs:
#     None: Saves a grid-method error comparison figure to disk.
#
def compare_types(filename, test_semi_implicit=False, initial='standard', directory='Figures/', ext='.pdf', L=8e6):

	# Create the output directory if required.
	if not os.path.exists(directory):
		os.makedirs(directory)

	# Define the resolutions used in the comparison.
	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	# Calculate errors for the explicit methods.
	colocated_errs = [np.array(revolution(int(Nx), 'colocated', initial=initial, L=L)) for Nx in Nx_steps]
	staggered_errs_4 = [4 * np.array(revolution(int(Nx), 'staggered', initial=initial, L=L)) for Nx in Nx_steps]

	# Optionally calculate and plot the semi-implicit errors.
	if test_semi_implicit:
		semi_implicit_errs = [np.array(semi_implicit.revolution(int(Nx), initial=initial, L=L)) for Nx in Nx_steps]
		plt.plot(dx_steps, semi_implicit_errs, label='l2 Error for semi implicit method')
		filepath = directory + filename + '_semi_implicit' + ext

	else:
		filepath = directory + filename + ext

	# Plot all requested error curves and save the comparison figure.
	plt.plot(dx_steps, colocated_errs, label='l2 Error on the colocated grid')
	plt.plot(dx_steps, staggered_errs_4, label='4 times l2 Error on the staggered grid')
	plt.title('Difference in l2 Error Between Grid Types')
	plt.xlabel('dx')
	plt.ylabel('l2 Error')
	plt.grid()
	plt.legend()
	plt.savefig(filepath)
	plt.clf()

	# The figure is saved to disk and no value is returned.
	return None


# Measure error as a function of CFL number for the available methods.
#
# Inputs:
#     filename (str): Base name of the output stability figure.
#     test_semi_implicit (bool): Include the semi-implicit solver if True.
#     initial (str): Initial condition name.
#     directory (str): Directory for the output figure.
#     ext (str): Output file extension.
# Outputs:
#     None: Saves an error-versus-CFL figure to disk.
#
def stability(filename, test_semi_implicit=False, initial='standard', directory='Figures/', ext='.pdf'):

	# Create the output directory if required.
	if not os.path.exists(directory):
		os.makedirs(directory)

	# Define the CFL values to test.
	CFL_s = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])

	# Calculate errors for the explicit staggered and colocated schemes.
	staggered_errs = [revolution(100, 'staggered', initial=initial, CFL=c) for c in CFL_s]
	colocated_errs = [revolution(100, 'colocated', initial=initial, CFL=c) for c in CFL_s]

	# Optionally calculate and plot semi-implicit errors.
	if test_semi_implicit:
		semi_implicit_errors = [semi_implicit.revolution(100, initial=initial, CFL=c) for c in CFL_s]
		plt.plot(CFL_s, semi_implicit_errors, label='Semi Implicit')
		filepath = directory + filename + '_semi_implicit' + ext

	else:
		filepath = directory + filename + ext

	# Plot the stability curves and save the resulting figure.
	plt.plot(CFL_s, staggered_errs, label='Staggered grid')
	plt.plot(CFL_s, colocated_errs, label='Colocated grid')
	plt.title('l2 Error')
	plt.ylabel('l2 Error')
	plt.ylim([0, 10])
	plt.xlabel('Courant Number')
	plt.grid()
	plt.legend()
	plt.savefig(filepath)
	plt.clf()

	# The figure is saved to disk and no value is returned.
	return None
