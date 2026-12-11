###############################################################################
# Date Revised: 11 Dec 2026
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
#     None: Saves a log-log error-versus-resolution figure to disk, with the
#           fitted order of convergence annotated in the legend.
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
	errs = np.array([revolution(int(Nx), type, initial=initial, L=L) for Nx in Nx_steps])

	# Drop any non-positive errors (e.g. exact zeros) before taking logs.
	mask = errs > 0
	dx_steps, errs = dx_steps[mask], errs[mask]

	# If too few points remain (e.g. all errors are exactly zero), skip the
	# fit/plot rather than crashing.
	if dx_steps.size < 2:
		print(f"plot_revolutions: not enough positive-error points for '{type}' "
		      f"with initial='{initial}' (errors are exactly zero); skipping plot.")
		return None

	# Fit the observed order of convergence from the log-log slope.
	order = np.polyfit(np.log(dx_steps), np.log(errs), 1)[0]

	# Plot and save the error-resolution relationship on log-log axes.
	plt.loglog(dx_steps, errs, 'o-', label=f'{type} (order={order:.2f})')
	plt.title('l2 Error Scaling with ' + type + ' grid')
	plt.xlabel('dx')
	plt.ylabel('l2 Error')
	plt.grid(True, which='both')
	plt.legend()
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
#     None: Saves a log-log grid-method error comparison figure to disk, with
#           the fitted order of convergence for each method in the legend.
#
def compare_types(filename, test_semi_implicit=False, initial='standard', directory='Figures/', ext='.pdf', L=8e6):

	# Create the output directory if required.
	if not os.path.exists(directory):
		os.makedirs(directory)

	# Define the resolutions used in the comparison.
	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	# Calculate errors for the explicit methods.
	colocated_errs = np.array([revolution(int(Nx), 'colocated', initial=initial, L=L) for Nx in Nx_steps])
	staggered_errs = np.array([revolution(int(Nx), 'staggered', initial=initial, L=L) for Nx in Nx_steps])

	# Drop any non-positive errors (e.g. exact zeros) before taking logs.
	mask_col = colocated_errs > 0
	mask_stag = staggered_errs > 0
	dx_col, colocated_errs = dx_steps[mask_col], colocated_errs[mask_col]
	dx_stag, staggered_errs = dx_steps[mask_stag], staggered_errs[mask_stag]

	# Fit the observed order of convergence from a log-log slope, skipping
	# the fit (returns None) if fewer than two positive-error points remain.
	def fit_order(dx, err):
		if dx.size < 2:
			return None
		return np.polyfit(np.log(dx), np.log(err), 1)[0]

	order_col = fit_order(dx_col, colocated_errs)
	order_stag = fit_order(dx_stag, staggered_errs)

	# Optionally calculate and plot the semi-implicit errors.
	if test_semi_implicit:
		semi_implicit_errs = np.array([semi_implicit.revolution(int(Nx), initial=initial, L=L) for Nx in Nx_steps])
		mask_semi = semi_implicit_errs > 0
		dx_semi, semi_implicit_errs = dx_steps[mask_semi], semi_implicit_errs[mask_semi]
		order_semi = fit_order(dx_semi, semi_implicit_errs)
		if order_semi is not None:
			plt.loglog(dx_semi, semi_implicit_errs, 'o-', label=f'l2 Error for semi implicit method (order={order_semi:.2f})')
		filepath = directory + filename + '_semi_implicit' + ext

	else:
		filepath = directory + filename + ext

	# Plot all requested error curves on log-log axes and save the comparison figure.
	if order_col is not None:
		plt.loglog(dx_col, colocated_errs, 'o-', label=f'l2 Error on the colocated grid (order={order_col:.2f})')
	if order_stag is not None:
		plt.loglog(dx_stag, staggered_errs, 'o-', label=f'l2 Error on the staggered grid (order={order_stag:.2f})')
	plt.title('Difference in l2 Error Between Grid Types')
	plt.xlabel('dx')
	plt.ylabel('l2 Error')
	plt.grid(True, which='both')
	plt.legend()
	plt.savefig(filepath)
	plt.clf()

	# The figure is saved to disk and no value is returned.
	return None


# Track a single grid point in time to distinguish a frozen null mode
# (colocated grid) from a standing Nyquist-frequency wave (staggered grid)
# when the grid-scale checkerboard initial condition is used.
#
# Inputs:
#     filename (str): Base name of the output figure.
#     Nx (int): Number of grid points.
#     nsteps (int): Number of time steps to integrate.
#     directory (str): Directory for the output figure.
#     ext (str): Output file extension.
#     L (float): Periodic domain length.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     CFL (float): Courant number used to choose the time step.
# Outputs:
#     None: Saves a time-series and frequency-spectrum figure to disk.
#
def nyquist_mode_test(filename, Nx=64, nsteps=100, directory='Figures/', ext='.pdf', L=8e6, g=10, H=1e4, CFL=0.4):

	# Create the output directory if required.
	if not os.path.exists(directory):
		os.makedirs(directory)

	# Calculate the grid spacing, wave speed, and time step.
	dx = L / Nx
	c = np.sqrt(g * H)
	dt = CFL * dx / c

	# Build the grid-scale checkerboard initial condition for each scheme.
	u_grid, h_grid = helpers.make_grid('colocated', L=L, dx=dx)
	h0 = helpers.spurious_initial(h_grid, L=L)
	u0 = helpers.spurious_initial(u_grid, L=L)

	# Integrate a scheme and record the height value at a single probe point.
	def run(step, h0, u0, probe=0):
		h, u = h0.copy(), u0.copy()
		series = np.zeros(nsteps)
		for n in range(nsteps):
			series[n] = h[probe]
			h, u = step(u, h, g, H, dt, dx)
		return series

	series_col = run(helpers.colocated_step, h0, u0)
	series_stag = run(helpers.staggered_step, h0, u0)

	# Calculate the time axis and the analytic Nyquist frequency.
	t = np.arange(nsteps) * dt
	f_analytic = (2 * c / dx) / (2 * np.pi)

	# Calculate the power spectra of the time series.
	spec = np.abs(np.fft.rfft(series_stag - series_stag.mean()))**2
	freqs = np.fft.rfftfreq(nsteps, d=dt)

	# Plot the point time series and the staggered-grid frequency spectrum.

	plt.plot(t, series_col, label='Colocated grid (frozen null mode)')
	plt.plot(t, series_stag, label='Staggered grid (standing wave)')
	plt.title('Probe-point height over time')
	plt.xlabel('Time (s)')
	plt.ylabel('h at probe point')
	plt.legend()
	plt.grid()
	plt.savefig(directory + filename + '_solutions' + ext)
	plt.clf()

	plt.plot(freqs, spec, label='Staggered spectrum')
	plt.axvline(f_analytic, color='k', linestyle='--', label='Analytic $2c/\\Delta x$')
	plt.title('Frequency spectrum (staggered grid)')
	plt.xlabel('Frequency (Hz)')
	plt.ylabel('Power')
	plt.legend()
	plt.grid()
	plt.savefig(directory + filename + ext)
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
	CFL_s = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0])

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
