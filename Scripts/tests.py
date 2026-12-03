import os
import helpers
import linear_sw
import numpy as np
import semi_implicit
import matplotlib.pyplot as plt

## Revolution around domain

def revolution(Nx, type, initial='standard', L=8e6, g=10, H=1e4, CFL=0.5):

	Nx = int(Nx)
	dx = L / Nx
	c = np.sqrt(g * H)
	T = L / c

	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	if type == 'semi implicit':

		return semi_implicit.revolution(Nx, initial=initial, L=L, g=g, H=H, CFL=CFL)

	elif type != 'semi implicit':

		if type == 'colocated':
			step = helpers.colocated_step

		elif type == 'staggered':
			step = helpers.staggered_step

		_, h_levels = linear_sw.simulate(initial=initial, step=step, Nt=Nt, dt=dt, dx=dx, g=g, H=H, L=L)

	else:
		raise ValueError("type must be 'semi implicit', 'colocated' or 'staggered'")

	return helpers.l2_error(h_levels[0], h_levels[-1])


def plot_revolutions(filename, type, initial='standard', directory='Figures/', ext='.pdf', L=8e6):

	if not os.path.exists(directory):
		os.makedirs(directory)

	filepath = directory + filename + ext

	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	errs = [np.array(revolution(int(Nx), type, initial=initial, L=L)) for Nx in Nx_steps]

	if type == 'colocated' or type == 'semi implicit':
		dx_plot = dx_steps.copy()
		dx_type = ''

	elif type == 'staggered':
		dx_plot = dx_steps.copy()**2
		dx_type = '**2'

	else:
		raise ValueError("grid_type must be 'colocated' or 'staggered'")

	plt.plot(dx_plot, errs)
	plt.title('l2 Error Scaling with ' + type + ' grid')
	plt.xlabel('dx' + dx_type)
	plt.ylabel('l2 Error')
	plt.grid()
	plt.savefig(filepath)
	plt.clf()

	return None

def compare_types(filename, test_semi_implicit=False, initial='standard', directory='Figures/', ext='.pdf', L=8e6):

	if not os.path.exists(directory):
		os.makedirs(directory)

	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	colocated_errs = [np.array(revolution(int(Nx), 'colocated', initial=initial, L=L)) for Nx in Nx_steps]
	staggered_errs_4 = [4 * np.array(revolution(int(Nx), 'staggered', initial=initial, L=L)) for Nx in Nx_steps]

	if test_semi_implicit:
		semi_implicit_errs = [np.array(semi_implicit.revolution(int(Nx), initial=initial, L=L)) for Nx in Nx_steps]
		plt.plot(dx_steps, semi_implicit_errs, label='l2 Error for semi implicit method')
		filepath = directory + filename + '_semi_implicit' + ext

	else:
		filepath = directory + filename + ext

	plt.plot(dx_steps, colocated_errs, label='l2 Error on the colocated grid')
	plt.plot(dx_steps, staggered_errs_4, label='4 times l2 Error on the staggered grid')
	plt.title('Difference in l2 Error Between Grid Types')
	plt.xlabel('dx')
	plt.ylabel('l2 Error')
	plt.grid()
	plt.legend()
	plt.savefig(filepath)
	plt.clf()

	return None

def stability(filename, test_semi_implicit=False, initial='standard', directory='Figures/', ext='.pdf'):

	if not os.path.exists(directory):
		os.makedirs(directory)

	CFL_s = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])

	staggered_errs = [revolution(100, 'staggered', initial=initial, CFL=c) for c in CFL_s]
	colocated_errs = [revolution(100, 'colocated', initial=initial, CFL=c) for c in CFL_s]

	if test_semi_implicit:
		semi_implicit_errors = [semi_implicit.revolution(100, initial=initial, CFL=c) for c in CFL_s]
		plt.plot(CFL_s, semi_implicit_errors, label='Semi Implicit')
		filepath = directory + filename + '_semi_implicit' + ext

	else:
		filepath = directory + filename + ext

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

	return None




























