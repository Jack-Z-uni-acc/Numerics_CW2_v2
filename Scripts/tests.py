import os
import helpers
import linear_sw
import numpy as np
import matplotlib.pyplot as plt

## Revolution around domain

def revolution(Nx, type, initial=helpers.initial, L=8e6, g=10, H=1e4):

	Nx = int(Nx)
	dx = L / Nx
	c = np.sqrt(g * H)
	T = L / c

	CFL = 0.5
	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	u0_func = h0_func = lambda x: initial(x, L=L)

	if type == 'colocated':
		step = helpers.colocated_step

	elif type == 'staggered':
		step = helpers.staggered_step

	else:
		raise ValueError("type must be 'colocated' or 'staggered'")

	u_levels, h_levels = linear_sw.simulate(u0_func, h0_func, step=step, Nt=Nt, dt=dt, dx=dx, g=g, H=H, L=L)

	return helpers.l2_error(h_levels[0], h_levels[-1])


def plot_revolutions(filename, type, directory='Figures/', ext='.pdf', L=8e6):

	if not os.path.exists(directory):
		os.makedirs(directory)

	filepath = directory + filename + ext

	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	errs = [np.array(revolution(int(Nx), type, L=L)) for Nx in Nx_steps]

	if type == 'colocated':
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

def compare_types(filename, directory='Figures/', ext='.pdf', L=8e6):

	if not os.path.exists(directory):
		os.makedirs(directory)

	filepath = directory + filename + ext

	Nx_steps = np.arange(200, 500, 20)
	dx_steps = L / Nx_steps

	colocated_errs = [np.array(revolution(int(Nx), 'colocated', L=L)) for Nx in Nx_steps]
	staggered_errs_4 = [4 * np.array(revolution(int(Nx), 'staggered', L=L)) for Nx in Nx_steps]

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

def grid_scale():
	return None

def stability():
	return None




























