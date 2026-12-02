import helpers
import linear_sw
import numpy as np
import matplotlib.pyplot as plt

## Revolution around domain

def revolution(Nx, initial=helpers.initial, L=8e6, g=10, H=1e4):

	Nx = int(Nx)
	dx = L / Nx
	c = np.sqrt(g * H)
	T = L / c

	CFL = 0.5
	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	u0_func = h0_func = lambda x: initial(x, L=L)

	u_levels, h_levels = linear_sw.simulate(u0_func, h0_func, step=helpers.staggered_step, Nt=Nt, dt=dt, dx=dx, g=g, H=H, L=L)

	return helpers.l2_error(h_levels[0], h_levels[-1])


def plot_revolutions(filepath, L=8e6):

	Nx_steps = np.arange(40, 200, 5)
	dx_steps = L / Nx_steps

	errs = [np.array(revolution(int(Nx), L=L)) for Nx in Nx_steps]

	plt.plot(dx_steps, errs)
	plt.show()

	return None