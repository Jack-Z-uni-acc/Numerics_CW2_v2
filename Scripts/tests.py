import helpers
import linear_sw
import numpy as np

## Revolution around domain

def revolution(dx, initial=helpers.initial, L=8e6, g=10, H=1e4):

	dt = dx / np.sqrt(2 * g * H)
	Nx = int(np.floor(L / dx))
	Nt = 2 * Nx

	u0_func = h0_func = initial

	u_levels, h_levels = linear_sw.simulate(u0_func, h0_func, step=helpers.staggered_step, Nt=Nt, dt=dt, dx=dx, g=g, H=H, L=L)

	return helpers.l2_error(h_levels[0], h_levels[-1])