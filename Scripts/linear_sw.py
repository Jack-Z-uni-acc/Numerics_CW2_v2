import numpy as np
import helpers

def simulate(u0_func, h0_func, step=helpers.colocated_step, Nt=5, dt=6, dx=2e5):

	if step == helpers.colocated_step:
		u_grid, h_grid = helpers.make_grid('colocated')

	elif step == helpers.staggered_step:
		u_grid, h_grid = helpers.make_grid('staggered')

	u_levels = [u0_func(u_grid)]
	h_levels = [h0_func(h_grid)]

	for _ in range(Nt):

		u_current = u_levels[-1]
		h_current = h_levels[-1]
		h, u = step(u_current, h_current, dt=dt, dx=dx)
		u_levels.append(u)
		h_levels.append(h)

	return u_levels, h_levels

## Implementation

u0 = h0 = helpers.initial
c_u, c_h = simulate(u0, h0)
s_u, s_h = simulate(u0, h0, step=helpers.staggered_step)

























