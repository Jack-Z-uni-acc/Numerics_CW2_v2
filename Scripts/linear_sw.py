import numpy as np
import helpers
import os
import matplotlib.pyplot as plt

def simulate(initial='standard', step=helpers.colocated_step, Nt=5, dt=6, dx=2e5, g=10, H=1e4, L=8e6):

	if step == helpers.colocated_step:
		u_grid, h_grid = helpers.make_grid('colocated', L=L, dx=dx)

	elif step == helpers.staggered_step:
		u_grid, h_grid = helpers.make_grid('staggered', L=L, dx=dx)

	u0_func = lambda x: helpers.initial(x, L=L)
	u_levels = [u0_func(u_grid)]

	if initial == 'standard':
		h_levels = [u0_func(h_grid)]

	elif initial == 'spurious':
		h0 = helpers.spurious_initial(h_grid, L=L)
		h_levels = [h0]

	for _ in range(Nt):

		u_current = u_levels[-1]
		h_current = h_levels[-1]
		h, u = step(u_current, h_current, dt=dt, dx=dx, g=g, H=H)
		u_levels.append(u)
		h_levels.append(h)

	return h_grid, h_levels

## Implementation

if __name__ == '__main__':

	if not os.path.exists('Figures'):
		os.makedirs('Figures')

	colocated_grid, colocated_h = simulate()
	staggered_grid, staggered_h = simulate(step=helpers.staggered_step)
	plt.plot(colocated_grid, colocated_h[-1])
	plt.plot(staggered_grid, staggered_h[-1])
	plt.savefig('Figures/standard_solutions.pdf')
	plt.clf()

	_, colocated_h_spurious = simulate(initial='spurious')
	_, staggered_h_spurious = simulate(initial='spurious', step=helpers.staggered_step)
	plt.plot(colocated_grid, colocated_h_spurious[-1])
	plt.plot(staggered_grid, staggered_h_spurious[-1])
	plt.savefig('Figures/spurious_solutions.pdf')
	plt.clf()

























