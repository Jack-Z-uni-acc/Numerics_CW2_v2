import numpy as np

def colocated_step(u, h, g=10, H=1e4, dt=6, dx=2e5):

	def h_step(u, h, H, dt, dx):
		h_new = h - (H * dt) * (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
		return h_new

	def u_step(u, h_new, g, dt, dx):
		u_new = u - (g * dt) * (np.roll(h_new, -1) - np.roll(h_new, 1)) / (2 * dx)
		return u_new

	h_new = h_step(u, h, H, dt, dx)
	u_new = u_step(u, h_new, g, dt, dx)

	return h_new, u_new

def u_step_staggered(u, h_new, g, dt, dx):
	u_new = u - (g * dt) * (np.roll(h_new, -1) - h_new) / dx
	return u_new

def staggered_step(u, h, g=10, H=1e4, dt=6, dx=2e5):

	def h_step_staggered(u, h, H, dt, dx):
		h_new = h - (H * dt) * (u - np.roll(u, 1)) / dx
		return h_new

	h_new = h_step_staggered(u, h, H, dt, dx)
	u_new = u_step_staggered(u, h_new, g, dt, dx)

	return h_new, u_new

def make_grid(type, L=8e6, dx=2e5):

	Nx = int(round(L / dx))
	h_grid = np.arange(Nx) * dx

	if type == 'colocated':
		u_grid = h_grid.copy()

	elif type == 'staggered':
		u_grid = (np.arange(Nx) + 0.5) * dx

	else:
		raise ValueError("grid_type must be 'colocated' or 'staggered'")

	return u_grid, h_grid

def initial(x, L=8e6):

	domain = lambda x: (x > L / 3) & (x < 2 * L / 3)
	argument = lambda x: (1 - np.cos(6 * np.pi * (x - L / 3) / L)) / 2

	return domain(x) * argument(x)

def spurious_initial(grid, L=8e6):

	initial_vals = np.array([2 * (i % 2 == 0) - 1 for i in range(len(grid))])
	
	return initial_vals

def l2_error(initial, final):

	l2_norm = np.sum((initial - final)**2)
	const = np.sum(initial**2)

	return np.sqrt(l2_norm / const)
















