import numpy as np
import helpers
from helpers import u_step_staggered as u_step

class SemiImplicit:

	def __init__(self, u0, h0, L, g, H, dt, dx):

		self.A = None
		self.b = None
		self.nx = len(h0)
		self.g = g
		self.H = H
		self.dt = dt
		self.dx = dx
		self.c2 = g * H * dt**2 / dx**2
		self.u = [u0]
		self.h = [h0]

	def update(self):
		self.b = self.h[-1] - self.H * self.dt * (self.u[-1] - np.roll(self.u[-1], 1)) / self.dx

	def build_matrix(self):
		self.A = (1 + 2 * self.c2) * np.eye(self.nx)
		for j in range(self.nx):
			self.A[j, (j + 1) % self.nx] = self.A[j, j - 1] = - self.c2
		self.update()

	def step(self):
		if (self.A is None) or (self.b is None):
			raise ValueError('Run SemiImplicit.build_matrix() first.')
		h_new = np.linalg.solve(self.A, self.b)
		u_new = u_step(self.u[-1], h_new, self.g, self.dt, self.dx)
		self.h.append(h_new)
		self.u.append(u_new)

def run_solver(Nt=5, initial='standard', L=8e6, g=10, H=1e4, dt=6, dx=2e5):

	u_grid, h_grid = helpers.make_grid('staggered', L=L, dx=dx)
	u0_func = lambda x: helpers.initial(x, L=L)
	u0 = u0_func(u_grid)

	if initial == 'standard':
		h0 = u0_func(h_grid)

	elif initial == 'spurious':
		h0 = helpers.spurious_initial(h_grid, L=L)

	solver = SemiImplicit(u0, h0, L, g, H, dt, dx)
	solver.build_matrix()

	for i in range(Nt):

		solver.step()
		solver.update()

	return solver.h

def revolution(Nx, initial='standard', L=8e6, g=10, H=1e4, CFL=0.5):

	Nx = int(Nx)
	dx = L / Nx
	c = np.sqrt(g * H)
	T = L / c

	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	h = run_solver(Nt=Nt, initial=initial, L=L, g=g, H=H, dt=dt, dx=dx)
	
	return helpers.l2_error(h[0], h[-1])







































