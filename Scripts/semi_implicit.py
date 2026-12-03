###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Semi-implicit time integration for the linear shallow-water
#              equations on a staggered grid.
###############################################################################

# Import NumPy for arrays, matrix construction, and linear solves.
import numpy as np

# Import the helper functions used to construct grids and update velocity.
import helpers

# Use the staggered-grid velocity update from the helper module.
from helpers import u_step_staggered as u_step


# Store the state and operators for the semi-implicit shallow-water solver.
#
# Stores the semi-implicit solver state and periodic linear-system operators.
#
class SemiImplicit:

	# Initialise the solver with the initial fields and model parameters.
	#
	# Inputs:
	#     u0 (1darray): Initial velocity field on the staggered grid.
	#     h0 (1darray): Initial height field.
	#     L (float): Periodic domain length.
	#     g (float): Gravitational acceleration.
	#     H (float): Mean fluid depth.
	#     dt (float): Time-step size.
	#     dx (float): Grid spacing.
	# Outputs:
	#     None: Initialises the solver state.
	#
	def __init__(self, u0, h0, L, g, H, dt, dx):

		# The matrix and right-hand side are constructed before stepping.
		self.A = None
		self.b = None

		# Store the grid size and physical and numerical parameters.
		self.nx = len(h0)
		self.g = g
		self.H = H
		self.dt = dt
		self.dx = dx

		# Store the nondimensional coefficient appearing in the implicit matrix.
		self.c2 = g * H * dt**2 / dx**2

		# Keep all velocity and height levels, including the initial state.
		self.u = [u0]
		self.h = [h0]

	# Construct the right-hand side from the current height and velocity fields.
	#
	# Inputs:
	#     self: SemiImplicit solver containing the latest fields and parameters.
	# Outputs:
	#     None: Updates self.b with the current right-hand side.
	#
	def update(self):
		self.b = self.h[-1] - self.H * self.dt * (self.u[-1] - np.roll(self.u[-1], 1)) / self.dx

	# Build the periodic tridiagonal matrix used for the implicit height solve.
	#
	# Inputs:
	#     self: SemiImplicit solver containing grid and model parameters.
	# Outputs:
	#     None: Stores the periodic implicit matrix in self.A and updates self.b.
	#
	def build_matrix(self):
		self.A = (1 + 2 * self.c2) * np.eye(self.nx)

		# Add the periodic off-diagonal entries to every matrix row.
		for j in range(self.nx):
			self.A[j, (j + 1) % self.nx] = self.A[j, j - 1] = - self.c2

		# Construct the right-hand side for the current initial state.
		self.update()

	# Advance the height implicitly and velocity explicitly by one time step.
	#
	# Inputs:
	#     self: SemiImplicit solver with a built matrix and current state.
	# Outputs:
	#     None: Appends the next height and velocity fields to self.h and self.u.
	#
	def step(self):
		# The matrix and right-hand side must be available before stepping.
		if (self.A is None) or (self.b is None):
			raise ValueError('Run SemiImplicit.build_matrix() first.')

		# Solve the implicit linear system for the new height field.
		h_new = np.linalg.solve(self.A, self.b)

		# Use the updated height field to calculate the new velocity.
		u_new = u_step(self.u[-1], h_new, self.g, self.dt, self.dx)

		# Append the new fields to the stored time levels.
		self.h.append(h_new)
		self.u.append(u_new)


# Run the semi-implicit solver for a prescribed number of time steps.
#
# Inputs:
#     Nt (int): Number of time steps.
#     initial (str): Initial condition name, either 'standard' or 'spurious'.
#     L (float): Periodic domain length.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     dt (float): Time-step size.
#     dx (float): Grid spacing.
# Outputs:
#     h (list): Height fields at the initial and every subsequent time level.
#
def run_solver(Nt=5, initial='standard', L=8e6, g=10, H=1e4, dt=6, dx=2e5):

	# Construct staggered velocity and height grids.
	u_grid, h_grid = helpers.make_grid('staggered', L=L, dx=dx)

	# Define the smooth initial condition and evaluate it on the velocity grid.
	u0_func = lambda x: helpers.initial(x, L=L)
	u0 = u0_func(u_grid)

	# Select the standard or spurious initial height condition.
	if initial == 'standard':
		h0 = u0_func(h_grid)

	elif initial == 'spurious':
		h0 = helpers.spurious_initial(h_grid, L=L)

	# Create the solver and construct its constant implicit matrix.
	solver = SemiImplicit(u0, h0, L, g, H, dt, dx)
	solver.build_matrix()

	# Advance the solution and refresh the right-hand side after each step.
	for i in range(Nt):

		solver.step()
		solver.update()

	# Return all stored height fields.
	return solver.h


# Run the solver for one wave revolution and measure the relative L2 error.
#
# Inputs:
#     Nx (int): Number of grid points.
#     initial (str): Initial condition name.
#     L (float): Periodic domain length.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     CFL (float): Courant number used to choose the time step.
# Outputs:
#     error (float): Relative L2 height error after one wave revolution.
#
def revolution(Nx, initial='standard', L=8e6, g=10, H=1e4, CFL=0.5):

	# Convert the requested grid resolution to an integer and calculate dx.
	Nx = int(Nx)
	dx = L / Nx

	# Calculate the gravity-wave speed and the corresponding revolution time.
	c = np.sqrt(g * H)
	T = L / c

	# Select a time step based on the requested CFL number.
	dt_cfl = CFL * dx / c
	Nt = int(round(T / dt_cfl))
	dt = T / Nt

	# Integrate for one complete revolution and compare final with initial height.
	h = run_solver(Nt=Nt, initial=initial, L=L, g=g, H=H, dt=dt, dx=dx)
	
	return helpers.l2_error(h[0], h[-1])
