###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Grid construction, finite-difference updates, initial
#              conditions, and error calculations for the shallow-water model.
###############################################################################

# Import NumPy for periodic array shifts and numerical calculations.
import numpy as np


# Advance the linear shallow-water equations on a colocated grid.
#
# Inputs:
#     u (1darray): Velocity values on the colocated grid.
#     h (1darray): Height values on the colocated grid.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     dt (float): Time-step size.
#     dx (float): Grid spacing.
# Outputs:
#     h_new (1darray): Height field after one time step.
#     u_new (1darray): Velocity field after one time step.
#
def colocated_step(u, h, g=10, H=1e4, dt=6, dx=2e5):

	# Calculate the new height using centred spatial differences.
	#
	# Inputs:
	#     u (1darray): Current velocity field.
	#     h (1darray): Current height field (unused directly in the update).
	#     H (float): Mean fluid depth.
	#     dt (float): Time-step size.
	#     dx (float): Grid spacing.
	# Outputs:
	#     h_new (1darray): Height field after the centred-difference update.
	def h_step(u, h, H, dt, dx):
		h_new = h - (H * dt) * (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
		return h_new

	# Calculate the new velocity using the updated height field.
	#
	# Inputs:
	#     u (1darray): Current velocity field.
	#     h_new (1darray): Updated height field.
	#     g (float): Gravitational acceleration.
	#     dt (float): Time-step size.
	#     dx (float): Grid spacing.
	# Outputs:
	#     u_new (1darray): Velocity field after the centred-difference update.
	def u_step(u, h_new, g, dt, dx):
		u_new = u - (g * dt) * (np.roll(h_new, -1) - np.roll(h_new, 1)) / (2 * dx)
		return u_new

	# Apply the height update before applying the velocity update.
	h_new = h_step(u, h, H, dt, dx)
	u_new = u_step(u, h_new, g, dt, dx)

	# Return the updated height and velocity fields.
	return h_new, u_new


# Update velocity on a staggered grid using the adjacent height values.
#
# Inputs:
#     u (1darray): Current velocity values on the staggered grid.
#     h_new (1darray): Updated height values on the height grid.
#     g (float): Gravitational acceleration.
#     dt (float): Time-step size.
#     dx (float): Grid spacing.
# Outputs:
#     u_new (1darray): Updated staggered-grid velocity field.
#
def u_step_staggered(u, h_new, g, dt, dx):
	u_new = u - (g * dt) * (np.roll(h_new, -1) - h_new) / dx
	return u_new


# Advance the linear shallow-water equations on a staggered grid.
#
# Inputs:
#     u (1darray): Velocity values on the staggered grid.
#     h (1darray): Height values on the staggered grid.
#     g (float): Gravitational acceleration.
#     H (float): Mean fluid depth.
#     dt (float): Time-step size.
#     dx (float): Grid spacing.
# Outputs:
#     h_new (1darray): Height field after one time step.
#     u_new (1darray): Velocity field after one time step.
#
def staggered_step(u, h, g=10, H=1e4, dt=6, dx=2e5):

	# Calculate the new height using the difference between neighbouring velocities.
	#
	# Inputs:
	#     u (1darray): Current staggered-grid velocity field.
	#     h (1darray): Current height field.
	#     H (float): Mean fluid depth.
	#     dt (float): Time-step size.
	#     dx (float): Grid spacing.
	# Outputs:
	#     h_new (1darray): Height field after the staggered update.
	def h_step_staggered(u, h, H, dt, dx):
		h_new = h - (H * dt) * (u - np.roll(u, 1)) / dx
		return h_new

	# Update height first, then use it to update the velocity.
	h_new = h_step_staggered(u, h, H, dt, dx)
	u_new = u_step_staggered(u, h_new, g, dt, dx)

	# Return the updated height and velocity fields.
	return h_new, u_new


# Construct periodic colocated or staggered one-dimensional grids.
#
# Inputs:
#     type (str): Either 'colocated' or 'staggered'.
#     L (float): Periodic domain length.
#     dx (float): Grid spacing.
# Outputs:
#     u_grid (1darray): Coordinates of the velocity points.
#     h_grid (1darray): Coordinates of the height points.
#
def make_grid(type, L=8e6, dx=2e5):

	# Determine the number of grid cells from the domain length and spacing.
	Nx = int(round(L / dx))

	# Place height points at the left edge of each periodic cell.
	h_grid = np.arange(Nx) * dx

	# Place velocity points either at the same locations or halfway between cells.
	if type == 'colocated':
		u_grid = h_grid.copy()

	elif type == 'staggered':
		u_grid = (np.arange(Nx) + 0.5) * dx

	else:
		raise ValueError("grid_type must be 'colocated' or 'staggered'")

	# Return velocity-grid and height-grid coordinates.
	return u_grid, h_grid


# Define a smooth compactly supported initial condition.
#
# Inputs:
#     x (1darray): Coordinates at which to evaluate the profile.
#     L (float): Periodic domain length.
# Outputs:
#     profile (1darray): Smooth compactly supported initial condition.
#
def initial(x, L=8e6):

	# Identify the portion of the domain containing the non-zero profile.
	domain = lambda x: (x > L / 3) & (x < 2 * L / 3)

	# Define the smooth cosine-shaped profile within that portion.
	argument = lambda x: (1 - np.cos(6 * np.pi * (x - L / 3) / L)) / 2

	# Apply the profile only inside the selected domain.
	return domain(x) * argument(x)


# Define an alternating-sign initial condition used to test spurious modes.
#
# Inputs:
#     grid (1darray): Grid coordinates; only its length is used.
#     L (float): Periodic domain length (retained for interface consistency).
# Outputs:
#     initial_vals (1darray): Alternating +1 and -1 values.
#
def spurious_initial(grid, L=8e6):

	# Alternate between +1 and -1 at consecutive grid points.
	initial_vals = np.array([2 * (i % 2 == 0) - 1 for i in range(len(grid))])

	return initial_vals


# Calculate the relative discrete L2 error between two fields.
#
# Inputs:
#     initial (1darray): Reference field.
#     final (1darray): Field to compare with the reference.
# Outputs:
#     error (float): Relative discrete L2 error.
#
def l2_error(initial, final):

	# Calculate the squared difference and squared reference norm.
	l2_norm = np.sum((initial - final)**2)
	const = np.sum(initial**2)

	# Return the normalised root-mean-square error.
	return np.sqrt(l2_norm / const)
