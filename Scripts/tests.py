import helpers
import linear_sw
import numpy as np
import matplotlib.pyplot as plt

## Revolution around domain

def revolution(Nt, dt, dx, initial=helpers.initial):

	u0_func = h0_func = initial

	u_levels, h_levels = linear_sw.simulate(u0_func, h0_func, step=helpers.staggered_step, Nt=Nt, dt=dt, dx=dx)

	u0 = u_levels[0]
	u_final = u_levels[-1]

	h0 = h_levels[0]
	h_final = h_levels[-1]

	u_err = helpers.l2_error(u0, u_final)
	h_err = helpers.l2_error(h0, h_final)

	return h_err

print(revolution(5, 6, 2e5))











