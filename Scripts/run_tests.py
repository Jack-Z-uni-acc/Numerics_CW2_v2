import tests
import numpy as np
import matplotlib.pyplot as plt

dx_steps = np.linspace(5e4, 5e5, 100)
dx_plots = dx_steps**2

errs = []

for _, dx in enumerate(dx_steps):

	err = tests.revolution(dx)
	errs.append(err)

plt.plot(dx_plots, errs)
plt.show()