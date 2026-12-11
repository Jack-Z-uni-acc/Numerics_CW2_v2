###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Run the full collection of shallow-water model tests and plots.
###############################################################################

def main():

	# Import the test routines used to generate convergence and stability figures.
	import tests

	# Import the linear shallow-water plotting routine.
	import linear_sw

	# Run convergence tests for the colocated-grid formulation.
	tests.plot_revolutions('colocated_error', 'colocated')

	# Run convergence tests for the staggered-grid formulation.
	tests.plot_revolutions('staggered_error', 'staggered')

	# Test the response to spurious initial conditions
	tests.nyquist_mode_test('nyquist_mode_test')

	# Run convergence tests for the semi-implicit formulation.
	tests.plot_revolutions('semi_implicit_error_standard', 'semi implicit')

	# Compare the semi-implicit method with the explicit methods.
	tests.compare_types('error_comparison', test_semi_implicit=True)

	# Test semi-implicit stability for both initial conditions.
	tests.stability('stability', test_semi_implicit=True)

	return None

if __name__ == '__main__':

	main()






















