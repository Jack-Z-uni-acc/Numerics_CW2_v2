###############################################################################
# Date Revised: 03 Dec 2026
# Authors: Jack Zanker <j.zanker26@imperial.ac.uk>
# Description: Run the full collection of shallow-water model tests and plots.
###############################################################################

# Import the test routines used to generate convergence and stability figures.
import tests

# Import the linear shallow-water plotting routine.
import linear_sw


# Run convergence tests for the colocated-grid formulation.
tests.plot_revolutions('colocated_error', 'colocated')

# Run convergence tests for the staggered-grid formulation.
tests.plot_revolutions('staggered_error', 'staggered')

# Compare the errors produced by the two explicit grid formulations.
tests.compare_types('error_comparison')

# Test the stability of the explicit formulations over a range of CFL numbers.
tests.stability('stability')


# Run the equivalent tests using the spurious alternating initial condition.
tests.plot_revolutions('spurious_colocated_error', 'colocated', initial='spurious')
tests.plot_revolutions('spurious_staggered_error', 'staggered', initial='spurious')
tests.compare_types('spurious_error_comparison', initial='spurious')
tests.stability('spurious_stability', initial='spurious')


# Run convergence tests for the semi-implicit formulation.
tests.plot_revolutions('semi_implicit_error_standard', 'semi implicit')
tests.plot_revolutions('semi_implicit_error_spurious', 'semi implicit', initial='spurious')

# Compare the semi-implicit method with the explicit methods.
tests.compare_types('error_comparison', test_semi_implicit=True)
tests.compare_types('spurious_error_comparison', test_semi_implicit=True, initial='spurious')

# Test semi-implicit stability for both initial conditions.
tests.stability('stability', test_semi_implicit=True)
tests.stability('spurious_stability', test_semi_implicit=True, initial='spurious')


# Produce the standard and spurious-condition solution plots.
linear_sw.plot()
