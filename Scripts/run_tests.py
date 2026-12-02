import tests

tests.plot_revolutions('colocated_error', 'colocated')
tests.plot_revolutions('staggered_error', 'staggered')
tests.compare_types('error_comparison')
tests.stability('stability')

tests.plot_revolutions('spurious_colocated_error', 'colocated', initial='spurious')
tests.plot_revolutions('spurious_staggered_error', 'staggered', initial='spurious')
tests.compare_types('spurious_error_comparison', initial='spurious')
tests.stability('spurious_stability', initial='spurious')