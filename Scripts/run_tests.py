import tests
import linear_sw

tests.plot_revolutions('colocated_error', 'colocated')
tests.plot_revolutions('staggered_error', 'staggered')
tests.compare_types('error_comparison')
tests.stability('stability')

tests.plot_revolutions('spurious_colocated_error', 'colocated', initial='spurious')
tests.plot_revolutions('spurious_staggered_error', 'staggered', initial='spurious')
tests.compare_types('spurious_error_comparison', initial='spurious')
tests.stability('spurious_stability', initial='spurious')

tests.plot_revolutions('semi_implicit_error_standard', 'semi implicit')
tests.plot_revolutions('semi_implicit_error_spurious', 'semi implicit', initial='spurious')
tests.compare_types('error_comparison', test_semi_implicit=True)
tests.compare_types('spurious_error_comparison', test_semi_implicit=True, initial='spurious')
tests.stability('stability', test_semi_implicit=True)
tests.stability('spurious_stability', test_semi_implicit=True, initial='spurious')

linear_sw.plot()