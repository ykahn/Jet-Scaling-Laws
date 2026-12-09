P_MAX, N_TEST, RUNS = 100_000, 200_000, 10


def krr_rows(r):
    """Rows of KRR run r in the KRR feature file: (training rows, test rows), two slices.

    Run r = 0, ..., RUNS - 1 takes P_MAX + N_TEST consecutive rows: P_MAX training events,
    then N_TEST test events.
    """
    start = r * (P_MAX + N_TEST)
    return slice(start, start + P_MAX), slice(start + P_MAX, start + P_MAX + N_TEST)
