
def allocate_time(remaining_ms, increment_ms=0,
                  moves_to_go=30):

    remaining = remaining_ms / 1000
    increment = increment_ms / 1000

    moves_to_go = max(1, moves_to_go)

    reserve = min(1.0, remaining * 0.1)
    usable_time = max(0, remaining - reserve)

    allocated = (
        usable_time / moves_to_go
        + increment * 0.75
    )

    maximum = min(
        usable_time,
        remaining * 0.2
    )

    return max(0, min(allocated, maximum))
