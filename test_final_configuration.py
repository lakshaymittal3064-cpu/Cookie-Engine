
import evaluation

from time import perf_counter, process_time
from statistics import median

from test_all_optimizations import (
    set_configuration,
    run_search,
    EXPECTED_RESULTS,
    EXPECTED_NODES
)

from profile_engine import positions


configurations = {
    "A": "Original engine",
    "B": "All four optimizations",
    "C": "Three optimizations"
}


results = {
    "A": [],
    "B": [],
    "C": []
}


def configure(name):

    set_configuration(name != "A")

    evaluation.PIECE_MAP_OPTIMIZED = (
        name == "B"
    )


orders = [
    ("A", "B", "C"),
    ("B", "C", "A"),
    ("C", "A", "B")
]


try:

    for round_number, order in enumerate(
        orders, start=1
    ):

        print(f"\nROUND {round_number}")
        print("=" * 45)

        for name in order:

            configure(name)

            total_nodes = 0

            start_wall = perf_counter()
            start_cpu = process_time()

            for position_name, board in positions.items():

                result = run_search(board)

                actual = (
                    result["move"],
                    result["score"],
                    result["nodes"]
                )

                assert result["depth"] == 4

                assert actual == EXPECTED_RESULTS[
                    position_name
                ], (
                    f"Search mismatch: "
                    f"{position_name}, {actual}"
                )

                total_nodes += result["nodes"]

            wall = perf_counter() - start_wall
            cpu = process_time() - start_cpu

            assert total_nodes == EXPECTED_NODES

            results[name].append((wall, cpu))

            print(f"\n{configurations[name]}")
            print("Nodes:", total_nodes)
            print("Wall time:", round(wall, 3))
            print("CPU time:", round(cpu, 3))
            print("NPS:", int(total_nodes / wall))


    print("\nFINAL CONFIGURATION SUMMARY")
    print("=" * 45)

    baseline = median(
        r[0] for r in results["A"]
    )

    for name in configurations:

        wall = median(
            r[0] for r in results[name]
        )

        cpu = median(
            r[1] for r in results[name]
        )

        print(f"\n{configurations[name]}")

        print(
            "Median wall time:",
            round(wall, 3)
        )

        print(
            "Median CPU time:",
            round(cpu, 3)
        )

        print(
            "Median-time NPS:",
            int(EXPECTED_NODES / wall)
        )

        print(
            "Speed multiplier:",
            round(baseline / wall, 3)
        )


    print("\nALL FINAL CONFIGURATION TESTS PASSED")


finally:

    configure("C")

