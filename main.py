"""
Case Study 192: Streaming Distinct Count Estimation
"""

import csv
import hashlib
import math
import random
import statistics
import sys
import time
from pathlib import Path

OUTPUT = Path("Output")
OUTPUT.mkdir(exist_ok=True)
REPEATS = 7


#Hash Function
def hash_id(identifier):
    raw = hashlib.blake2b(identifier.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(raw, "big")


#HLL
class HyperLogLog:
    def __init__(self, p=10):
        if not isinstance(p, int) or isinstance(p, bool) or not 4 <= p <= 16:
            raise ValueError("Precision p must be an integer from 4 to 16.")
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)

    def add(self, identifier):
        value = hash_id(str(identifier))
        index = value >> (64 - self.p)
        remaining = value & ((1 << (64 - self.p)) - 1)
        width = 64 - self.p

        # Rank = position of the first 1 in the remaining bits, starting at 1.
        rank = width + 1 if remaining == 0 else width - remaining.bit_length() + 1
        if rank > self.registers[index]:
            self.registers[index] = rank

    def estimate(self):
        if not any(self.registers):
            return 0.0

        if self.m == 16:
            alpha = 0.673
        elif self.m == 32:
            alpha = 0.697
        elif self.m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1 + 1.079 / self.m)

        harmonic_sum = sum(2.0 ** (-r) for r in self.registers)
        estimate = alpha * self.m * self.m / harmonic_sum

        # linear counting
        empty = self.registers.count(0)
        if estimate <= 2.5 * self.m and empty:
            estimate = self.m * math.log(self.m / empty)

        # 64-bit hash space.
        hash_space = 2 ** 64
        if estimate > hash_space / 30:
            if estimate >= hash_space:
                return float("inf")
            estimate = -hash_space * math.log1p(-estimate / hash_space)
        return estimate

    def memory_bytes(self):
        # Size of the fixed register array
        return sys.getsizeof(self.registers)


#EXACT BASELINE AND METRICS
def exact_count(stream):
    return len(set(stream))


def error_values(exact, estimate):
    absolute = abs(exact - estimate)
    percentage = 0.0 if exact == 0 else absolute / exact * 100
    return absolute, percentage


def median_runtime(function, repeats=REPEATS):
    measurements = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        measurements.append((time.perf_counter() - start) * 1000)
    return statistics.median(measurements)


def hash_set_memory(stream):
    unique = set(stream)
    return sys.getsizeof(unique) + sum(sys.getsizeof(item) for item in unique)


def hll_for(stream, p=10):
    sketch = HyperLogLog(p)
    for item in stream:
        sketch.add(item)
    return sketch


def compare_stream(stream, p=10):
    exact = exact_count(stream)
    sketch = hll_for(stream, p)
    estimate = sketch.estimate()
    absolute, percentage = error_values(exact, estimate)
    hash_time = median_runtime(lambda: exact_count(stream))
    hll_time = median_runtime(lambda: hll_for(stream, p).estimate())
    return {
        "total_ids": len(stream),
        "exact_count": exact,
        "hll_estimate": estimate,
        "absolute_error": absolute,
        "error_percent": percentage,
        "hash_set_time_ms": hash_time,
        "hll_time_ms": hll_time,
        "hash_set_memory_bytes": hash_set_memory(stream),
        "hll_register_memory_bytes": sketch.memory_bytes(),
        "precision_p": p,
        "registers": sketch.m,
    }


#TEST DATASETS
def make_datasets():
    rng = random.Random(192)
    return [
        ("Empty stream", []),
        ("Repeated IDs", ["DEVICE_A"] * 1000),
        ("All unique (1k)", [f"ID_{i}" for i in range(1000)]),
        ("Low cardinality", [f"ID_{i % 10}" for i in range(1000)]),
        ("High cardinality", [f"ID_{i}" for i in range(10000)]),
        ("Skewed stream", [
            "HOT_ID" if rng.random() < 0.8 else f"ID_{rng.randint(1, 100)}"
            for _ in range(10000)
        ]),
        ("Boundary: one ID", ["ONLY_ONE"]),
    ]


def run_correctness_tests():
    print("\n=== REQUIRED CORRECTNESS / EDGE TESTS ===")
    cases = [
        ("Empty", [], 0),
        ("One identifier", ["A"], 1),
        ("All repeated", ["A"] * 20, 1),
        ("All unique", ["A", "B", "C", "D"], 4),
        ("Mixed duplicates", ["A", "B", "A", "C", "B", "D"], 4),
        ("Low cardinality", [str(i % 3) for i in range(30)], 3),
    ]
    all_passed = True
    for name, stream, expected in cases:
        actual = exact_count(stream)
        passed = actual == expected
        all_passed &= passed
        print(f"{name:<22} expected={expected:<5} actual={actual:<5} {'PASS' if passed else 'FAIL'}")

    print("\nInput validation:")
    try:
        HyperLogLog(3)
        print("Invalid precision p=3: FAIL (should reject)")
        all_passed = False
    except ValueError:
        print("Invalid precision p=3: PASS (rejected)")
    try:
        HyperLogLog(17)
        print("Invalid precision p=17: FAIL (should reject)")
        all_passed = False
    except ValueError:
        print("Invalid precision p=17: PASS (rejected)")
    print("Correctness tests:", "ALL PASSED" if all_passed else "CHECK FAILED")
    return all_passed


#CSV AND GRAPH HELPERS
def write_csv(filename, rows):
    if not rows:
        return
    path = OUTPUT / filename
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def load_plotting():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("\nMatplotlib is missing. Install it with:")
        print("python3 -m pip install matplotlib")
        return None


def save_experiment_graphs(benchmark_rows, precision_rows):
    plt = load_plotting()
    if plt is None:
        return

    # Runtime against stream size.
    sizes = sorted(set(row["total_ids"] for row in benchmark_rows))
    hash_times, hll_times = [], []
    for size in sizes:
        matching = [r for r in benchmark_rows if r["total_ids"] == size]
        hash_times.append(statistics.mean(r["hash_set_time_ms"] for r in matching))
        hll_times.append(statistics.mean(r["hll_time_ms"] for r in matching))
    plt.figure()
    plt.plot(sizes, hash_times, marker="o", label="Exact Hash Set")
    plt.plot(sizes, hll_times, marker="o", label="HyperLogLog")
    plt.xlabel("Number of incoming IDs")
    plt.ylabel("Median runtime (milliseconds)")
    plt.title("Runtime Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / "runtime_comparison.png", dpi=160)
    plt.close()

    # Memory against stream size.
    hash_memory, hll_memory = [], []
    for size in sizes:
        matching = [r for r in benchmark_rows if r["total_ids"] == size]
        hash_memory.append(statistics.mean(r["hash_set_memory_bytes"] for r in matching) / 1024)
        hll_memory.append(statistics.mean(r["hll_register_memory_bytes"] for r in matching) / 1024)
    plt.figure()
    plt.plot(sizes, hash_memory, marker="o", label="Exact Hash Set")
    plt.plot(sizes, hll_memory, marker="o", label="HLL register array")
    plt.xlabel("Number of incoming IDs")
    plt.ylabel("Approximate memory (KB)")
    plt.title("Memory Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / "memory_comparison.png", dpi=160)
    plt.close()

    # Estimation error for test datasets.
    labels = [r["dataset"] for r in benchmark_rows]
    errors = [r["error_percent"] for r in benchmark_rows]
    plt.figure(figsize=(10, 5))
    plt.bar(labels, errors)
    plt.xlabel("Test dataset")
    plt.ylabel("Estimation error (%)")
    plt.title("HyperLogLog Estimation Error")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(OUTPUT / "estimation_error.png", dpi=160)
    plt.close()

    # Observed error versus precision on a fixed dataset.
    plt.figure()
    plt.plot([r["p"] for r in precision_rows],
             [r["error_percent"] for r in precision_rows], marker="o")
    plt.xlabel("Precision (p)")
    plt.ylabel("Observed estimation error (%)")
    plt.title("Precision vs Estimation Error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / "precision_comparison.png", dpi=160)
    plt.close()

    print("Generated 4 graphs in:", OUTPUT.resolve())


#COMPLETE EXPERIMENTS
def complete_experiments():
    run_correctness_tests()
    print("\n=== DATASET TESTS AND BENCHMARKS ===")
    rows = []
    for name, stream in make_datasets():
        result = compare_stream(stream, p=10)
        result["dataset"] = name
        rows.append(result)
        print(
            f"{name:<22} exact={result['exact_count']:<7} "
            f"HLL={result['hll_estimate']:.2f} "
            f"error={result['error_percent']:.3f}% "
            f"HashSet={result['hash_set_time_ms']:.3f}ms "
            f"HLL={result['hll_time_ms']:.3f}ms"
        )
    write_csv("test_and_benchmark_results.csv", rows)

    print("\n=== STREAM-SIZE BENCHMARKS ===")
    size_rows = []
    for size in (1000, 10000, 50000, 100000):
        stream = [f"STREAM_ID_{i}" for i in range(size)]
        result = compare_stream(stream, p=10)
        result["dataset"] = f"{size} unique IDs"
        size_rows.append(result)
        print(f"{size:>7} IDs | HashSet {result['hash_set_time_ms']:.3f} ms | "
              f"HLL {result['hll_time_ms']:.3f} ms | "
              f"memory {result['hash_set_memory_bytes']/1024:.1f} KB vs "
              f"{result['hll_register_memory_bytes']/1024:.1f} KB")
    write_csv("stream_size_benchmarks.csv", size_rows)

    print("\n=== PRECISION EXPERIMENT ===")
    precision_rows = []
    precision_stream = [f"PRECISION_ID_{i}" for i in range(20000)]
    exact = exact_count(precision_stream)
    for p in (4, 6, 8, 10, 12, 14):
        estimate = hll_for(precision_stream, p).estimate()
        absolute, percentage = error_values(exact, estimate)
        row = {"p": p, "registers": 1 << p,
               "register_memory_bytes": 1 << p,
               "exact_count": exact, "hll_estimate": estimate,
               "absolute_error": absolute, "error_percent": percentage}
        precision_rows.append(row)
        print(f"p={p:>2} registers={1 << p:>6} estimate={estimate:>10.2f} "
              f"error={percentage:.3f}%")
    write_csv("precision_results.csv", precision_rows)

    # Combine datasets and size runs for runtime/memory trend graphs.
    graph_rows = size_rows
    save_experiment_graphs(graph_rows, precision_rows)
    print("\nComplete experiments finished.")
    print("Output folder:", OUTPUT.resolve())



def live_demonstration():
    print("\n=== LIVE DEMONSTRATION ===")
    try:
        n = int(input("How many IDs will you enter? ").strip())
        if n < 0:
            print("Invalid input: number of IDs cannot be negative.")
            return
        p = int(input("Enter precision p (4 to 16, default 10): ").strip() or "10")
        sketch_check = HyperLogLog(p)  # validates p
        del sketch_check
        if n == 0:
            stream = []
        else:
            print(f"Enter exactly {n} IDs, separated by spaces or new lines:")
            tokens = []
            while len(tokens) < n:
                tokens.extend(input().split())
            if len(tokens) != n:
                print(f"Please enter exactly {n} IDs; received {len(tokens)}.")
                return
            stream = tokens
    except ValueError as error:
        print("Invalid input:", error)
        return

    exact = exact_count(stream)
    sketch = hll_for(stream, p)
    estimate = sketch.estimate()
    absolute, percentage = error_values(exact, estimate)
    print("\n--- LIVE RESULTS ---")
    print("Incoming IDs:", len(stream))
    print("Exact distinct count (Hash Set):", exact)
    print(f"Estimated distinct count (HyperLogLog): {estimate:.2f}")
    print(f"Absolute error: {absolute:.2f}")
    print(f"Percentage error: {percentage:.3f}%")
    print(f"Precision p={p}; registers={sketch.m}")
    print(f"HLL register-array memory: {sketch.memory_bytes()} bytes")
    print(f"Approximate Hash Set memory: {hash_set_memory(stream)} bytes")

    live_row = {
        "incoming_ids": len(stream), "exact_count": exact,
        "hll_estimate": estimate, "absolute_error": absolute,
        "error_percent": percentage, "precision_p": p,
        "registers": sketch.m,
        "hash_set_memory_bytes": hash_set_memory(stream),
        "hll_register_memory_bytes": sketch.memory_bytes()
    }
    write_csv("latest_live_result.csv", [live_row])

    plt = load_plotting()
    if plt is not None:
        plt.figure()
        plt.bar(["Exact Hash Set", "HyperLogLog estimate"],
                [exact, estimate])
        plt.ylabel("Distinct identifiers")
        plt.title("Live Distinct Count Comparison")
        plt.grid(axis="y")
        plt.tight_layout()
        plt.savefig(OUTPUT / "live_distinct_count.png", dpi=160)
        plt.show()
        plt.close()
        print("Live graph saved:", (OUTPUT / "live_distinct_count.png").resolve())


# THREE-OPTION MENU
def main():
    while True:
        print("\n" + "=" * 58)
        print("STREAMING DISTINCT COUNT ESTIMATION")
        print("HyperLogLog vs Exact Hash Set")
        print("=" * 58)
        print("1. Complete Experiments (tests, benchmarks, precision, graphs)")
        print("2. Live Demonstration + Automatic Graph")
        print("3. Exit")
        choice = input("Choose an option: ").strip()

        if choice == "1":
            complete_experiments()
        elif choice == "2":
            live_demonstration()
        elif choice == "3":
            print("Program closed.")
            break
        else:
            print("Please choose 1, 2, or 3.")


if __name__ == "__main__":
    main()
