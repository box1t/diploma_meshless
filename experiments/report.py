def print_benchmark_table(results):

    print("\n" + "="*120)
    print("NUMERICAL BENCHMARK")
    print("="*120)

    header = (
        f"{'Task':<10}"
        f"{'Method':<20}"
        f"{'Geometry':<15}"
        f"{'Points':<15}"
        f"{'Iterations':<15}"
        f"{'Error':<20}"
        f"{'Time':<15}"
    )

    print(header)

    print("-"*120)

    for r in results:

        print(
            f"{r['task']:<10}"
            f"{r['method']:<20}"
            f"{r['geometry']:<15}"
            f"{r['points']:<15}"
            f"{r['iterations']:<15}"
            f"{r['error']:<20.3e}"
            f"{r['time']:<15.4f}"
        )