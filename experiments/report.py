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


def print_extended_benchmark(

    rectangle_data,
    circle_data,
    convergence_data,
    cloud_conv,
    polar_conv
):



    # =====================================================
    # RECTANGLE CONVERGENCE
    # =====================================================

    print("\n")
    print("=" * 120)

    print("RECTANGLE FD vs meshless CONVERGENCE")

    print("=" * 120)

    conv = convergence_data["SOR"]

    header = (
        f"{'Grid':<12}"
        f"{'FD error':<18}"
        f"{'meshless error':<18}"
    )

    print(header)

    print("-" * len(header))

    for i in range(len(conv["point_counts"])):

        print(

            f"{conv['point_counts'][i]:<12}"

            f"{conv['fd_errors'][i]:<18.3e}"

            f"{conv['meshless_errors'][i]:<18.3e}"
        )

    # =====================================================
    # meshless CLOUD CONVERGENCE
    # =====================================================

    print("\n")
    print("=" * 120)

    print("meshless CLOUD CONVERGENCE")

    print("=" * 120)

    header = (
        f"{'Cloud points':<18}"
        f"{'Iterations':<16}"
        f"{'Error':<18}"
        f"{'Time (s)':<12}"
    )

    print(header)

    print("-" * len(header))

    for i in range(len(cloud_conv["points"])):

        print(

            f"{cloud_conv['points'][i]:<18}"

            f"{cloud_conv['iterations'][i]:<16}"

            f"{cloud_conv['errors'][i]:<18.3e}"

            f"{cloud_conv['times'][i]:<12.4f}"
        )

    # =====================================================
    # POLAR FD CONVERGENCE
    # =====================================================

    print("\n")
    print("=" * 120)

    print("POLAR FD CONVERGENCE")

    print("=" * 120)

    header = (
        f"{'Polar points':<18}"
        f"{'Error':<18}"
    )

    print(header)

    print("-" * len(header))

    for i in range(len(polar_conv["points"])):

        print(

            f"{polar_conv['points'][i]:<18}"

            f"{polar_conv['errors'][i]:<18.3e}"
        )

    print("\n" + "=" * 120)