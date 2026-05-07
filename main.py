
import os
import numpy as np
import matplotlib.pyplot as plt
import time
from core.ellip_solver import ELLIP_SOLVER
from core.cloud import PointCloud
from utils.meshfree_verifier import meshfreeVerifier
from utils.result_handler import ResultHandler
from config import *
from experiments.runner import build_paths
from experiments.benchmark import (
    run_rectangle_experiment,
    run_circle_experiment
)
from experiments.visualizer import (
    visualize_rectangle_experiment,
    visualize_circle_experiment,
    visualize_final_figures
)

from experiments.report import (
    print_benchmark_table
)

def main():

    # =====================================================
    # PATHS
    # =====================================================

    paths = build_paths(
        DATA_PATH,
        METHODS
    )

    # =====================================================
    # RECTANGLE EXPERIMENT
    # =====================================================

    rectangle_data = run_rectangle_experiment(
        task_id=10,
        methods=METHODS,
        paths=paths,
        x_steps=X_STEPS,
        y_steps=Y_STEPS,
        relaxation=RELAXATION
    )

    # =====================================================
    # RECTANGLE VISUALIZATION
    # =====================================================

    visualize_rectangle_experiment(
        rectangle_data
    )

    # =====================================================
    # CIRCLE EXPERIMENT
    # =====================================================

    circle_data = run_circle_experiment(
        methods=METHODS,
        data_path=DATA_PATH,
        x_steps=X_STEPS,
        y_steps=Y_STEPS,
        relaxation=RELAXATION
    )

    # =====================================================
    # CIRCLE VISUALIZATION
    # =====================================================

    visualize_circle_experiment(
        circle_data
    )

    # =====================================================
    # FINAL FIGURES
    # =====================================================

    visualize_final_figures(
        rectangle_data,
        paths,
        METHODS
    )

    # =====================================================
    # REPORT
    # =====================================================

    all_results = (
        rectangle_data["results"] +
        circle_data["results"]
    )

    print_benchmark_table(
        all_results
    )

    # =====================================================
    # SHOW
    # =====================================================

    plt.show()


if __name__ == "__main__":
    main()