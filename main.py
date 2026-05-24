import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt

from config import *

from experiments.runner import build_paths

from experiments.benchmark import (
    run_rectangle_experiment,
    run_circle_experiment,
    run_convergence_experiment,
    run_cloud_convergence_experiment,
    run_polar_convergence_experiment
)

from experiments.visualizer import (
    visualize_rectangle_experiment,
    visualize_final_figures,
    visualize_circle_solution_comparison,
    visualize_all_convergence
)

from experiments.report import (
    print_benchmark_table,
    print_extended_benchmark
)


class MeshlessGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Meshless Solver GUI"
        )

        self.root.geometry("500x500")

        # =================================================
        # PATHS
        # =================================================

        self.paths = build_paths(
            DATA_PATH,
            METHODS
        )

        # =================================================
        # DATA CACHE
        # =================================================

        self.rectangle_data = None
        self.circle_data = None
        self.convergence_data = None
        self.cloud_conv = None
        self.polar_conv = None

        # =================================================
        # TITLE
        # =================================================

        title = tk.Label(
            root,
            text="Meshless / FD Visualization",
            font=("Arial", 16)
        )

        title.pack(pady=20)

        # =================================================
        # BUTTONS
        # =================================================

        self.create_button(
            "Rectangle solution",
            self.show_rectangle
        )

        self.create_button(
            "Convergence plots",
            self.show_convergence
        )

        self.create_button(
            "Circle comparison",
            self.show_circle
        )

        self.create_button(
            "Final figures",
            self.show_final_figures
        )

        self.create_button(
            "Print report",
            self.print_report
        )

        self.create_button(
            "Close all plots",
            self.close_plots
        )

        self.create_button(
            "Exit",
            root.destroy
        )

    # =====================================================
    # BUTTON FACTORY
    # =====================================================

    def create_button(self, text, command):

        button = ttk.Button(
            self.root,
            text=text,
            command=command
        )

        button.pack(
            fill='x',
            padx=40,
            pady=10
        )

    # =====================================================
    # RECTANGLE
    # =====================================================

    def load_rectangle(self):

        if self.rectangle_data is None:

            print("Loading rectangle experiment...")

            self.rectangle_data = run_rectangle_experiment(
                task_id=4,
                methods=METHODS,
                paths=self.paths,
                x_steps=X_STEPS,
                y_steps=Y_STEPS,
                relaxation=RELAXATION
            )

    def show_rectangle(self):

        self.load_rectangle()

        visualize_rectangle_experiment(
            self.rectangle_data
        )

        plt.show()

    # =====================================================
    # CONVERGENCE
    # =====================================================

    def load_convergence(self):

        if self.convergence_data is None:

            print("Loading convergence data...")

            self.convergence_data = (
                run_convergence_experiment(
                    task_id=4,
                    methods=METHODS,
                    paths=self.paths,
                    relaxation=RELAXATION
                )
            )

            self.cloud_conv = (
                run_cloud_convergence_experiment(
                    task_id=4,
                    paths=self.paths,
                    relaxation=RELAXATION
                )
            )

            self.polar_conv = (
                run_polar_convergence_experiment(
                    relaxation=RELAXATION
                )
            )

    def show_convergence(self):

        self.load_convergence()

        conv = self.convergence_data["SOR"]

        visualize_all_convergence(

            rect_point_counts=conv["point_counts"],
            rect_fd_errors=conv["fd_errors"],
            rect_meshless_errors=conv["meshless_errors"],

            cloud_point_counts=self.cloud_conv["points"],
            cloud_errors=self.cloud_conv["errors"],

            polar_point_counts=self.polar_conv["points"],
            polar_errors=self.polar_conv["errors"]
        )

        plt.show()

    # =====================================================
    # CIRCLE
    # =====================================================

    def load_circle(self):

        if self.circle_data is None:

            print("Loading circle experiment...")

            self.circle_data = run_circle_experiment(
                methods=METHODS,
                data_path=DATA_PATH,
                x_steps=X_STEPS,
                y_steps=Y_STEPS,
                relaxation=RELAXATION
            )

    def show_circle(self):

        self.load_circle()

        solver_circle_fd = (
            self.circle_data["solvers_fd"]["SOR"]
        )

        u_circle_fd = (
            self.circle_data["solutions_fd"]["SOR"]
        )

        solver_circle_meshless = (
            self.circle_data["solvers_meshless"]["SOR"]
        )

        u_circle_meshless = (
            self.circle_data["solutions_meshless"]["SOR"]
        )

        visualize_circle_solution_comparison(
            solver_circle_fd,
            u_circle_fd,
            solver_circle_meshless,
            u_circle_meshless
        )

        plt.show()

    # =====================================================
    # FINAL FIGURES
    # =====================================================

    def show_final_figures(self):

        self.load_rectangle()

        visualize_final_figures(
            self.rectangle_data,
            self.paths,
            METHODS
        )

        plt.show()

    # =====================================================
    # REPORT
    # =====================================================

    def print_report(self):

        self.load_rectangle()
        self.load_circle()
        self.load_convergence()

        all_results = (

            self.rectangle_data["results"]

            +

            self.circle_data["results"]
        )

        print_benchmark_table(
            all_results
        )

        print_extended_benchmark(

            self.rectangle_data,

            self.circle_data,

            self.convergence_data,

            self.cloud_conv,

            self.polar_conv
        )

    # =====================================================
    # CLOSE PLOTS
    # =====================================================

    def close_plots(self):

        plt.close('all')

        print("All plots closed")


# =========================================================
# MAIN
# =========================================================

def main():

    root = tk.Tk()

    app = MeshlessGUI(root)

    root.mainloop()


if __name__ == "__main__":

    main()