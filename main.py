import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt

from config import *

from experiments.runner import build_paths

from experiments.convergence import (
    run_convergence_experiment
)

from experiments.benchmark import (
    run_rectangle_experiment,
    run_circle_experiment
)

from experiments.visualizer import (

    visualize_rectangle_experiment,

    visualize_circle_experiment,

    visualize_final_figures,

    visualize_two_convergences
)

from experiments.report import (
    print_benchmark_table
)


class MeshlessGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Meshless / FD GUI"
        )

        self.root.geometry("520x750")

        # =====================================================
        # PATHS
        # =====================================================

        self.paths = build_paths(
            DATA_PATH,
            METHODS
        )

        # =====================================================
        # DATA STORAGE
        # =====================================================

        self.rectangle_data = None
        self.circle_data = None

        self.rectangle_convergence = None
        self.circle_convergence = None

        # =====================================================
        # TITLE
        # =====================================================

        title = tk.Label(

            root,

            text="Meshless / FD Solver",

            font=("Arial", 20)
        )

        title.pack(pady=20)

        # =====================================================
        # TASK SELECTION
        # =====================================================

        task_frame = tk.Frame(root)

        task_frame.pack(pady=10)

        tk.Label(

            task_frame,

            text="Rectangle task id:",

            font=("Arial", 12)
        ).pack(side=tk.LEFT)

        self.task_var = tk.IntVar(
            value=7
        )

        self.task_menu = ttk.Combobox(

            task_frame,

            textvariable=self.task_var,

            values=list(range(1, 11)),

            state="readonly",

            width=10
        )

        self.task_menu.pack(
            side=tk.LEFT,
            padx=10
        )

        # =====================================================
        # BUTTONS
        # =====================================================

        self.make_button(

            "Run rectangle experiment",

            self.run_rectangle
        )

        self.make_button(

            "Run circle experiment",

            self.run_circle
        )

        self.make_button(

            "Run convergence experiments",

            self.run_convergence
        )

        self.make_button(

            "Show rectangle figures",

            self.show_rectangle_figures
        )

        self.make_button(

            "Show circle figures",

            self.show_circle_figures
        )
        self.make_button(

            "Show convergence plots",

            self.show_convergence_plots
        )

        self.make_button(

            "Show final comparison figures",

            self.show_final_figures
        )

        self.make_button(

            "Print benchmark report",

            self.print_report
        )

        self.make_button(

            "Close all plots",

            self.close_plots
        )

        self.make_button(

            "Reset data",

            self.reset_data
        )

        self.make_button(

            "Exit",

            root.quit
        )

    # =========================================================
    # BUTTON HELPER
    # =========================================================

    def make_button(self, text, command):

        btn = tk.Button(

            self.root,

            text=text,

            command=command,

            height=1,

            width=32,

            font=("Arial", 12)
        )

        btn.pack(pady=8)

    # =========================================================
    # RECTANGLE
    # =========================================================

    def run_rectangle(self):

        task_id = self.task_var.get()

        print(
            f"\nRunning rectangle task {task_id}...\n"
        )

        self.rectangle_data = (
            run_rectangle_experiment(

                task_id=task_id,

                methods=METHODS,

                paths=self.paths,

                x_steps=X_STEPS,

                y_steps=Y_STEPS,

                relaxation=RELAXATION
            )
        )

        print(
            "\nRectangle experiment completed.\n"
        )

    # =========================================================
    # CIRCLE
    # =========================================================

    def run_circle(self):

        print(
            "\nRunning circle experiment...\n"
        )

        self.circle_data = (
            run_circle_experiment(

                methods=METHODS,

                data_path=DATA_PATH,

                x_steps=X_STEPS,

                y_steps=Y_STEPS,

                relaxation=RELAXATION
            )
        )

        print(
            "\nCircle experiment completed.\n"
        )

    # =========================================================
    # CONVERGENCE
    # =========================================================

    def run_convergence(self):

        task_id = self.task_var.get()

        print(
            "\nRunning convergence experiments...\n"
        )

        # -----------------------------------------------------
        # RECTANGLE
        # -----------------------------------------------------

        self.rectangle_convergence = (
            run_convergence_experiment(

                task_id=task_id,

                data_path=DATA_PATH,

                relaxation=RELAXATION
            )
        )

        # -----------------------------------------------------
        # CIRCLE
        # -----------------------------------------------------

        self.circle_convergence = (
            run_convergence_experiment(

                task_id=11,

                data_path=DATA_PATH,

                relaxation=RELAXATION
            )
        )

        print(
            "\nConvergence experiments completed.\n"
        )

    # =========================================================
    # SOLUTION FIGURES
    # =========================================================

    # =========================================================
    # RECTANGLE FIGURES
    # =========================================================

    def show_rectangle_figures(self):

        if self.rectangle_data is None:

            print(
                "\nRun rectangle experiment first.\n"
            )

            return

        visualize_rectangle_experiment(
            self.rectangle_data
        )

        plt.show(block=False)


    # =========================================================
    # CIRCLE FIGURES
    # =========================================================

    def show_circle_figures(self):

        if self.circle_data is None:

            print(
                "\nRun circle experiment first.\n"
            )

            return

        visualize_circle_experiment(
            self.circle_data
        )

        plt.show(block=False)

    # =========================================================
    # CONVERGENCE FIGURES
    # =========================================================

    def show_convergence_plots(self):

        if (
            self.rectangle_convergence is None
            or self.circle_convergence is None
        ):

            print(
                "\nRun convergence experiments first.\n"
            )

            return

        visualize_two_convergences(

            self.rectangle_convergence,

            self.circle_convergence
        )

        plt.show(block=False)

    # =========================================================
    # FINAL FIGURES
    # =========================================================

    def show_final_figures(self):

        # -----------------------------------------------------
        # RECTANGLE
        # -----------------------------------------------------

        if (
            self.rectangle_data is not None
            and self.rectangle_convergence is not None
        ):

            visualize_final_figures(

                self.rectangle_data,

                self.rectangle_convergence,

                METHODS
            )

        else:

            print(
                "\nRectangle data/convergence missing.\n"
            )

        # -----------------------------------------------------
        # CIRCLE
        # -----------------------------------------------------

        if (
            self.circle_data is not None
            and self.circle_convergence is not None
        ):

            visualize_final_figures(

                self.circle_data,

                self.circle_convergence,

                METHODS
            )

        else:

            print(
                "\nCircle data/convergence missing.\n"
            )

        plt.show(block=False)

    # =========================================================
    # REPORT
    # =========================================================

    def print_report(self):

        all_results = []

        if self.rectangle_data is not None:

            all_results += (
                self.rectangle_data["results"]
            )

        if self.circle_data is not None:

            all_results += (
                self.circle_data["results"]
            )

        if len(all_results) == 0:

            print(
                "\nNo experiment data available.\n"
            )

            return

        print_benchmark_table(
            all_results
        )

    # =========================================================
    # CLOSE PLOTS
    # =========================================================

    def close_plots(self):

        plt.close('all')

        print(
            "\nAll plots closed.\n"
        )

    # =========================================================
    # RESET
    # =========================================================

    def reset_data(self):

        self.rectangle_data = None
        self.circle_data = None

        self.rectangle_convergence = None
        self.circle_convergence = None

        plt.close('all')

        print(
            "\nGUI data reset completed.\n"
        )


# =============================================================
# MAIN
# =============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = MeshlessGUI(root)

    root.mainloop()