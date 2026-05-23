import numpy as np

class meshlessVerifier:
    def __init__(self, solver):
        self.solver = solver
        self.points = solver.points
        self.meshless = solver._meshless

    # =========================
    # PATCH TESTS
    # =========================

    def test_constant(self):
        errors = []
        for k, data in self.meshless.items():
            val = 0.0
            for idx, j in enumerate(data['neigh']):
                val += data['gamma'][idx] * (1 - 1)
            errors.append(abs(val))
        print("CONST error:", np.max(errors))

    def test_linear(self):
        err_x = []
        err_y = []

        for k, data in self.meshless.items():
            x0, y0 = self.points[k]

            val_x = 0.0
            val_y = 0.0

            for idx, j in enumerate(data['neigh']):
                xj, yj = self.points[j]
                g = data['gamma'][idx]

                val_x += g * (xj - x0)
                val_y += g * (yj - y0)

            err_x.append(abs(val_x))
            err_y.append(abs(val_y))

        print("LINEAR x error:", np.max(err_x))
        print("LINEAR y error:", np.max(err_y))

    def test_quadratic(self):
        errors = []

        for k, data in self.meshless.items():
            x0, y0 = self.points[k]

            val = 0.0
            for idx, j in enumerate(data['neigh']):
                xj, yj = self.points[j]
                g = data['gamma'][idx]

                uj = xj**2 + yj**2
                ui = x0**2 + y0**2

                val += g * (uj - ui)

            errors.append(abs(val - 4.0))

        print("QUADRATIC error:", np.max(errors))

    # =========================
    # STRUCTURE TESTS
    # =========================

    def check_sum_gamma(self):
        vals = [np.sum(data['gamma']) for data in self.meshless.values()]
        print("mean sum gamma:", np.mean(vals))
        print("max |sum gamma|:", np.max(np.abs(vals)))

    def check_symmetry(self):
        asym = []

        for i, data in self.meshless.items():
            for idx, j in enumerate(data['neigh']):
                g_ij = data['gamma'][idx]

                if j not in self.meshless:
                    continue

                data_j = self.meshless[j]

                if i in data_j['neigh']:
                    j_idx = list(data_j['neigh']).index(i)
                    g_ji = data_j['gamma'][j_idx]
                    asym.append(abs(g_ij - g_ji))

        if len(asym) > 0:
            print("symmetry error (mean):", np.mean(asym))
            print("symmetry error (max):", np.max(asym))
        else:
            print("symmetry check: not enough reciprocal neighbors")

    # =========================
    # ENERGY TEST
    # =========================

    def check_energy(self, u):
        energy = 0.0
        for k, data in self.meshless.items():
            for idx, j in enumerate(data['neigh']):
                g = data['gamma'][idx]
                energy += u[k] * g * (u[j] - u[k])
        print("energy:", energy)

    # =========================
    # RUN ALL
    # =========================

    def run_all_tests(self, u=None):
        print("\n=== meshless STRICT VERIFICATION ===")

        print("\n--- Patch tests ---")
        self.test_constant()
        self.test_linear()
        self.test_quadratic()

        print("\n--- Operator structure ---")
        self.check_sum_gamma()
        self.check_symmetry()

        if u is not None:
            print("\n--- Energy test ---")
            self.check_energy(u)
    