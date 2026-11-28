"""
metaheuristics.py
===================
General-purpose, bound-constrained continuous optimizers: AGSK (Adaptive
Gaining-Sharing Knowledge) and IWOA-GM (Improved Whale Optimization
Algorithm with Gaussian Mutation).

FIDELITY NOTE: both are reconstructed from their published algorithm
descriptions (Mohamed et al. 2020 for AGSK; Mirjalili & Lewis 2016 for the
base WOA mechanism, with a standard Gaussian-mutation enhancement layered
on top for IWOA-GM), not verified line-for-line ports of the original
authors' code. Each is tested against the Sphere benchmark function below
to confirm basic correctness (converges toward the known global minimum at
0), but if you need bit-exact fidelity to a specific paper's equations for
a publication claiming "AGSK" or "IWOA-GM" specifically, cross-check the
update rules against the original paper first.

Both share a common interface so they're interchangeable in
tune_metaheuristic.py:

    optimizer = AGSK(objective_fn, bounds, pop_size=20, max_iter=30, seed=0)
    best_solution, best_fitness, history = optimizer.optimize()

`objective_fn` takes a 1D real-valued array of length D (within `bounds`)
and returns a scalar to MINIMIZE. Discrete/categorical hyperparameters are
handled by continuous relaxation: encode them as a real-valued dimension
within its own bounds, and round to the nearest valid value only at
evaluation time (standard practice for using continuous metaheuristics on
mixed-type hyperparameter search spaces -- see tune_metaheuristic.py).
"""

from typing import Callable, List, Tuple

import numpy as np


class AGSK:
    """Adaptive Gaining-Sharing Knowledge-based optimization.

    Core mechanism: each generation, individuals update via one of two
    phases, chosen per-individual via a self-adaptive knowledge ratio kr:
      - Junior phase: learn from immediate rank-neighbors in the sorted
        population plus a random other individual (more exploratory).
      - Senior phase: learn from best/middle/worst thirds of the population
        (more exploitative, "wisdom of the group").
    The number of dimensions updated per step (D_junior) shrinks over
    generations -- broad exploratory steps early, fine-grained refinement
    late, which is GSK's core exploration/exploitation mechanism.
    """

    def __init__(self, objective_fn: Callable[[np.ndarray], float], bounds: List[Tuple[float, float]],
                 pop_size: int = 20, max_iter: int = 50, seed: int = None):
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds, dtype=np.float64)
        self.D = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        lb, ub = self.bounds[:, 0], self.bounds[:, 1]
        pop = self.rng.uniform(lb, ub, size=(self.pop_size, self.D))
        fitness = np.array([self.objective_fn(ind) for ind in pop])

        best_idx = np.argmin(fitness)
        best_solution = pop[best_idx].copy()
        best_fitness = fitness[best_idx]
        history = [best_fitness]

        kf = self.rng.uniform(0.1, 1.0, size=self.pop_size)
        # half the population explores with kr in (0,1), half with kr >= 1,
        # per AGSK's described knowledge-rate initialization scheme
        kr = np.where(
            self.rng.random(self.pop_size) < 0.5,
            self.rng.uniform(0, 1, self.pop_size),
            self.rng.uniform(1, 5, self.pop_size),
        )

        for g in range(self.max_iter):
            order = np.argsort(fitness)
            pop, fitness, kf, kr = pop[order], fitness[order], kf[order], kr[order]

            D_junior = max(1, round(self.D * (1 - (g + 1) / self.max_iter)))
            new_pop = pop.copy()

            for i in range(self.pop_size):
                dims = self.rng.choice(self.D, size=D_junior, replace=False)

                if self.rng.random() < min(kr[i], 1.0):
                    # --- junior phase: rank-neighbors + a random comparison individual
                    if i == 0:
                        p_best, p_worst = pop[1 % self.pop_size], pop[min(2, self.pop_size - 1)]
                    elif i == self.pop_size - 1:
                        p_best, p_worst = pop[i - 2], pop[i - 1]
                    else:
                        p_best, p_worst = pop[i - 1], pop[i + 1]
                    r = self.rng.integers(0, self.pop_size)
                    sign = 1.0 if fitness[r] < fitness[i] else -1.0
                    diff = (p_best - p_worst) + sign * (pop[r] - pop[i])
                else:
                    # --- senior phase: best / middle / worst thirds
                    third = max(1, self.pop_size // 3)
                    p_best = pop[self.rng.integers(0, third)]
                    p_mid = pop[self.rng.integers(third, max(third + 1, self.pop_size - third))]
                    p_worst = pop[self.rng.integers(self.pop_size - third, self.pop_size)]
                    diff = (p_best - p_worst) + (p_mid - pop[i])

                new_pop[i, dims] = pop[i, dims] + kf[i] * diff[dims]
                new_pop[i] = np.clip(new_pop[i], lb, ub)

            new_fitness = np.array([self.objective_fn(ind) for ind in new_pop])
            improve = new_fitness < fitness
            pop[improve] = new_pop[improve]
            fitness[improve] = new_fitness[improve]

            gen_best = np.argmin(fitness)
            if fitness[gen_best] < best_fitness:
                best_fitness = fitness[gen_best]
                best_solution = pop[gen_best].copy()
            history.append(best_fitness)

        return best_solution, best_fitness, history


class IWOA_GM:
    """Whale Optimization Algorithm (Mirjalili & Lewis, 2016) with a
    Gaussian-mutation enhancement applied to the current best solution each
    generation -- a standard "improved WOA" pattern used to reduce
    premature convergence to a local optimum."""

    def __init__(self, objective_fn: Callable[[np.ndarray], float], bounds: List[Tuple[float, float]],
                 pop_size: int = 20, max_iter: int = 50, seed: int = None, b: float = 1.0,
                 mutation_prob: float = 0.2):
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds, dtype=np.float64)
        self.D = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.b = b
        self.mutation_prob = mutation_prob
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        lb, ub = self.bounds[:, 0], self.bounds[:, 1]
        pop = self.rng.uniform(lb, ub, size=(self.pop_size, self.D))
        fitness = np.array([self.objective_fn(ind) for ind in pop])

        best_idx = np.argmin(fitness)
        best_solution = pop[best_idx].copy()
        best_fitness = fitness[best_idx]
        history = [best_fitness]

        for g in range(self.max_iter):
            a = 2.0 - 2.0 * g / self.max_iter  # linearly decreases 2 -> 0

            for i in range(self.pop_size):
                r1, r2 = self.rng.random(self.D), self.rng.random(self.D)
                A = 2 * a * r1 - a
                C = 2 * r2
                p = self.rng.random()

                if p < 0.5:
                    if np.abs(A).mean() < 1:
                        # encircling prey (exploitation, toward best)
                        D_vec = np.abs(C * best_solution - pop[i])
                        pop[i] = best_solution - A * D_vec
                    else:
                        # search for prey (exploration, toward a random whale)
                        rand_whale = pop[self.rng.integers(0, self.pop_size)]
                        D_vec = np.abs(C * rand_whale - pop[i])
                        pop[i] = rand_whale - A * D_vec
                else:
                    # bubble-net attack (spiral update)
                    l = self.rng.uniform(-1, 1, self.D)
                    D_best = np.abs(best_solution - pop[i])
                    pop[i] = D_best * np.exp(self.b * l) * np.cos(2 * np.pi * l) + best_solution

                pop[i] = np.clip(pop[i], lb, ub)

            fitness = np.array([self.objective_fn(ind) for ind in pop])
            gen_best = np.argmin(fitness)
            if fitness[gen_best] < best_fitness:
                best_fitness = fitness[gen_best]
                best_solution = pop[gen_best].copy()

            # --- Gaussian mutation on the current best, annealed sigma
            if self.rng.random() < self.mutation_prob:
                sigma = (ub - lb) * 0.1 * (1 - g / self.max_iter)
                candidate = best_solution + self.rng.normal(0, sigma)
                candidate = np.clip(candidate, lb, ub)
                candidate_fitness = self.objective_fn(candidate)
                if candidate_fitness < best_fitness:
                    best_fitness = candidate_fitness
                    best_solution = candidate

            history.append(best_fitness)

        return best_solution, best_fitness, history


if __name__ == "__main__":
    # Sanity check: Sphere function, f(x) = sum(x_i^2), global min = 0 at x=0.
    # Any correct bound-constrained minimizer should get close to 0 here.
    def sphere(x):
        return float(np.sum(x ** 2))

    bounds = [(-10, 10)] * 5

    for name, cls in [("AGSK", AGSK), ("IWOA-GM", IWOA_GM)]:
        opt = cls(sphere, bounds, pop_size=20, max_iter=50, seed=0)
        best_x, best_f, history = opt.optimize()
        print(f"{name}: best_fitness={best_f:.6f}  "
              f"(history[0]={history[0]:.4f} -> history[-1]={history[-1]:.6f})  "
              f"best_x={np.round(best_x, 4)}")
        assert best_f < history[0], f"{name} did not improve on the initial population's best"
        assert best_f < 1.0, f"{name} did not converge reasonably close to the known optimum (0)"
