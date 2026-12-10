"""Optimisation des GRP par énumération exhaustive des supports (masques binaires).

Pour chaque support, les GRP des semaines actives sont optimisés par SLSQP afin de
maximiser l'intégrale de mémorisation sous contraintes de budget et de mémorisation.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import Bounds, minimize

from memodememo.utils.support import Campaign, Context, OptimizeCampaign

context = Context(
    grp_budget=300 * 10,
    memorization_objective=0.62,
    tolerance=0.15,
    total_periode=10,
    authorized_grp=100 * np.arange(10),  # np.arange(30, 601, 95),
)
morgensztern = context.get_morgensztern_fct()


# ─────────────────────────────────────────────────────────────────
# Optimisation sur un support fixé (masque binaire)
# ─────────────────────────────────────────────────────────────────
def optimize_support(
    mask,
    n0,
    n_restarts=3,
):
    """
    Pour un masque binaire fixé, optimise les GRP sur les semaines
    actives pour maximiser np.trapezoid(memo).

    Contraintes :
        (C1) Σ g_w <= 1                          (budget)
        (C2) G_min ≤ g_w ≤ G_max  si w actif     (bornes)
        (C3) memo_w ≥ target  ∀w           (plancher)
        (C4) memo_w ≤ target + tol  ∀w           (plafond)

    Objectif : max  trapezoid(memo)
             ↔ min  -trapezoid(memo)

    Parameters
    ----------
    mask : array-like
        Masque binaire des semaines actives.
    n0 : int
        Indice de la semaine à partir de laquelle les contraintes de
        mémorisation s'appliquent (fin de la période de charge).
    n_restarts : int, optional
        Nombre de démarrages de SLSQP (le premier uniforme, les suivants
        aléatoires), par défaut 3.

    Returns
    -------
    OptimizeCampaign or None
        Campagne optimisée (gamma arrondis aux valeurs autorisées), ou ``None``
        si le masque ne contient aucune semaine active.
    """
    active = np.where(np.array(mask, dtype=bool))[0]
    n_weeks = len(mask)
    k = len(active)
    if k == 0:
        return None

    weeks = np.arange(n_weeks, dtype=float)

    def g_full(g_active):
        """Complète le vecteur des semaines actives par des zéros.

        Parameters
        ----------
        g_active : np.ndarray
            Gamma des semaines actives.

        Returns
        -------
        np.ndarray
            Gamma sur toutes les semaines.
        """
        g = np.zeros(n_weeks)
        g[active] = g_active
        return g

    def objective(g_active):
        """Opposé de l'intégrale de mémorisation.

        Parameters
        ----------
        g_active : np.ndarray
            Gamma des semaines actives.

        Returns
        -------
        float
            ``-trapezoid(memo)``.
        """
        gamma = g_full(g_active)
        memo = morgensztern(gamma)
        return -np.trapezoid(memo, weeks)  # on minimise le négatif

    def obj_grad(g_active):
        """Objectif et gradient par différences finies avant.

        Parameters
        ----------
        g_active : np.ndarray
            Gamma des semaines actives.

        Returns
        -------
        tuple[float, np.ndarray]
            Valeur de l'objectif et son gradient.
        """
        eps = 0.5
        grad = np.zeros(k)
        f0 = objective(g_active)
        for i in range(k):
            g_p = g_active.copy()
            g_p[i] += eps
            grad[i] = (objective(g_p) - f0) / eps
        return f0, grad

    # ── Contraintes ──
    constraints = [
        # C1 : budget
        {
            "type": "ineq",
            "fun": lambda x: 1 - x.sum(),  # 1  - x.sum() >= 0
            # "jac": lambda x: -np.ones(k),
        },
        # C3 : atteindre le plancher de mémorisation
        {
            "type": "ineq",
            "fun": lambda x: (
                morgensztern(g_full(x))[n0] - context.memorization_objective
            ),
        },
        # C4 : atteindre le plafond de mémorisation
        {
            "type": "ineq",
            "fun": lambda x: (
                (context.memorization_objective + context.tolerance)
                - morgensztern(g_full(x))[n0]
            ),
        },
        # C3 : maintenir plancher mémo (fin de la période)
        {
            "type": "ineq",
            "fun": lambda x: (
                morgensztern(g_full(x))[n0:] - context.memorization_objective
            ),
        },
        # C4 : maintenir plafond mémo (fin de la période)
        {
            "type": "ineq",
            "fun": lambda x: (
                (context.memorization_objective + context.tolerance)
                - morgensztern(g_full(x))[n0:]
            ),
        },
    ]

    bounds = Bounds(
        lb=np.full(k, 0),  # context.authorized_gamma[1]),
        ub=np.full(k, context.authorized_gamma[-1]),
    )

    best_res = None
    best_val = np.inf
    rng = np.random.default_rng(0)

    for restart in range(n_restarts):
        if restart == 0:
            # Initialisation uniforme
            g0 = np.full(k, 1.0 / k)
        else:
            # Initialisation aléatoire sur le simplex [G_min, G_max]
            g0 = np.clip(
                rng.dirichlet(np.ones(k)),
                context.authorized_gamma[1],
                context.authorized_gamma[-1],
            )
            g0 = g0 / g0.sum()

        g0 = np.clip(g0, context.authorized_gamma[1], context.authorized_gamma[-1])

        res = minimize(
            obj_grad,
            g0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9},
        )

        if res.fun < best_val:
            best_val = res.fun
            best_res = res

    if best_res is None:
        return None

    gamma_opt = np.zeros(n_weeks)
    gamma_opt[active] = best_res.x
    gamma_opt = context.snap_to_allowed_gamma(gamma_opt)
    memo = morgensztern(gamma_opt)

    return OptimizeCampaign(
        campaign=Campaign.from_gamma(context, gamma_opt),
        integral=float(np.trapezoid(memo, weeks)),
    )


# ─────────────────────────────────────────────────────────────────
# Énumération exhaustive de tous les supports
# ─────────────────────────────────────────────────────────────────
def generate_masks(n_weeks: int, n0: int):
    """
    Génère tous les masques binaires de longueur n_weeks où :
      - les positions 0..n0-1 sont forcées à 1
      - les positions n0..n_weeks-1 sont libres (toutes combinaisons)

    Parameters
    ----------
    n_weeks : int
        Longueur totale du masque.
    n0 : int
        Nombre de semaines initiales forcées à 1.

    Yields
    ------
    np.ndarray
        Masque de shape (n_weeks,), dtype=int.

    Raises
    ------
    ValueError
        Si ``n0`` n'est pas dans ``[0, n_weeks]``.
    """
    if n0 < 0 or n0 > n_weeks:
        raise ValueError(f"n0 doit être dans [0, {n_weeks}], reçu : {n0}")

    n_free = n_weeks - n0

    for bits in range(2**n_free):
        mask = np.zeros(n_weeks, dtype=int)
        mask[:n0] = 1

        # Encode les bits de gauche à droite sur la partie libre
        for j in range(n_free):
            shift = n_free - 1 - j
            mask[n0 + j] = (bits >> shift) & 1

        yield mask


def enumerate_all_supports(verbose=True):
    """Optimise chaque support possible et trie les résultats par intégrale.

    Parameters
    ----------
    verbose : bool, optional
        Affiche la progression et un récapitulatif, par défaut ``True``.

    Returns
    -------
    tuple[list[OptimizeCampaign], list[OptimizeCampaign]]
        Campagnes faisables et infaisables, triées par intégrale décroissante.
    """
    n_weeks = context.total_periode
    n0 = context.charge_periode

    total_masks = 2 ** (n_weeks - n0) - 1

    if verbose:
        print(f"\n{'═' * 65}")
        print("  Énumération exhaustive des supports")
        print(f"  n_weeks={n_weeks}  |  supports à tester : {total_masks:,}")
        print(f"{'─' * 65}")

    results_feasible = []
    results_infeasible = []
    n_skipped = 0
    t0 = time.time()

    for i, mask in enumerate(generate_masks(n_weeks, n0=n0)):
        n_on = sum(mask)

        # Filtres rapides
        if n_on < 1:  # pas de semaines actives
            n_skipped += 1
            continue
        if n_on > n_weeks - n0 // 2:  # trop d'activation
            n_skipped += 1
            continue

        res = optimize_support(mask=mask, n0=n0)

        if res is None:
            n_skipped += 1
            continue

        if res.is_feasible:
            results_feasible.append(res)
        else:
            results_infeasible.append(res)

        if verbose and (i % max(1, total_masks // 20) == 0):
            elapsed = time.time() - t0
            pct = (i + 1) / total_masks * 100
            print(
                f"  {pct:5.1f}%  |  faisables : {len(results_feasible):4d}"
                f"  |  {elapsed:.1f}s"
            )

    # Tri par intégrale décroissante
    results_feasible.sort(key=lambda r: -r.integral)
    results_infeasible.sort(key=lambda r: -r.integral)

    elapsed = time.time() - t0
    if verbose:
        print(f"{'─' * 65}")
        print(f"  Supports faisables   : {len(results_feasible)}")
        print(f"  Supports infaisables : {len(results_infeasible)}")
        print(f"  Ignorés (filtres)    : {n_skipped}")
        print(f"  Temps total          : {elapsed:.1f}s")
        print(f"{'═' * 65}\n")

    return results_feasible, results_infeasible


def main():
    """Énumère tous les supports et trace les 5 meilleures campagnes faisables."""
    results_feasible, _ = enumerate_all_supports(verbose=True)

    for res in results_feasible[:5]:
        print(res)
        res.plot.plot_results()
        plt.show()


if __name__ == "__main__":
    main()
