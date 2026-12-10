"""Optimisation de la répartition GRP par MINLP.

Deux méthodes :

- :class:`MorgenszternMINLP` : outer approximation + branch-and-bound SCIP (pyscipopt) ;
- :func:`branch_and_bound_exact` : énumération des masques + NLP SLSQP (sans SCIP).

Migré depuis ``work_memodememo_optim/NEOPT.py`` : les trois copies locales du
modèle de Morgensztern sont remplacées par
:func:`memodememo.utils.morgensztern.morgensztern_from_beta`.
"""

import time

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import gridspec
from pyscipopt import Model, quicksum
from scipy.optimize import Bounds, minimize

from memodememo.utils.morgensztern import morgensztern_from_beta as morgensztern

# ─────────────────────────────────────────────────────────────────
# Stratégie MINLP : outer approximation + branch-and-bound SCIP
#
# Reformulation du problème :
#
#   Variables :
#     z_w  ∈ {0,1}         — semaine w active (1) ou en pause (0)
#     g_w  ∈ [0, G_max]    — GRP absolus alloués à la semaine w
#
#   Contraintes :
#     (C1) g_w ≤ G_max × z_w          — si z_w=0, g_w=0 (Big-M)
#     (C2) g_w ≥ G_min × z_w          — seuil minimum si actif
#     (C3) Σ g_w = G_total             — budget GRP total fixé
#     (C4) z_w ∈ {0,1}                — binaire
#     (C5) mémo finale ≥ target_memo   — contrainte non-linéaire
#          → gérée via callback (lazy constraint / outer approximation)
#
#   Objectif :
#     min  Σ_w  w^α × g_w             — minimise les GRP tardifs
#          + λ_speed × first_week_above_target / n_weeks
#
# La non-linéarité de Morgensztern est encapsulée dans un
# "expression handler" SCIP via des contraintes de type nlcons
# ou via une boucle d'outer approximation (cuts linéaires).
#
# On utilise ici l'outer approximation (OA) :
#   À chaque noeud entier faisable, SCIP appelle notre oracle
#   qui évalue f(g) et génère un plan coupant linéaire local.
# ─────────────────────────────────────────────────────────────────


class MorgenszternMINLP:
    """
    Résout le problème de planification GRP par MINLP avec SCIP.

    Approche : Branch-and-Bound avec Outer Approximation (OA)
    ──────────────────────────────────────────────────────────
    L'OA remplace la contrainte non-linéaire
        memo_finale(g) ≥ target
    par une séquence de coupes linéaires (plans tangents) générées
    à la volée à chaque solution entière trouvée par SCIP.

    Chaque coupe est de la forme :
        memo_finale(g^k) + ∇memo(g^k)·(g - g^k) ≥ target
    ce qui est une contrainte linéaire en g.

    La procédure converge car memo est concave en g (rendements
    décroissants de Morgensztern).

    Parameters
    ----------
    n_weeks : int, optional
        Nombre de semaines de la campagne.
    grp_ref : float, optional
        GRP de référence par semaine ; le budget total vaut ``grp_ref * n_weeks``.
    beta_base : float, optional
        Taux de mémorisation de base du modèle de Morgensztern.
    format_coeff : float, optional
        Coefficient multiplicatif du format (``beta = min(beta_base * format_coeff, 0.999)``).
    target_memo : float, optional
        Mémorisation finale minimale à atteindre (entre 0 et 1).
    penalty_exp : float, optional
        Exposant des poids temporels ``(w / n_weeks) ** penalty_exp`` de l'objectif.
    G_min_frac : float, optional
        Fraction minimale du budget total allouée à une semaine active.
    G_max_frac : float, optional
        Fraction maximale du budget total allouée à une semaine.
    time_limit : float, optional
        Limite de temps de SCIP, en secondes, pour chaque résolution MILP.
    gap_tolerance : float, optional
        Gap relatif d'optimalité (SCIP et critère d'arrêt de l'OA).
    verbose : bool, optional
        Si ``False``, masque la sortie de SCIP.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        n_weeks=12,
        grp_ref=150,  # GRP de référence (budget total)
        beta_base=0.15,
        format_coeff=1.0,
        target_memo=0.45,
        penalty_exp=2.0,
        G_min_frac=0.05,  # fraction min du budget si semaine active
        G_max_frac=0.40,  # fraction max du budget par semaine
        time_limit=120,  # secondes
        gap_tolerance=1e-3,  # gap relatif d'optimalité
        verbose=True,
    ):
        self.n_weeks = n_weeks
        self.grp_ref = grp_ref
        self.G_total = grp_ref * n_weeks  # budget GRP total
        self.beta = min(beta_base * format_coeff, 0.999)
        self.target_memo = target_memo
        self.penalty_exp = penalty_exp
        self.G_min = G_min_frac * self.G_total
        self.G_max = G_max_frac * self.G_total
        self.time_limit = time_limit
        self.gap_tolerance = gap_tolerance
        self.verbose = verbose
        self.weeks = np.arange(1, n_weeks + 1)

        # Poids temporels pour la fonction objectif
        self.time_weights = (self.weeks / n_weeks) ** penalty_exp

        self.model = None
        self.g_vars = None  # variables GRP
        self.z_vars = None  # variables binaires

        # Compteur de coupes OA générées
        self.n_cuts = 0
        self.oa_history = []  # (iter, memo_val, gap)

    # ── Gradient numérique de memo_finale par rapport à g ──────

    def _memo_and_grad(self, g_vec, eps=1.0):
        """
        Retourne (memo_finale, gradient numérique ∂memo_finale/∂g_w).

        Utilise des différences finies centrées (le point ``g_w - eps`` est
        tronqué à 0).

        Parameters
        ----------
        g_vec : numpy.ndarray
            GRP absolus alloués à chaque semaine.
        eps : float, optional
            Pas des différences finies, en GRP.

        Returns
        -------
        final_memo : float
            Mémorisation à la dernière semaine.
        grad : numpy.ndarray
            Gradient numérique de la mémorisation finale par rapport à chaque ``g_w``.
        """
        # On travaille en GRP absolus, la mémo dépend de gamma
        # Reformulation : on passe g directement au modèle en posant
        # contacts_w = g_w / 100 (sans renormaliser, budget fixé)
        memo = self._eval_memo_absolute(g_vec)
        final_memo = memo[-1]

        grad = np.zeros(self.n_weeks)
        for w in range(self.n_weeks):
            g_plus = g_vec.copy()
            g_plus[w] += eps
            g_minus = g_vec.copy()
            g_minus[w] -= eps
            g_minus[w] = max(g_minus[w], 0.0)
            memo_plus = self._eval_memo_absolute(g_plus)[-1]
            memo_minus = self._eval_memo_absolute(g_minus)[-1]
            grad[w] = (memo_plus - memo_minus) / (2 * eps)

        return final_memo, grad

    def _eval_memo_absolute(self, g_vec):
        """
        Évalue Morgensztern en passant les GRP absolus directement
        (contacts_w = g_w / 100, sans renormalisation).
        Cela correspond au modèle réel : chaque semaine reçoit g_w GRP.

        Parameters
        ----------
        g_vec : numpy.ndarray
            GRP absolus alloués à chaque semaine.

        Returns
        -------
        numpy.ndarray
            Mémorisation à chaque semaine.
        """
        return morgensztern(g_vec, grp_ref=1.0, beta_base=self.beta)

    # ── Construction du modèle SCIP ─────────────────────────────

    def build_model(self):
        """
        Construit le modèle MILP SCIP initial (sans contrainte de mémorisation).

        Crée les variables continues ``g_w`` et binaires ``z_w``, les contraintes
        Big-M (C1, C2), de budget (C3) et « au moins une semaine active », ainsi
        que l'objectif linéaire pondéré par ``time_weights``. Le modèle et ses
        variables sont stockés dans ``self.model``, ``self.g_vars`` et ``self.z_vars``.
        """
        m = Model("Morgensztern_MINLP")

        if not self.verbose:
            m.hideOutput()

        m.setParam("limits/time", self.time_limit)
        m.setParam("limits/gap", self.gap_tolerance)
        m.setParam("numerics/feastol", 1e-6)

        # ── Variables ──
        g = [
            m.addVar(f"g_{w}", lb=0.0, ub=self.G_max, vtype="C")
            for w in range(self.n_weeks)
        ]
        z = [m.addVar(f"z_{w}", vtype="B") for w in range(self.n_weeks)]

        # ── Contraintes linéaires ──

        # C1 : Big-M upper  →  g_w ≤ G_max × z_w
        for w in range(self.n_weeks):
            m.addCons(g[w] <= self.G_max * z[w], name=f"bigM_up_{w}")

        # C2 : Big-M lower  →  g_w ≥ G_min × z_w
        for w in range(self.n_weeks):
            m.addCons(g[w] >= self.G_min * z[w], name=f"bigM_lo_{w}")

        # C3 : Budget total  →  Σ g_w = G_total
        m.addCons(quicksum(g) == self.G_total, name="budget")

        # C4 : Au moins 1 semaine active
        m.addCons(quicksum(z) >= 1, name="at_least_one")

        # ── Objectif linéaire ──
        # min  Σ_w  time_weight_w × g_w
        obj = quicksum(self.time_weights[w] * g[w] for w in range(self.n_weeks))
        m.setObjective(obj, "minimize")

        self.model = m
        self.g_vars = g
        self.z_vars = z

    # ── Outer Approximation : génération de coupes ─────────────

    def outer_approximation_solve(  # pylint: disable=too-many-locals,too-many-statements
        self, max_oa_iter=50
    ):
        """
        Boucle d'Outer Approximation (OA) :

        1. Résoudre la relaxation MILP courante (sans contrainte memo)
        2. Évaluer memo_finale au point g* entier
        3. Si memo_finale ≥ target → faisable, mettre à jour le meilleur
        4. Sinon → générer une coupe linéaire (plan tangent) et ajouter
        5. Répéter jusqu'à convergence ou max_oa_iter

        La coupe générée à l'itération k est :
            memo(g^k) + ∇memo(g^k) · (g - g^k) ≥ target
        soit :
            ∇memo(g^k) · g ≥ target - memo(g^k) + ∇memo(g^k) · g^k

        Lorsqu'une solution faisable est trouvée, une coupe sur l'objectif
        (``objectif ≤ best_obj - 1e-5``) est ajoutée pour forcer l'exploration ;
        la boucle s'arrête si le gap avec la borne duale SCIP passe sous
        ``gap_tolerance``. L'historique est ajouté à ``self.oa_history``.

        Parameters
        ----------
        max_oa_iter : int, optional
            Nombre maximal d'itérations d'outer approximation.

        Returns
        -------
        best_g : numpy.ndarray or None
            Meilleure allocation GRP faisable trouvée, ou ``None`` si aucune.
        best_memo : numpy.ndarray or None
            Mémorisation hebdomadaire associée à ``best_g``, ou ``None`` si aucune.
        """
        self.build_model()
        m = self.model
        g = self.g_vars

        best_obj = np.inf
        best_g = None
        best_memo = None
        feasible = False

        print(f"\n{'═' * 65}")
        print(f"  Outer Approximation MINLP — {self.n_weeks} semaines")
        print(
            f"  Budget : {self.G_total:.0f} GRP  |  "
            f"Cible mémo : {self.target_memo * 100:.0f}%"
        )
        print(f"  G_min/sem : {self.G_min:.0f}  |  G_max/sem : {self.G_max:.0f}")
        print(f"{'─' * 65}")
        print(
            f"  {'OA iter':>8}  {'Obj MILP':>10}  "
            f"{'Mémo finale':>12}  {'Coupes':>7}  {'Statut':>10}"
        )
        print(f"  {'─' * 8}  {'─' * 10}  {'─' * 12}  {'─' * 7}  {'─' * 10}")

        t0 = time.time()

        for oa_iter in range(1, max_oa_iter + 1):
            # ── Résoudre la MILP relaxée courante ──
            m.optimize()
            status = m.getStatus()

            if status in ("infeasible", "inforunbd"):
                print(f"  {'MILP infaisable':>50}")
                break

            if status == "timelimit" and m.getNSols() == 0:
                print(f"  {'Time limit sans solution':>50}")
                break

            # Récupérer la solution entière
            g_val = np.array([m.getVal(g[w]) for w in range(self.n_weeks)])
            obj_val = m.getObjVal()

            # ── Évaluer la contrainte non-linéaire ──
            memo_val, grad = self._memo_and_grad(g_val)
            final_memo = memo_val

            elapsed = time.time() - t0
            feasible_iter = final_memo >= self.target_memo - 1e-4

            print(
                f"  {oa_iter:>8}  {obj_val:>10.4f}  "
                f"{final_memo * 100:>11.1f}%  {self.n_cuts:>7}  "
                f"{'✓ OK' if feasible_iter else '✗ coupe':>10}"
                f"  [{elapsed:.1f}s]"
            )

            self.oa_history.append(
                {
                    "iter": oa_iter,
                    "obj": obj_val,
                    "memo": final_memo,
                    "n_cuts": self.n_cuts,
                    "feasible": feasible_iter,
                }
            )

            # ── Solution faisable → mise à jour du meilleur ──
            if feasible_iter:
                if obj_val < best_obj:
                    best_obj = obj_val
                    best_g = g_val.copy()
                    best_memo = self._eval_memo_absolute(g_val)
                    feasible = True

                # Convergence : si la MILP ne peut plus améliorer
                # (gap entre borne inférieure MILP et meilleur faisable)
                milp_lb = m.getDualbound()
                gap = (best_obj - milp_lb) / (abs(best_obj) + 1e-10)
                if gap < self.gap_tolerance:
                    print(f"\n  Convergence OA atteinte (gap={gap:.2e})")
                    break

                # Ajouter une coupe d'amélioration (objectif)
                # pour forcer SCIP à explorer d'autres régions
                m.addCons(
                    quicksum(self.time_weights[w] * g[w] for w in range(self.n_weeks))
                    <= best_obj - 1e-5,
                    name=f"obj_cut_{oa_iter}",
                )

            else:
                # ── Générer la coupe de faisabilité (OA cut) ──
                # memo(g^k) + grad · (g - g^k) ≥ target
                # ↔  grad · g ≥ target - memo(g^k) + grad · g^k
                rhs = self.target_memo - final_memo + float(np.dot(grad, g_val))

                m.addCons(
                    quicksum(float(grad[w]) * g[w] for w in range(self.n_weeks)) >= rhs,
                    name=f"oa_cut_{oa_iter}",
                )
                self.n_cuts += 1

        print(f"{'═' * 65}\n")

        if not feasible:
            print("⚠ Aucune solution faisable trouvée.")
            print("  → Essayez d'augmenter grp_ref, réduire target_memo,")
            print("    ou augmenter max_oa_iter / time_limit.")
            return None, None

        return best_g, best_memo


# ─────────────────────────────────────────────────────────────────
# Alternative : Branch-and-Bound sur masques binaires (exact, sans SCIP)
# Pour n_weeks ≤ 20, énumération intelligente avec élagage
# ─────────────────────────────────────────────────────────────────


def branch_and_bound_exact(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    n_weeks=12,
    grp_ref=150,
    beta_base=0.15,
    format_coeff=1.0,
    target_memo=0.45,
    penalty_exp=2.0,
    G_min_frac=0.05,
    G_max_frac=0.40,
    verbose=True,
):
    """
    Branch-and-Bound exact sur les 2^n_weeks masques binaires.

    Pour chaque masque z fixé (structure ON/OFF) :
      → Résoudre le sous-problème continu (NLP) :
            min  Σ time_w × g_w
            s.t. memo_finale(g) ≥ target
                 Σ g_w = G_total
                 G_min ≤ g_w ≤ G_max  pour w actif
                 g_w = 0               pour w inactif
      → Ce NLP est résolu par scipy.optimize.minimize (SLSQP)

    Élagage :
      - Borne supérieure sur memo : si même en allouant G_max sur toutes
        les semaines actives la cible n'est pas atteinte → élaguer
      - Borne inférieure sur objectif : si déjà ≥ best_obj → élaguer

    Parameters
    ----------
    n_weeks : int, optional
        Nombre de semaines de la campagne.
    grp_ref : float, optional
        GRP de référence par semaine ; le budget total vaut ``grp_ref * n_weeks``.
    beta_base : float, optional
        Taux de mémorisation de base du modèle de Morgensztern.
    format_coeff : float, optional
        Coefficient multiplicatif du format (``beta = min(beta_base * format_coeff, 0.999)``).
    target_memo : float, optional
        Mémorisation finale minimale à atteindre (entre 0 et 1).
    penalty_exp : float, optional
        Exposant des poids temporels ``(w / n_weeks) ** penalty_exp`` de l'objectif.
    G_min_frac : float, optional
        Fraction minimale du budget total allouée à une semaine active.
    G_max_frac : float, optional
        Fraction maximale du budget total allouée à une semaine.
    verbose : bool, optional
        Si ``True``, affiche la progression et un résumé dans la console.

    Returns
    -------
    best_g : numpy.ndarray or None
        Meilleure allocation GRP trouvée, ou ``None`` si aucun masque n'est faisable.
    best_memo : numpy.ndarray or None
        Mémorisation hebdomadaire associée à ``best_g``, ou ``None``.
    """

    beta = min(beta_base * format_coeff, 0.999)
    G_total = grp_ref * n_weeks
    G_min = G_min_frac * G_total
    G_max = G_max_frac * G_total
    weeks = np.arange(1, n_weeks + 1)
    tw = (weeks / n_weeks) ** penalty_exp

    def eval_memo(g_vec):
        """
        Évaluation Morgensztern en GRP absolus.

        Parameters
        ----------
        g_vec : numpy.ndarray
            GRP absolus alloués à chaque semaine.

        Returns
        -------
        numpy.ndarray
            Mémorisation à chaque semaine.
        """
        return morgensztern(g_vec, grp_ref=1.0, beta_base=beta)

    def solve_nlp(active_mask):
        """
        Sous-problème NLP pour un masque binaire fixé.

        Parameters
        ----------
        active_mask : numpy.ndarray
            Masque booléen des semaines actives.

        Returns
        -------
        g_full : numpy.ndarray or None
            Allocation GRP optimale (nulle sur les semaines inactives), ou ``None``
            si le masque est vide, si SLSQP échoue ou si la cible n'est pas atteinte.
        cost : float
            Valeur de l'objectif pondéré, ``inf`` en cas d'échec.
        """
        active = np.where(active_mask)[0]
        k = len(active)
        if k == 0:
            return None, np.inf

        # Initialisation : répartition uniforme sur actives
        g0 = np.zeros(n_weeks)
        g0[active] = G_total / k

        def obj(g_active):
            """
            Objectif pondéré pour les GRP des semaines actives.

            Parameters
            ----------
            g_active : numpy.ndarray
                GRP des semaines actives.

            Returns
            -------
            float
                ``Σ time_w × g_w``.
            """
            g = np.zeros(n_weeks)
            g[active] = g_active
            return float(np.dot(tw, g))

        def memo_margin(g_active):
            """
            Marge de la contrainte de mémorisation finale.

            Parameters
            ----------
            g_active : numpy.ndarray
                GRP des semaines actives.

            Returns
            -------
            float
                Mémorisation finale moins la cible (≥ 0 si la contrainte est respectée).
            """
            # SLSQP "ineq" : fun(x) >= 0  ⇔  memo finale >= cible
            g = np.zeros(n_weeks)
            g[active] = g_active
            return eval_memo(g)[-1] - target_memo

        bounds = Bounds(lb=np.full(k, G_min), ub=np.full(k, G_max))
        constraints = [
            {"type": "eq", "fun": lambda x: x.sum() - G_total},
            {"type": "ineq", "fun": memo_margin},
        ]

        res = minimize(
            obj,
            g0[active],
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-8},
        )

        if not res.success:
            return None, np.inf

        g_full = np.zeros(n_weeks)
        g_full[active] = res.x
        memo = eval_memo(g_full)

        if memo[-1] < target_memo - 1e-4:
            return None, np.inf

        cost = float(np.dot(tw, g_full))
        return g_full, cost

    # ── Élagage : borne supérieure de memo pour un masque ──
    def memo_upper_bound(active_mask):
        """
        Borne optimiste : allouer G_max sur les semaines actives
        les plus précoces (meilleur cas possible).

        Parameters
        ----------
        active_mask : numpy.ndarray
            Masque booléen des semaines actives.

        Returns
        -------
        float
            Mémorisation finale de l'allocation optimiste.
        """
        active = np.where(active_mask)[0]
        g_optimistic = np.zeros(n_weeks)
        remaining = G_total
        for w in active:
            alloc = min(G_max, remaining)
            g_optimistic[w] = alloc
            remaining -= alloc
            if remaining <= 0:
                break
        return eval_memo(g_optimistic)[-1]

    # ── Énumération par B&B (ordre BFS sur nombre de semaines actives) ──
    best_g = None
    best_cost = np.inf
    best_memo = None
    n_explored = 0
    n_pruned = 0

    # Tri des masques par nombre de semaines actives croissant
    # (solution parcimonieuse en premier)
    total_masks = 2**n_weeks

    if verbose:
        print(f"\n{'═' * 60}")
        print(f"  Branch-and-Bound exact — {n_weeks} semaines")
        print(f"  Masques à explorer : {total_masks:,}")
        print(f"{'─' * 60}")

    t0 = time.time()

    for mask_int in range(1, total_masks):  # 0 = aucune active → skip
        active_mask = np.array(
            [(mask_int >> w) & 1 for w in range(n_weeks)], dtype=bool
        )

        # Élagage 1 : borne supérieure de memo insuffisante
        ub_memo = memo_upper_bound(active_mask)
        if ub_memo < target_memo - 1e-4:
            n_pruned += 1
            continue

        # Élagage 2 : borne inférieure sur l'objectif
        # (si même en mettant tout sur S1, l'obj est déjà ≥ best)
        lb_obj = tw[np.where(active_mask)[0]].min() * G_total
        if lb_obj >= best_cost:
            n_pruned += 1
            continue

        # Résoudre le NLP
        g_sol, cost_sol = solve_nlp(active_mask)
        n_explored += 1

        if cost_sol < best_cost:
            best_cost = cost_sol
            best_g = g_sol
            best_memo = eval_memo(g_sol)
            if verbose:
                elapsed = time.time() - t0
                n_on = active_mask.sum()
                print(
                    f"  ★ Nouveau meilleur  coût={best_cost:.4f}  "
                    f"memo={best_memo[-1] * 100:.1f}%  "
                    f"actives={n_on}  [{elapsed:.1f}s]"
                )

    elapsed = time.time() - t0
    if verbose:
        print(f"{'─' * 60}")
        print(f"  Masques explorés : {n_explored:,}  |  Élagués : {n_pruned:,}")
        print(f"  Temps total : {elapsed:.1f}s")
        print(f"{'═' * 60}\n")

    return best_g, best_memo


# ─────────────────────────────────────────────────────────────────
# Visualisation unifiée
# ─────────────────────────────────────────────────────────────────


def plot_result(  # pylint: disable=too-many-locals,too-many-statements
    g_opt,
    memo_opt,
    params,
    oa_history=None,
    title="MINLP — Optimisation GRP",
):
    """
    Trace et résume une allocation GRP optimisée.

    Affiche la mémorisation hebdomadaire comparée à une répartition uniforme,
    les GRP par semaine et, si fourni, l'historique de convergence de l'outer
    approximation ; imprime ensuite un tableau récapitulatif dans la console.

    Parameters
    ----------
    g_opt : numpy.ndarray
        GRP absolus alloués à chaque semaine.
    memo_opt : numpy.ndarray
        Mémorisation hebdomadaire associée à ``g_opt``.
    params : dict
        Paramètres du problème ; utilise les clés ``n_weeks``, ``grp_ref``,
        ``target_memo``, ``beta_base`` et ``format_coeff``.
    oa_history : list of dict, optional
        Historique d'OA (clés ``iter``, ``memo``, ``obj``, ``feasible``), tel
        que :attr:`MorgenszternMINLP.oa_history`.
    title : str, optional
        Titre de la figure.
    """
    n_weeks = params["n_weeks"]
    grp_ref = params["grp_ref"]
    G_total = grp_ref * n_weeks
    target_memo = params["target_memo"]
    weeks = np.arange(1, n_weeks + 1)

    gamma_uni = np.ones(n_weeks) / n_weeks
    memo_uni = morgensztern(
        gamma_uni, grp_ref, params["beta_base"], params["format_coeff"]
    )

    has_oa = oa_history is not None and len(oa_history) > 0
    n_rows = 3 if has_oa else 2
    fig = plt.figure(figsize=(13, 4.5 * n_rows))
    gs = gridspec.GridSpec(n_rows, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax_memo = fig.add_subplot(gs[0, :])
    ax_grp = fig.add_subplot(gs[1, :])

    fig.suptitle(title, fontsize=13, fontweight="bold")

    # ── Mémorisation ──
    ax_memo.plot(
        weeks,
        memo_uni * 100,
        "o--",
        color="#bbb",
        lw=1.5,
        ms=4,
        label="Uniforme (référence)",
    )
    ax_memo.plot(
        weeks,
        memo_opt * 100,
        "o-",
        color="#3266ad",
        lw=2.5,
        ms=5,
        label="MINLP optimisé",
    )
    ax_memo.axhline(
        target_memo * 100,
        color="#D85A30",
        lw=1.2,
        ls=":",
        label=f"Cible {target_memo * 100:.0f}%",
    )
    ax_memo.fill_between(
        weeks,
        memo_opt * 100,
        target_memo * 100,
        where=memo_opt >= target_memo,
        alpha=0.12,
        color="#3266ad",
    )

    above = np.where(memo_opt >= target_memo)[0]
    if len(above):
        w0 = above[0]
        ax_memo.annotate(
            f"Cible atteinte S{w0 + 1}\n({memo_opt[w0] * 100:.1f}%)",
            xy=(weeks[w0], memo_opt[w0] * 100),
            xytext=(weeks[w0] + 0.6, memo_opt[w0] * 100 - 7),
            fontsize=8.5,
            color="#3266ad",
            arrowprops={"arrowstyle": "->", "color": "#3266ad", "lw": 1},
        )

    ax_memo.set_ylabel("Mémorisation (%)")
    ax_memo.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax_memo.set_ylim(0, min(100, memo_opt.max() * 100 + 10))
    ax_memo.legend(fontsize=9, ncol=3)
    ax_memo.grid(axis="y", alpha=0.2)
    ax_memo.set_xticks(weeks)
    ax_memo.set_xticklabels([f"S{w}" for w in weeks], fontsize=8)

    # ── GRP ──
    bw = 0.35
    bars = ax_grp.bar(
        weeks - bw / 2,
        g_opt,
        width=bw,
        color="#3266ad",
        alpha=0.85,
        label="MINLP optimisé",
    )
    ax_grp.bar(
        weeks + bw / 2,
        gamma_uni * G_total,
        width=bw,
        color="#bbb",
        alpha=0.5,
        label="Uniforme",
    )
    for rect, gv in zip(bars, g_opt):
        if gv > 1:
            ax_grp.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 1,
                f"{gv:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#3266ad",
            )
    ax_grp.set_ylabel("GRP / semaine")
    ax_grp.set_xlabel("Semaine")
    ax_grp.set_xticks(weeks)
    ax_grp.set_xticklabels([f"S{w}" for w in weeks], fontsize=8)
    ax_grp.legend(fontsize=9)
    ax_grp.grid(axis="y", alpha=0.2)

    # ── Historique OA (si disponible) ──
    if has_oa:
        ax_memo_oa = fig.add_subplot(gs[2, 0])
        ax_obj_oa = fig.add_subplot(gs[2, 1])

        iters = [h["iter"] for h in oa_history]
        memos = [h["memo"] * 100 for h in oa_history]
        objs = [h["obj"] for h in oa_history]
        colors = ["#1D9E75" if h["feasible"] else "#D85A30" for h in oa_history]

        ax_memo_oa.scatter(iters, memos, c=colors, s=50, zorder=3)
        ax_memo_oa.axhline(
            target_memo * 100,
            color="#D85A30",
            ls=":",
            lw=1.2,
            label=f"Cible {target_memo * 100:.0f}%",
        )
        ax_memo_oa.set_xlabel("Itération OA")
        ax_memo_oa.set_ylabel("Mémo finale (%)")
        ax_memo_oa.set_title("Convergence OA — mémorisation", fontsize=10)
        ax_memo_oa.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:.0f}%")
        )
        ax_memo_oa.legend(fontsize=8)
        ax_memo_oa.grid(alpha=0.2)

        ax_obj_oa.plot(iters, objs, "o-", color="#3266ad", lw=1.5, ms=5)
        ax_obj_oa.set_xlabel("Itération OA")
        ax_obj_oa.set_ylabel("Objectif MILP")
        ax_obj_oa.set_title("Convergence OA — objectif", fontsize=10)
        ax_obj_oa.grid(alpha=0.2)

    plt.show()

    # ── Résumé console ──
    n_active = int((g_opt > 1).sum())
    print(f"\n{'═' * 55}")
    print(f"  Semaines actives : {n_active} / {n_weeks}")
    print(f"  Mémo finale      : {memo_opt[-1] * 100:.1f}%")
    print(
        f"  Mémo max         : {memo_opt.max() * 100:.1f}%  (S{memo_opt.argmax() + 1})"
    )
    if len(above):
        print(f"  Cible atteinte   : S{above[0] + 1}")
    print(f"{'─' * 55}")
    print(f"  {'Sem':>4}  {'GRP':>7}  {'γ (%)':>7}  {'Mémo':>7}  Statut")
    for w in range(n_weeks):
        gv = g_opt[w]
        m = memo_opt[w] * 100
        st = "■ ON " if gv > 1 else "  OFF"
        tg = " ✓" if memo_opt[w] >= target_memo else ""
        print(
            f"  S{w + 1:02d}  {gv:>7.1f}  {gv / G_total * 100:>6.1f}%"
            f"  {m:>6.1f}%  {st}{tg}"
        )
    print(f"{'═' * 55}\n")


# ─────────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────────


def main():
    """Exemple : optimise une campagne de 12 semaines et trace le résultat."""
    params = {
        "n_weeks": 12,
        "grp_ref": 150,
        "beta_base": 0.15,
        "format_coeff": 1.0,
        "target_memo": 0.45,
        "penalty_exp": 2.0,
        "G_min_frac": 0.05,
        "G_max_frac": 0.40,
    }

    # ── Choix de la méthode ──────────────────────────────────────
    method = "OA"  # "OA" (SCIP) | "BB" (Branch-and-Bound exact)

    if method == "OA":
        solver = MorgenszternMINLP(
            **params,
            time_limit=120,
            gap_tolerance=1e-3,
            verbose=True,
        )
        g_opt, memo_opt = solver.outer_approximation_solve(max_oa_iter=40)

        if g_opt is not None:
            plot_result(
                g_opt,
                memo_opt,
                params,
                oa_history=solver.oa_history,
                title="MINLP (Outer Approximation + SCIP)",
            )

    elif method == "BB":
        # Branch-and-Bound exact — sans dépendance externe
        # Recommandé pour n_weeks ≤ 16
        g_opt, memo_opt = branch_and_bound_exact(**params, verbose=True)

        if g_opt is not None:
            plot_result(g_opt, memo_opt, params, title="MINLP (Branch-and-Bound exact)")


if __name__ == "__main__":
    main()
