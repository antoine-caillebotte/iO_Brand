"""
Problème d'optimisation en nombres entiers mixtes (MINLP) avec Pyomo
====================================================================

Formulation :
    max  ∫₀ᴺ m(γ) dt   ≈   ∑ₜ m(γ) · Δt   (méthode des trapèzes)

Sous contraintes :
    C1  wᵢ ∈ {0, 1}                          ∀ i
    C2  0 ≤ γᵢ ≤ wᵢ                          ∀ i
    C3  ∑ᵢ γᵢ ≤ 1
    C4  m_obj ≤ m(γ) ≤ m_obj + ε          ∀ t ∈ [0, N]   (désactivée)

Solveur : Bonmin (MINLP) ou Ipopt (relaxation continue NLP).

Migré depuis ``work_memodememo_optim/minlp.py``.

.. warning::
    En l'état, :func:`build_model` échoue : :func:`memodememo.utils.morgensztern.morgensztern`
    contient des branchements (``if gamma > 0``) qui ne peuvent pas être évalués
    sur des variables Pyomo (``PyomoException``). Pour que ce modèle fonctionne, il
    faut exprimer m(γ) autrement, par exemple via les variables binaires ``w`` ou
    un ``ExternalGreyBoxModel`` (PyNumero / idaes-pse).
"""

import pyomo.environ as pyo

from memodememo.utils.support import Context


def build_model(context: Context, n: int | None = None) -> pyo.ConcreteModel:
    """Construit le modèle Pyomo MINLP.

    Parameters
    ----------
    context : Context
        Contexte de campagne (budget GRP, beta, format, objectif de mémorisation).
    n : int, optional
        Nombre de semaines ; par défaut ``context.total_periode``.

    Returns
    -------
    pyo.ConcreteModel
        Le modèle, prêt à être passé à :func:`solve_model`.
    """
    n = context.total_periode if n is None else n

    model = pyo.ConcreteModel(name="MINLP_m_gamma")

    # --- Ensembles ---
    model.N = pyo.Set(initialize=range(n), doc="Semaines")

    # --- Paramètres ---
    model.m_obj = pyo.Param(initialize=context.memorization_objective)
    model.eps = pyo.Param(initialize=context.tolerance)

    # --- Variables de décision ---
    model.w = pyo.Var(model.N, within=pyo.Binary, doc="Semaine i active")
    model.gamma = pyo.Var(
        model.N,
        within=pyo.NonNegativeReals,
        bounds=(0.0, 1.0),
        doc="Part du budget GRP allouée à la semaine i",
    )

    # --- Expressions intermédiaires : m(γ) ---
    memo = context.morgensztern([model.gamma[i] for i in model.N])
    model.m = pyo.Expression(model.N, rule=lambda _, i: memo[i])

    # --- Objectif : maximiser ∫ m dt (trapèzes, Δt = 1) ---
    model.obj = pyo.Objective(
        expr=sum((model.m[i] + model.m[i + 1]) / 2 for i in range(n - 1)),
        sense=pyo.maximize,
    )

    # --- C2 : 0 ≤ γᵢ ≤ wᵢ ---
    model.c2 = pyo.Constraint(model.N, rule=lambda m, i: m.gamma[i] <= m.w[i])

    # --- C3 : ∑ᵢ γᵢ ≤ 1 ---
    model.c3 = pyo.Constraint(expr=sum(model.gamma[i] for i in model.N) <= 1.0)

    # --- C4 : m_obj ≤ m(γ) ≤ m_obj + ε   ∀ t  (désactivée dans la version d'origine) ---
    # model.c4_lower = pyo.Constraint(model.N, rule=lambda m, t: m.m_obj <= m.m[t])
    # model.c4_upper = pyo.Constraint(model.N, rule=lambda m, t: m.m[t] <= m.m_obj + m.eps)

    return model


def solve_model(model: pyo.ConcreteModel, solver_name: str = "bonmin"):
    """Résout le modèle avec Bonmin (MINLP) ou Ipopt (relaxation NLP).

    Les solveurs s'installent avec ``idaes get-extensions`` (idaes-pse)
    ou ``conda install -c conda-forge coinbonmin``.

    Parameters
    ----------
    model : pyo.ConcreteModel
        Modèle construit par :func:`build_model`.
    solver_name : str, default "bonmin"
        Nom du solveur Pyomo.

    Returns
    -------
    SolverResults
        Résultats renvoyés par le solveur.

    Raises
    ------
    RuntimeError
        Si le solveur n'est pas disponible.
    """
    solver = pyo.SolverFactory(solver_name)

    if not solver.available(exception_flag=False):
        raise RuntimeError(
            f"Solveur '{solver_name}' non disponible. "
            "Installe-le via : conda install -c conda-forge coinbonmin "
            "ou via idaes-pse."
        )

    results = solver.solve(model, tee=True)  # tee=True : affiche les logs

    status = results.solver.termination_condition
    print(f"\n=== Statut solveur : {status} ===")

    if status == pyo.TerminationCondition.optimal:
        print_solution(model)
    else:
        print(
            "⚠️  Solution non optimale — vérifier les contraintes ou l'initialisation."
        )

    return results


def print_solution(model: pyo.ConcreteModel) -> None:
    """Affiche les valeurs optimales des variables.

    Parameters
    ----------
    model : pyo.ConcreteModel
        Modèle résolu.
    """
    print("\n--- Variables de décision ---")
    for i in model.N:
        print(
            f"  w[{i}] = {pyo.value(model.w[i]):.0f}   "
            f"γ[{i}] = {pyo.value(model.gamma[i]):.6f}"
        )

    print(f"\n  ∑ γᵢ  = {sum(pyo.value(model.gamma[i]) for i in model.N):.6f}")
    print(f"  Objectif (∫ m dt) = {pyo.value(model.obj):.6f}")

    print("\n--- Valeurs de m(γ) ---")
    m_obj, eps = pyo.value(model.m_obj), pyo.value(model.eps)
    for t in model.N:
        val = pyo.value(model.m[t])
        ok = "✓" if m_obj <= val <= m_obj + eps else "✗"
        print(f"  t={t:2d}  m={val:8.4f}  {ok}")


if __name__ == "__main__":
    minlp_model = build_model(Context())
    minlp_model.pprint()
    # Remplace "bonmin" par "ipopt" pour une relaxation continue
    solve_model(minlp_model, solver_name="bonmin")
