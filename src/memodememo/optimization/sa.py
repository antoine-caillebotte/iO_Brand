# pylint: disable=too-many-lines
"""Optimisation de la répartition GRP par recuit simulé (simulated annealing).

Migré depuis ``work_memodememo_optim/SA.py`` : la copie locale du modèle de
Morgensztern est remplacée par :func:`memodememo.utils.morgensztern.morgensztern_from_beta`.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import gridspec

from memodememo.utils.morgensztern import morgensztern_from_beta as morgensztern
from memodememo.utils.support import Context

# ─────────────────────────────────────────────────────────────────
# État de la solution : vecteur binaire + amplitudes
# ─────────────────────────────────────────────────────────────────


@dataclass
class SAState:
    """État continu du recuit : masque d'activité et amplitudes relatives.

    Attributes
    ----------
    z : np.ndarray
        Masque binaire (n_weeks,) — 1 = semaine active, 0 = pause.
    alpha : np.ndarray
        Amplitudes relatives (n_weeks,) sur les semaines actives :
        ``gamma_w = alpha_w / sum(alpha[z])`` pour ``z_w = 1``, sinon 0.
    """

    z: np.ndarray
    alpha: np.ndarray

    def to_gamma(self):
        """Convertit l'état en parts de budget GRP par semaine.

        Returns
        -------
        np.ndarray
            Vecteur (n_weeks,) des parts ``gamma`` : amplitudes des semaines actives
            normalisées à une somme de 1, zéro ailleurs (tout à zéro si la somme
            des amplitudes actives est quasi nulle).
        """
        gamma = np.zeros(len(self.z))
        active = self.z.astype(bool)
        s = self.alpha[active].sum()
        if s > 1e-12:
            gamma[active] = self.alpha[active] / s
        return gamma

    def copy(self):
        """Copie profonde de l'état.

        Returns
        -------
        SAState
            Nouvel état dont ``z`` et ``alpha`` sont des copies indépendantes.
        """
        return SAState(self.z.copy(), self.alpha.copy())

    @property
    def n_active(self):
        """Nombre de semaines actives.

        Returns
        -------
        int
            Somme du masque ``z``.
        """
        return int(self.z.sum())


# ─────────────────────────────────────────────────────────────────
# Fonction objectif
# ─────────────────────────────────────────────────────────────────


def cost(  # pylint: disable=too-many-positional-arguments
    state: SAState,
    grp_ref: float,
    beta_base: float,
    format_coeff: float,
    target_memo: float,
    penalty_exp: float,
    lambda_time: float,
    lambda_under: float,
    lambda_speed: float,
    n_weeks: int,
):
    """Fonction objectif du recuit continu.

    Somme de trois pénalités calculées sur la courbe de mémorisation de Morgensztern :
    un terme temporel pénalisant les GRP tardifs, un terme quadratique si la
    mémorisation finale est sous la cible, et un terme de vitesse dépendant de la
    première semaine où la cible est atteinte.

    Parameters
    ----------
    state : SAState
        Solution évaluée.
    grp_ref : float
        Budget GRP total de référence.
    beta_base : float
        Taux d'oubli de base du modèle de Morgensztern.
    format_coeff : float
        Coefficient de format du modèle de Morgensztern.
    target_memo : float
        Mémorisation cible (fraction entre 0 et 1).
    penalty_exp : float
        Exposant appliqué aux poids temporels ``(w / n_weeks)``.
    lambda_time : float
        Poids de la pénalité temporelle.
    lambda_under : float
        Poids de la pénalité de mémorisation finale sous la cible.
    lambda_speed : float
        Poids de la pénalité de vitesse (pénalité maximale si la cible n'est
        jamais atteinte).
    n_weeks : int
        Nombre de semaines de la campagne.

    Returns
    -------
    float
        Coût total (plus petit = meilleur).
    """
    gamma = state.to_gamma()
    memo = morgensztern(gamma, grp_ref, beta_base, format_coeff)
    weeks = np.arange(1, n_weeks + 1)

    # 1) Pénalité temporelle : poids croissants sur les GRP tardifs
    time_weights = (weeks / n_weeks) ** penalty_exp
    cost_time = lambda_time * np.dot(gamma, time_weights)

    # 2) Pénalité si mémo finale < cible
    final_memo = memo[-1]
    cost_under = lambda_under * max(0.0, target_memo - final_memo) ** 2

    # 3) Pénalité de vitesse : pénalise la semaine d'atteinte de la cible
    above = np.where(memo >= target_memo)[0]
    if len(above) == 0:
        cost_speed = lambda_speed * 1.0  # jamais atteint → pénalité max
    else:
        first_week = above[0] + 1
        cost_speed = lambda_speed * (first_week / n_weeks) ** penalty_exp

    return cost_time + cost_under + cost_speed


# ─────────────────────────────────────────────────────────────────
# Voisinage discret — mutations élémentaires
# ─────────────────────────────────────────────────────────────────


def mutate(  # pylint: disable=too-many-return-statements,too-many-branches
    state: SAState, rng: np.random.Generator, sigma_alpha: float = 0.15
):
    """
    Six types de mutations, tirées uniformément.

    M1 — FLIP ON→OFF  : désactive une semaine active (si ≥ 2 actives)
    M2 — FLIP OFF→ON  : active une semaine en pause
    M3 — SWAP         : échange l'état de deux semaines (une active, une inactive)
    M4 — SHIFT        : déplace une semaine active vers une semaine adjacente inactive
    M5 — PERTURB AMP  : perturbe l'amplitude d'une semaine active (gaussien tronqué)
    M6 — TRANSFER     : transfère une fraction d'amplitude d'une semaine active à une autre

    Si la mutation tirée est inapplicable, une nouvelle mutation est tirée
    récursivement à partir de l'état d'origine.

    Parameters
    ----------
    state : SAState
        État de départ (non modifié).
    rng : np.random.Generator
        Générateur aléatoire.
    sigma_alpha : float, optional
        Écart-type relatif des perturbations gaussiennes d'amplitude (M2, M5).

    Returns
    -------
    SAState
        Nouvel état voisin.
    """
    s = state.copy()
    n = len(s.z)
    active = np.where(s.z == 1)[0]
    inactive = np.where(s.z == 0)[0]

    mutation_type = rng.integers(1, 7)  # 1..6

    # M1 — désactiver une semaine active
    if mutation_type == 1:
        if len(active) <= 1:
            return mutate(state, rng, sigma_alpha)  # retry
        w = rng.choice(active)
        s.z[w] = 0
        s.alpha[w] = 0.0

    # M2 — activer une semaine inactive
    elif mutation_type == 2:
        if len(inactive) == 0:
            return mutate(state, rng, sigma_alpha)
        w = rng.choice(inactive)
        s.z[w] = 1
        # amplitude initiale = moyenne des actives (légèrement bruitée)
        s.alpha[w] = s.alpha[active].mean() * (1 + rng.normal(0, sigma_alpha))
        s.alpha[w] = max(s.alpha[w], 1e-3)

    # M3 — swap (une active ↔ une inactive)
    elif mutation_type == 3:
        if len(active) == 0 or len(inactive) == 0:
            return mutate(state, rng, sigma_alpha)
        wa = rng.choice(active)
        wi = rng.choice(inactive)
        s.z[wa], s.z[wi] = 0, 1
        s.alpha[wi] = s.alpha[wa]
        s.alpha[wa] = 0.0

    # M4 — shift vers semaine adjacente
    elif mutation_type == 4:
        if len(active) == 0 or len(inactive) == 0:
            return mutate(state, rng, sigma_alpha)
        wa = rng.choice(active)
        # cherche un voisin inactif (±1, ±2)
        neighbors = [wa - 2, wa - 1, wa + 1, wa + 2]
        neighbors = [v for v in neighbors if 0 <= v < n and s.z[v] == 0]
        if not neighbors:
            return mutate(state, rng, sigma_alpha)
        wi = rng.choice(neighbors)
        s.z[wa], s.z[wi] = 0, 1
        s.alpha[wi] = s.alpha[wa]
        s.alpha[wa] = 0.0

    # M5 — perturbation d'amplitude
    elif mutation_type == 5:
        if len(active) == 0:
            return mutate(state, rng, sigma_alpha)
        w = rng.choice(active)
        noise = rng.normal(0, sigma_alpha)
        s.alpha[w] = max(s.alpha[w] * (1 + noise), 1e-3)

    # M6 — transfert d'amplitude entre deux semaines actives
    elif mutation_type == 6:
        if len(active) < 2:
            return mutate(state, rng, sigma_alpha)
        w1, w2 = rng.choice(active, size=2, replace=False)
        frac = rng.uniform(0.05, 0.5)
        transfer = s.alpha[w1] * frac
        s.alpha[w1] -= transfer
        s.alpha[w2] += transfer
        s.alpha[w1] = max(s.alpha[w1], 1e-3)

    return s


# ─────────────────────────────────────────────────────────────────
# Simulated Annealing
# ─────────────────────────────────────────────────────────────────


def _temperature(it, n_iter, T_init, T_final, cooling):
    """Calendrier de température commun aux deux recuits."""
    t = it / n_iter
    if cooling == "exponential":
        return T_init * (T_final / T_init) ** t
    if cooling == "linear":
        return T_init + (T_final - T_init) * t
    if cooling == "adaptive":
        # refroidissement plus lent au début, accéléré à la fin
        return T_init * (T_final / T_init) ** (t**0.7)
    return T_init


@dataclass
class SAResult:
    """Résultat d'un recuit simulé (continu ou discret).

    Attributes
    ----------
    gamma_opt : np.ndarray
        Parts de budget GRP (n_weeks,) de la meilleure solution trouvée.
    memo_opt : np.ndarray
        Courbe de mémorisation (n_weeks,) associée à ``gamma_opt``.
    best_cost : float
        Coût de la meilleure solution.
    cost_history : list
        Coût de l'état courant à chaque itération.
    temp_history : list
        Température à chaque itération.
    accept_history : list
        Taux d'acceptation glissant (fenêtre de 500 itérations) à chaque itération.
    """

    gamma_opt: np.ndarray
    memo_opt: np.ndarray
    best_cost: float
    cost_history: list
    temp_history: list
    accept_history: list


def simulated_annealing(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    n_weeks=12,
    grp_ref=150,
    beta_base=0.15,
    format_coeff=1.0,
    target_memo=0.45,
    penalty_exp=2.0,
    lambda_time=5.0,
    lambda_under=50.0,
    lambda_speed=10.0,
    # ── Hyperparamètres SA ──
    T_init=1.0,  # température initiale
    T_final=1e-4,  # température finale
    cooling="exponential",  # "exponential" | "linear" | "adaptive"
    n_iter=30_000,  # nombre d'itérations total
    n_active_init=6,  # semaines actives au départ
    sigma_alpha=0.20,  # écart-type des perturbations d'amplitude
    seed=42,
    verbose=True,
):
    """Recuit simulé sur la répartition continue du budget GRP.

    L'état initial active ``n_active_init`` semaines tirées au hasard avec des
    amplitudes de Dirichlet ; chaque itération applique :func:`mutate` puis le
    critère de Metropolis sur :func:`cost`. La meilleure solution rencontrée est
    conservée.

    Parameters
    ----------
    n_weeks : int, optional
        Nombre de semaines de la campagne.
    grp_ref : float, optional
        Budget GRP total de référence.
    beta_base : float, optional
        Taux d'oubli de base du modèle de Morgensztern.
    format_coeff : float, optional
        Coefficient de format du modèle de Morgensztern.
    target_memo : float, optional
        Mémorisation cible (fraction entre 0 et 1).
    penalty_exp : float, optional
        Exposant des poids temporels du coût.
    lambda_time : float, optional
        Poids de la pénalité temporelle.
    lambda_under : float, optional
        Poids de la pénalité de mémorisation finale sous la cible.
    lambda_speed : float, optional
        Poids de la pénalité de vitesse d'atteinte de la cible.
    T_init : float, optional
        Température initiale.
    T_final : float, optional
        Température finale.
    cooling : str, optional
        Calendrier de refroidissement : ``"exponential"``, ``"linear"`` ou
        ``"adaptive"`` (toute autre valeur garde ``T_init`` constante).
    n_iter : int, optional
        Nombre total d'itérations.
    n_active_init : int, optional
        Nombre de semaines actives dans l'état initial.
    sigma_alpha : float, optional
        Écart-type relatif des perturbations d'amplitude.
    seed : int, optional
        Graine du générateur aléatoire.
    verbose : bool, optional
        Affiche la progression toutes les 5000 itérations.

    Returns
    -------
    SAResult
        Meilleure répartition trouvée, sa courbe de mémorisation, son coût et
        les historiques de coût, de température et d'acceptation.
    """
    rng = np.random.default_rng(seed)
    cost_kwargs = {
        "grp_ref": grp_ref,
        "beta_base": beta_base,
        "format_coeff": format_coeff,
        "target_memo": target_memo,
        "penalty_exp": penalty_exp,
        "lambda_time": lambda_time,
        "lambda_under": lambda_under,
        "lambda_speed": lambda_speed,
        "n_weeks": n_weeks,
    }

    # ── Initialisation ──
    z0 = np.zeros(n_weeks, dtype=int)
    idx = rng.choice(n_weeks, size=n_active_init, replace=False)
    z0[idx] = 1
    alpha0 = np.zeros(n_weeks)
    alpha0[idx] = rng.dirichlet(np.ones(n_active_init))

    current = SAState(z0, alpha0)
    current_cost = cost(current, **cost_kwargs)

    best = current.copy()
    best_cost = current_cost

    # ── Calendrier de température ──
    def temperature(it):
        """Température à l'itération ``it`` (cf. :func:`_temperature`).

        Parameters
        ----------
        it : int
            Indice de l'itération courante.

        Returns
        -------
        float
            Température courante.
        """
        return _temperature(it, n_iter, T_init, T_final, cooling)

    # ── Historiques ──
    cost_history = []
    temp_history = []
    accept_history = []
    window = 500  # pour le taux d'acceptation glissant
    accept_window = []

    if verbose:
        print(
            f"{'Iter':>8}  {'Temp':>10}  {'Cost':>10}  "
            f"{'Best':>10}  {'Accept%':>8}  {'Active':>7}"
        )
        print("─" * 60)

    for it in range(n_iter):
        T = temperature(it)

        # Mutation
        candidate = mutate(current, rng, sigma_alpha)
        candidate_cost = cost(candidate, **cost_kwargs)

        # Critère d'acceptation de Metropolis
        delta = candidate_cost - current_cost
        if delta < 0 or rng.random() < np.exp(-delta / T):
            current = candidate
            current_cost = candidate_cost
            accepted = True
        else:
            accepted = False

        # Mise à jour du meilleur
        if current_cost < best_cost:
            best = current.copy()
            best_cost = current_cost

        # Historique
        cost_history.append(current_cost)
        temp_history.append(T)
        accept_window.append(int(accepted))
        if len(accept_window) > window:
            accept_window.pop(0)
        accept_rate = np.mean(accept_window)
        accept_history.append(accept_rate)

        # Log
        if verbose and (it % 5000 == 0 or it == n_iter - 1):
            print(
                f"{it:>8}  {T:>10.5f}  {current_cost:>10.4f}  "
                f"{best_cost:>10.4f}  {accept_rate * 100:>7.1f}%  "
                f"{current.n_active:>6}W"
            )

    gamma_opt = best.to_gamma()
    memo_opt = morgensztern(gamma_opt, grp_ref, beta_base, format_coeff)

    return SAResult(
        gamma_opt, memo_opt, best_cost, cost_history, temp_history, accept_history
    )


# ─────────────────────────────────────────────────────────────────
# Recuit simulé discret : GRP restreints aux valeurs autorisées
# ─────────────────────────────────────────────────────────────────


@dataclass
class SADiscreteState:
    """État discret du recuit : un niveau de GRP autorisé par semaine.

    Attributes
    ----------
    k : np.ndarray
        Indices (n_weeks,) dans la grille triée des GRP autorisés.
        Le niveau 0 vaut 0 GRP (pause) : une semaine est active ssi k_w > 0.
        Par construction, gamma_w = levels_gamma[k_w] est toujours une valeur
        autorisée ; la contrainte de budget est Σ gamma ≤ 1 (et non = 1).
    """

    k: np.ndarray

    def to_gamma(self, levels_gamma: np.ndarray) -> np.ndarray:
        """Convertit les indices de niveaux en parts de budget.

        Parameters
        ----------
        levels_gamma : np.ndarray
            Grille triée des gamma autorisés (cf. :func:`discrete_levels`).

        Returns
        -------
        np.ndarray
            Vecteur (n_weeks,) ``levels_gamma[k]``.
        """
        return levels_gamma[self.k]

    def copy(self):
        """Copie profonde de l'état.

        Returns
        -------
        SADiscreteState
            Nouvel état dont ``k`` est une copie indépendante.
        """
        return SADiscreteState(self.k.copy())

    @property
    def n_active(self):
        """Nombre de semaines actives.

        Returns
        -------
        int
            Nombre de semaines dont le niveau est strictement positif.
        """
        return int((self.k > 0).sum())


def discrete_levels(context: Context) -> np.ndarray:
    """Grille triée des gamma autorisés, 0 (pause) inclus en première position.

    Parameters
    ----------
    context : Context
        Contexte fournissant ``authorized_grp`` et la conversion ``grp_to_gamma``.

    Returns
    -------
    np.ndarray
        Valeurs uniques et triées de ``authorized_grp ∪ {0}`` converties en gamma.
    """
    grp = np.unique(np.append(np.asarray(context.authorized_grp, dtype=float), 0.0))
    return context.grp_to_gamma(grp)


def cost_discrete(  # pylint: disable=too-many-positional-arguments
    gamma: np.ndarray,
    memo: np.ndarray,
    target_memo: float,
    penalty_exp: float,
    lambda_time: float,
    lambda_under: float,
    lambda_speed: float,
    upper_memo: float = np.inf,
    lambda_over: float = 0.0,
):
    """Même coût que :func:`cost`, avec un terme temporel normalisé par Σγ
    et une pénalité de dépassement de la borne haute de mémorisation.

    Le budget n'étant plus saturé (Σγ ≤ 1), le terme temporel non normalisé
    pousserait à ne rien dépenser : on le divise par Σγ pour qu'il ne mesure
    que la *répartition* dans le temps, pas le volume.

    La pénalité de dépassement vaut ``lambda_over · Σ_w max(0, memo_w − upper_memo)²``
    sur toutes les semaines (désactivée par défaut).

    Parameters
    ----------
    gamma : np.ndarray
        Parts de budget GRP (n_weeks,).
    memo : np.ndarray
        Courbe de mémorisation (n_weeks,) associée à ``gamma``.
    target_memo : float
        Mémorisation cible (fraction entre 0 et 1).
    penalty_exp : float
        Exposant des poids temporels ``(w / n_weeks)``.
    lambda_time : float
        Poids de la pénalité temporelle normalisée (nulle si Σγ = 0).
    lambda_under : float
        Poids de la pénalité de mémorisation finale sous la cible.
    lambda_speed : float
        Poids de la pénalité de vitesse d'atteinte de la cible.
    upper_memo : float, optional
        Borne haute de mémorisation (``np.inf`` par défaut).
    lambda_over : float, optional
        Poids de la pénalité de dépassement de ``upper_memo`` (0 par défaut).

    Returns
    -------
    float
        Coût total (plus petit = meilleur).
    """
    n_weeks = len(gamma)
    weeks = np.arange(1, n_weeks + 1)

    # 1) Pénalité temporelle normalisée : barycentre pondéré des GRP
    time_weights = (weeks / n_weeks) ** penalty_exp
    total = gamma.sum()
    cost_time = lambda_time * np.dot(gamma, time_weights) / total if total > 0 else 0.0

    # 2) Pénalité si mémo finale < cible
    cost_under = lambda_under * max(0.0, target_memo - memo[-1]) ** 2

    # 3) Pénalité de vitesse
    above = np.where(memo >= target_memo)[0]
    if len(above) == 0:
        cost_speed = lambda_speed * 1.0
    else:
        cost_speed = lambda_speed * ((above[0] + 1) / n_weeks) ** penalty_exp

    # 4) Pénalité de dépassement de la borne haute, semaine par semaine
    cost_over = lambda_over * np.sum(np.maximum(0.0, memo - upper_memo) ** 2)

    return cost_time + cost_under + cost_speed + cost_over


def mutate_discrete(  # pylint: disable=too-many-branches
    state: SADiscreteState,
    rng: np.random.Generator,
    levels_gamma: np.ndarray,
    max_tries: int = 50,
):
    """
    Équivalents discrets des six mutations de :func:`mutate`.

    M1 — OFF      : k_w ← 0 (si ≥ 2 actives)
    M2 — ON       : semaine en pause → niveau aléatoire > 0
    M3 — SWAP     : échange les niveaux d'une active et d'une inactive
    M4 — SHIFT    : déplace une active vers une voisine inactive (±1, ±2)
    M5 — STEP     : k_w ± 1, en restant ≥ 1
    M6 — TRANSFER : k_w1 − 1 et k_w2 + 1, en restant ≥ 1

    Tout candidat dont Σγ > 1 (dépassement de budget) ou inapplicable est
    rejeté et une autre mutation est tirée. Après ``max_tries`` échecs, l'état
    est renvoyé inchangé.

    Parameters
    ----------
    state : SADiscreteState
        État de départ (non modifié).
    rng : np.random.Generator
        Générateur aléatoire.
    levels_gamma : np.ndarray
        Grille triée des gamma autorisés (cf. :func:`discrete_levels`).
    max_tries : int, optional
        Nombre maximal de tirages de mutation avant abandon.

    Returns
    -------
    SADiscreteState
        Premier voisin admissible trouvé, ou une copie de ``state`` après
        ``max_tries`` échecs.
    """
    n_levels = len(levels_gamma)
    n = len(state.k)

    for _ in range(max_tries):
        s = state.copy()
        active = np.where(s.k > 0)[0]
        inactive = np.where(s.k == 0)[0]
        mutation_type = rng.integers(1, 7)

        if mutation_type == 1:
            if len(active) <= 1:
                continue
            s.k[rng.choice(active)] = 0

        elif mutation_type == 2:
            if len(inactive) == 0:
                continue
            s.k[rng.choice(inactive)] = rng.integers(1, n_levels)

        elif mutation_type == 3:
            if len(active) == 0 or len(inactive) == 0:
                continue
            wa, wi = rng.choice(active), rng.choice(inactive)
            s.k[wa], s.k[wi] = 0, state.k[wa]

        elif mutation_type == 4:
            if len(active) == 0 or len(inactive) == 0:
                continue
            wa = rng.choice(active)
            neighbors = [
                v
                for v in (wa - 2, wa - 1, wa + 1, wa + 2)
                if 0 <= v < n and s.k[v] == 0
            ]
            if not neighbors:
                continue
            wi = rng.choice(neighbors)
            s.k[wa], s.k[wi] = 0, state.k[wa]

        elif mutation_type == 5:
            if len(active) == 0:
                continue
            w = rng.choice(active)
            new_k = s.k[w] + rng.choice([-1, 1])
            if not 1 <= new_k < n_levels:
                continue
            s.k[w] = new_k

        else:  # mutation_type == 6
            if len(active) < 2:
                continue
            w1, w2 = rng.choice(active, size=2, replace=False)
            if s.k[w1] <= 1 or s.k[w2] >= n_levels - 1:
                continue
            s.k[w1] -= 1
            s.k[w2] += 1

        if s.to_gamma(levels_gamma).sum() <= 1.0 + 1e-9:
            return s

    return state.copy()


def _random_discrete_state(rng, n_weeks, n_active_init, levels_gamma):
    """Initialisation gloutonne aléatoire respectant le budget."""
    if levels_gamma[1] > 1.0 + 1e-9:
        raise ValueError(
            "Le plus petit GRP autorisé non nul dépasse le budget : "
            "aucune solution admissible."
        )
    k = np.zeros(n_weeks, dtype=int)
    remaining = 1.0
    for w in rng.permutation(n_weeks)[:n_active_init]:
        fitting = np.where((levels_gamma > 0) & (levels_gamma <= remaining + 1e-9))[0]
        if len(fitting) == 0:
            break
        k[w] = rng.choice(fitting)
        remaining -= levels_gamma[k[w]]
    return SADiscreteState(k)


def simulated_annealing_discrete(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
    context: Context | None = None,
    target_memo: float | None = None,
    penalty_exp=2.0,
    lambda_time=5.0,
    lambda_under=50.0,
    lambda_speed=10.0,
    lambda_over=50.0,
    upper_memo: float | None = None,  # None → target_memo + context.tolerance
    # ── Hyperparamètres SA ──
    T_init: float | None = None,  # None → calibré (≈ 80 % d'acceptation initiale)
    T_final: float | None = None,  # None → T_init × 1e-4
    cooling="exponential",
    n_iter=30_000,
    n_active_init: int | None = None,  # None → n_weeks // 2
    seed=42,
    verbose=True,
):
    """Recuit simulé restreint aux GRP autorisés de ``context.authorized_grp``.

    Différences avec :func:`simulated_annealing` :

    - chaque semaine prend un GRP de ``context.authorized_grp`` (0 = pause) ;
    - le budget est une inégalité : Σ GRP ≤ ``context.grp_budget`` ;
    - le terme temporel du coût est normalisé par Σγ (cf. :func:`cost_discrete`) ;
    - toute semaine au-dessus de ``upper_memo`` est pénalisée (``lambda_over``) ;
    - le modèle de mémorisation est ``context.morgensztern`` (beta, format,
      couverture du contexte) ;
    - les coûts sont mis en cache (espace de recherche fini).

    Le résultat est un :class:`SAResult` dont ``gamma_opt`` est en part de
    ``context.grp_budget`` (GRP = ``gamma_opt * context.grp_budget``).

    Parameters
    ----------
    context : Context or None, optional
        Contexte de campagne ; ``None`` → ``Context()`` par défaut.
    target_memo : float or None, optional
        Mémorisation cible ; ``None`` → ``context.memorization_objective``.
    penalty_exp : float, optional
        Exposant des poids temporels du coût.
    lambda_time : float, optional
        Poids de la pénalité temporelle normalisée.
    lambda_under : float, optional
        Poids de la pénalité de mémorisation finale sous la cible.
    lambda_speed : float, optional
        Poids de la pénalité de vitesse d'atteinte de la cible.
    lambda_over : float, optional
        Poids de la pénalité de dépassement de ``upper_memo``.
    upper_memo : float or None, optional
        Borne haute de mémorisation ; ``None`` → ``target_memo + context.tolerance``.
    T_init : float or None, optional
        Température initiale ; ``None`` → calibrée sur 200 mutations pour viser
        environ 80 % d'acceptation des dégradations (1.0 si aucune dégradation).
    T_final : float or None, optional
        Température finale ; ``None`` → ``T_init * 1e-4``.
    cooling : str, optional
        Calendrier de refroidissement : ``"exponential"``, ``"linear"`` ou
        ``"adaptive"``.
    n_iter : int, optional
        Nombre total d'itérations.
    n_active_init : int or None, optional
        Nombre de semaines actives visé à l'initialisation ;
        ``None`` → ``n_weeks // 2``.
    seed : int, optional
        Graine du générateur aléatoire.
    verbose : bool, optional
        Affiche les niveaux, les températures et la progression.

    Returns
    -------
    SAResult
        Meilleure répartition discrète trouvée et historiques du recuit.

    Raises
    ------
    ValueError
        Si le plus petit GRP autorisé non nul dépasse le budget (aucune
        solution admissible).
    """
    context = Context() if context is None else context
    rng = np.random.default_rng(seed)
    n_weeks = context.total_periode
    target_memo = context.memorization_objective if target_memo is None else target_memo
    upper_memo = target_memo + context.tolerance if upper_memo is None else upper_memo
    n_active_init = n_weeks // 2 if n_active_init is None else n_active_init
    levels_gamma = discrete_levels(context)

    cache: dict[tuple, float] = {}

    def evaluate(state: SADiscreteState) -> float:
        """Coût mis en cache d'un état discret (cf. :func:`cost_discrete`).

        Parameters
        ----------
        state : SADiscreteState
            État à évaluer.

        Returns
        -------
        float
            Coût de l'état.
        """
        key = tuple(state.k)
        if key not in cache:
            gamma = state.to_gamma(levels_gamma)
            cache[key] = cost_discrete(
                gamma,
                context.morgensztern(gamma),
                target_memo=target_memo,
                penalty_exp=penalty_exp,
                lambda_time=lambda_time,
                lambda_under=lambda_under,
                lambda_speed=lambda_speed,
                upper_memo=upper_memo,
                lambda_over=lambda_over,
            )
        return cache[key]

    # ── Initialisation ──
    current = _random_discrete_state(rng, n_weeks, n_active_init, levels_gamma)
    current_cost = evaluate(current)
    best, best_cost = current.copy(), current_cost

    # ── Calibration de la température initiale ──
    if T_init is None:
        deltas = [
            evaluate(mutate_discrete(current, rng, levels_gamma)) - current_cost
            for _ in range(200)
        ]
        positive = [d for d in deltas if d > 0]
        T_init = -np.mean(positive) / np.log(0.8) if positive else 1.0
    if T_final is None:
        T_final = T_init * 1e-4

    cost_history, temp_history, accept_history = [], [], []
    window = 500
    accept_window = []

    if verbose:
        print(f"  Niveaux GRP : {np.round(levels_gamma * context.grp_budget, 1)}")
        print(f"  T_init = {T_init:.5f}   T_final = {T_final:.2e}")
        print(
            f"{'Iter':>8}  {'Temp':>10}  {'Cost':>10}  "
            f"{'Best':>10}  {'Accept%':>8}  {'Active':>7}"
        )
        print("─" * 60)

    for it in range(n_iter):
        T = _temperature(it, n_iter, T_init, T_final, cooling)

        candidate = mutate_discrete(current, rng, levels_gamma)
        candidate_cost = evaluate(candidate)

        delta = candidate_cost - current_cost
        accepted = delta < 0 or rng.random() < np.exp(-delta / T)
        if accepted:
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best, best_cost = current.copy(), current_cost

        cost_history.append(current_cost)
        temp_history.append(T)
        accept_window.append(int(accepted))
        if len(accept_window) > window:
            accept_window.pop(0)
        accept_rate = np.mean(accept_window)
        accept_history.append(accept_rate)

        if verbose and (it % 5000 == 0 or it == n_iter - 1):
            print(
                f"{it:>8}  {T:>10.5f}  {current_cost:>10.4f}  "
                f"{best_cost:>10.4f}  {accept_rate * 100:>7.1f}%  "
                f"{current.n_active:>6}W"
            )

    gamma_opt = best.to_gamma(levels_gamma)
    memo_opt = context.morgensztern(gamma_opt)

    if verbose:
        print(
            f"  Budget utilisé : {gamma_opt.sum() * context.grp_budget:.0f}"
            f" / {context.grp_budget} GRP ({gamma_opt.sum() * 100:.1f}%)"
            f"   — {len(cache):,} états distincts évalués"
        )

    return SAResult(
        gamma_opt, memo_opt, best_cost, cost_history, temp_history, accept_history
    )


# ─────────────────────────────────────────────────────────────────
# Visualisation complète
# ─────────────────────────────────────────────────────────────────


def plot_sa_result(  # pylint: disable=too-many-locals,too-many-statements
    result: SAResult, params: dict
):
    """Trace et résume le résultat d'un recuit simulé continu.

    Affiche une figure à quatre panneaux (mémorisation vs répartition uniforme,
    GRP par semaine, convergence du coût, température et taux d'acceptation),
    puis imprime un résumé semaine par semaine dans la console.

    Parameters
    ----------
    result : SAResult
        Résultat de :func:`simulated_annealing`.
    params : dict
        Paramètres du recuit ; les clés ``n_weeks``, ``grp_ref``, ``beta_base``,
        ``format_coeff`` et ``target_memo`` sont utilisées.
    """
    n_weeks = params["n_weeks"]
    grp_ref = params["grp_ref"]
    target_memo = params["target_memo"]
    weeks = np.arange(1, n_weeks + 1)

    gamma_uni = np.ones(n_weeks) / n_weeks
    memo_uni = morgensztern(
        gamma_uni, params["grp_ref"], params["beta_base"], params["format_coeff"]
    )

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    ax_memo = fig.add_subplot(gs[0, :])  # mémorisation — pleine largeur
    ax_grp = fig.add_subplot(gs[1, :])  # GRP — pleine largeur
    ax_cost = fig.add_subplot(gs[2, 0])  # convergence coût
    ax_temp = fig.add_subplot(gs[2, 1])  # température + taux acceptation

    fig.suptitle(
        "Simulated Annealing — Optimisation de la répartition GRP\n"
        "Modèle de Morgensztern",
        fontsize=13,
        fontweight="bold",
    )

    # ── Mémorisation ──
    ax_memo.plot(
        weeks,
        memo_uni * 100,
        "o--",
        color="#aaa",
        lw=1.5,
        ms=4,
        label="Uniforme (référence)",
    )
    ax_memo.plot(
        weeks,
        result.memo_opt * 100,
        "o-",
        color="#3266ad",
        lw=2.5,
        ms=5,
        label="SA optimisé",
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
        result.memo_opt * 100,
        target_memo * 100,
        where=result.memo_opt >= target_memo,
        alpha=0.12,
        color="#3266ad",
        label="Au-dessus de la cible",
    )

    above = np.where(result.memo_opt >= target_memo)[0]
    if len(above):
        w0 = above[0]
        ax_memo.annotate(
            f"Cible atteinte\nS{w0 + 1} ({result.memo_opt[w0] * 100:.1f}%)",
            xy=(weeks[w0], result.memo_opt[w0] * 100),
            xytext=(weeks[w0] + 0.5, result.memo_opt[w0] * 100 - 6),
            fontsize=8.5,
            color="#3266ad",
            arrowprops={"arrowstyle": "->", "color": "#3266ad", "lw": 1},
        )

    ax_memo.set_ylabel("Mémorisation (%)")
    ax_memo.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax_memo.set_ylim(0, min(100, result.memo_opt.max() * 100 + 10))
    ax_memo.legend(fontsize=9, ncol=2)
    ax_memo.grid(axis="y", alpha=0.2)
    ax_memo.set_xticks(weeks)
    ax_memo.set_xticklabels([f"S{w}" for w in weeks], fontsize=8)

    # ── GRP ──
    bw = 0.35
    grp_opt = result.gamma_opt * grp_ref
    grp_uni = gamma_uni * grp_ref
    bars = ax_grp.bar(
        weeks - bw / 2,
        grp_opt,
        width=bw,
        color="#3266ad",
        alpha=0.85,
        label="SA optimisé",
    )
    ax_grp.bar(
        weeks + bw / 2, grp_uni, width=bw, color="#aaa", alpha=0.5, label="Uniforme"
    )

    # Étiquettes GRP sur les barres actives
    for rect, g in zip(bars, grp_opt):
        if g > 1:
            ax_grp.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 1.5,
                f"{g:.0f}",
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

    # ── Convergence du coût ──
    iters = np.arange(len(result.cost_history))
    # Moyenne glissante pour lisibilité
    window = max(1, len(iters) // 200)
    smooth = np.convolve(result.cost_history, np.ones(window) / window, mode="valid")
    ax_cost.plot(iters, result.cost_history, color="#ddd", lw=0.4, alpha=0.6)
    ax_cost.plot(
        iters[: len(smooth)], smooth, color="#3266ad", lw=1.5, label="Coût (lissé)"
    )
    ax_cost.axhline(
        result.best_cost,
        color="#1D9E75",
        lw=1.2,
        ls="--",
        label=f"Meilleur : {result.best_cost:.4f}",
    )
    ax_cost.set_xlabel("Itération")
    ax_cost.set_ylabel("Coût")
    ax_cost.set_title("Convergence", fontsize=10)
    ax_cost.legend(fontsize=8)
    ax_cost.grid(alpha=0.2)

    # ── Température + taux d'acceptation ──
    ax_temp2 = ax_temp.twinx()
    ax_temp.plot(
        iters, result.temp_history, color="#D85A30", lw=1.2, label="Température"
    )
    ax_temp2.plot(
        iters,
        [a * 100 for a in result.accept_history],
        color="#888",
        lw=1.0,
        alpha=0.7,
        label="Accept. % (glissant)",
    )
    ax_temp.set_xlabel("Itération")
    ax_temp.set_ylabel("Température", color="#D85A30")
    ax_temp2.set_ylabel("Taux acceptation (%)", color="#888")
    ax_temp.set_title("Température & acceptation", fontsize=10)
    ax_temp.tick_params(axis="y", labelcolor="#D85A30")
    ax_temp2.tick_params(axis="y", labelcolor="#888")
    lines1, labels1 = ax_temp.get_legend_handles_labels()
    lines2, labels2 = ax_temp2.get_legend_handles_labels()
    ax_temp.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax_temp.grid(alpha=0.2)

    plt.show()

    # ── Résumé console ──
    n_active = int((result.gamma_opt > 1e-6).sum())
    above = np.where(result.memo_opt >= target_memo)[0]
    print(f"\n{'═' * 50}")
    print(f"  Semaines actives   : {n_active} / {n_weeks}")
    print(f"  Mémo finale        : {result.memo_opt[-1] * 100:.1f}%")
    print(
        f"  Mémo max           : {result.memo_opt.max() * 100:.1f}%"
        f"  (S{result.memo_opt.argmax() + 1})"
    )
    if len(above):
        print(f"  Cible {target_memo * 100:.0f}% atteinte  : S{above[0] + 1}")
    print(f"  Coût final SA      : {result.best_cost:.5f}")
    print(f"{'─' * 50}")
    print(f"  {'Sem':>4}  {'γ (%)':>7}  {'GRP':>7}  {'Mémo':>7}  Statut")
    print(f"  {'─' * 4}  {'─' * 7}  {'─' * 7}  {'─' * 7}  {'─' * 6}")
    for w in range(n_weeks):
        g = result.gamma_opt[w]
        grp = g * grp_ref
        m = result.memo_opt[w] * 100
        st = "■ ON " if g > 1e-6 else "  OFF"
        tgt = " ✓" if result.memo_opt[w] >= target_memo else ""
        print(f"  S{w + 1:02d}  {g * 100:>6.1f}%  {grp:>7.1f}  {m:>6.1f}%  {st}{tgt}")
    print(f"{'═' * 50}\n")


# ─────────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────────


def main():
    """Exemple : recuit continu sur 12 semaines puis affichage du résultat."""
    params = {
        "n_weeks": 12,
        "grp_ref": 150,
        "beta_base": 0.15,
        "format_coeff": 1.0,
        "target_memo": 0.45,
        "penalty_exp": 2.0,
        "lambda_time": 5.0,
        "lambda_under": 50.0,
        "lambda_speed": 10.0,
        "T_init": 1.0,
        "T_final": 1e-4,
        "cooling": "adaptive",
        "n_iter": 40_000,
        "n_active_init": 6,
        "sigma_alpha": 0.20,
        "seed": 42,
        "verbose": True,
    }

    result = simulated_annealing(**params)
    plot_sa_result(result, params)


if __name__ == "__main__":
    main()
