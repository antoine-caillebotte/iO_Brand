"""Encodage générique d'un problème d'optimisation combinatoire et recherche locale.

Définit la classe abstraite :class:`Solution` (ensemble nommé de :class:`Variable`)
ainsi qu'un hill climbing avec redémarrages aléatoires.
"""

from abc import ABC
from dataclasses import dataclass, field

from typing import Callable, Generator
import numpy as np

from memodememo.optimization.variable import Variable


@dataclass
class Solution(ABC):
    """Solution candidate d'un problème d'optimisation.

    Attributes
    ----------
    values : dict[str, Variable]
        Variables de décision, indexées par leur nom.
    miscellaneous : dict
        Informations annexes (paramètres, score, résultats calculés...).
    best_neighbour : dict[str, Callable[[any], list[Variable]]]
        Générateurs de voisinage spécifiques, par nom de variable ; à défaut,
        :meth:`Variable.neighbours` est utilisé.
    """

    values: dict[str, Variable]
    miscellaneous: dict
    best_neighbour: dict[str, Callable[[any], list[Variable]]] = field(
        default_factory=dict
    )

    def __getitem__(self, key):
        if key in self.miscellaneous:
            return self.miscellaneous[key]
        raise KeyError(f"Key {key} not found in solution !")

    def copy(self) -> "Solution":
        """Copie superficielle de la solution.

        Returns
        -------
        Solution
            Nouvelle instance de la même classe, avec des copies des
            dictionnaires ``values`` et ``miscellaneous``.
        """
        return self.__class__(self.values.copy(), self.miscellaneous.copy())

    @property
    def is_feasible(self) -> bool:
        """Indique si la solution respecte les contraintes du problème.

        Returns
        -------
        bool
            ``True`` si la solution est réalisable.

        Raises
        ------
        NotImplementedError
            Doit être implémentée par les sous-classes.
        """
        raise NotImplementedError("Subclasses must implement the is_feasible method.")

    def finish(self):
        """Finalise la solution (calculs annexes) après l'optimisation.

        Raises
        ------
        NotImplementedError
            Doit être implémentée par les sous-classes.
        """
        raise NotImplementedError("Subclasses must implement the finish method.")

    def neighbours(self) -> Generator["Solution", None, None]:
        """Parcourt les solutions voisines, une variable modifiée à la fois.

        Yields
        ------
        Solution
            Solution voisine, où une seule variable diffère de ``self``.
        """
        new_values = self.values.copy()
        for name, var in self.values.items():
            if name in self.best_neighbour:
                all_neighbours = self.best_neighbour[name](var)
            else:
                all_neighbours = var.neighbours()

            for neighbour in all_neighbours:
                new_values[name] = neighbour
                yield self.__class__(new_values.copy(), self.miscellaneous.copy())

    def random(self, rng: np.random.Generator) -> None:
        """Réinitialise aléatoirement (en place) toutes les variables.

        Parameters
        ----------
        rng : np.random.Generator
            Générateur aléatoire utilisé pour tirer les nouvelles valeurs.

        Raises
        ------
        ValueError
            Si une variable a un type ``within`` inconnu.
        """
        for name, var in self.values.items():
            if var.within == "bool":
                new_value = rng.integers(0, 2, size=var.value.shape)
            elif var.within == "bounded_int":
                new_value = rng.integers(
                    int(var.lower_bound), int(var.upper_bound + 1), size=var.value.shape
                )
            elif var.within == "bounded_float":
                new_value = rng.uniform(
                    var.lower_bound, var.upper_bound, size=var.value.shape
                )
            elif var.within == "int":
                new_value = rng.integers(
                    int(var.lower_bound), int(var.upper_bound + 1), size=var.value.shape
                )
            elif var.within == "float":
                new_value = rng.uniform(
                    var.lower_bound, var.upper_bound, size=var.value.shape
                )
            else:
                raise ValueError(f"Unknown variable type: {var.within}")

            self.values[name] = var.new_with_value(new_value)


# ── Problem encoding ────────────────────────────────────────────────────────────


def hill_climb(x: Solution, objective, **kwargs):
    """Hill climbing en « first improvement » jusqu'à un optimum local.

    Parameters
    ----------
    x : Solution
        Solution de départ.
    objective : Callable[..., float]
        Fonction objectif à maximiser, appelée ``objective(solution, **kwargs)``.
    **kwargs
        Arguments supplémentaires transmis à ``objective``.

    Returns
    -------
    tuple[Solution, float, list[Solution]]
        Optimum local atteint, son score, et la liste des solutions
        successivement retenues.
    """
    current_score = objective(x, **kwargs)
    all_choices = []

    improved = True
    while improved:  # monte jusqu'à un optimum local
        improved = False
        for x2 in x.neighbours():
            # if x2.is_feasible:
            score = objective(x2, **kwargs)
            if score > current_score:
                x = x2.copy()
                all_choices.append(x)
                current_score = score
                improved = True
                break  # first-improvement: restart neighbour scan

    return x, current_score, all_choices


def optimize(
    objective,
    objective_kwargs: dict,
    x0: Solution,
    n_restarts: int = 100,
    seed: int | None = None,
    verbatim: bool = False,
) -> tuple[Solution, list[Solution]]:
    """Hill climbing avec redémarrages aléatoires.

    Parameters
    ----------
    objective : Callable[..., float]
        Fonction objectif à maximiser, appelée ``objective(solution, **objective_kwargs)``.
    objective_kwargs : dict
        Arguments supplémentaires de ``objective`` ; ils sont aussi recopiés dans
        ``miscellaneous`` de la meilleure solution.
    x0 : Solution
        Solution initiale (sert aussi de modèle pour les redémarrages).
    n_restarts : int, optional
        Nombre de redémarrages aléatoires, par défaut 100.
    seed : int or None, optional
        Graine du générateur aléatoire.
    verbatim : bool, optional
        Affiche chaque amélioration du meilleur score si ``True``.

    Returns
    -------
    tuple[Solution, list[Solution]]
        Meilleure solution trouvée (finalisée par :meth:`Solution.finish`) et la
        trajectoire de solutions retenues lors du meilleur redémarrage.
    """
    rng = np.random.default_rng(seed)
    best_x = x0.copy()
    best_all_choices = []
    x = x0.copy()
    best_score = objective(best_x, **objective_kwargs)

    for _ in range(n_restarts):
        # Random initialisation — respect budget loosely at start
        x.random(rng)

        x_opt, score, all_choices = hill_climb(x, objective, **objective_kwargs)

        if score > best_score:
            if verbatim:
                print(f"New best score: {score:.4f}")
            best_score = score
            best_x = x_opt.copy()
            best_all_choices = all_choices

    best_x.miscellaneous["n_restarts"] = n_restarts
    best_x.miscellaneous["score"] = best_score
    for key, value in objective_kwargs.items():
        best_x.miscellaneous[key] = value
    best_x.finish()

    return best_x, best_all_choices
