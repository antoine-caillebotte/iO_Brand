"""Variables de décision typées utilisées par les solveurs de recherche locale."""

from typing import NamedTuple, Literal

import numpy as np
import matplotlib.pyplot as plt


WITHIN = Literal["int", "bool", "float", "bounded_float", "bounded_int"]


class Variable(NamedTuple):
    """Variable de décision vectorielle, avec son domaine et ses bornes.

    Attributes
    ----------
    value : np.ndarray
        Valeur courante de la variable.
    within : {"int", "bool", "float", "bounded_float", "bounded_int"}
        Domaine de la variable.
    lower_bound : float or int
        Borne inférieure (``-inf`` par défaut).
    upper_bound : float or int
        Borne supérieure (``+inf`` par défaut).
    """

    value: np.ndarray
    within: WITHIN
    lower_bound: float | int = -np.inf
    upper_bound: float | int = np.inf

    def __post_init__(self):
        if self.within not in ["int", "bool", "float", "bounded_float", "bounded_int"]:
            raise ValueError(
                f"Invalid 'within' value: {self.within}. "
                f"Must be one of 'int', 'bool', 'float', 'bounded_float', or 'bounded_int'."
            )

        if self.within == "bool":
            if not np.all(np.isin(self.value, [0, 1])):
                raise ValueError(
                    f"Invalid value for 'bool' type: {self.value}. "
                    f"All elements must be 0 or 1."
                )
        elif self.within == "bounded_float":
            if not np.all(
                (self.value >= self.lower_bound) & (self.value <= self.upper_bound)
            ):
                raise ValueError(
                    f"Value {self.value} is out of bounds "
                    f"[{self.lower_bound}, {self.upper_bound}] for 'bounded_float' type."
                )
        elif self.within == "bounded_int":
            if not np.all(
                (self.value >= self.lower_bound) & (self.value <= self.upper_bound)
            ):
                raise ValueError(
                    f"Value {self.value} is out of bounds "
                    f"[{self.lower_bound}, {self.upper_bound}] for 'bounded_int' type."
                )

    def copy(self) -> "Variable":
        """Copie la variable (y compris le tableau de valeurs).

        Returns
        -------
        Variable
            Nouvelle variable de même domaine et mêmes bornes.
        """
        return Variable(
            value=self.value.copy(),
            within=self.within,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

    def new_with_value(self, new_value: np.ndarray) -> "Variable":
        """Crée une variable de même domaine avec une nouvelle valeur.

        Parameters
        ----------
        new_value : np.ndarray
            Nouvelle valeur (utilisée telle quelle, sans copie).

        Returns
        -------
        Variable
            Nouvelle variable de même domaine et mêmes bornes.
        """
        return Variable(
            value=new_value,
            within=self.within,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
        )

    def best_neighbour(self) -> list["Variable"]:
        """Voisinage spécialisé, à surcharger ; vide par défaut.

        Returns
        -------
        list[Variable]
            Liste (vide ici) de voisins privilégiés.
        """
        return []

    def neighbours(self) -> list["Variable"]:
        """Génère le voisinage de la variable.

        Pour ``bool`` : inversion d'une composante ; pour ``int`` et
        ``bounded_int`` : ±1 sur une composante, dans les bornes.

        Returns
        -------
        list[Variable]
            Variables voisines (ou :meth:`best_neighbour` s'il est non vide).

        Raises
        ------
        ValueError
            Si le domaine est continu (``float``, ``bounded_float``) ou inconnu.
        """
        # if best neighbour is available, return it
        neighbours = self.best_neighbour()
        if len(neighbours) > 0:
            return neighbours

        if self.within == "bool":
            for i in range(len(self.value)):
                new_value = self.value.copy()
                new_value[i] = 1 - new_value[i]  # Flip the boolean value
                neighbours.append(self.new_with_value(new_value))

        elif self.within in ("bounded_int", "int"):
            for i, current in enumerate(self.value):
                # une copie par voisin : sinon le +1 modifie en place le voisin -1
                if current > self.lower_bound:
                    new_value = self.value.copy()
                    new_value[i] -= 1
                    neighbours.append(self.new_with_value(new_value))
                if current < self.upper_bound:
                    new_value = self.value.copy()
                    new_value[i] += 1
                    neighbours.append(self.new_with_value(new_value))

        elif self.within in ("bounded_float", "float"):
            raise ValueError(
                f"Neighbour generation not implemented for type {self.within}"
            )
        else:
            raise ValueError(f"Unknown variable type: {self.within}")

        return neighbours


def plot_variable(
    variable: Variable,
    title: str = "Variable",
    ax=None,
    plot_kwargs: dict | None = None,
):
    """Trace les valeurs d'une variable selon son domaine.

    Parameters
    ----------
    variable : Variable
        Variable à tracer (``float``, ``int`` ou ``bounded_float``).
    title : str, optional
        Titre du graphique, par défaut ``"Variable"``.
    ax : matplotlib.axes.Axes or None, optional
        Axe sur lequel tracer ; un nouvel axe est créé si ``None``.
    plot_kwargs : dict or None, optional
        Options de style (``color``, ``fill_color``, ``fill_alpha``) pour
        ``bounded_float``.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        Figure et axe utilisés.
    """
    if plot_kwargs is None:
        plot_kwargs = {}

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(8, 4))

    if variable.within == "float":
        ax.plot(variable.value)

    elif variable.within == "int":
        ax.plot(variable.value, marker="o", linestyle="None")

    elif variable.within == "bounded_float":
        ax.plot(variable.value, color=plot_kwargs.get("color", "orange"))
        ax.fill_between(
            np.arange(len(variable.value)),
            variable.lower_bound,
            variable.upper_bound,
            color=plot_kwargs.get("fill_color", "orange"),
            alpha=plot_kwargs.get("fill_alpha", 0.2),
        )

    ax.set_title(title)
    ax.set_xlabel("Index")
    ax.set_ylabel("Value")

    return ax.figure, ax
