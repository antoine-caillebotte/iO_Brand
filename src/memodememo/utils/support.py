"""Contexte et représentation des campagnes de mémorisation (supports GRP).

Définit le :class:`Context` d'une campagne, la :class:`Campaign` (GRP hebdomadaires
et mémorisation associée) et :class:`OptimizeCampaign` (campagne optimisée avec son
intégrale de mémorisation et la validation des contraintes).
"""

from dataclasses import dataclass, field

import numpy as np

from memodememo.utils.morgensztern import morgensztern

# ── Constants ────────────────────────────────────────────────────────────────
FORMAT_COEFFICIENTS = {10: 0.6, 20: 0.85, 30: 1.0, 40: 1.12, 50: 1.22}

AUTHORIZED_GRP = [0, 90, 120, 220, 330, 450]


# ── Context Class ─────────────────────────────────────────────────────────────
@dataclass
class Context:
    """Context for memorization campaign optimization.

    Attributes:
        grp_budget (int): Total GRP budget.
        memorization_objective (float): Target memorization level.
        tolerance (float): Allowed deviation from the target.
        charge_periode (int): Number of initial periods with free memorization.
        total_periode (int): Total number of periods.
        beta (float): Base beta parameter for the model.
        coverage (float): Coverage level.
        format (int): Format key for coefficient adjustment.
        authorized_grp (list): List of authorized GRP values.
    """

    grp_budget: int = 300 * 7
    memorization_objective: float = 0.62
    tolerance: float = 0.15
    charge_periode: int = 4
    total_periode: int = 12
    beta: float = 0.15
    coverage: float = 1.0
    format: int = list(FORMAT_COEFFICIENTS.keys())[1]
    authorized_grp: list = field(default_factory=AUTHORIZED_GRP.copy)

    def __post_init__(self):
        # Validate format
        if self.format not in FORMAT_COEFFICIENTS:
            raise ValueError(
                f"Invalid format {self.format}. "
                f"Valid formats are: {list(FORMAT_COEFFICIENTS.keys())}"
            )

        self.authorized_gamma = [grp / self.grp_budget for grp in self.authorized_grp]

    @property
    def beta_adjusted(self) -> float:
        """Beta ajusté par le coefficient du format.

        Returns
        -------
        float
            ``beta * FORMAT_COEFFICIENTS[format]``.
        """
        return self.beta * FORMAT_COEFFICIENTS[self.format]

    @property
    def lower_bounds(self) -> np.ndarray:
        """Bornes inférieures de mémorisation par période.

        Returns
        -------
        np.ndarray
            0 pendant la période de charge, puis l'objectif de mémorisation.
        """
        return np.array(
            [0] * self.charge_periode  # free
            + [self.memorization_objective] * (self.total_periode - self.charge_periode)
        )

    @property
    def upper_bounds(self) -> np.ndarray:
        """Bornes supérieures de mémorisation par période.

        Returns
        -------
        np.ndarray
            Objectif de mémorisation plus la tolérance, pour chaque période.
        """
        return np.array(
            [self.memorization_objective + self.tolerance] * self.total_periode
        )

    @property
    def grp_min(self) -> float:
        """GRP hebdomadaire minimal autorisé.

        Returns
        -------
        float
            Minimum de ``authorized_grp``.
        """
        return min(self.authorized_grp)

    @property
    def grp_max(self) -> float:
        """GRP hebdomadaire maximal autorisé.

        Returns
        -------
        float
            Maximum de ``authorized_grp``.
        """
        return max(self.authorized_grp)

    # def decode_gamma(self, gamma_idx: np.ndarray) -> np.ndarray:
    #     return np.array([self.authorized_gamma[idx] for idx in gamma_idx])

    # def code_gamma(self, grp: np.ndarray) -> np.ndarray:
    #     gamma_idx = np.array([self.authorized_grp.index(int(g)) for g in grp])
    #     return self.decode_gamma(gamma_idx)

    def gamma_to_grp(self, gamma: np.ndarray) -> np.ndarray:
        """Convertit des parts de budget (gamma) en GRP.

        Parameters
        ----------
        gamma : np.ndarray
            Parts du budget GRP total.

        Returns
        -------
        np.ndarray
            GRP correspondants.
        """
        return gamma * self.grp_budget

    def grp_to_gamma(self, grp: np.ndarray) -> np.ndarray:
        """Convertit des GRP en parts de budget (gamma).

        Parameters
        ----------
        grp : np.ndarray
            GRP hebdomadaires.

        Returns
        -------
        np.ndarray
            Parts du budget GRP total.
        """
        return grp / self.grp_budget

    def snap_to_allowed_gamma(self, gamma: np.ndarray):
        """Arrondit chaque gamma à la valeur autorisée la plus proche.

        Parameters
        ----------
        gamma : np.ndarray
            Valeurs de gamma à arrondir.

        Returns
        -------
        np.ndarray
            Valeurs de ``authorized_gamma`` les plus proches, de même forme.
        """
        allowed = np.array(self.authorized_gamma)
        indices = np.argmin(
            np.abs(np.asarray(gamma)[..., np.newaxis] - allowed), axis=-1
        )
        return allowed[indices]

    def decode_gamma(self, gamma_idx: np.ndarray) -> np.ndarray:
        """Convertit des indices de ``authorized_gamma`` en valeurs de gamma.

        Parameters
        ----------
        gamma_idx : np.ndarray
            Indices dans ``authorized_gamma``.

        Returns
        -------
        np.ndarray
            Valeurs de gamma correspondantes.
        """
        return np.array([self.authorized_gamma[idx] for idx in gamma_idx])

    def morgensztern(self, gamma: np.ndarray) -> np.ndarray:
        """Applique le modèle de Morgensztern avec les paramètres du contexte.

        Parameters
        ----------
        gamma : np.ndarray
            Parts du budget GRP par période.

        Returns
        -------
        np.ndarray
            Mémorisation par période.
        """
        return morgensztern(
            beta_adjusted=self.beta_adjusted,
            grp=self.grp_budget,
            coverage=self.coverage,
            gamma=gamma,
        )

    def get_morgensztern_fct(self):
        """Renvoie le modèle de Morgensztern paramétré par le contexte.

        Returns
        -------
        Callable[[np.ndarray], np.ndarray]
            Fonction ``gamma -> mémorisation par période``.
        """
        return lambda gamma: morgensztern(
            beta_adjusted=self.beta_adjusted,
            grp=self.grp_budget,
            coverage=self.coverage,
            gamma=gamma,
        )


# ── Campaign Class ─────────────────────────────────────────────────────────────
class Campaign:
    """Classe représentant une campagne avec un masque binaire et des GRP associés."""

    def __init__(self, context, grp: np.ndarray):
        self.context = context
        self.morgensztern_fct = context.get_morgensztern_fct()

        # for g in grp:
        #     if g not in context.authorized_grp:
        #         raise ValueError(
        #             f"Invalid grp value {g}. Valid values are: {context.authorized_grp}"
        #         )

        self.grp: np.ndarray = np.concatenate(
            [grp, np.zeros(self.context.total_periode - len(grp))]
        )
        self.gamma = context.grp_to_gamma(np.array(self.grp))
        self.memorization = self.morgensztern_fct(self.gamma)

    @classmethod
    def from_gamma(cls, context, gamma):
        """Construit une campagne à partir de parts de budget (gamma).

        Parameters
        ----------
        context : Context
            Contexte de la campagne.
        gamma : array-like
            Parts du budget GRP par période.

        Returns
        -------
        Campaign
            Campagne dont les GRP valent ``gamma * grp_budget``.
        """
        # for g in gamma:
        #     if g not in context.authorized_gamma:
        #         raise ValueError(
        #             f"Invalid gamma value {g}. "
        #             f"Valid values are: {context.authorized_gamma}"
        #         )

        # grp = np.array(
        #     [context.authorized_grp[context.authorized_gamma.index(g)] for g in gamma]
        # )
        grp = context.gamma_to_grp(np.array(gamma))
        return cls(context, grp)

    # @property
    # def idx_mask(self):
    #     return np.where(np.array(self.mask, dtype=bool))[0]

    def __repr__(self):
        msg = (
            f"Campaign(grp={self.grp},\n"
            f"\t  gamma ={self.gamma},\n"
            f"\t  memorization={self.memorization})"
        )
        return msg

    def constraints_validation(self):
        """Évalue les contraintes de budget et de mémorisation.

        Returns
        -------
        tuple[float, np.ndarray, np.ndarray]
            Somme des GRP, masque « mémorisation >= objectif » et masque
            « mémorisation <= objectif + tolérance », par période.
        """
        return (
            self.grp.sum(),
            self.memorization >= self.context.memorization_objective,
            self.memorization
            <= self.context.memorization_objective + self.context.tolerance,
        )


class OptimizeCampaign:
    """Classe représentant une campagne optimisée avec un support et des GRP optimaux."""

    def __init__(
        self,
        campaign: Campaign,
        integral: float,
    ):
        self.campaign = campaign
        self.integral = integral

        self.constraints = self.campaign.constraints_validation()

    @property
    def plot(self):
        """Objet de tracé associé à la campagne optimisée.

        Returns
        -------
        CampaignPlot
            Vue de tracé de cette campagne.
        """
        # Import différé : CampaignPlot hérite d'OptimizeCampaign, donc
        # memodememo.utils.plotting doit importer ce module à l'exécution.
        from memodememo.utils.plotting import (  # pylint: disable=import-outside-toplevel,cyclic-import
            CampaignPlot,
        )

        return CampaignPlot(self)

    def __repr__(self):
        msg = self.campaign.__repr__()

        msg += "\n\t  constraints : "
        msg += "\n\t\t ".join(f"{c}" for c in self.constraints)
        return msg

    @property
    def is_feasible(self):
        """Indique si les contraintes de mémorisation sont respectées après la charge.

        Returns
        -------
        bool
            ``True`` si plancher et plafond sont respectés sur toutes les périodes
            suivant la période de charge.
        """
        feasible = True  # abs(constraints[0] - 1.0) >= 0.0
        for c in self.constraints[1:]:
            feasible = feasible and np.all(c[self.campaign.context.charge_periode :])
        return feasible
