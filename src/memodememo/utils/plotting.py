"""Visualisation des campagnes optimisées (mémorisation et GRP hebdomadaires)."""

import numpy as np
import matplotlib.pyplot as plt

from memodememo.utils.support import Campaign, Context, OptimizeCampaign

# Colors definition
COLORS = {
    "valid": "#2ca02c",
    "invalid": "#d62728",
    "memorisation": "#1f77b4",
    "grp": "#1f77b4",
    "target": "#ff7f0e",
    "charge": "#9467bd",
    "grp_min": "#2ca02c",
    "grp_max": "#d62728",
}


class CampaignPlot(OptimizeCampaign):
    """Campagne optimisée enrichie de méthodes de tracé.

    Parameters
    ----------
    campaign : OptimizeCampaign
        Campagne optimisée à représenter.
    """

    def __init__(self, campaign: OptimizeCampaign):
        super().__init__(
            campaign=campaign.campaign,
            integral=campaign.integral,
        )

    @property
    def weeks(self):
        """Indices des semaines de la campagne.

        Returns
        -------
        np.ndarray
            ``0, 1, ..., n_semaines - 1``.
        """
        return np.arange(len(self.campaign.grp))

    @property
    def memo(self):
        """Mémorisation en pourcentage, précédée de la semaine 0 (0 %).

        Returns
        -------
        np.ndarray
            Score de mémorisation (%) par semaine.
        """
        return 100 * np.concatenate(([0], self.campaign.memorization))

    # ── Plot support ───────────────────────────────────────────────────────────────────
    def plot_results(self):
        """Trace la mémorisation et les GRP hebdomadaires avec leurs contraintes."""
        grp = np.concatenate(([0], self.campaign.grp))
        weeks = np.arange(len(self.memo))

        # Couleur de chaque point selon validation des contraintes de mémorisation
        c_floor = np.asarray(self.constraints[1], dtype=bool)
        c_ceil = np.asarray(self.constraints[2], dtype=bool)
        valid_tail = c_floor & c_ceil
        valid_tail = np.concatenate(([False], valid_tail))

        point_colors = np.where(valid_tail, COLORS["valid"], COLORS["invalid"])
        # point_colors[:n0] = "#7f7f7f"  # période de charge (hors validation maintien)

        fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 8))
        fig.tight_layout(pad=4.0)

        # --- mémorisation plot ---
        axes[0].plot(weeks, self.memo, color=COLORS["memorisation"], alpha=0.6)
        axes[0].scatter(weeks, self.memo, c=point_colors, zorder=3)
        axes[0].set_title("Mémorisation au fil des semaines")
        axes[0].set_xlabel("Semaines")
        axes[0].set_ylabel("Score de mémorisation (%)")
        axes[0].grid()

        # --- Nombre de GRP hebdomadaire plot ---
        axes[1].plot(weeks, grp, color=COLORS["grp"], alpha=0.6)
        axes[1].scatter(weeks, grp, c=point_colors, zorder=3)
        axes[1].set_title("Nombre de GRP hebdomadaire")
        axes[1].set_xlabel("Semaines")
        axes[1].set_ylabel("Nombre de GRP")
        axes[1].grid()

        # --- Annotations et lignes de référence ---
        axes[0].set_title(
            f"Support : {self.campaign.grp.astype(int)}  |  Intégrale : {self.integral * 100}%"
        )
        axes[0].axhline(
            y=100 * self.campaign.context.memorization_objective,
            color=COLORS["target"],
            linestyle="--",
            label="Objectif de mémorisation",
        )
        axes[0].axvline(
            x=self.campaign.context.charge_periode,
            color=COLORS["charge"],
            linestyle="--",
            label="Période de charge",
        )

        axes[0].fill_between(
            x=[self.campaign.context.charge_periode, len(self.campaign.grp)],
            y1=100 * self.campaign.context.memorization_objective,
            y2=100
            * (
                self.campaign.context.memorization_objective
                + self.campaign.context.tolerance
            ),
            color=COLORS["target"],
            alpha=0.2,
            label="Tolérance de mémorisation",
        )
        axes[0].legend()

        axes[1].axhline(
            y=self.campaign.context.grp_min,
            color=COLORS["grp_min"],
            linestyle="--",
            label="GRP min",
        )
        axes[1].axhline(
            y=self.campaign.context.grp_max,
            color=COLORS["grp_max"],
            linestyle="--",
            label="GRP max",
        )
        axes[1].axvline(
            x=self.campaign.context.charge_periode,
            color=COLORS["charge"],
            linestyle="--",
            label="Période de charge",
        )
        axes[1].legend()


def main():
    """Exemple d'utilisation avec des données fictives."""
    context = Context()
    campaign_base = Campaign(
        context=context,
        grp=np.array([270, 0, 180, 360]),
    )

    campaign = OptimizeCampaign(
        campaign=campaign_base,
        integral=0.75,
    )
    CampaignPlot(campaign).plot_results()
    plt.show()


if __name__ == "__main__":
    main()
