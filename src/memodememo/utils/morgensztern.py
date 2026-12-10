"""Module for calculating memorization, dememorization,
and rememorization based on advertising exposure."""

import numpy as np


def grp_for_a_week(score: float, grp: float) -> float:
    """Compute the advertising pressure (GRP) for a given week.

    Parameters
    ----------
    score : float
        Weekly weight applied to the GRP (share of the total GRP
        allocated to the week).
    grp : float
        Gross Rating Points, i.e. the total advertising pressure.

    Returns
    -------
    float
        GRP allocated to the week, ``score * grp``.
    """
    return score * grp


def average_contacts(grp: float, coverage: float) -> float:
    """Compute the average number of contacts per reached individual.

    Parameters
    ----------
    grp : float
        Gross Rating Points (advertising pressure).
    coverage : float
        Coverage, i.e. the share of the target population reached at
        least once. Must be non-zero.

    Returns
    -------
    float
        Average number of contacts, ``grp / coverage``.
    """
    return grp / coverage


def memorization(beta: float, average_contact: float) -> float:
    """Compute the memorization rate after a number of contacts.

    Parameters
    ----------
    beta : float
        Morgensztern beta coefficient, i.e. the probability of
        memorizing the message after a single contact, in ``[0, 1]``.
    average_contact : float
        Cumulated average number of contacts.

    Returns
    -------
    float
        Memorization rate, ``1 - (1 - beta) ** average_contact``.
    """
    value = 1 - (1 - beta) ** average_contact
    return value


def dememorization(
    initial_memo_percentage: float, contact_cumules: float, semaines_sans_contact: int
) -> float:
    """Compute the residual memorization after weeks without contact.

    Parameters
    ----------
    initial_memo_percentage : float
        Memorization rate reached at the last week with contact,
        in ``[0, 1]``.
    contact_cumules : float
        Cumulated average number of contacts so far.
    semaines_sans_contact : int
        Number of consecutive weeks without any contact.

    Returns
    -------
    float
        Decayed memorization rate, in ``[0, 1]``.

    Notes
    -----
    The forgetting factor is ``n * (n + 1) / 2`` where ``n`` is the
    number of weeks without contact, and the memorization becomes
    ``1 - (1 - m0) ** (c / (c + n * (n + 1) / 2))``.
    """
    forgetting_factor = (semaines_sans_contact * (semaines_sans_contact + 1)) / 2
    exponent = contact_cumules / (contact_cumules + forgetting_factor)
    value = 1 - (1 - initial_memo_percentage) ** exponent
    return value


def calculate_theta(
    weeks_without_contact: int, beta: float, total_contacts: float
) -> float:
    """Compute the rememorization coefficient theta.

    Theta is the probability for an individual who has forgotten the
    message to memorize it again after a new contact.

    Parameters
    ----------
    weeks_without_contact : int
        Number of consecutive weeks without any contact.
    beta : float
        Morgensztern beta coefficient, in ``[0, 1]``.
    total_contacts : float
        Cumulated average number of contacts so far.

    Returns
    -------
    float
        Rememorization coefficient theta, in ``[beta, 1]``.
    """
    return beta ** (
        weeks_without_contact
        / (weeks_without_contact + 2 * (total_contacts + 1) * (total_contacts + 2))
    )


def rememorization(
    initial_memo_percentage: float,
    total_contacts: float,
    weeks_without_contact: int,
    beta: float,
    residual_recall: float,
    grp_for_this_week: float,
) -> float:
    """Compute the memorization rate when contacts resume after a pause.

    The population is split into three groups: those who still
    remember the message, those who have forgotten it, and those who
    have never memorized it.

    Parameters
    ----------
    initial_memo_percentage : float
        Memorization rate reached at the last week with contact,
        in ``[0, 1]``.
    total_contacts : float
        Cumulated average number of contacts so far.
    weeks_without_contact : int
        Number of consecutive weeks without any contact before the
        current week.
    beta : float
        Morgensztern beta coefficient, in ``[0, 1]``.
    residual_recall : float
        Memorization rate of the previous week (after dememorization),
        i.e. the share of individuals still remembering the message.
    grp_for_this_week : float
        Advertising pressure (GRP) of the current week.

    Returns
    -------
    float
        Memorization rate for the current week, in ``[0, 1]``.

    See Also
    --------
    calculate_theta : Rememorization coefficient for forgotten individuals.
    """
    tp = residual_recall  # Ceux qui se souviennent encore
    theta = calculate_theta(weeks_without_contact, beta, total_contacts)
    w = (initial_memo_percentage - tp) * (
        1 - (1 - theta) ** grp_for_this_week
    )  # Ceux qui ont oublié
    e = (1 - initial_memo_percentage) * (
        1 - (1 - beta) ** grp_for_this_week
    )  # Ceux qui n'ont jamais été en contact
    return tp + w + e


def morgensztern(
    beta_adjusted: float,
    grp: float,
    coverage: float,
    gamma: np.ndarray,
) -> np.ndarray:
    """Simulate weekly memorization scores with the Morgensztern model.

    For each week, the memorization score is updated according to the
    advertising pressure:

    - first week with contact: :func:`memorization`;
    - consecutive week with contact: :func:`memorization` on the
      cumulated contacts;
    - week with contact after a pause: :func:`rememorization`;
    - week without contact: :func:`dememorization`.

    Parameters
    ----------
    beta_adjusted : float
        Adjusted Morgensztern beta coefficient, in ``[0, 1]``.
    grp : float
        Total Gross Rating Points of the campaign.
    coverage : float
        Coverage of the campaign, i.e. the share of the target
        population reached at least once. Must be non-zero.
    gamma : np.ndarray
        Weekly GRP distribution, in percent of ``grp`` (one value per
        week). A value of ``0`` means no advertising that week.

    Returns
    -------
    np.ndarray
        Memorization score for each week, same length as ``gamma``.

    Examples
    --------
    >>> gamma = np.array([50, 50, 0, 0, 100])
    >>> scores = morgensztern(0.1, 200.0, 0.8, gamma)
    >>> scores.shape
    (5,)
    """
    last_average_contact = 0.0
    last_memorization = 0.0
    nb_weeks_without_contact = 0
    calculated_scores: list[float] = []

    for i, nb_of_grp in enumerate(gamma):
        grp_this_week = grp_for_a_week(nb_of_grp, grp) / 100  # gamma[i] * grp
        average_contact_this_week = average_contacts(grp_this_week, coverage)

        if not last_average_contact:
            # Pas encore eu de contact
            if nb_of_grp > 0:
                # Première mémorisation
                score = memorization(beta_adjusted, average_contact_this_week)
                last_average_contact += average_contact_this_week
                last_memorization = score
                calculated_scores.append(score)
            else:
                calculated_scores.append(0)

        else:
            # A déjà eu des contacts
            if nb_of_grp > 0:
                if gamma[i - 1] > 0:
                    # Suite de mémorisation
                    new_average_contact = (
                        last_average_contact + average_contact_this_week
                    )
                    score = memorization(beta_adjusted, new_average_contact)
                    last_average_contact = new_average_contact
                    last_memorization = score
                    calculated_scores.append(score)
                else:
                    # Remémorisation après période sans contact
                    score = rememorization(
                        last_memorization,
                        last_average_contact,
                        nb_weeks_without_contact,
                        beta_adjusted,
                        calculated_scores[-1],
                        grp_this_week,
                    )
                    calculated_scores.append(score)
                    last_average_contact += average_contact_this_week
                    last_memorization = score
                    nb_weeks_without_contact = 0
            else:
                # Démémorisation
                nb_weeks_without_contact += 1
                score = dememorization(
                    last_memorization, last_average_contact, nb_weeks_without_contact
                )
                calculated_scores.append(score)

    return np.array(calculated_scores)


def morgensztern_from_beta(
    gamma: np.ndarray,
    grp_ref: float = 150,
    beta_base: float = 0.15,
    format_coeff: float = 1.0,
) -> np.ndarray:
    """Run :func:`morgensztern` from a base beta and a format coefficient.

    Convenience signature used by the optimizers in :mod:`memodememo.optimization.sa`
    and :mod:`memodememo.optimization.neopt`, with a full coverage.

    Parameters
    ----------
    gamma : np.ndarray
        Weekly GRP distribution, in share of ``grp_ref`` (one value per week).
    grp_ref : float, default 150
        Reference GRP: week ``w`` receives ``gamma[w] * grp_ref / 100`` contacts.
    beta_base : float, default 0.15
        Base Morgensztern beta coefficient.
    format_coeff : float, default 1.0
        Multiplicative format coefficient applied to ``beta_base``
        (the adjusted beta is capped at ``0.999``).

    Returns
    -------
    np.ndarray
        Memorization score for each week, same length as ``gamma``.
    """
    return morgensztern(
        beta_adjusted=min(beta_base * format_coeff, 0.999),
        grp=grp_ref,
        coverage=1.0,
        gamma=np.asarray(gamma, dtype=float),
    )
