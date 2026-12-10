"""Tests du modèle MINLP Pyomo (:mod:`memodememo.optimization.minlp`)."""

import pytest
from pyomo.common.errors import PyomoException

from memodememo import Context
from memodememo.optimization.minlp import build_model


@pytest.mark.xfail(
    raises=PyomoException,
    strict=True,
    reason="morgensztern branche sur les valeurs de gamma : non exprimable en Pyomo",
)
def test_build_model():
    build_model(Context(total_periode=5))
