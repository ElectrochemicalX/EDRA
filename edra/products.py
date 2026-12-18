"""The product table of the engine (engine/edra_products.py), for the app."""
import sys

from .config import PROJECT_ROOT

_ENGINE = PROJECT_ROOT / "engine"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

from edra_products import *  # noqa: E402,F401,F403
from edra_products import (C1, C2PLUS, CATALYSTS, DERIVED, DERIVED_LABELS, LIQUID_GROUP_COLORS,  # noqa: E402,F401
                          LIQUIDS, ORDER, PRODUCTS, SPLIT_ORDER, Liquid, Product, add_derived,
                          catalyst_key, headline_order, label, liquid, liquid_label, of_means, present,
                          target, target_of)
