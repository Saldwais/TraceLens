"""TraceLens: offline comparisons of supplied interpretability observations."""
from .core import compare, load_csv

__all__ = ["compare", "load_csv"]
__version__ = "0.2.0"
