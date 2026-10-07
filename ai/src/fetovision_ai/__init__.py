"""FetoVision - IA : classification des plans et segmentation biométrique, from scratch."""
import os

# MONAI importe MLflow s'il est installé : on coupe ses messages d'information inutiles
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = "0.1.0"
