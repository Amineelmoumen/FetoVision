"""Logique partagée entre l'IA et le backend FetoVision.

Ce paquet ne dépend PAS de PyTorch : uniquement numpy, OpenCV et (pour
l'inférence) onnxruntime. Le backend peut donc l'utiliser dans une image
Docker légère, et l'équipe IA l'utilise pour garantir que le prétraitement
est identique à l'entraînement et en production.
"""

__version__ = "0.1.0"
