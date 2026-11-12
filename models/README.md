# Modèles

- `planes/<run>/` et `hc18/<run>/` : sorties des entraînements (`best.pt`, historique, résultats,
  matrices de confusion). Non versionnés dans Git.
- `onnx/` : modèles exportés pour le backend (`planes.onnx`, `hc18_unet.onnx` et leurs fichiers
  `.json` de prétraitement), produits par `python -m fetovision_ai.export_onnx <best.pt>`.

L'export exige le marqueur `trained_from_scratch: true` écrit par nos scripts
d'entraînement. Il vérifie des lots de 1 et 3 images : les sorties ONNX doivent avoir
la même forme que PyTorch, être finies et présenter un écart absolu maximal inférieur
à `1e-3`. Un export refusé conserve le modèle et ses métadonnées déjà installés.

Tous les modèles sont entraînés from scratch : aucun poids pré-entraîné n'est autorisé
(`fetovision_ai.guard` bloque leur téléchargement).
