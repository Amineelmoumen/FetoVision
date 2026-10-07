# Modèles

- `planes/<run>/` et `hc18/<run>/` : sorties des entraînements (`best.pt`, historique, résultats,
  matrices de confusion). Non versionnés dans Git.
- `onnx/` : modèles exportés pour le backend (`planes.onnx`, `hc18_unet.onnx` et leurs fichiers
  `.json` de prétraitement), produits par `python -m fetovision_ai.export_onnx <best.pt>`.

Tous les modèles sont entraînés from scratch : aucun poids pré-entraîné n'est autorisé
(`fetovision_ai.guard` bloque leur téléchargement).
