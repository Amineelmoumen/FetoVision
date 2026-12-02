# Modèles

- `planes/<run>/`, `hc18/<run>/`, `hc18_structures/<run>/` et `acouslic/<run>/` : sorties des
  entraînements (`best.pt`, historique, résultats, matrices de confusion). Non versionnés dans Git.
- `onnx/` : modèles exportés pour le backend, produits par `python -m fetovision_ai.export_onnx <best.pt>` :

  | Fichier | Module | Sortie du réseau |
  |---|---|---|
  | `planes.onnx` | M1 | 6 plans (softmax) |
  | `hc18_unet.onnx` | M2 | tête (1 canal, sigmoïde) |
  | `structures_unet.onnx` | M2, M5 | fond, cerveau, CSP, ventricules (4 canaux, softmax) |
  | `abdomen_unet.onnx` | M3 | fond, abdomen optimal, abdomen sous-optimal (3 canaux, softmax) |

  Chaque `.onnx` a son fichier `.json` : taille d'entrée, normalisation, classes et activation.

Tous les modèles sont entraînés from scratch : aucun poids pré-entraîné n'est autorisé
(`fetovision_ai.guard` bloque leur téléchargement).
