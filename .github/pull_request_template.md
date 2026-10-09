## Changement

Décrire le problème et le résultat obtenu.

## Tâche ou exigence

Issue liée et/ou identifiant du cahier des charges :

## Vérifications

- [ ] `ruff check .` et `python -m pytest -q` passent en local (ou raison précise si non applicables).
- [ ] Interface modifiée : pages vérifiées dans le navigateur et tests `frontend/tests` à jour.
- [ ] Modèles initialisés aléatoirement ; aucun poids pré-entraîné introduit.
- [ ] Aucun secret, donnée de patiente ou poids de modèle ajouté à Git.
- [ ] Données : catalogue (`data/catalog.yaml`, `data/README.md`) à jour ; rien de modifié à la main dans `data/metadata`, `data/splits`, `data/sample`.
- [ ] Dépendances modifiées : verrous régénérés avec `python scripts/update_locks.py`.
- [ ] Documentation et configurations mises à jour si nécessaire.

Résultats des commandes et limites connues :
