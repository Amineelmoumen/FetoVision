# Décision 0001 : entraîner tous les modèles from scratch

- Date : 7 octobre 2026
- Statut : accepté par le porteur de projet
- Source : instruction explicite d'Amine lors de la préparation du dépôt

## Décision

Chaque modèle apprend depuis des poids initialisés aléatoirement. Les architectures
U-Net, ResNet, EfficientNet, ConvNeXt, nnU-Net et YOLO peuvent être utilisées avec cette
initialisation. Aucun poids ImageNet, FetalCLIP, MobileFetalCLIP, SAM pré-entraîné ou
checkpoint tiers ne sert de point de départ.

Cette décision remplace les propositions de pré-entraînement du cahier des charges
original, notamment OS6 et les sections 8.6 et 9.2. Le PDF original est conservé sans
modification pour assurer la traçabilité. La version 2.0 du cahier des charges
(`docs/specifications/Cahier_des_charges_FetoVision_v2.md`) aligne OS6 sur une comparaison
d'architectures entraînées from scratch.

## Application dans le code

- Classifieurs torchvision construits avec `weights=None`.
- Détection YOLO construite depuis un fichier d'architecture `.yaml`, avec
  `pretrained=False` à l'entraînement.
- Garde-fou `fetovision_ai.guard.enforce_from_scratch()` conservé.
- Tests du blocage des téléchargements et du fonctionnement des architectures conservés.
- Contrôle statique à chaque pull request (`tests/test_project_rules.py`, job « Règles
  FetoVision ») : code, notebooks, scripts et configurations ne doivent charger aucun poids.

Le garde-fou couvre les fonctions de téléchargement des bibliothèques déjà importées ;
la revue de code reste nécessaire pour contrôler les chargements directs de fichiers locaux
et les nouvelles bibliothèques. Seuls les checkpoints produits par l'équipe depuis des
poids aléatoires peuvent être repris ou exportés en ONNX pour l'application.

## Conséquences

Les comparaisons portent sur les architectures, les augmentations et les protocoles
d'entraînement. Les temps de calcul et la qualité des données doivent être mesurés dans
les baselines. Chaque expérience documente la provenance des poids et le découpage des données.
