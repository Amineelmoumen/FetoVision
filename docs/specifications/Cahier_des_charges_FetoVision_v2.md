# Cahier des charges — FetoVision

**Plateforme intelligente de suivi prénatal par vision artificielle : reconnaissance des plans
échographiques, biométrie fœtale automatisée et dépistage assisté d'anomalies**

EMSI Marrakech — École Marocaine des Sciences de l'Ingénieur\
5e année · Ingénierie Informatique et Réseaux (IIR) · Option Intelligence Artificielle & Data Science\
Projet Capstone · Année universitaire 2026–2027

| | |
|---|---|
| Réalisé par | Amine El Moumen, Ilyass Rbaai, Safa Agoumi, Manal Hebri, Badr-Eddine Ait Ben Ijja |
| Encadré par | M. Aniq |
| Version | **2.1 · 9 octobre 2026** — version mise à jour, soumise à validation |
| Versions précédentes | 2.0 du 8 octobre 2026 ; [1.0 du 7 octobre 2026](Cahier_des_charges_FetoVision.pdf), conservée sans modification |

## Fiche d'identification du document

Cette version 2.1 remplace la version 2.0 du 8 octobre 2026. La version 1.0 du 7 octobre est
conservée sans modification.

| Rubrique | Valeur |
|---|---|
| Projet | FetoVision : plateforme intelligente de suivi prénatal par vision artificielle |
| Type de document | Cahier des charges |
| Cadre | Projet Capstone, 5e année IIR, option Intelligence Artificielle & Data Science, EMSI Marrakech, 2026–2027 |
| Équipe | Amine El Moumen, Ilyass Rbaai, Safa Agoumi, Manal Hebri, Badr-Eddine Ait Ben Ijja |
| Encadrant | M. Aniq |
| Version | 2.1 · 9 octobre 2026 |
| Statut | Soumise à validation |

### Historique des versions

| Version | Date | Modifications |
|---|---|---|
| 2.1 | 9 octobre 2026 | Entraînement sur GPU gratuit (Kaggle, Colab) ; chaîne de prétraitement et effectifs des découpages ; protection de `main` conditionnée à GitHub Pro ; gestion des secrets ; nouveaux risques |
| 2.0 | 8 octobre 2026 | Pile FastAPI + Streamlit ; règle from scratch ; données vérifiées et versionnées ; organisation, planning et livrables ; intégration continue |
| 1.0 | 7 octobre 2026 | Création du document |

### Validation du document

| Rôle | Nom | Date | Signature |
|---|---|---|---|
| Équipe projet (représentant) | | | |
| Encadrant | M. Aniq | | |

## Sommaire

1. Présentation, contexte et objectifs
2. Périmètre
3. Acteurs et cas d'utilisation
4. Exigences fonctionnelles
5. Exigences non fonctionnelles
6. Données et prétraitement
7. Modèles et entraînement
8. Architecture
9. Critères d'évaluation et de recette
10. Organisation de l'équipe et qualité
11. Livrables et jalons
12. Contraintes, risques et conformité
13. Glossaire
14. Références
15. Annexe A — Changements par rapport à la version 2.0

## 1. Présentation, contexte et objectifs

FetoVision aide le praticien à lire une échographie fœtale 2D. Il reconnaît le plan, mesure le
fœtus, situe sa croissance et signale des anomalies ciblées, toujours sous validation médicale.

### 1.1 Intitulé

Intitulé retenu : **FetoVision, plateforme intelligente de suivi prénatal par vision
artificielle : reconnaissance des plans échographiques, biométrie fœtale automatisée et
dépistage assisté d'anomalies.**

Version courte pour la fiche officielle : « Suivi intelligent de la grossesse par analyse
automatique des échographies fœtales ». Version anglaise : « FetoVision: AI-assisted prenatal
monitoring through automated fetal ultrasound analysis ».

| Angle possible | Variante d'intitulé |
|---|---|
| Clinique | Aide au diagnostic prénatal par deep learning : de l'image échographique au rapport de croissance fœtale |
| Recherche | Généralisation des modèles de vision artificielle en échographie fœtale : du jeu européen au contexte africain |
| Produit | Assistant d'échographie obstétricale pour sages-femmes et centres de santé ruraux |

Le terme « dépistage assisté » est préféré à « diagnostic » : le système signale, le médecin
décide.

### 1.2 Équipe et encadrement

Le projet s'inscrit dans le Capstone de 5e année IIR, option Intelligence Artificielle & Data
Science, à l'EMSI Marrakech, année 2026–2027. L'équipe réunit cinq élèves-ingénieurs, encadrés
par M. Aniq ; les rôles figurent à la section 10. Le code, les données versionnées et la
documentation sont dans le dépôt GitHub privé `Amineelmoumen/FetoVision`.

### 1.3 Contexte

L'échographie est l'outil central du suivi de grossesse : elle date la grossesse, suit la
croissance du fœtus et dépiste des anomalies. Sa fiabilité dépend fortement de l'opérateur et de
l'expertise disponible.

Le Maroc a fortement réduit la mortalité maternelle : de 112 à 72,6 décès pour 100 000
naissances vivantes entre 2009-2010 et 2015-2016 [1]. La mortalité néonatale est descendue à 11
pour 1 000 naissances en 2022 [2], mais les écarts entre milieux urbain et rural persistent [3].

Lire une échographie fœtale exige de trouver le bon plan de coupe, de mesurer au millimètre
près et de repérer des signes discrets. La pénurie de sonographistes formés est mondiale [4], et
plus marquée hors des grands centres hospitaliers.

### 1.4 Problématique

> **Comment la vision artificielle peut-elle fiabiliser l'interprétation des échographies
> obstétricales et outiller le suivi de grossesse là où l'expertise manque ?**

Le sujet répond à un enjeu de santé publique concret au Maroc. Il mobilise un éventail
technique complet : classification, segmentation, détection, entraînement from scratch,
généralisation entre populations, MLOps et plateforme. Il s'appuie sur des jeux publics dont les
licences et les sommes de contrôle ont été vérifiées (section 6).

### 1.5 Objectifs

Objectif général : concevoir, entraîner et déployer une plateforme d'aide au suivi prénatal qui,
à partir d'une image échographique 2D, reconnaît le plan, mesure le fœtus, estime l'âge
gestationnel et la croissance, signale des anomalies ciblées et archive un suivi validé par le
médecin. Tous les modèles sont entraînés par l'équipe, à partir de poids aléatoires.

| Code | Objectif spécifique | Indicateur de réussite |
|---|---|---|
| OS1 | Reconnaître le plan échographique (6 classes, 3 sous-plans cérébraux) | F1 macro sur le test officiel de FETAL_PLANES_DB ; écart mesuré sur le jeu africain |
| OS2 | Mesurer le PC, le BIP et le PA en millimètres | Erreur absolue moyenne en mm, comparée aux classements HC18 et ACOUSLIC-AI |
| OS3 | Estimer l'âge gestationnel et l'EPF, puis situer la croissance (Hadlock 1991 aujourd'hui, INTERGROWTH-21st visé) | Erreur d'âge gestationnel en jours ; percentiles conformes aux références publiées |
| OS4 | Signaler les anomalies ciblées : ventriculomégalie, anomalies cérébrales, plan de clarté nucale | Sensibilité, spécificité, AUC |
| OS5 | Garantir la validation médicale et la traçabilité de chaque résultat | Aucun résultat archivé sans validation ; journal des actions complet |
| OS6 | Comparer des architectures entraînées from scratch et mesurer l'apport des augmentations propres à l'échographie | Tableau comparatif à découpage identique : performance, robustesse sur le jeu africain, temps et mémoire d'entraînement |
| OS7 | Livrer une plateforme démontrable de bout en bout | Scénario de recette exécuté lors de la soutenance |

## 2. Périmètre

Le périmètre compte sept modules : six modules d'intelligence artificielle (M1 à M6) et la
plateforme qui les intègre (M7).

### 2.1 Modules inclus

| Module | Fonction | Résultat pour le praticien | Données |
|---|---|---|---|
| M1 · Plan échographique | Classification : abdomen, cerveau (3 sous-plans), fémur, thorax, col, autre | Plan reconnu et indice de confiance ; image rejetée si douteuse | FETAL_PLANES_DB [5], jeu africain [6] |
| M2 · Biométrie céphalique | Segmentation et ajustement d'ellipse | PC, BIP et DFO en mm | HC18 [7], Large Fetal Head Biometry [8] |
| M3 · Biométrie abdominale | Choix de la meilleure image et segmentation | PA en mm | ACOUSLIC-AI [9], FASS [13] |
| M4 · Âge et croissance | Formules de Hadlock, courbes de référence (Hadlock 1991, INTERGROWTH-21st visé) | Âge gestationnel, EPF, percentile, alerte petit ou gros pour l'âge | Sorties de M2 et M3 |
| M5 · Anomalies cérébrales | Segmentation des ventricules latéraux et détection multi-classes | Alerte « à contrôler » au-delà de 10 mm ; zone mise en évidence | Large Fetal Head Biometry [8], Roboflow [15] |
| M6 · Premier trimestre (option) | Détection de 9 structures du plan sagittal (11–14 SA) | Plan valide ou non pour mesurer la clarté nucale | Dataset for Fetus Framework [10] |
| M7 · Plateforme de suivi | API FastAPI et interface Streamlit | Dossier patiente, visites, courbes, compte rendu PDF validé | Résultats de M1 à M6 |

### 2.2 Extensions optionnelles

Si le planning le permet : l'angle de progression de la tête fœtale pendant le travail (jeu
PSFHS [11]) et le rapport cardiothoracique sur la vue des quatre cavités (jeu FOCUS [12]).

### 2.3 Hors périmètre

- Le diagnostic des cardiopathies congénitales, faute de jeu public étiqueté.
- Le suivi longitudinal sur données réelles : aucun jeu public ne suit le même fœtus sur
  plusieurs visites.
- L'analyse vidéo en temps réel pendant l'examen.
- La certification du logiciel comme dispositif médical.
- Tout modèle pré-entraîné : poids ImageNet, modèles de fondation, checkpoints tiers.

## 3. Acteurs et cas d'utilisation

Le médecin décide en dernier : la sage-femme prépare le dossier et les images, l'IA propose, le
médecin valide, corrige ou rejette.

### 3.1 Acteurs

| Acteur | Rôle dans le système |
|---|---|
| Médecin (gynécologue-obstétricien ou radiologue) | Consulte les résultats et leurs explications ; valide, corrige ou rejette chaque mesure ; signe le compte rendu |
| Sage-femme | Crée le dossier, téléverse les images et consulte les résultats ; la validation finale reste au médecin |
| Administrateur | Gère les comptes, les rôles et les paramètres ; consulte le journal d'audit |
| Patiente | Bénéficiaire du suivi ; reçoit le compte rendu validé, sans accès direct à la plateforme dans cette version |
| Moteur d'IA | Exécute le pipeline d'analyse (modèles ONNX servis par l'API) et renvoie mesures, scores de confiance et explications |

### 3.2 Cas d'utilisation principaux

| Code | Cas d'utilisation | Acteur principal |
|---|---|---|
| UC1 | Créer ou consulter un dossier patiente (code pseudonyme, jamais de nom) | Sage-femme, médecin |
| UC2 | Téléverser une image (fichier DICOM ou PNG, ou envoi depuis le serveur DICOM) | Sage-femme, médecin |
| UC3 | Lancer l'analyse automatique | Sage-femme, médecin |
| UC4 | Consulter les résultats, les scores de confiance et les explications visuelles | Médecin |
| UC5 | Valider, corriger ou rejeter un résultat | Médecin |
| UC6 | Consulter l'historique des visites et les courbes de croissance | Médecin, sage-femme |
| UC7 | Générer et télécharger le compte rendu PDF | Médecin |
| UC8 | Gérer les comptes utilisateurs et les rôles | Administrateur |

## 4. Exigences fonctionnelles

Les 19 exigences fonctionnelles sont inchangées depuis la version 2.0 : 14 essentielles,
3 souhaitables et 2 optionnelles.

Une exigence **essentielle** est requise pour la soutenance ; une exigence **souhaitable** est
prévue si le planning le permet ; une exigence **optionnelle** est une extension. Chaque
identifiant est repris dans la recette (section 9) ; l'avancement est suivi dans
`docs/ROADMAP.md`.

| ID | Exigence | Module | Priorité |
|---|---|---|---|
| EF-01 | Téléverser une image échographique 2D au format DICOM ou PNG et la rattacher à une visite | M7 | Essentielle |
| EF-02 | Anonymiser l'image et extraire l'échelle en millimètres par pixel | Prétraitement | Essentielle |
| EF-03 | Reconnaître le plan parmi 6 classes et 3 sous-plans cérébraux, avec un indice de confiance | M1 | Essentielle |
| EF-04 | Rejeter une image douteuse ou hors distribution et demander une nouvelle acquisition | M1 | Essentielle |
| EF-05 | Segmenter la tête fœtale et mesurer le PC et le BIP en millimètres | M2 | Essentielle |
| EF-06 | Sélectionner la meilleure image d'un balayage et mesurer le PA en millimètres | M3 | Essentielle |
| EF-07 | Calculer l'âge gestationnel et l'EPF, puis le percentile (Hadlock 1991 ; INTERGROWTH-21st visé) | M4 | Essentielle |
| EF-08 | Signaler un fœtus petit ou gros pour l'âge gestationnel | M4 | Essentielle |
| EF-09 | Mesurer les ventricules latéraux et signaler toute valeur supérieure à 10 mm | M5 | Essentielle |
| EF-10 | Détecter des anomalies cérébrales multi-classes, en preuve de concept | M5 | Souhaitable |
| EF-11 | Vérifier la conformité du plan sagittal du premier trimestre pour la mesure de la clarté nucale | M6 | Optionnelle |
| EF-12 | Afficher, pour chaque résultat, le masque, la carte Grad-CAM et le score de confiance | Explicabilité | Essentielle |
| EF-13 | Permettre au médecin de valider, corriger ou rejeter chaque résultat avant archivage | Validation | Essentielle |
| EF-14 | Gérer le dossier patiente et l'historique des visites | M7 | Essentielle |
| EF-15 | Tracer les courbes de croissance visite après visite | M7 | Essentielle |
| EF-16 | Générer un compte rendu PDF validé par le médecin | M7 | Essentielle |
| EF-17 | Gérer les comptes et les rôles : médecin, sage-femme, administrateur | M7 | Souhaitable |
| EF-18 | Recevoir les images depuis un serveur DICOM de test (Orthanc) | M7 | Souhaitable |
| EF-19 | Mesurer l'angle de progression (PSFHS) et le rapport cardiothoracique (FOCUS) | Extensions | Optionnelle |

## 5. Exigences non fonctionnelles

La version 2.1 précise deux exigences (ENF-06 et ENF-12) et en ajoute une sur la gestion des
secrets (ENF-13).

| ID | Catégorie | Exigence |
|---|---|---|
| ENF-01 | Sécurité et confidentialité | Anonymisation systématique des images, accès authentifié par rôle, échanges chiffrés (HTTPS), aucune donnée nominative dans les jeux d'entraînement ni dans le dépôt |
| ENF-02 | Sûreté clinique | Aucun résultat archivé sans validation médicale ; mention « aide à la décision » sur chaque écran et chaque compte rendu |
| ENF-03 | Explicabilité | Chaque alerte est accompagnée d'une explication visuelle et d'un niveau de confiance |
| ENF-04 | Traçabilité | Journal horodaté des analyses, validations et corrections, avec la version du modèle utilisée |
| ENF-05 | Performance | Temps d'analyse par image compatible avec une consultation ; cible chiffrée à fixer avec l'encadrant |
| ENF-06 | Reproductibilité | Catalogue des données versionné (sources, licences, MD5), découpages par patiente versionnés, graines fixées, suivi des expériences (MLflow), versionnage des données transformées (DVC). **Un entraînement sur GPU distant (Kaggle, Colab) utilise les mêmes scripts, configurations et découpages qu'en local** |
| ENF-07 | Robustesse | Évaluation séparée sur le jeu africain ; rejet des images hors distribution |
| ENF-08 | Portabilité | Déploiement complet (PostgreSQL, API, interface) par Docker Compose en une seule commande |
| ENF-09 | Interopérabilité | Lecture des fichiers DICOM et échange avec un serveur PACS de test (Orthanc) |
| ENF-10 | Ergonomie | Interface en français, utilisable sur ordinateur et tablette ; test d'utilisabilité (questionnaire SUS) avec au moins un praticien |
| ENF-11 | Conformité | Respect de la loi n° 09-08 pour toute donnée réelle [20], des licences des jeux de données et de la règle from scratch |
| ENF-12 | Qualité logicielle | Toute modification de `main` passe par une pull request relue et approuvée, fusionnée par squash ; l'intégration continue doit être verte avant la fusion. **La protection technique de `main` est activée dès que le compte propriétaire passe à GitHub Pro** |
| ENF-13 | Gestion des secrets | **Aucun mot de passe, jeton ou clé dans Git ni dans les sorties des notebooks. Les jetons GitHub sont personnels, à portée minimale et à durée courte, rangés dans les secrets de Kaggle ou Colab, et révoqués dès qu'ils sont exposés** |

## 6. Données et prétraitement

L'entraînement utilise les jeux publics complets, environ 2,3 Go pour les trois jeux utilisés
aujourd'hui. Git ne contient que leurs métadonnées, les découpages par patiente et un
échantillon de 18 fichiers (2 Mo) pour les tests et la démonstration.

> **Les données existent.** Les jeux retenus couvrent les modules M1 à M6. Pour HC18,
> FETAL_PLANES_DB et le jeu africain, la licence (CC BY 4.0), les fichiers et leurs sommes MD5
> ont été revérifiés le 8 octobre 2026 auprès de Zenodo. Les jeux sont riches pour les plans et
> la biométrie, plus minces pour les pathologies, et aucun n'est marocain.

### 6.1 Jeux principaux

| Jeu | Contenu | Volume | Module | Licence |
|---|---|---|---|---|
| FETAL_PLANES_DB (Barcelone) [5] | 6 classes de plans dont 3 sous-plans cérébraux ; découpage officiel par patiente | 12 400 images, 1 792 patientes, 2,1 Go | M1 | CC BY 4.0 |
| Plans fœtaux africains [6] | 4 plans ; 5 pays (Algérie, Égypte, Ghana, Malawi, Ouganda) | environ 450 images, 42,8 Mo | M1 (test externe) | CC BY 4.0 |
| HC18 (Radboudumc) [7] | Tête, contour du PC annoté, taille du pixel (0,05 à 0,39 mm) | 999 images annotées (806 patientes) + 335 de test, 176,5 Mo | M2, M4 | CC BY 4.0 |
| Large Fetal Head Biometry [8] | Cerveau, cavum du septum pellucidum, ventricules latéraux ; taille du pixel | 3 832 images | M2, M5 | CC BY 4.0 |
| ACOUSLIC-AI (MICCAI 2024) [9] | Balayages à l'aveugle avec une sonde portable ; masques et PA de référence | 300 cas, 37,9 Go | M3 | CC BY-NC-SA 4.0 |
| Dataset for Fetus Framework [10] | Plans sagittaux de 11 à 14 SA, 9 structures dont la clarté nucale | 1 528 images + 156 en test externe | M6 | CC BY 4.0 |

### 6.2 Jeux complémentaires et jeux écartés

| Jeu | Contenu | Usage | Licence |
|---|---|---|---|
| PSFHS [11] | 1 358 images transpérinéales ; symphyse pubienne et tête segmentées | Angle de progression | à vérifier |
| FOCUS [12] | 300 vues des quatre cavités ; cœur et thorax segmentés | Rapport cardiothoracique | à vérifier |
| FASS [13] | Aorte, veine ombilicale, estomac et foie segmentés ; 169 patientes | Contrôle du plan abdominal (M3) | à vérifier |
| Fetal Planes & Organs [14] | 11 plans et 18 structures ; 215 patientes | Plans supplémentaires pour M1 | à vérifier |

Une licence « à vérifier » est relue avant tout usage, puis reportée dans `data/catalog.yaml`.
Le jeu Roboflow fetal-brain [15] (1 391 images, 14 classes d'anomalies) sert de preuve de
concept seulement : ses images déjà augmentées doivent être regroupées par image d'origine avant
tout découpage. L'Ultrasound Fetus Dataset [16], trop peu décrit, est écarté.

### 6.3 Lacunes

| Lacune | Conséquence | Réponse retenue |
|---|---|---|
| Cardiopathies congénitales | Aucun grand jeu public étiqueté | Hors périmètre ; seule la biométrie cardiaque (FOCUS) est envisagée |
| Suivi longitudinal | Aucun jeu ne suit le même fœtus sur plusieurs visites | Historique démontré avec des parcours simulés |
| Longueur fémorale | Aucun jeu public avec masques et échelle | EPF par une formule tête et abdomen, ou petit lot annoté par l'équipe |
| Données marocaines | Performance locale inconnue | Test sur le jeu africain ; validation locale via un partenariat hospitalier |

### 6.4 Découpages par patiente

Une patiente n'apparaît jamais dans deux parties : sinon des images d'une même grossesse se
retrouvent à l'entraînement et au test. Les découpages sont calculés avec la graine 42 et
versionnés dans `data/splits/` ; un test vérifie que le code produit exactement ces fichiers.

| Jeu | Entraînement | Validation | Test |
|---|---|---|---|
| HC18 (70 / 15 / 15 % des patientes) | 700 images, 564 patientes | 150 images, 121 patientes | 149 images, 121 patientes |
| FETAL_PLANES_DB (test officiel) | 6 050 images, 761 patientes | 1 079 images, 135 patientes | 5 271 images, 896 patientes |

Le jeu africain n'est jamais utilisé pour l'entraînement : il reste un test externe de
généralisation.

### 6.5 Organisation dans le dépôt

| Élément | Contenu | Dans Git |
|---|---|---|
| `data/catalog.yaml`, `data/README.md` | Tous les jeux : source, DOI, licence, fichiers et MD5, modules | Oui |
| `data/metadata/` | Métadonnées officielles : taille du pixel, PC de référence, plan, patiente, découpage officiel | Oui |
| `data/splits/` | Découpages par patiente (section 6.4) | Oui |
| `data/sample/` | 18 fichiers, 2 Mo, pris dans la partie test : tests automatiques et démonstration | Oui |
| `data/MANIFEST.csv` | Origine, licence et MD5 de chaque fichier versionné ; la CI refuse tout fichier inconnu | Oui |
| `data/raw/` | Jeux complets téléchargés et vérifiés par `scripts/download_data.py` | Non |
| `data/processed/` | Cache des masques HC18 | Non |

### 6.6 Chaîne de prétraitement

Le prétraitement est du code, appliqué à chaque lecture d'image. Les étapes 3 et 4 sont le même
code à l'entraînement et dans l'API : le modèle reçoit en production exactement ce qu'il a vu à
l'entraînement.

1. Téléchargement depuis Zenodo, sommes MD5 vérifiées, extraction dans `data/raw/`
   (`scripts/download_data.py`).
2. HC18 : contours d'ellipse convertis une fois en masques pleins, mis en cache dans
   `data/processed/` (`core/fetovision_core/biometry.py`, `ai/src/fetovision_ai/data/hc18.py`).
3. Lecture en niveaux de gris et redimensionnement : 384 × 256 pour la segmentation, 224 × 224
   avec bandes noires pour la classification (`core/fetovision_core/imaging.py`).
4. Normalisation par image (z-score), plus robuste aux différences entre échographes.
5. Augmentations à l'entraînement seulement : retournements, rotations et zoom, luminosité et
   contraste, flou ; même transformation géométrique pour l'image et son masque
   (`ai/src/fetovision_ai/data/transforms.py`).
6. Classes déséquilibrées : poids inversement proportionnels à la fréquence
   (`ai/src/fetovision_ai/data/planes.py`).

Reste à compléter pour EF-02 : l'anonymisation des fichiers DICOM et la lecture de l'échelle
dans leurs métadonnées.

## 7. Modèles et entraînement

Tous les modèles apprennent depuis des poids aléatoires, sur les seules données du projet. Ils
s'entraînent sur un GPU local ou sur un GPU gratuit (Kaggle, Colab), avec les mêmes scripts.

### 7.1 Règle from scratch

Les architectures connues sont autorisées (ResNet, EfficientNet, ConvNeXt, U-Net, nnU-Net,
YOLO…). Aucun poids ImageNet, aucun modèle de fondation et aucun checkpoint tiers ne sert de
point de départ (décision 0001) ; FetalCLIP [17] et MobileFetalCLIP [18] sont donc exclus.

La règle est contrôlée deux fois. À l'exécution, le garde-fou `fetovision_ai.guard` bloque tout
téléchargement de poids ; avant chaque fusion, la CI refuse tout chargement de poids
pré-entraînés. Seuls les checkpoints produits par l'équipe depuis une initialisation aléatoire
peuvent être repris ou exportés.

### 7.2 Architectures comparées

| Brique | Choix | Justification |
|---|---|---|
| Classification (M1) | Réseau léger maison (FetoNet), ResNet-18/34/50, EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny/Small | Mesurer l'apport de l'architecture et des augmentations sans pré-entraînement (OS6) |
| Segmentation (M2, M3, M5) | U-Net maison ; variantes MONAI (U-Net, Attention U-Net, U-Net++) ; nnU-Net v2 comme référence forte | Comparaison à découpage identique ; nnU-Net sert aussi de référence au challenge ACOUSLIC-AI |
| Détection (M5, M6) | YOLO (Ultralytics) construit depuis son fichier `.yaml`, sans poids `.pt` | Boîtes et classes, inférence rapide, conforme à la règle |
| Calculs cliniques (M4) | Formules de Hadlock (AG, EPF) [21–23], percentiles Hadlock 1991 ; INTERGROWTH-21st [24] à intégrer | Références cliniques publiées, sans apprentissage |
| Explicabilité | Grad-CAM, masques superposés, score de confiance | Le médecin voit sur quoi repose l'alerte |

Configurations par défaut (`ai/configs/`) : U-Net maison de 7,76 millions de paramètres, images
de 384 × 256, 100 époques, arrêt après 20 époques sans progrès. Pour la classification :
ResNet-18 de 11,17 millions de paramètres, images de 224 × 224, 60 époques, arrêt après 12.
Toute valeur se surcharge en ligne de commande, par exemple `train.epochs=150`.

### 7.3 Entraînement sur GPU gratuit

Le notebook `ai/notebooks/02_entrainement_gpu_colab_kaggle.ipynb` permet d'entraîner sans GPU
NVIDIA local. Il enchaîne :

1. le clone du dépôt privé avec un jeton rangé dans le secret `GITHUB_TOKEN`, jamais écrit sur le
   disque ;
2. l'installation de MONAI et MLflow aux versions verrouillées ;
3. le téléchargement des données (section 6.6) ;
4. un test rapide de 2 époques sur données synthétiques ;
5. la segmentation HC18, puis la classification des plans.

| Plateforme | Exécution | Résultats |
|---|---|---|
| Kaggle (recommandé) | GPU T4 en arrière-plan, navigateur fermé ; 12 h par session, 30 h de GPU par semaine ; compte vérifié par téléphone | Onglet Output : `models/` et `fetovision_resultats.zip` |
| Google Colab | GPU T4, onglet ouvert pendant tout l'entraînement | Google Drive, `MyDrive/FetoVision/models/` ; `best.pt` réécrit à chaque amélioration |

Chaque run produit `best.pt` et `results.json` (métriques de validation et de test). L'export
ONNX se fait en local (`python -m fetovision_ai.export_onnx`), puis l'application recharge les
modèles. Les poids restent hors de Git.

**État au 9 octobre 2026** : le test rapide est réussi sur un GPU Tesla T4 (PyTorch 2.11). Le
premier entraînement complet de M1 et M2 tourne sur Kaggle ; ses métriques alimenteront le
jalon J2.

### 7.4 Suivi des expériences

La configuration, la graine et le découpage de chaque run sont enregistrés avec ses résultats ;
les métriques et paramètres vont dans MLflow (`mlruns/`). Chaque expérience documente la
provenance de ses poids.

## 8. Architecture

Chaque image suit le même parcours, du contrôle du plan jusqu'à la validation médicale.
L'application, servie par Docker Compose, est séparée de l'entraînement : les modèles lui
arrivent en ONNX, en lecture seule.

### 8.1 Parcours d'une image

![Figure 1 — Parcours d'une image : le plan reconnu oriente l'image, le médecin valide en dernier.](figures/parcours.png)

*Figure 1 — Parcours d'une image : le plan reconnu oriente l'image, le médecin valide en dernier.*

Après anonymisation et calibration, M1 identifie le plan et écarte les images douteuses. Le plan
reconnu oriente l'image vers la tête (M2 et M5), l'abdomen (M3) ou le plan sagittal du premier
trimestre (M6). Les mesures alimentent les calculs cliniques (M4), présentés au médecin avec
leurs explications ; rien n'est archivé dans le dossier (M7) sans sa validation.

En production, l'échelle en millimètres vient des métadonnées DICOM ; pendant le développement,
elle vient des fichiers de HC18 et de Large Fetal Head Biometry.

### 8.2 Architecture logicielle

![Figure 2 — Architecture logicielle : entraînement, application et contrôles qualité.](figures/architecture.png)

*Figure 2 — Architecture logicielle : entraînement, application et contrôles qualité.*

L'API est la seule source de vérité : l'interface ne lit ni la base ni les modèles, elle appelle
l'API. L'entraînement produit des modèles ONNX que l'API charge en lecture seule, sans PyTorch.

| Brique | Choix | Justification |
|---|---|---|
| Export et inférence | ONNX et ONNX Runtime (modèle + fichier de prétraitement) | L'API n'embarque pas PyTorch ; image Docker légère |
| API | FastAPI, SQLAlchemy 2 (PostgreSQL ; SQLite en local), authentification JWT, ReportLab pour le PDF | Contrat d'API documenté (OpenAPI), seule source de vérité |
| Interface praticien | Streamlit, avec Altair pour les courbes ; appelle l'API, sans logique clinique propre | Même langage que le reste du projet (décision 0002) |
| Interopérabilité | Orthanc, serveur DICOM de test | Démonstration proche du flux hospitalier (souhaitable) |
| Déploiement | Docker Compose : PostgreSQL, API (port 8000) et interface (port 8501) | Portabilité (ENF-08) |
| Entraînement | PyTorch, MONAI, OpenCV ; Python 3.12 géré par uv, dépendances verrouillées par plateforme | Versions identiques sur chaque poste ; sur Kaggle ou Colab, MONAI et MLflow suivent le verrou, PyTorch est celui de la plateforme |

## 9. Critères d'évaluation et de recette

Chaque module est évalué sur des patientes jamais vues à l'entraînement, selon les découpages
de `data/splits/` ; M1 est aussi testé sur le jeu africain.

### 9.1 Métriques par module

| Module | Métriques | Point de comparaison |
|---|---|---|
| M1 | Exactitude, F1 macro, matrice de confusion ; écart entre jeu espagnol et jeu africain ; comparaison des architectures | Résultats publiés sur FETAL_PLANES_DB [5] et sur le jeu africain [6] |
| M2, M3 | Dice, distance de Hausdorff, erreur absolue moyenne en mm | Classements HC18 [7] et ACOUSLIC-AI [9] ; U-Net maison contre nnU-Net |
| M4 | Erreur d'âge gestationnel en jours | Âge calculé depuis le PC de référence de HC18 |
| M5, M6 | Sensibilité, spécificité, AUC, mAP@0,5 | Sensibilité prioritaire, faux positifs plafonnés |
| Plateforme | Temps d'analyse par image ; questionnaire d'utilisabilité SUS | Cibles à fixer avec l'encadrant |

Les scripts d'entraînement calculent déjà, sur la validation puis sur le test, le Dice et
l'erreur sur le PC en mm pour M2, le F1 macro et l'exactitude pour M1.

### 9.2 Scénario de recette

La recette rejoue un examen complet devant le jury, dans l'interface Streamlit de la pile
Docker Compose :

1. créer un dossier patiente ;
2. téléverser une image de tête et une image abdominale, ou les choisir parmi les images de
   démonstration de `data/sample` ;
3. reconnaître les plans, mesurer le PC, le BIP et le PA, calculer l'âge gestationnel et l'EPF,
   afficher les explications ;
4. valider les résultats et générer le compte rendu PDF ;
5. soumettre volontairement une image hors plan, qui doit être rejetée.

Chaque étape est rattachée aux exigences essentielles de la section 4. Une version automatisée
du parcours (dossier, examen, courbe, PDF, analyse) tourne déjà à chaque pull request.

## 10. Organisation de l'équipe et qualité

Cinq membres travaillent sur un dépôt GitHub privé. Chaque changement passe par une pull request
relue, fusionnée seulement quand la CI est verte.

### 10.1 Rôles et responsabilités

| Code | Rôle | Périmètre | Membre |
|---|---|---|---|
| R1 | Données et MLOps | Catalogue `data/`, téléchargement et harmonisation des jeux, anonymisation, découpage par patiente, MLflow et DVC, notebook d'entraînement sur GPU gratuit | À attribuer |
| R2 | Classification et généralisation | M1, comparaison d'architectures from scratch, test sur le jeu africain | À attribuer |
| R3 | Segmentation et biométrie | M2, M3 et M4 : PC, BIP, PA, âge gestationnel, EPF, percentiles ; nnU-Net | À attribuer |
| R4 | Anomalies et explicabilité | M5, M6, Grad-CAM, réglage des seuils d'alerte | À attribuer |
| R5 | Plateforme et intégration | M7 : API FastAPI, interface Streamlit, dossier patiente, compte rendu PDF, DICOM, Docker | À attribuer |

Le rapport et la soutenance sont préparés en commun ; la coordination tourne par sprints de deux
semaines. Le propriétaire du dépôt gère les accès.

### 10.2 Processus GitHub

1. Chaque changement part d'une branche `feat/…`, `fix/…` ou `docs/…`, créée depuis `main` à
   jour.
2. La pull request suit le modèle du dépôt ; un membre d'un autre rôle la relit et l'approuve.
   Un nouveau commit annule l'approbation.
3. La fusion exige la CI « CI OK » verte et des conversations résolues.
4. La fusion se fait par *Squash and merge* : un seul commit dans `main`, qui reprend le titre et
   la description de la PR. La branche est ensuite effacée automatiquement.

Sur un dépôt privé, GitHub Free ne permet pas de protéger `main` (pull request obligatoire, CI
requise, ni push forcé ni suppression). Cette protection sera activée dès que le compte
propriétaire passera à GitHub Pro, gratuit pour les étudiants. D'ici là, la règle repose sur
l'équipe.

### 10.3 Contrôles de la CI

| Contrôle | Rôle |
|---|---|
| Lint (Ruff) | Erreurs Python courantes : noms indéfinis, pièges classiques, appels bloquants |
| Règles FetoVision | Aucun poids pré-entraîné, ni donnée de patiente, ni base locale, ni secret dans Git ; notebooks sans sorties ; `data/` conforme à son manifeste ; verrous à jour |
| Tests Python | IA (dont un entraînement synthétique de bout en bout), API, interface Streamlit contre la vraie API, découpages et biométrie sur l'échantillon |
| Secrets (Gitleaks) | Aucun mot de passe, jeton ou clé dans les commits |
| Sécurité du code (Bandit) | Analyse statique de sécurité du code Python |
| Images Docker et démo | Construction des images, démarrage de la pile et parcours de démonstration |

Un audit des vulnérabilités des dépendances tourne aussi chaque semaine.

### 10.4 Accès et secrets

- Le propriétaire invite les membres comme collaborateurs du dépôt.
- Pour entraîner sur Kaggle ou Colab, chacun crée son propre jeton GitHub. Le propriétaire
  utilise un jeton *fine-grained* en lecture seule ; un collaborateur, un jeton *classic*
  (portée `repo`, 30 jours), car GitHub refuse les jetons *fine-grained* sur le dépôt d'un autre
  compte.
- Un jeton ne se colle jamais dans un message, un fichier ou une cellule ; un jeton exposé est
  révoqué aussitôt (ENF-13).

## 11. Livrables et jalons

Le projet tient en seize semaines, en cinq phases et quatre jalons. La validation de ce cahier
des charges ouvre le jalon J1.

![Figure 3 — Planning sur 16 semaines : travaux par rôle, phases et jalons J1 à J4.](figures/planning.png)

*Figure 3 — Planning sur 16 semaines : travaux par rôle, phases et jalons J1 à J4.*

Les semaines sont comptées depuis le début du projet et seront calées sur le calendrier officiel
du Capstone. Le socle technique (environnement, API, interface, CI, données, entraînement sur
GPU gratuit) étant en place, les phases suivantes portent sur les modèles et l'intégration.

### 11.1 Jalons

| Jalon | Échéance | Critère de passage | Livrables |
|---|---|---|---|
| J1 · Sujet validé | Fin de la semaine 2 | Cahier des charges v2.1 approuvé par l'encadrant ; rôles attribués | Cahier des charges, dépôt et CI opérationnels |
| J2 · Baselines mesurées | Fin de la semaine 5 | M1 et M2 entraînés from scratch et évalués sur leurs jeux de test | Rapport d'exploration des données, premiers résultats |
| J3 · Démo gelée | Fin de la semaine 13 | Modules essentiels intégrés ; scénario de recette passé ; CI verte | Plateforme Docker Compose avec modèles exportés |
| J4 · Soutenance | Semaine 16 | Rapport remis ; démonstration et présentation devant le jury | Rapport final, support, vidéo |

### 11.2 Livrables

| Livrable | Contenu | Échéance |
|---|---|---|
| Cahier des charges validé | Le présent document, version 2.1, approuvé par l'encadrant | J1 (semaine 2) |
| Rapport d'exploration des données | Statistiques, qualité et préparation des jeux ; découpages par patiente | J2 (semaine 5) |
| Dépôt GitHub | Code, configurations, notebooks sans sorties (dont l'entraînement sur GPU gratuit), catalogue et échantillon de données, tests et CI, instructions de reproduction | Continu ; version finale à J4 |
| Modèles entraînés | Exports ONNX et résultats de chaque run, partagés hors Git (DVC ou espace de l'équipe) | J3, puis J4 |
| Plateforme web | API FastAPI et interface Streamlit déployables par Docker Compose, avec les images de démonstration | J3 (semaine 13) |
| Rapport technique final | État de l'art, données, méthodes, comparaison des architectures from scratch, résultats et limites | J4 (semaine 16) |
| Support de soutenance et vidéo | Présentation et démonstration de trois minutes | J4 (semaine 16) |
| Article court ou poster | Valorisation scientifique, en option | Après la soutenance |

## 12. Contraintes, risques et conformité

Les risques les plus forts restent la fuite de données entre entraînement et test et des modèles
from scratch moins performants. La version 2.1 ajoute trois risques constatés le 9 octobre 2026.

### 12.1 Contraintes

- **Réglementaires** : toute collecte de données réelles au Maroc relève de la loi n° 09-08 et de
  la CNDP [20]. Elle exige l'accord d'un comité d'éthique et l'anonymisation des fichiers DICOM.
- **Licences** : ACOUSLIC-AI (CC BY-NC-SA 4.0) interdit l'usage commercial. L'échantillon
  redistribué dans le dépôt vient uniquement de jeux sous CC BY 4.0, avec attribution.
- **Méthodologiques** : la règle from scratch interdit tout poids pré-entraîné.
- **Matérielles** : l'entraînement demande un GPU. Les GPU gratuits sont limités (Kaggle : 30 h
  par semaine, 12 h par session) et le téléchargement depuis Zenodo est lent : 0,2 à 0,9 Mo/s le
  9 octobre, à refaire à chaque session distante.
- **Temporelles** : seize semaines, d'où la priorisation des exigences (section 4).

### 12.2 Analyse des risques

| Risque | Probabilité | Impact | Mesure de maîtrise |
|---|---|---|---|
| Écart de performance sur d'autres appareils ou populations | Moyenne | Élevé | Évaluation séparée sur le jeu africain ; adaptation de nos modèles sur un petit échantillon ; rejet des images hors distribution |
| Fuite de données entre entraînement et test (même patiente, images déjà augmentées) | Élevée | Élevé | Découpage par patiente et par image d'origine, versionné et vérifié automatiquement ; contrôle des doublons |
| Modèles from scratch moins performants | Élevée | Moyen | Augmentations propres à l'échographie ; nnU-Net comme référence ; architectures adaptées à la taille des jeux ; limites rapportées |
| Calcul ou stockage insuffisants (ACOUSLIC-AI : 37,9 Go) | Moyenne | Moyen | Sous-échantillonnage des balayages ; GPU de l'école, Kaggle ou Colab |
| Téléchargement Zenodo lent ou interrompu ; quota de GPU consommé à attendre | Élevée | Moyen | Reprise et contrôle MD5 automatiques ; données placées une fois dans un dataset Kaggle privé, réutilisé à chaque entraînement |
| Fausses alertes inquiétant les patientes | Moyenne | Élevé | Validation médicale obligatoire ; seuils calibrés ; formulation « à contrôler » |
| Retard d'intégration entre modèles et plateforme | Moyenne | Moyen | Contrat d'API fixé (export ONNX + API) ; tests d'intégration en CI ; démo gelée à J3 |
| Régression introduite par une modification non vérifiée | Moyenne | Élevé | Pull request relue ; CI obligatoire ; protection de `main` dès GitHub Pro |
| Protection de `main` inactive tant que le dépôt reste sur GitHub Free | Élevée | Élevé | GitHub Pro étudiant activé avant d'inviter les membres ; relecture obligatoire en attendant |
| Jeton d'accès exposé (message, capture d'écran, fichier) | Moyenne | Élevé | Jetons personnels à portée minimale et à durée courte, rangés dans les secrets ; Gitleaks en CI ; révocation immédiate |
| Aucun praticien disponible pour le test d'usage | Moyenne | Moyen | Sollicitation précoce d'un service de gynécologie-obstétrique, par l'intermédiaire de l'encadrant |

### 12.3 Positionnement éthique

FetoVision est un outil d'aide à la décision, pas un dispositif de diagnostic. Ses alertes sont
formulées « à contrôler », pour éviter toute inquiétude injustifiée chez la patiente. Les
performances annoncées ne valent que pour les appareils et les populations testés, et sont
présentées avec leurs limites.

## 13. Glossaire

| Terme | Signification |
|---|---|
| AG | Âge gestationnel, exprimé en semaines d'aménorrhée |
| SA | Semaines d'aménorrhée, comptées depuis le premier jour des dernières règles |
| PC, BIP, DFO | Périmètre céphalique, diamètre bipariétal, diamètre fronto-occipital |
| PA, LF | Périmètre abdominal, longueur fémorale |
| EPF | Estimation du poids fœtal, calculée à partir des biométries |
| PAG, GAG | Fœtus petit ou gros pour l'âge gestationnel (percentile inférieur à 10 ou supérieur à 90) |
| CN | Clarté nucale, mesurée entre 11 et 14 SA |
| Ventriculomégalie | Dilatation des ventricules latéraux du cerveau fœtal, suspectée au-delà de 10 mm [19] |
| Plan standard | Coupe échographique normalisée permettant une mesure reproductible |
| DICOM, PACS | Norme d'échange des images médicales ; système d'archivage de ces images, simulé ici par Orthanc |
| From scratch | Entraînement à partir de poids aléatoires, sans aucun poids pré-entraîné |
| Découpage par patiente | Répartition entraînement, validation et test où une patiente n'apparaît que dans une seule partie |
| Prétraitement | Transformations appliquées à chaque image avant le modèle : lecture, redimensionnement, normalisation |
| Augmentation | Transformation aléatoire d'une image à l'entraînement (rotation, retournement, luminosité…) pour mieux généraliser |
| Test rapide | 2 époques sur données synthétiques pour vérifier qu'une machine est prête |
| Grad-CAM | Méthode qui met en évidence les zones de l'image ayant pesé dans la décision du modèle |
| Dice | Indice de recouvrement entre une segmentation prédite et la référence, de 0 à 1 |
| ONNX | Format d'échange des modèles, exécuté par l'API sans PyTorch |
| Kaggle, Colab | Plateformes de notebooks qui fournissent un GPU gratuit |
| Secret | Valeur sensible (jeton, mot de passe) rangée dans le coffre d'une plateforme, jamais dans le code |
| API | Interface de programmation : ici, le service FastAPI qui expose dossiers, calculs et analyses |
| CI | Intégration continue : vérifications automatiques lancées sur chaque pull request |
| Squash and merge | Fusion d'une pull request en un seul commit dans `main` |
| CNDP | Commission nationale de contrôle de la protection des données à caractère personnel |

## 14. Références

1. OMS, bureau régional de la Méditerranée orientale. Résultats de l'Enquête nationale sur la population et la santé familiale (ENPSF 2018). <https://www.emro.who.int/fr/mor/morocco-news/resultats-de-lenquete-nationale-sur-la-population-et-la-sante-familiale-enpsf-2018.html>
2. Aujourd'hui le Maroc. La mortalité infantile continue de reculer au Maroc (rapport UNICEF, OMS et Banque mondiale). <https://aujourdhui.ma/?p=460080>
3. Exemplars in Global Health. Morocco: neonatal and maternal mortality, conclusions. <https://www.exemplars.health/topics/neonatal-and-maternal-mortality/morocco/conclusions>
4. Alasmawi H., Saeed N., Yaqub M. Fetal-Gauge: a benchmark for assessing vision-language models in fetal ultrasound. arXiv 2512.22278, 2025. <https://arxiv.org/abs/2512.22278>
5. Burgos-Artizzu X. P. et al. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Scientific Reports 10, 10200, 2020. Données : Zenodo, <https://zenodo.org/records/3904280>
6. Sendra-Balcells C. et al. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Scientific Reports 13, 2728, 2023. Données : Zenodo, <https://zenodo.org/records/7540448>
7. van den Heuvel T. L. A. et al. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS ONE 13(8), 2018. Données : Zenodo, <https://zenodo.org/records/1327317> ; <https://hc18.grand-challenge.org/>
8. Alzubaidi M. et al. Large-scale annotation dataset for fetal head biometry in ultrasound images. Data in Brief 51, 109708, 2023. <https://zenodo.org/record/8265464>
9. Sappia M. S. et al. ACOUSLIC-AI: Abdominal Circumference Operator-agnostic UltraSound measurement. Challenge MICCAI 2024. <https://acouslic-ai.grand-challenge.org/datasets/>
10. Cui C., Dong F. Dataset for Fetus Framework. Mendeley Data, 2022. <https://data.mendeley.com/datasets/n2rbrb9t4f/1>
11. Chen G. et al. PSFHS: intrapartum ultrasound image dataset for AI-based segmentation of pubic symphysis and fetal head. Scientific Data 11, 2024. <https://zenodo.org/records/10969427>
12. Wu S. et al. FOCUS: four-chamber ultrasound image dataset for fetal cardiac biometric measurement. Zenodo, 2025. <https://doi.org/10.5281/zenodo.14597550>
13. Da Correggio K. S. et al. Fetal abdominal structures segmentation dataset using ultrasonic images (FASS). Mendeley Data, 2023. <https://doi.org/10.17632/4gcpm9dsc3.1>
14. Belciug S. Fetal planes and organs. Zenodo, 2024. <https://doi.org/10.5281/zenodo.14093338>
15. Roboflow Universe. Fetal brain, object detection dataset. 2023. <https://universe.roboflow.com/computer-vision-m75wg/object-detection-oitdc>
16. Anitha A. Ultrasound Fetus Dataset, version 2. Mendeley Data, 2026. <https://data.mendeley.com/datasets/yrzzw9m6kk/2>
17. Maani F., Saeed N. et al. FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis. MBZUAI, 2025. Cité pour mémoire : exclu par la règle from scratch. <https://github.com/BioMedIA-MBZUAI/FetalCLIP>
18. Saeed N. et al. MobileFetalCLIP. Hugging Face, 2026. Cité pour mémoire : exclu par la règle from scratch. <https://huggingface.co/numansaeed/MobileFetalCLIP>
19. Hamad Bin Khalifa University. FADA, plateforme d'aide à l'analyse des échographies cérébrales fœtales. <https://hikma.hbku.edu.qa/fada/>
20. Chambers and Partners. Data Protection & Privacy 2026: Morocco (loi n° 09-08 et CNDP). <https://practiceguides.chambers.com/practice-guides/data-protection-privacy-2026/morocco>
21. Hadlock F. P., Deter R. L., Harrist R. B., Park S. K. Estimating fetal age: computer-assisted analysis of multiple fetal growth parameters. Radiology 152, 497-501, 1984.
22. Hadlock F. P., Harrist R. B., Sharman R. S., Deter R. L., Park S. K. Estimation of fetal weight with the use of head, body, and femur measurements. American Journal of Obstetrics and Gynecology 151, 333-337, 1985.
23. Hadlock F. P., Harrist R. B., Martinez-Poyer J. In utero analysis of fetal growth: a sonographic weight standard. Radiology 181, 129-133, 1991.
24. Papageorghiou A. T. et al. International standards for fetal growth based on serial ultrasound measurements: the Fetal Growth Longitudinal Study of the INTERGROWTH-21st Project. The Lancet 384, 869-879, 2014.

## 15. Annexe A — Changements par rapport à la version 2.0

Les objectifs, le périmètre, les acteurs et les 19 exigences fonctionnelles ne changent pas. La
version 2.1 ajuste le reste à l'état du projet au 9 octobre 2026.

| Section | Version 2.0 | Version 2.1 | Raison |
|---|---|---|---|
| Fiche, historique | 2.0 du 8 octobre 2026 | 2.1 du 9 octobre 2026 | Traçabilité |
| 5 · ENF-06 | Reproductibilité sur les postes de l'équipe | Mêmes scripts, configurations et découpages sur GPU distant | Notebook Kaggle et Colab |
| 5 · ENF-12 | « Branche `main` protégée » | Protection effective dès GitHub Pro ; fusion par squash | GitHub Free ne protège pas les branches d'un dépôt privé |
| 5 · ENF-13 | Absente | Gestion des secrets | Jetons utilisés par l'entraînement distant |
| 6 · Données | Découpages en pourcentages ; échantillon non chiffré ; prétraitement non décrit | Effectifs exacts par partie ; échantillon de 18 fichiers (2 Mo) ; chaîne de prétraitement en six étapes | Clarté pour l'équipe et le jury |
| 7 · Modèles | GPU « de l'école, Kaggle ou Colab », sans procédure | Notebook d'entraînement, limites des plateformes, configurations par défaut, état du premier entraînement | Postes sans GPU NVIDIA |
| 8 · Architecture | Entraînement sur un poste GPU | Entraînement local ou sur GPU gratuit ; versions de PyTorch par plateforme | Notebook Kaggle et Colab |
| 10 · Organisation | Protection présentée comme active | Processus de pull request détaillé ; accès et jetons des collaborateurs | Arrivée des membres sur le dépôt |
| 11 · Livrables | Poids dans la ligne « Dépôt GitHub » | Ligne « Modèles entraînés » séparée ; J1 sur la version 2.1 | Clarté des livrables |
| 12 · Risques | Huit risques | Trois risques ajoutés : débit Zenodo et quota GPU, protection inactive, jeton exposé | Constats du 9 octobre 2026 |
| 13 · Glossaire | Sans les termes d'entraînement distant | Prétraitement, augmentation, test rapide, ONNX, Kaggle, Colab, secret, squash | Nouveaux usages du projet |
