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
| Version | **2.0 · 8 octobre 2026** — version rectifiée, soumise à validation |
| Version précédente | [1.0 du 7 octobre 2026](Cahier_des_charges_FetoVision.pdf), conservée sans modification |

## Fiche d'identification du document

| Rubrique | Valeur |
|---|---|
| Projet | FetoVision — Plateforme intelligente de suivi prénatal par vision artificielle |
| Type de document | Cahier des charges |
| Cadre | Projet Capstone, 5e année IIR, option Intelligence Artificielle & Data Science, EMSI Marrakech |
| Équipe | Amine El Moumen, Ilyass Rbaai, Safa Agoumi, Manal Hebri, Badr-Eddine Ait Ben Ijja |
| Encadrant | M. Aniq |
| Version et date | 2.0 · 8 octobre 2026 |
| Statut | Version rectifiée, soumise à validation |
| Source | `docs/specifications/Cahier_des_charges_FetoVision_v2.md` (le PDF en est l'export) |

### Historique des versions

| Version | Date | Auteur | Modifications |
|---|---|---|---|
| 1.0 | 07/10/2026 | Équipe FetoVision | Création du document |
| 2.0 | 08/10/2026 | Équipe FetoVision | Rectification : pile FastAPI + Streamlit ; règle « from scratch » (OS6, sections 8.6 et 9.2, risques) ; données (catalogue versionné, chiffres vérifiés, découpages par patiente, échantillon) ; organisation, planning et livrables ; qualité logicielle (intégration continue) |

### Principales corrections de la version 2.0

1. **Pile technique** : l'interface praticien est développée en **Streamlit** (Python) au-dessus
   de l'**API FastAPI**, à la place de React. Tout le projet utilise ainsi un seul langage
   (décision 0002).
2. **Règle « from scratch »** : tous les modèles sont entraînés à partir de poids aléatoires.
   L'objectif OS6, la section 8.6 et les choix de la section 9.2, qui proposaient des réseaux
   pré-entraînés sur ImageNet et des modèles de fondation (FetalCLIP, MobileFetalCLIP), sont
   remplacés par une comparaison d'architectures entraînées from scratch (décision 0001).
3. **Données** : chiffres revérifiés le 8 octobre 2026 sur les sources (licences, MD5, effectifs) ;
   le dépôt contient désormais un dossier `data/` qui catalogue tous les jeux, versionne les
   métadonnées officielles, les découpages par patiente et un petit échantillon d'images.
4. **Organisation, planning et livrables** : rôles précisés pour la nouvelle pile, planning
   aligné sur l'état du dépôt, livrables corrigés (les poids des modèles ne sont pas versionnés
   dans Git), processus qualité (pull request relue et intégration continue obligatoire).

L'annexe A liste chaque modification, section par section.

### Validation du document

| Rôle | Nom | Date | Signature |
|---|---|---|---|
| Équipe projet (représentant) | | | |
| Encadrant | M. Aniq | | |

## Sommaire

1. Présentation du projet
2. Contexte et problématique
3. Objectifs du projet
4. Périmètre du projet
5. Acteurs et cas d'utilisation
6. Exigences fonctionnelles
7. Exigences non fonctionnelles
8. Données
9. Architecture et choix techniques
10. Critères d'évaluation et de recette
11. Organisation et planning
12. Contraintes, risques et conformité
13. Livrables
14. Références
15. Annexe A — Corrections de la version 1.0

## 1. Présentation du projet

### 1.1 Intitulé du projet

Intitulé retenu : **FetoVision — Plateforme intelligente de suivi prénatal par vision
artificielle : reconnaissance des plans échographiques, biométrie fœtale automatisée et
dépistage assisté d'anomalies.**

Version courte pour la fiche officielle : « Suivi intelligent de la grossesse par analyse
automatique des échographies fœtales ». Version anglaise : « FetoVision: AI-assisted prenatal
monitoring through automated fetal ultrasound analysis ».

Selon l'angle attendu par l'encadrant, trois variantes restent possibles :

| Angle | Variante d'intitulé |
|---|---|
| Clinique | Aide au diagnostic prénatal par deep learning : de l'image échographique au rapport de croissance fœtale |
| Recherche | Généralisation des modèles de vision artificielle en échographie fœtale : du jeu européen au contexte africain |
| Produit | Assistant d'échographie obstétricale pour sages-femmes et centres de santé ruraux |

Le terme « dépistage assisté » est préféré à « diagnostic » : le système signale, le médecin
décide. Cette formulation reflète la responsabilité médicale et les limites des données
disponibles.

### 1.2 Équipe et encadrement

Le projet s'inscrit dans le Capstone de 5e année de la filière Ingénierie Informatique et
Réseaux (IIR), option Intelligence Artificielle & Data Science, à l'EMSI Marrakech, pour
l'année universitaire 2026–2027. L'équipe réunit cinq élèves-ingénieurs : Amine El Moumen,
Ilyass Rbaai, Safa Agoumi, Manal Hebri et Badr-Eddine Ait Ben Ijja. Le projet est encadré par
M. Aniq ; la répartition des rôles figure à la section 11. Le code, les données versionnées et
la documentation sont réunis dans le dépôt GitHub privé `Amineelmoumen/FetoVision`.

### 1.3 Glossaire

| Terme | Signification |
|---|---|
| AG | Âge gestationnel, exprimé en semaines d'aménorrhée. |
| SA | Semaines d'aménorrhée, comptées depuis le premier jour des dernières règles (DDR). |
| PC | Périmètre céphalique, mesuré sur une coupe standard de la tête. |
| BIP | Diamètre bipariétal. |
| DFO | Diamètre fronto-occipital. |
| PA | Périmètre abdominal. |
| LF | Longueur fémorale. |
| EPF | Estimation du poids fœtal, calculée à partir des biométries. |
| PAG, GAG | Fœtus petit ou gros pour l'âge gestationnel (percentile < 10 ou > 90). |
| CN | Clarté nucale, mesurée entre 11 et 14 SA pour le dépistage des anomalies chromosomiques. |
| Ventriculomégalie | Dilatation des ventricules latéraux du cerveau fœtal, suspectée au-delà de 10 mm [19]. |
| Plan standard | Coupe échographique normalisée permettant une mesure reproductible. |
| DICOM, PACS | Norme d'échange des images médicales ; système d'archivage de ces images, simulé ici par Orthanc. |
| From scratch | Entraînement à partir de poids initialisés aléatoirement, sans aucun poids pré-entraîné (règle du projet, section 8.6). |
| Découpage par patiente | Répartition entraînement / validation / test telle qu'une patiente n'apparaît que dans une seule partie. |
| Grad-CAM | Méthode d'explicabilité qui met en évidence les zones de l'image ayant pesé dans la décision du modèle. |
| Dice | Indice de recouvrement entre une segmentation prédite et la référence, de 0 à 1. |
| API | Interface de programmation : ici, le service FastAPI qui expose dossiers, calculs et analyses. |
| CI | Intégration continue : vérifications automatiques lancées sur chaque pull request (section 9.3). |
| CNDP | Commission nationale de contrôle de la protection des données à caractère personnel. |

## 2. Contexte et problématique

### 2.1 Contexte

L'échographie est l'outil central du suivi de grossesse : elle permet de dater la grossesse,
de suivre la croissance du fœtus et de dépister des anomalies. Sa fiabilité dépend toutefois
fortement de l'opérateur et de l'expertise disponible.

Le Maroc a fortement réduit la mortalité maternelle : selon l'Enquête nationale sur la
population et la santé familiale (ENPSF 2018), elle est passée de 112 à 72,6 décès pour
100 000 naissances vivantes entre 2009-2010 et 2015-2016 [1]. Le ministère de la Santé
attribue notamment ce recul à l'amélioration du suivi de la grossesse. La mortalité néonatale
est descendue à 11 pour 1 000 naissances en 2022 [2], mais les écarts entre milieux urbain et
rural persistent [3].

Lire une échographie fœtale exige de trouver le bon plan de coupe, de mesurer au millimètre
près et de repérer des signes parfois discrets. La pénurie de sonographistes formés est un
problème mondial [4], plus marqué hors des grands centres hospitaliers.

### 2.2 Problématique

**Comment la vision artificielle peut-elle fiabiliser l'interprétation des échographies
obstétricales et outiller le suivi de grossesse là où l'expertise manque ?**

### 2.3 Justification du sujet

Le sujet réunit trois atouts pour un Capstone en IA & Data Science. Il répond à un enjeu de
santé publique concret au Maroc. Il mobilise un éventail technique complet : classification,
segmentation, détection, entraînement de modèles from scratch, généralisation entre
populations, MLOps et développement d'une plateforme. Enfin, il s'appuie sur des jeux de
données publics dont la disponibilité, les licences et les sommes de contrôle ont été
vérifiées (section 8).

## 3. Objectifs du projet

### 3.1 Objectif général

Concevoir, entraîner et déployer une plateforme d'aide au suivi prénatal qui, à partir d'une
image échographique 2D, reconnaît le plan de coupe, mesure le fœtus, estime l'âge
gestationnel et la croissance, signale des anomalies ciblées et archive un suivi validé par le
médecin. Tous les modèles sont entraînés par l'équipe, à partir de poids aléatoires.

### 3.2 Objectifs spécifiques

Chaque objectif spécifique est associé à un indicateur vérifiable, repris dans la recette
(section 10).

| Code | Objectif | Indicateur de réussite |
|---|---|---|
| OS1 | Reconnaître automatiquement le plan échographique (6 classes, 3 sous-plans cérébraux) | F1 macro sur le test officiel de FETAL_PLANES_DB ; écart mesuré sur le jeu africain |
| OS2 | Mesurer le PC, le BIP et le PA en millimètres | Erreur absolue moyenne en mm, comparée aux classements HC18 et ACOUSLIC-AI |
| OS3 | Estimer l'âge gestationnel et l'EPF, puis situer la croissance sur des courbes de référence (Hadlock 1991 dans la version actuelle, standards INTERGROWTH-21st visés) | Erreur d'âge gestationnel en jours ; percentiles conformes aux références publiées |
| OS4 | Signaler les anomalies ciblées : ventriculomégalie, anomalies cérébrales, plan de clarté nucale | Sensibilité, spécificité, AUC |
| OS5 | Garantir la validation médicale et la traçabilité de chaque résultat | Aucun résultat archivé sans validation ; journal des actions complet |
| OS6 | **Comparer des architectures entraînées from scratch** (CNN de classification de tailles différentes ; U-Net maison, Attention U-Net et nnU-Net pour la segmentation) et mesurer l'apport des augmentations propres à l'échographie | Tableau comparatif à protocole et découpage identiques : performance, robustesse sur le jeu africain, temps et mémoire d'entraînement |
| OS7 | Livrer une plateforme démontrable de bout en bout | Scénario de recette exécuté lors de la soutenance |

## 4. Périmètre du projet

### 4.1 Modules inclus

Le périmètre comprend sept modules : M1 à M6 relèvent de l'intelligence artificielle, M7 les
intègre dans une plateforme web (API FastAPI et interface Streamlit).

| Module | Fonction | Résultat pour le praticien | Données |
|---|---|---|---|
| M1 · Plan échographique | Classification : abdomen, cerveau (3 sous-plans), fémur, thorax, col, autre | Plan reconnu et indice de confiance ; image rejetée si douteuse | FETAL_PLANES_DB [5], jeu africain [6] |
| M2 · Biométrie céphalique | Segmentation et ajustement d'ellipse | PC, BIP et DFO en mm | HC18 [7], Large Fetal Head Biometry [8] |
| M3 · Biométrie abdominale | Choix de la meilleure image et segmentation | PA en mm | ACOUSLIC-AI [9], FASS [13] |
| M4 · Âge et croissance | Calcul : formules de Hadlock, courbes de référence (Hadlock 1991, INTERGROWTH-21st visé) | Âge gestationnel, EPF, percentile, alerte petit ou gros pour l'âge | Sorties de M2 et M3 |
| M5 · Anomalies cérébrales | Segmentation des ventricules latéraux et détection multi-classes | Alerte « à contrôler » si un ventricule dépasse 10 mm ; zone mise en évidence | Large Fetal Head Biometry [8], Roboflow [15] |
| M6 · Premier trimestre (option) | Détection de 9 structures du plan sagittal (11–14 SA) | Plan valide ou non pour mesurer la clarté nucale | Dataset for Fetus Framework [10] |
| M7 · Plateforme de suivi | API FastAPI + interface Streamlit | Dossier patiente, visites, courbes, compte rendu PDF validé | Résultats de M1 à M6 |

### 4.2 Extensions optionnelles

Si le planning le permet, deux extensions pourront être ajoutées : la mesure de l'angle de
progression de la tête fœtale pendant le travail, à partir du jeu PSFHS [11], et le calcul du
rapport cardiothoracique sur la vue des quatre cavités, à partir du jeu FOCUS [12].

### 4.3 Hors périmètre

Sont explicitement exclus le diagnostic des cardiopathies congénitales, faute de jeu public
étiqueté, et le suivi longitudinal sur données réelles, aucun jeu public ne suivant le même
fœtus sur plusieurs visites. L'analyse vidéo en temps réel pendant l'examen et la
certification du logiciel comme dispositif médical sont également hors périmètre, de même que
**tout modèle pré-entraîné** (poids ImageNet, modèles de fondation, checkpoints tiers).

## 5. Acteurs et cas d'utilisation

### 5.1 Acteurs

| Acteur | Rôle dans le système |
|---|---|
| Médecin (gynécologue-obstétricien ou radiologue) | Consulte les résultats et leurs explications ; valide, corrige ou rejette chaque mesure ; signe le compte rendu. |
| Sage-femme | Crée le dossier, téléverse les images et consulte les résultats ; la validation finale reste au médecin. |
| Administrateur | Gère les comptes, les rôles et les paramètres ; consulte le journal d'audit. |
| Patiente | Bénéficiaire du suivi ; reçoit le compte rendu validé, sans accès direct à la plateforme dans cette version. |
| Moteur d'IA | Exécute le pipeline d'analyse (modèles ONNX servis par l'API) et renvoie mesures, scores de confiance et explications. |

### 5.2 Cas d'utilisation principaux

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

## 6. Exigences fonctionnelles

Chaque exigence porte un identifiant unique, réutilisé dans la recette. La priorité suit trois
niveaux : **Essentielle** (requise pour la soutenance), **Souhaitable** (prévue si le planning
le permet) et **Optionnelle** (extension). L'avancement est suivi dans la feuille de route du
dépôt (`docs/ROADMAP.md`).

| ID | Exigence | Module | Priorité |
|---|---|---|---|
| EF-01 | Téléverser une image échographique 2D au format DICOM ou PNG et la rattacher à une visite | M7 | Essentielle |
| EF-02 | Anonymiser l'image et extraire l'échelle en millimètres par pixel | Prétraitement | Essentielle |
| EF-03 | Reconnaître le plan échographique parmi 6 classes et 3 sous-plans cérébraux, avec un indice de confiance | M1 | Essentielle |
| EF-04 | Rejeter une image douteuse ou hors distribution et demander une nouvelle acquisition | M1 | Essentielle |
| EF-05 | Segmenter la tête fœtale et mesurer le PC et le BIP en millimètres | M2 | Essentielle |
| EF-06 | Sélectionner la meilleure image d'un balayage et mesurer le PA en millimètres | M3 | Essentielle |
| EF-07 | Calculer l'âge gestationnel et l'EPF, puis le percentile (Hadlock 1991 ; standards INTERGROWTH-21st visés) | M4 | Essentielle |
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

## 7. Exigences non fonctionnelles

Les exigences suivantes conditionnent la qualité, la sûreté et la conformité de la solution,
indépendamment des fonctionnalités.

| ID | Catégorie | Exigence |
|---|---|---|
| ENF-01 | Sécurité et confidentialité | Anonymisation systématique des images, accès authentifié par rôle, échanges chiffrés (HTTPS), aucune donnée nominative dans les jeux d'entraînement ni dans le dépôt. |
| ENF-02 | Sûreté clinique | Aucun résultat archivé sans validation médicale ; mention « aide à la décision » sur chaque écran et chaque compte rendu. |
| ENF-03 | Explicabilité | Chaque alerte est accompagnée d'une explication visuelle et d'un niveau de confiance. |
| ENF-04 | Traçabilité | Journal horodaté des analyses, validations et corrections, avec la version du modèle utilisée. |
| ENF-05 | Performance | Temps d'analyse par image compatible avec une consultation ; cible chiffrée à fixer avec l'encadrant. |
| ENF-06 | Reproductibilité | Catalogue des données versionné (sources, licences, MD5), découpages par patiente versionnés, graines fixées, suivi des expériences (MLflow), versionnage des données transformées (DVC). |
| ENF-07 | Robustesse | Évaluation séparée sur le jeu africain ; rejet des images hors distribution. |
| ENF-08 | Portabilité | Déploiement complet (PostgreSQL, API, interface) par Docker Compose en une seule commande. |
| ENF-09 | Interopérabilité | Lecture des fichiers DICOM et échange avec un serveur PACS de test (Orthanc). |
| ENF-10 | Ergonomie | Interface en français, utilisable sur ordinateur et tablette ; test d'utilisabilité (questionnaire SUS) avec au moins un praticien. |
| ENF-11 | Conformité | Respect de la loi n° 09-08 pour toute donnée réelle [20], des licences des jeux de données et de la règle from scratch (aucun poids pré-entraîné). |
| ENF-12 | Qualité logicielle | Toute modification de `main` passe par une pull request relue et approuvée ; l'intégration continue (lint, règles du projet, tests, analyse de sécurité, images Docker) doit être verte avant la fusion. |

## 8. Données

### 8.1 Synthèse de la vérification

> **Verdict : oui, les données existent.** Les jeux publics retenus couvrent les modules M1
> à M6. Pour les trois jeux utilisés dès maintenant (HC18, FETAL_PLANES_DB, jeu africain), la
> licence (CC BY 4.0), les fichiers et leurs sommes MD5 ont été revérifiés le 8 octobre 2026
> auprès de Zenodo, ainsi que les effectifs ci-dessous. Les jeux sont riches pour la
> reconnaissance des plans et la biométrie, plus minces pour les pathologies, et aucun n'est
> marocain.

Le jeu africain [6], acquis avec des appareils variés dans cinq pays, sert de test de
généralisation au plus près du contexte marocain.

Tous les jeux sont décrits dans le **dossier `data/` du dépôt** (section 8.7) : un catalogue
lisible par les scripts et par l'équipe, qui sert à télécharger les jeux complets en une
commande avec vérification des sommes MD5.

### 8.2 Jeux de données principaux

| Jeu | Contenu | Volume | Module | Accès, licence |
|---|---|---|---|---|
| FETAL_PLANES_DB (Barcelone) [5] | 6 classes de plans (dont 3 sous-plans cérébraux : trans-thalamique, trans-cérébelleux, trans-ventriculaire), appareil et opérateur ; découpage officiel par patiente (7 129 images d'entraînement, 5 271 de test, 896 patientes de chaque côté) | 12 400 images, 1 792 patientes, 2,1 Go | M1 | Zenodo, CC BY 4.0 |
| Plans fœtaux africains [6] | 4 plans (abdomen, cerveau, fémur, thorax) ; 5 pays : Algérie, Égypte, Ghana, Malawi, Ouganda ; découpage de la publication fourni | environ 450 images, 42,8 Mo | M1 (test) | Zenodo, CC BY 4.0 |
| HC18 (Radboudumc) [7] | Plans de tête, contour du PC annoté, taille du pixel en mm (0,05 à 0,39 mm) ; PC de 44 à 346 mm | 1 334 images (999 annotées, issues de 806 patientes, + 335 de test), 176,5 Mo | M2, M4 | Zenodo, CC BY 4.0 |
| Large Fetal Head Biometry [8] | Masques du cerveau, du cavum du septum pellucidum et des ventricules latéraux ; taille du pixel ; formats YOLO, COCO… | 3 832 images | M2, M5 | Zenodo, CC BY 4.0 |
| ACOUSLIC-AI (MICCAI 2024) [9] | Balayages à l'aveugle par des novices avec une sonde portable bas coût ; masques et PA de référence en mm | 300 cas (Sierra Leone), 37,9 Go | M3 | Zenodo, CC BY-NC-SA 4.0 |
| Dataset for Fetus Framework (Shenzhen) [10] | Plans sagittaux de 11 à 14 SA, 9 structures annotées dont la clarté nucale, plan standard ou non | 1 528 images + 156 en test externe | M6 | Mendeley, CC BY 4.0 |

### 8.3 Jeux complémentaires

| Jeu | Contenu | Usage | Licence |
|---|---|---|---|
| PSFHS [11] | 1 358 images transpérinéales de 1 124 patientes ; symphyse pubienne et tête fœtale segmentées | Angle de progression pendant le travail | à vérifier |
| FOCUS [12] | 300 vues des quatre cavités ; cœur et thorax segmentés | Rapport cardiothoracique | à vérifier |
| FASS [13] | Aorte, veine ombilicale, estomac et foie segmentés ; 169 patientes (Brésil) | Contrôle qualité du plan abdominal (M3) | à vérifier |
| Fetal Planes & Organs [14] | 11 plans et 18 structures annotées ; 215 patientes (Roumanie) | Plans supplémentaires pour M1 | à vérifier |

Une licence « à vérifier » doit être relue sur la page du jeu avant tout usage ; le catalogue
`data/catalog.yaml` est mis à jour en conséquence.

### 8.4 Jeux à manier avec prudence

Le jeu Roboflow fetal-brain [15] propose 1 391 images et 14 classes d'anomalies cérébrales
(ventriculomégalie légère à sévère, kyste arachnoïdien, holoprosencéphalie…), sous licence
CC BY 4.0. Sa provenance n'est pas documentée et ses images sont déjà augmentées (suffixe
`_aug_` dans les noms de fichiers) : il faut les regrouper par image d'origine avant tout
découpage, sinon l'évaluation est faussée. Il servira de preuve de concept, pas de base de
validation.

Le Ultrasound Fetus Dataset [16], réparti en classes normal, bénin et malin, est trop peu
décrit pour servir de base : il est écarté.

### 8.5 Lacunes identifiées

| Lacune | Conséquence | Réponse retenue |
|---|---|---|
| Cardiopathies congénitales | Aucun grand jeu public étiqueté ; diagnostic impossible à entraîner | Hors périmètre ; seule la biométrie cardiaque (FOCUS) est envisagée |
| Suivi longitudinal | Aucun jeu ne suit le même fœtus sur plusieurs visites | Historique démontré avec des parcours simulés |
| Longueur fémorale | Aucun jeu public avec masques et échelle | EPF par une formule tête et abdomen, ou petit lot annoté par l'équipe |
| Données marocaines | Aucune donnée publique ; performance locale inconnue | Test sur le jeu africain ; validation locale via un partenariat hospitalier (section 12) |

### 8.6 Règle « from scratch » : aucun modèle pré-entraîné

Tous les modèles de FetoVision apprennent à partir de **poids initialisés aléatoirement**,
uniquement sur les données du projet (décision 0001 du dépôt). Les architectures connues
restent autorisées (ResNet, EfficientNet, ConvNeXt, U-Net, nnU-Net, YOLO…), mais aucun poids
ImageNet, aucun modèle de fondation et aucun checkpoint tiers ne sert de point de départ. Les
modèles de fondation fœtaux cités dans la version 1.0, FetalCLIP [17] et MobileFetalCLIP [18],
sont donc exclus du projet.

La règle est contrôlée à deux niveaux : à l'exécution, le garde-fou `fetovision_ai.guard`
bloque tout téléchargement de poids ; avant chaque fusion, l'intégration continue analyse le
code, les notebooks et les configurations pour refuser tout chargement de poids pré-entraînés.
Seuls les checkpoints produits par l'équipe depuis une initialisation aléatoire peuvent être
repris ou exportés en ONNX pour l'application.

Conséquence : les comparaisons (OS6) portent sur les architectures, les augmentations et les
protocoles d'entraînement, à découpage identique ; le temps de calcul et la qualité des
données sont mesurés et rapportés avec les résultats.

### 8.7 Organisation des données dans le dépôt

Le dossier `data/` rassemble toutes les données du projet. Seuls de petits fichiers
redistribuables y sont versionnés ; les jeux complets restent hors de Git.

| Élément | Contenu |
|---|---|
| `data/catalog.yaml` et `data/README.md` | Catalogue de tous les jeux (utilisés, à la demande, prévus, écarté) : source, DOI, licence, fichiers et MD5, modules concernés |
| `data/metadata/` | Fichiers officiels de métadonnées, recopiés tels quels : taille du pixel et PC de référence (HC18), plan, patiente et découpage officiel (FETAL_PLANES_DB), tableau du jeu africain |
| `data/splits/` | Découpages par patiente utilisés à l'entraînement : HC18 en 70 / 15 / 15 % des patientes, FETAL_PLANES_DB avec le test officiel et 15 % des patientes d'entraînement en validation ; graine 42 |
| `data/sample/` | Échantillon d'images (CC BY 4.0, avec attribution) pris hors entraînement, pour les tests automatiques et la démonstration |
| `data/MANIFEST.csv` | Origine, licence et MD5 de chaque fichier ci-dessus ; la CI refuse tout fichier inconnu ou modifié à la main |
| `data/raw/` (non versionné) | Jeux complets téléchargés par `python scripts/download_data.py` (MD5 vérifiés, reprise automatique) |

Le jeu africain n'est jamais utilisé pour l'entraînement : il reste un test externe. Un test
automatique vérifie que le code d'entraînement produit exactement les découpages versionnés ;
changer de découpage est donc visible et justifié dans la revue.

## 9. Architecture et choix techniques

### 9.1 Architecture fonctionnelle

Chaque image suit le même parcours, du contrôle du plan jusqu'à la validation médicale
(figure 1).

![Figure 1 — Pipeline FetoVision : le plan reconnu oriente l'image, le médecin valide en dernier.](figures/pipeline.svg)

*Figure 1 — Pipeline FetoVision : le plan reconnu oriente l'image, le médecin valide en dernier.*

Après anonymisation et calibration, le module M1 identifie le plan de coupe et écarte les
images douteuses. Le plan reconnu oriente l'image vers le module spécialisé : tête (M2 et M5),
abdomen (M3) ou plan sagittal du premier trimestre (M6). Les mesures alimentent les calculs
cliniques (M4) ; elles sont présentées au médecin avec leurs explications, et rien n'est
archivé dans le dossier (M7) sans sa validation.

En production, l'échelle en millimètres provient en priorité des métadonnées DICOM ; pendant
le développement, elle provient des fichiers fournis par HC18 et Large Fetal Head Biometry.

L'architecture logicielle (figure 2) sépare l'application, servie par Docker Compose, de
l'entraînement des modèles, réalisé sur un poste GPU : les modèles entraînés sont exportés en
ONNX et l'API les charge en lecture seule, sans PyTorch.

![Figure 2 — Architecture logicielle : interface Streamlit, API FastAPI, modèles ONNX et contrôles qualité.](figures/architecture.svg)

*Figure 2 — Architecture logicielle : interface Streamlit, API FastAPI, modèles ONNX et contrôles qualité.*

### 9.2 Choix techniques

| Brique | Choix | Justification |
|---|---|---|
| Classification (M1) | Architectures entraînées from scratch : réseau léger maison (FetoNet), ResNet-18/34/50, EfficientNet-B0, DenseNet-121, ConvNeXt-Tiny/Small | Mesurer l'apport de l'architecture et des augmentations sans poids pré-entraîné (OS6, section 8.6) |
| Segmentation (M2, M3, M5) | U-Net maison ; variantes MONAI (U-Net, Attention U-Net, U-Net++) ; nnU-Net v2 comme référence forte, from scratch | nnU-Net sert aussi de référence au challenge ACOUSLIC-AI ; comparaison à découpage identique |
| Détection (M5, M6) | YOLO (Ultralytics) construit depuis son fichier d'architecture `.yaml`, sans poids `.pt` | Boîtes et classes, inférence rapide, conforme à la règle from scratch |
| Calculs cliniques (M4) | Formules de Hadlock (AG, EPF) [21-23], percentiles de Hadlock 1991 ; standards INTERGROWTH-21st [24] à intégrer | Références cliniques publiées, sans apprentissage |
| Explicabilité | Grad-CAM, masques superposés, score de confiance | Le médecin voit sur quoi repose l'alerte |
| Export et inférence | ONNX et ONNX Runtime (modèle + fichier de prétraitement) | L'API n'embarque pas PyTorch ; image Docker légère |
| Données et MLOps | Catalogue et découpages par patiente versionnés (`data/`), augmentations propres à l'échographie, MLflow, DVC | Résultats reproductibles, sans fuite entre entraînement et test |
| API | FastAPI, SQLAlchemy 2 (PostgreSQL ; SQLite en local), authentification JWT, ReportLab pour le PDF | Contrat d'API documenté (OpenAPI), seule source de vérité de la plateforme |
| Interface praticien | Streamlit (Python) et Altair pour les courbes ; appelle l'API, sans logique clinique propre | Même langage que le reste du projet ; écrans clairs pour la démonstration et le test d'usage |
| Interopérabilité | Orthanc (serveur DICOM de test) | Démonstration proche du flux hospitalier (souhaitable) |
| Déploiement | Docker Compose : PostgreSQL + API + interface en une commande | Portabilité (ENF-08) |
| Qualité | GitHub Actions : intégration continue obligatoire avant fusion ; branche `main` protégée | Projet partagé à cinq qui reste toujours fonctionnel (ENF-12) |

### 9.3 Environnement de développement

Le développement s'appuie sur Python 3.12 (environnement géré par uv, dépendances
verrouillées par plateforme), PyTorch, MONAI pour l'imagerie médicale et OpenCV pour les
traitements géométriques. L'entraînement nécessite un GPU (machines de l'école, Kaggle ou
Google Colab) et un stockage suffisant pour ACOUSLIC-AI. Des scripts installent
l'environnement complet sous Windows et Linux, et vérifient la machine.

Le code est versionné sur GitHub. Chaque modification passe par une branche et une pull
request relue par un autre membre ; la fusion dans `main` exige que l'intégration continue
soit verte :

| Vérification | Rôle |
|---|---|
| Lint (Ruff) | Erreurs Python courantes (noms indéfinis, pièges classiques, appels bloquants…) |
| Règles FetoVision | Aucun poids pré-entraîné, aucune donnée de patiente, image médicale, base locale ou secret dans Git ; notebooks sans sorties ; `data/` conforme à son manifeste ; verrous de dépendances à jour |
| Tests Python | IA (dont un entraînement synthétique de bout en bout), API, interface Streamlit contre la vraie API, découpages et biométrie sur l'échantillon réel |
| Secrets (Gitleaks) | Aucun mot de passe, jeton ou clé dans les commits |
| Sécurité du code (Bandit) | Analyse statique de sécurité du code Python |
| Images Docker | Construction des images, démarrage de la pile et parcours de démonstration (patiente, examen, courbe, PDF, analyse) |

## 10. Critères d'évaluation et de recette

### 10.1 Métriques par module

Chaque module est évalué sur des patientes jamais vues à l'entraînement, selon les découpages
versionnés dans `data/splits/` ; M1 est en plus testé sur le jeu africain pour quantifier la
généralisation.

| Module | Métriques | Point de comparaison |
|---|---|---|
| M1 | Exactitude, F1 macro, matrice de confusion ; écart entre jeu espagnol et jeu africain ; comparaison des architectures from scratch | Résultats publiés sur FETAL_PLANES_DB [5] et sur le jeu africain [6] |
| M2, M3 | Dice, distance de Hausdorff, erreur absolue moyenne en mm | Classements publics HC18 [7] et ACOUSLIC-AI [9] ; U-Net maison contre nnU-Net |
| M4 | Erreur d'âge gestationnel en jours | Âge calculé à partir du PC de référence de HC18 |
| M5, M6 | Sensibilité, spécificité, AUC, mAP@0,5 | Sensibilité prioritaire, faux positifs plafonnés |
| Plateforme | Temps d'analyse par image, questionnaire d'utilisabilité SUS | Cibles à fixer avec l'encadrant |

### 10.2 Scénario de recette

La recette finale rejoue un examen complet devant le jury, dans l'interface Streamlit de la
pile Docker Compose. Un dossier est créé, puis une image de tête et une image abdominale sont
téléversées (ou choisies parmi les images de démonstration de `data/sample`). Le système
reconnaît les plans, mesure le PC, le BIP et le PA, calcule l'âge gestationnel et l'EPF, puis
affiche les explications. Le médecin valide les résultats et génère le compte rendu PDF. Une
image hors plan, soumise volontairement, doit être rejetée. Chaque étape du scénario est
rattachée aux exigences essentielles de la section 6. Une version automatisée du parcours
(dossier, examen, courbe, PDF, analyse) tourne déjà à chaque pull request.

## 11. Organisation et planning

### 11.1 Rôles et responsabilités

| Code | Rôle | Périmètre | Membre |
|---|---|---|---|
| R1 | Données et MLOps | Catalogue `data/`, téléchargement et harmonisation des jeux, anonymisation, découpage par patiente, MLflow et DVC | À attribuer |
| R2 | Classification et généralisation | M1, comparaison d'architectures from scratch, test sur le jeu africain | À attribuer |
| R3 | Segmentation et biométrie | M2, M3 et M4 : PC, BIP, PA, âge gestationnel, EPF, percentiles ; nnU-Net | À attribuer |
| R4 | Anomalies et explicabilité | M5, M6, Grad-CAM, réglage des seuils d'alerte | À attribuer |
| R5 | Plateforme et intégration | M7 : API FastAPI, interface Streamlit, dossier patiente, compte rendu PDF, DICOM, Docker | À attribuer |

La répartition nominative sera arrêtée lors du cadrage. La rédaction du rapport et la
préparation de la soutenance sont partagées ; la coordination agile tourne à chaque sprint de
deux semaines. Chaque pull request est relue par un membre d'un autre rôle ; le propriétaire du
dépôt administre les accès et la protection de la branche `main`.

### 11.2 Planning prévisionnel

Le projet est planifié sur seize semaines, en cinq phases (figure 3). Les semaines sont
comptées depuis le début du projet ; elles seront calées sur le calendrier officiel du
Capstone. Le socle technique (environnement, API, interface, CI, catalogue des données) étant
en place dès le cadrage, les phases suivantes se concentrent sur les modèles et l'intégration.

![Figure 3 — Planning prévisionnel sur 16 semaines (S1 à S16), phases et jalons J1 à J4.](figures/planning.svg)

*Figure 3 — Planning prévisionnel sur 16 semaines (S1 à S16), phases et jalons J1 à J4.*

### 11.3 Jalons de validation

| Jalon | Échéance | Critère de passage | Livrables |
|---|---|---|---|
| J1 · Sujet validé | Fin de la semaine 2 | Cahier des charges v2.0 approuvé par l'encadrant ; rôles attribués | Cahier des charges, dépôt et CI opérationnels |
| J2 · Baselines mesurées | Fin de la semaine 5 | M1 et M2 entraînés from scratch et évalués sur leurs jeux de test | Rapport d'exploration des données, premiers résultats |
| J3 · Démo gelée | Fin de la semaine 13 | Modules essentiels intégrés ; scénario de recette passé ; CI verte | Plateforme Docker Compose avec modèles exportés |
| J4 · Soutenance | Semaine 16 | Rapport remis ; démonstration et présentation devant le jury | Rapport final, support, vidéo |

## 12. Contraintes, risques et conformité

### 12.1 Contraintes

**Réglementaires.** Toute collecte de données réelles au Maroc relève de la loi n° 09-08 et du
contrôle de la CNDP, les données de santé étant sensibles [20]. Elle exige aussi l'accord d'un
comité d'éthique et l'anonymisation des fichiers DICOM.

**Licences.** ACOUSLIC-AI (CC BY-NC-SA 4.0) interdit l'usage commercial : sans effet pour un
projet académique, cette restriction deviendrait bloquante en cas de création d'une startup.
L'échantillon d'images redistribué dans le dépôt provient uniquement de jeux sous licence
CC BY 4.0, avec leur attribution.

**Méthodologiques.** La règle from scratch interdit tout poids pré-entraîné : les modèles
doivent atteindre des performances utiles avec les seules données publiques du projet.

**Matérielles.** L'entraînement from scratch des modèles de segmentation et de détection
nécessite un GPU, du temps de calcul et plusieurs dizaines de gigaoctets de stockage.

**Temporelles.** Le projet doit tenir en seize semaines, ce qui justifie la priorisation des
exigences (section 6).

### 12.2 Analyse des risques

| Risque | Probabilité | Impact | Mesure de maîtrise |
|---|---|---|---|
| Écart de performance sur des images d'autres appareils ou populations | Moyenne | Élevé | Évaluation séparée sur le jeu africain, adaptation de nos modèles par fine-tuning sur un petit échantillon, rejet des images hors distribution |
| Fuite de données entre entraînement et test (même patiente, images déjà augmentées) | Élevée | Élevé | Découpage par patiente et par image d'origine, versionné et vérifié automatiquement ; contrôle des doublons |
| Modèles from scratch moins performants faute de pré-entraînement | Élevée | Moyen | Augmentations propres à l'échographie, nnU-Net comme référence, architectures adaptées à la taille des jeux, résultats rapportés avec leurs limites |
| Calcul ou stockage insuffisants (ACOUSLIC-AI : 37,9 Go) | Moyenne | Moyen | Sous-échantillonnage des balayages ; GPU de l'école, Kaggle ou Google Colab |
| Fausses alertes inquiétant les patientes | Moyenne | Élevé | Validation médicale obligatoire, seuils calibrés, formulation « à contrôler » |
| Retard d'intégration entre modèles et plateforme | Moyenne | Moyen | Contrat d'API fixé (export ONNX + API), tests d'intégration en CI, démo gelée à J3 |
| Régression introduite par une modification non vérifiée (dépôt partagé à cinq) | Moyenne | Élevé | Branche `main` protégée, pull request relue, intégration continue obligatoire |
| Aucun praticien disponible pour le test d'usage | Moyenne | Moyen | Sollicitation précoce d'un service de gynécologie-obstétrique, par l'intermédiaire de l'encadrant |

### 12.3 Positionnement éthique

FetoVision est un outil d'aide à la décision, pas un dispositif de diagnostic. Les alertes sont
formulées « à contrôler » et ne constituent jamais un diagnostic, afin d'éviter toute
inquiétude injustifiée chez la patiente. Les performances annoncées ne valent que pour les
appareils et les populations testés ; elles seront présentées avec leurs limites.

## 13. Livrables

| Livrable | Contenu | Échéance |
|---|---|---|
| Cahier des charges validé | Le présent document (version 2.0, source Markdown et PDF), approuvé par l'encadrant | J1 (semaine 2) |
| Rapport d'exploration des données | Statistiques, qualité et préparation des jeux retenus ; découpages par patiente | J2 (semaine 5) |
| Dépôt GitHub | Code, configurations, notebooks enregistrés sans sorties, catalogue et échantillon de données, tests et intégration continue, instructions de reproduction ; les poids entraînés sont exportés en ONNX et partagés hors Git (DVC ou espace de l'équipe) | Continu ; version finale à J4 |
| Plateforme web | API FastAPI et interface Streamlit déployables par Docker Compose, avec les images de démonstration de `data/sample` | J3 (semaine 13) |
| Rapport technique final | État de l'art, données, méthodes, comparaison des architectures from scratch, résultats et limites | J4 (semaine 16) |
| Support de soutenance et vidéo | Présentation et démonstration de trois minutes | J4 (semaine 16) |
| Article court ou poster | Valorisation scientifique, en option | Après la soutenance |

## 14. Références

1. OMS, bureau régional de la Méditerranée orientale. Résultats de l'Enquête nationale sur la population et la santé familiale (ENPSF 2018). <https://www.emro.who.int/fr/mor/morocco-news/resultats-de-lenquete-nationale-sur-la-population-et-la-sante-familiale-enpsf-2018.html>
2. Aujourd'hui le Maroc. La mortalité infantile continue de reculer au Maroc (rapport UNICEF, OMS et Banque mondiale). <https://aujourdhui.ma/?p=460080>
3. Exemplars in Global Health. Morocco: neonatal and maternal mortality, conclusions. <https://www.exemplars.health/topics/neonatal-and-maternal-mortality/morocco/conclusions>
4. Alasmawi H., Saeed N., Yaqub M. Fetal-Gauge: a benchmark for assessing vision-language models in fetal ultrasound. arXiv 2512.22278, 2025. <https://arxiv.org/abs/2512.22278>
5. Burgos-Artizzu X. P. et al. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Scientific Reports 10, 10200, 2020. Données : Zenodo, doi:10.5281/zenodo.3904280.
6. Sendra-Balcells C. et al. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Scientific Reports 13, 2728, 2023. Données : Zenodo, doi:10.5281/zenodo.7540448.
7. van den Heuvel T. L. A. et al. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS ONE 13(8), 2018. Données : Zenodo, doi:10.5281/zenodo.1327317. <https://hc18.grand-challenge.org/>
8. Alzubaidi M. et al. Large-scale annotation dataset for fetal head biometry in ultrasound images. Data in Brief 51, 109708, 2023. <https://zenodo.org/record/8265464>
9. Sappia M. S. et al. ACOUSLIC-AI: Abdominal Circumference Operator-agnostic UltraSound measurement. Challenge MICCAI 2024. Données : Zenodo, doi:10.5281/zenodo.12697994. <https://acouslic-ai.grand-challenge.org/datasets/>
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

## 15. Annexe A — Corrections de la version 1.0

| Section | Version 1.0 | Version 2.0 | Raison |
|---|---|---|---|
| Fiche, historique | Version 1.0 du 7 octobre 2026 | Version 2.0 du 8 octobre 2026, liste des corrections | Traçabilité ; le PDF 1.0 est conservé tel quel |
| 1.3 Glossaire | « Modèle de fondation » | Retiré ; ajout de From scratch, découpage par patiente, DFO, PAG/GAG, API, CI | Cohérence avec la règle from scratch et la nouvelle pile |
| 3.2 OS3 | Standards INTERGROWTH-21st | Hadlock 1991 dans la version actuelle, INTERGROWTH-21st visés | Aligné sur l'implémentation (M4) |
| 3.2 OS6 | Réseau pré-entraîné ImageNet contre modèle de fondation fœtal | Comparaison d'architectures entraînées from scratch et des augmentations | Décision 0001 |
| 4.1, 4.3 | M7 sans technologie ; pré-entraînement non exclu | M7 = API FastAPI + interface Streamlit ; modèles pré-entraînés hors périmètre | Décisions 0001 et 0002 |
| 6 EF-07 | Percentile INTERGROWTH-21st | Percentile Hadlock 1991, INTERGROWTH-21st visé | Aligné sur l'implémentation |
| 7 | ENF-06 sans catalogue ; ENF-08 sans détail ; pas d'exigence qualité | ENF-06 avec catalogue et découpages versionnés ; ENF-08 précisé ; ENF-11 étendue à la règle from scratch ; ENF-12 qualité logicielle | Données et processus d'équipe |
| 8.1, 8.2 | Vérification du 7 octobre ; HC18 « accès libre » ; FETAL_PLANES_DB sans détail du découpage | Revérification du 8 octobre (licences, MD5, effectifs) ; HC18 sous CC BY 4.0 ; découpage officiel détaillé (7 129 / 5 271 images, 896 patientes de chaque côté) ; 806 patientes HC18 | Chiffres vérifiés sur les sources |
| 8.3, 8.4 | Licences des jeux complémentaires non indiquées | Licences « à vérifier » signalées ; Ultrasound Fetus Dataset écarté | Conformité des licences |
| 8.6 | Modèles pré-entraînés FetalCLIP, MobileFetalCLIP | Règle from scratch et ses contrôles | Décision 0001 |
| 8.7 | — | Organisation des données dans le dépôt (`data/`) | Dossier de données versionné |
| 9.1 | Figure du pipeline seule | Ajout de l'architecture logicielle (figure 2) | Nouvelle pile |
| 9.2 | EfficientNet ou ConvNeXt pré-entraînés, FetalCLIP ; SAM adapté ; React | Architectures from scratch ; U-Net et nnU-Net ; YOLO depuis `.yaml` ; ONNX ; FastAPI + Streamlit ; qualité | Décisions 0001 et 0002 |
| 9.3 | Intégration continue minimale | Processus de pull request et détail des vérifications obligatoires | Projet toujours fonctionnel |
| 10 | Découpage non précisé ; recette manuelle | Évaluation sur les découpages versionnés ; recette dans Streamlit, parcours automatisé en CI | Reproductibilité |
| 11 | R5 sans technologie ; planning sans socle ; jalons sans livrables | R1 et R5 précisés, relecture croisée ; planning aligné sur le socle en place ; livrables par jalon | Organisation et planning |
| 12 | Licence MobileFetalCLIP ; risque « poids de FetalCLIP non publiés » | Contrainte méthodologique from scratch ; risques « modèles from scratch » et « régression » ajoutés | Décision 0001, qualité |
| 13 | Modèles entraînés dans le dépôt GitHub ; plateforme non précisée | Poids exportés en ONNX et partagés hors Git ; plateforme FastAPI + Streamlit ; cahier en Markdown + PDF | Règles du dépôt |
| 14 | 20 références | Références de Hadlock et d'INTERGROWTH-21st ajoutées ; [17] et [18] cités pour mémoire | Calculs cliniques (M4) |
