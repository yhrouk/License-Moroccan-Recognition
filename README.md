# Moroccan License Plate Recognition — Double YOLOv8

Système de vision par ordinateur pour détecter les plaques d'immatriculation marocaines et reconnaître leurs chiffres et lettres arabes à partir d'une image, d'une vidéo ou d'une webcam.

**Projet académique — Master Intelligence Artificielle et Sciences des Données (IASD)**  
Université Mohammed I — Faculté des Sciences d'Oujda  
Réalisé par **Youssef Hrouk**.

## Objectifs

- Localiser automatiquement une ou plusieurs plaques sur une image.
- Reconnaître les chiffres, les lettres arabes et les caractères pris en charge.
- Reconstruire le numéro d'immatriculation à partir des positions des caractères.
- Proposer une application interactive pour tester le système sur différents médias.

## Architecture de la solution

La solution finale repose sur deux modèles YOLOv8 entraînés séparément, plutôt que sur un moteur OCR générique.

```mermaid
flowchart TD
    A[Image, vidéo ou webcam] --> B[YOLOv8 1 : détecter la plaque]
    B --> C[Recadrage de la plaque]
    C --> D[YOLOv8 2 : détecter les caractères]
    D --> E[Tri spatial de gauche à droite]
    E --> F[Vérification du format]
    F --> G[Plaque annotée et texte reconnu]
```

| Modèle | Entrée | Sortie |
|---|---|---|
| YOLOv8 — Détecteur de plaques | Image du véhicule | Coordonnées et confiance de chaque plaque |
| YOLOv8n — Détecteur de caractères | Plaque recadrée | Boîtes, classes et scores des caractères |
| Post-traitement | Caractères détectés | Numéro, lettre et code de région |

Le post-traitement trie les caractères selon la position horizontale de leur centre. Il contrôle la plausibilité du format sans inventer de caractère manquant.

Exemple illustratif : `12345 | ب | 48`.

## Datasets

### Détection de plaques

Deux sources servent à constituer le corpus de détection :

- **Moroccan License Plate Detection** — export Roboflow v4 au format TensorFlow.
- **Moroccan ANPR** — corpus marocain enrichi, export Roboflow v2 au format YOLOv8.

La préparation inclut la collecte de photos de véhicules, l'annotation des plaques avec Roboflow, l'augmentation des données (variation de contraste, bruit, etc.) et la normalisation des classes en une seule classe de plaque. Les variantes d'une même photo doivent rester dans le même ensemble, afin de limiter les fuites de données.

Découpage cible par groupes : **70 % entraînement, 15 % validation, 15 % test**. Les effectifs définitifs dépendent du corpus enrichi et de son audit.

### Détection de caractères

Source : [Read License Plate v3 — SmartTechInnov, Roboflow Universe](https://universe.roboflow.com/smarttechinnov/read-license-plate-1w2dp/dataset/3), sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les annotations ont été adaptées en boîtes englobantes.

Le corpus préparé contient **949 plaques recadrées, 6 653 annotations de caractères et 18 classes** :

- 10 chiffres : `0 1 2 3 4 5 6 7 8 9`.
- 7 lettres arabes : `أ ب د ط ه و ي`.
- 1 lettre latine : `W` (notamment pour les plaques WW).

| Split | Nombre d'images | Proportion |
|---|---:|---:|
| Train | 765 | 80,6 % |
| Validation | 92 | 9,7 % |
| Test | 92 | 9,7 % |
| **Total** | **949** | **100 %** |

## Entraînement

Les notebooks sont exécutés sur **Kaggle**, avec **PyTorch** et **Ultralytics**. Le détecteur de caractères utilise YOLOv8n préentraîné, adapté aux classes du corpus.

Configuration du détecteur de caractères :

| Paramètre | Valeur |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Taille d'entrée | 640 × 640 |
| Batch size | 16 |
| Époques maximum | 35 |
| Early stopping (patience) | 8 |
| Seed | 42 |
| Précision mixte (AMP) | Activée |
| Époques réalisées | 26 |
| Meilleur checkpoint | Époque 18 |

Les retournements et Mosaic sont désactivés pour le modèle caractères, car ils risquent de modifier la structure ou le sens de lecture des plaques.

## Résultats expérimentaux

Métriques observées sur les **ensembles de validation** :

| Indicateur | Détection de plaques (essai initial, 2 époques) | Détection des caractères (meilleur checkpoint) |
|---|---:|---:|
| Précision | 87,9 % | 94,5 % |
| Rappel | 75,0 % | 94,3 % |
| mAP@0.50 | 84,7 % | **99,0 %** |
| mAP@0.50:0.95 | 45,0 % | 68,3 % |
| Images de validation | 60 | 92 |

Pour le second modèle, la validation contient 662 annotations. Le temps d'entraînement affiché est **2,7 minutes** sur Tesla T4, avec **3,5 ms par plaque recadrée** lors de la validation (prétraitement : 0,1 ms, inférence : 2,0 ms, post-traitement : 1,4 ms).

Une démonstration de l'application a traité une image avec une plaque en **0,16 s**. Cette mesure isolée ne constitue pas une moyenne.

> Le mAP caractérise la qualité de détection des objets. Un mAP de 99 % ne signifie pas que 99 % des plaques complètes sont correctement lues. Le notebook prévoit aussi une évaluation de la transcription avec le CER, l'Exact Match et l'exactitude de la lettre arabe ; les résultats définitifs de test et de bout en bout restent à documenter.

## Technologies

| Technologie | Utilité |
|---|---|
| Python | Développement du pipeline |
| PyTorch | Cadre de deep learning et calcul sur GPU |
| Ultralytics YOLOv8 | Détection des plaques et des caractères |
| Roboflow | Annotation et augmentation des données |
| Kaggle | Environnement d'entraînement |
| OpenCV / Pillow | Traitement et annotation des images et vidéos |
| Gradio | Interface interactive locale |
| imageio-ffmpeg | Encodage vidéo |

## Utilisation

### 1. Entraîner les modèles sur Kaggle

1. Activer un accélérateur GPU dans les paramètres Kaggle.
2. Exécuter le notebook `Moroccan_ANPR_YOLOv8_Kaggle_GPU.ipynb` avec le dataset de plaques pour obtenir le premier détecteur.
3. Ajouter les poids de détection de plaques et le dataset de caractères `Moroccan_YOLOv8_Characters_Dataset.zip` dans le notebook `Moroccan_ANPR_Double_YOLOv8_Kaggle.ipynb`.
4. Configurer les chemins `PLATE_WEIGHTS` et `DATA_SOURCE` si la détection automatique des fichiers ne suffit pas.
5. Exécuter la préparation des données, l'entraînement et l'évaluation, puis récupérer les modèles finaux.

Fichiers attendus pour l'application :

- `plate_detector.pt` : détecteur de plaques.
- `character_detector.pt` : détecteur des 18 classes de caractères.
- `character_config.json` : configuration facultative issue de la validation, avec la clé `threshold`.

### 2. Lancer l'application en local

Décompresser `Moroccan_ANPR_Double_YOLOv8_Application.zip`, puis copier les deux poids dans le même dossier que `app.py`.

```text
application/
├── app.py
├── anpr_core.py
├── requirements.txt
├── plate_detector.pt
├── character_detector.pt
└── character_config.json   # facultatif
```

Avec [uv](https://docs.astral.sh/uv/) et Python 3.11, depuis le dossier de l'application :

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
uv run --no-project app.py
```

Ouvrir **http://127.0.0.1:7860** dans le navigateur.

Pour un projet uv disposant déjà d'un `pyproject.toml`, utiliser `uv sync` puis `uv run app.py` si les dépendances y sont définies. Pour accélérer les prédictions, installer une version de [PyTorch compatible avec CUDA](https://pytorch.org/get-started/locally/) dans le même environnement.

### Fonctionnalités de l'interface

- **Image :** téléverser une photo, visualiser les boîtes et le texte reconstruit.
- **Vidéo :** analyser les images échantillonnées, exporter la vidéo annotée et les détections en CSV horodaté.
- **Webcam :** lancer une capture périodique avec affichage des lectures. La cadence dépend du matériel.
- **Confiance :** régler les seuils de détection et consulter le statut de lecture.

Le traitement vidéo ne réalise pas le suivi des véhicules uniques. La sortie vidéo est exportée sans audio.

## Perspectives

- Renforcer la diversité des lettres rarement représentées et des conditions de capture.
- Évaluer le pipeline complet sur des véhicules indépendants des données d'entraînement.
- Améliorer le redressement des plaques inclinées et la prise en charge des nouveaux formats.

Ce projet est destiné à un usage académique. Utiliser uniquement des médias autorisés, respecter la licence de chaque dataset et éviter la diffusion de données d'immatriculation identifiantes sans autorisation.

## Auteur

**Youssef Hrouk** — Master IASD, Université Mohammed I, Oujda  
[GitHub](https://github.com/yhrouk) · [LinkedIn](https://www.linkedin.com/in/youssefhrouk/)
