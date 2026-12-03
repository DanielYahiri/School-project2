# Classification des fèves de cacao par la couleur

Master 2 Data Science & IA (DSIA), Université Félix Houphouët-Boigny — Deep Learning, Projet 2.
Binôme : **ASSAMOI Amoin Armida Yassine** et **YAHIRI Boh Daniel**.

Ce projet classe des photos de fèves de cacao en **3 catégories** et cherche à comprendre *sur quoi* les modèles s'appuient. Il compare trois approches :
- un apprentissage automatique classique à partir de caractéristiques extraites à la main (couleur et texture dans RGB, HSV et LAB) ;
- huit architectures de Deep Learning ;
- une étude d'ablation.

L'interprétabilité (Grad-CAM, SHAP, règles floues ANFIS) relie enfin les décisions des modèles à la couleur des fèves.

## Résultat principal

| | Modèle retenu | Macro-F1 (test) |
|---|---|---|
| Machine Learning | XGBoost, RGB + LAB, couleur + texture | 0,948 |
| **Deep Learning** | **M3 · EfficientNet-B0 pré-entraîné** | **0,959 ± 0,008** |

**M3** est le modèle final. ResNet50 (M2) obtient un score proche (0,967), mais M3 est près de 6 fois plus léger (4 M de paramètres contre 23,5 M) et plus rapide en prédiction. Il sépare aussi mieux les catégories 1 et 2, la principale source d'erreurs : ROC-AUC de 0,992 contre 0,980 pour XGBoost.

## Données

- **Images brutes** : 4 470 images de 60×60 pixels, réparties en 3 catégories (`data/feve.zip`, décompressé automatiquement).
- **Contrôle qualité** : plusieurs photos d'une même fève ont été repérées par similarité, puis regroupées (`data/groups.csv`). Les clichés redondants ou défectueux ont été écartés (`data/exclusions.csv`). Il reste **4 399 images de 1 540 fèves distinctes**.
- **Découpage** : 80 % / 20 %, **groupé par fève** (StratifiedGroupKFold). Une même fève ne se retrouve jamais à la fois dans l'entraînement et le test, ce qui évite toute fuite d'information. Le découpage est figé dans `data/splits/split.csv` et commun à toutes les expériences.

## Démarche

| Notebook | Partie | Contenu |
|---|---|---|
| `01_eda` | — | Exploration, qualité des images, répartition des classes |
| `01b_doublons` | — | Détection des photos d'une même fève, regroupement, exclusions |
| `02_pretraitement_couleurs` | I | Segmentation de la fève, espaces RGB / HSV / LAB, séparabilité, augmentation |
| `03_features` | II | 414 caractéristiques par espace : statistiques, histogrammes, GLCM, LBP, Gabor, HOG ; pouvoir séparateur (η²), t-SNE |
| `04_ml_classique` | III | KNN, SVM, Random Forest, XGBoost × 7 combinaisons d'espaces × couleur / texture / les deux ; vote par fève |
| `05_deep_learning` | IV | Architectures M1 à M8, 3 graines, tests de McNemar et bootstrap, coût / performance |
| `06_ablation` | V | Variantes A1 à A7 : apport de chaque composant, erreurs, fèves difficiles, règles ANFIS |
| `07_interpretabilite` | VII | Courbes ROC, Grad-CAM, SHAP, lien avec l'épreuve à la coupe |

Toutes les métriques sont en **moyenne macro** (précision, rappel, F1), avec en plus le MCC, le kappa et la ROC-AUC. Les réseaux sont entraînés sur **3 graines** (42, 7, 123) et présentés en moyenne ± écart-type (Partie VI).

## Résultats

### Machine Learning (Partie III)

| Algorithme | Macro-F1 (image) | Macro-F1 (vote par fève) |
|---|---|---|
| KNN | 0,895 | 0,879 |
| SVM | 0,922 | 0,909 |
| Random Forest | 0,914 | 0,893 |
| **XGBoost** | **0,948** | **0,939** |

Meilleure configuration : XGBoost, espaces RGB + LAB, caractéristiques de couleur et de texture.

### Deep Learning (Partie IV, test, 3 graines)

| Modèle | Macro-F1 | Paramètres | Prédiction (ms/image) |
|---|---|---|---|
| M1 · CNN classique | 0,891 ± 0,035 | 0,29 M | 0,33 |
| M2 · ResNet50 | 0,967 ± 0,007 | 23,51 M | 0,77 |
| **M3 · EfficientNet-B0** | **0,959 ± 0,008** | **4,01 M** | **0,48** |
| M4 · CNN multi-échelle | 0,912 ± 0,034 | 0,45 M | 0,42 |
| M5 · CNN + Transformer | 0,905 ± 0,018 | 0,56 M | 0,39 |
| M6 · CNN siamois | 0,908 ± 0,017 | 0,30 M | 0,34 |
| M7 · CNN-Transformer siamois | 0,888 ± 0,044 | 0,57 M | 0,39 |
| M8 · CNN-Transformer-ANFIS | 0,856 ± 0,024 | 0,72 M | 0,43 |

Les deux réseaux pré-entraînés (M2, M3) dépassent XGBoost. Les architectures entraînées depuis zéro restent en dessous, car le jeu de données est petit.

### Ablation (Partie V, test, 3 graines)

| Variante | Macro-F1 | Rappel cat. 2 |
|---|---|---|
| A1 · CNN seul | 0,920 ± 0,012 | 0,866 |
| A2 · CNN + espaces de couleur | 0,899 ± 0,009 | 0,822 |
| A3 · CNN multi-échelle + fusion | 0,912 ± 0,011 | 0,862 |
| A4 · CNN + siamois | 0,912 ± 0,015 | 0,846 |
| A5 · CNN + ANFIS | 0,897 ± 0,023 | 0,803 |
| A6 · CNN + Transformer + siamois | 0,886 ± 0,005 | 0,769 |
| A7 · CNN-Transformer-ANFIS (complet) | 0,888 ± 0,006 | 0,724 |

Sur des images de 60×60, ajouter des composants n'améliore pas le CNN de base. A5 et A7 sont même significativement moins bons (test de McNemar). Le gain vient surtout du **pré-entraînement** (M2, M3).

### Interprétabilité (Partie VII)

- **Grad-CAM (M3)** : dans chaque catégorie, le réseau regarde les zones de la fève à la couleur la plus typique : plus foncées et rouge-brun pour la cat. 1, violettes pour la cat. 2, claires et orangées pour la cat. 3.
- **SHAP (XGBoost)** : le canal **b\*** (axe bleu–jaune) est le critère principal, surtout pour la cat. 2. La texture joue un rôle secondaire.
- **Couleur de référence** (médianes des fèves de test, éclairage corrigé) :

| Catégorie | Teinte | L\* | a\* | b\* |
|---|---|---|---|---|
| Cat. 1 | brun-rouge | 39 | 19 | 13 |
| Cat. 2 | brun violacé, sombre | 36 | 16 | 5 |
| Cat. 3 | brun clair orangé | 59 | 16 | 23 |

- **Épreuve à la coupe** : les fèves de cat. 2 ressemblent aux fèves violettes et ardoisées, c'est-à-dire peu ou pas fermentées. C'est une ressemblance visuelle, pas une correspondance officielle.

<p align="center">
  <img src="results/figures/07_gradcam_exemples.png" width="620" alt="Exemples Grad-CAM">
</p>

### Limites et pistes d'amélioration

- **Limites** :
  - Grad-CAM est calculé à basse résolution (8×8).
  - SHAP répartit l'importance entre caractéristiques redondantes.
  - Une explication cohérente ne prouve pas qu'une décision est juste.
  - Les couleurs dépendent de l'éclairage des photos, qui est bleuté.
- **Améliorations possibles** :
  - Photographier en laboratoire, sous un éclairage neutre et constant, avec une carte de référence couleur, en meilleure résolution, idéalement sur fèves coupées.
  - Collecter plus de fèves distinctes, surtout les cas ambigus entre cat. 1 et cat. 2.
  - Faire étiqueter le niveau de fermentation par des experts.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Les notebooks s'exécutent dans l'ordre, depuis le dossier `notebooks/`. Les Parties IV et V ont été entraînées sur GPU (Google Colab et Kaggle, T4). Les notebooks 05 et 06 détectent l'environnement et réutilisent les modèles déjà entraînés s'ils sont présents.

**Modèles entraînés** : ils ne sont pas versionnés, car trop lourds. Ils sont à placer dans `models/` (`ml_meilleur.joblib`, `dl/M3_s42.pt`, …). Lien de téléchargement : *à compléter*.

## Application (Partie VIII) : CacaoScan

**Application en ligne : [cacoascan.streamlit.app](https://cacoascan.streamlit.app/)**

Application Streamlit de démonstration du modèle final **M3 (EfficientNet-B0, graine 42, macro-F1 test 0,952)**. Elle
reproduit exactement le prétraitement et le modèle validés dans le mémoire ; les tests automatiques le vérifient.

### Lancement

Depuis la racine du dépôt, avec `models/modele_final.pt` en place (produit par le notebook 07) :

```powershell
pip install -r app/requirements.txt
streamlit run app/app.py
```

L'application s'ouvre sur `http://localhost:8501`. Streamlit 1.50 ou plus récent est nécessaire.

### Fonctionnalités

| Rubrique | Contenu |
|---|---|
| **Accueil** | Présentation, fiche technique du modèle, accès direct à l'analyse |
| **Classification** | Une fève : import JPG / PNG, caméra ou galerie des 880 images de test ; vérification du format et des dimensions ; catégorie prédite, scores de confiance des 3 catégories, temps d'inférence, contrôles qualité, Grad-CAM, **fiche PDF**. Plusieurs fèves : traitement par lot, répartition, export CSV |
| **Analyse des images** | Prétraitement réellement appliqué (carré central → 60 × 60 px → normalisation ImageNet), espaces RGB / HSV / LAB et leurs 9 canaux, Grad-CAM commenté, couleur de la fève face aux références |
| **Historique** | Analyses de la session (date, fichier, catégorie, 3 scores, temps d'inférence), comparaison graphique, export CSV |
| **À propos** | Contexte, méthode, performances détaillées (matrice de confusion, ROC, effet du seuil, comparaison des modèles, galerie des erreurs), limites |

Garde-fous, appliqués avant la prédiction (`app/garde_fous.py`) :
- **plusieurs fèves sur une photo** : sur un fond clair et uni, les fèves sont repérées, découpées avec une marge de fond et classées une par une ;
- **image sans rapport avec une fève** : la représentation interne du réseau est comparée à celle des 3 519 images d'entraînement (distance de Mahalanobis et 10 plus proches voisins). Seuils fixés pour que 99,5 % des fèves de test passent chaque mesure. Au-delà, l'image est signalée « éloignée » et sa catégorie donnée sous réserve, mais seulement si elle montre un objet isolé et compact sur un fond clair ; sinon (texte, capture d'écran, scène, fond sombre), ou nettement au-delà du seuil (× 1,3), elle est déclarée « hors domaine » et aucune catégorie n'est affichée ;
- **image vide ou uniforme** : refusée.

Choix de rigueur :
- les scores sont présentés comme la confiance du réseau, pas comme des certitudes ; le repère « confiance élevée » est une convention d'affichage réglable, pas une validation ;
- HSV et LAB sont affichés pour l'analyse uniquement : le modèle ne reçoit que l'image RGB ;
- Grad-CAM est calculé sur le bloc 5 réel d'EfficientNet-B0 et présenté comme une localisation des régions contributives ;
- aucune image n'est enregistrée sur le serveur ; l'historique disparaît à la fermeture de l'onglet (miniatures seulement sur accord) ;
- l'application ne remplace ni une expertise professionnelle de la qualité du cacao, ni l'épreuve officielle à la coupe.

### Organisation du code

```
app/
  app.py          point d'entrée : configuration, menu latéral, routage
  vues/           une page par rubrique (accueil, classification, analyse_images, historique, apropos)
  inference.py    chargement du modèle, prétraitement, prédiction, Grad-CAM, contrôles qualité (sans Streamlit)
  rapport.py      fiche de classification PDF (ReportLab)
  etat.py         cache des ressources, historique et état partagé entre les pages
  ui.py           identité visuelle et composants
  garde_fous.py   détection de plusieurs fèves et des images hors domaine
  precalcul.py    performances sur le test et statistiques des garde-fous -> assets/
  assets/         bannière, illustration, performances pré-calculées
tests/            tests automatiques de l'application
.streamlit/       thème de l'application
```

Si le modèle change, régénérer les performances : `python app/precalcul.py`.

### Tests

```powershell
python -m pytest tests -v
```

21 tests, tous réussis :
- **fidélité** : image identique à celle de `src.data.load_images` ; probabilités identiques à `src.dl.predict` sur les 880 images de test (écart < 10⁻⁴) ; macro-F1 retrouvée (0,952) ;
- **fiabilité** : probabilités de somme 1, associées à la bonne classe ; poids inchangés après Grad-CAM ;
- **formats** : JPG et PNG donnent le même résultat ; PNG transparent et grande image rectangulaire acceptés ; fichier corrompu, GIF et image trop petite refusés avec un message clair ;
- **exports** : fiche PDF valide ; identifiant d'historique propre à chaque image ;
- **garde-fous** : aucune des 880 fèves de test vue comme plusieurs fèves ni déclarée hors domaine (≈ 1 % signalées « éloignées ») ; photos de 2, 3 et 4 fèves correctement comptées ; images sans fève (bannière, bruit, image uniforme, captures d'écran de texte) rejetées.

L'affichage a aussi été vérifié sur écran large (1 440 px) et sur mobile (400 px).

### Limites techniques restantes

- Le modèle a appris sur des photos de 60 × 60 px, sur fond blanc bleuté : une photo prise autrement peut être mal classée (les contrôles qualité le signalent, sans pouvoir le corriger).
- La caméra du navigateur ne fonctionne qu'en local (`localhost`) ou en HTTPS.
- Le temps d'inférence affiché dépend de la machine (processeur ou GPU).
- Garde-fous : des fèves qui se touchent sont comptées comme une seule, la détection de plusieurs fèves suppose un fond clair et uni, et une image intermédiaire (par exemple un objet brun sur fond clair) peut passer avec le seul avertissement « éloignée ».

## Structure

```
data/
  feve.zip               images (décompressées automatiquement)
  groups.csv             regroupement des photos par fève
  exclusions.csv         images écartées et motif
  splits/split.csv       découpage entraînement / test figé
  features/              caractéristiques extraites (non versionnées)
notebooks/               01 à 07, une partie du projet par notebook
src/                     code réutilisable
  config.py  data.py  preprocess.py  colorspaces.py
  features.py  ml.py  dl.py  evaluation.py  interpret.py
models/                  modèles entraînés (non versionnés)
results/
  figures/               figures des notebooks
  tables/                résultats chiffrés (CSV)
docs/                    photos de référence de l'épreuve à la coupe
app/                     application Streamlit CacaoScan (voir Partie VIII)
tests/                   tests automatiques de l'application
```

## Références

- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Lundberg et al. (2020). *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence.
- Jang (1993). *ANFIS: Adaptive-Network-based Fuzzy Inference System*. IEEE Trans. SMC.
- Fawcett (2006). *An introduction to ROC analysis*. Pattern Recognition Letters.
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
- Racine et al. (2019). *Development and Characterization of a Pilot-Scale Model Cocoa Fermentation System…*. Foods 8(3), 102 — photo de fève coupée (Fig. 1C) réutilisée sous licence CC BY 3.0.
- ISO 1114 — *Fèves de cacao — Épreuve à la coupe*.
