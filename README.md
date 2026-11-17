# Projet 2 : classification des fèves de cacao

Master 2 DSIA, Deep Learning. Binôme : ASSAMOI Amoin Armida Yassine, YAHIRI Boh Daniel.

Classification de fèves de cacao en 3 catégories par fusion d'espaces de couleur (RGB, HSV, LAB), Machine Learning, Deep Learning et ANFIS.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Le dataset est versionné sous forme d'archive (`data/feve.zip`). Il est décompressé automatiquement au premier appel de `src.data.get_split()`.

## Structure

```
data/
  feve.zip            dataset (4 470 images 60x60, 3 classes)
  splits/split.csv    split 80/20 figé, commun à toutes les expériences
  features/           matrices de caractéristiques (non versionnées)
notebooks/            01 EDA -> 07 interprétabilité
src/                  code réutilisable (config, données, couleurs, features, modèles, évaluation)
models/               modèles entraînés (non versionnés)
results/              figures et tableaux
app/app.py            application Streamlit
docs/                 énoncé et supports
```

## Application

```powershell
streamlit run app/app.py
```
