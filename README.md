# NLP Product Categorization

Automatic categorization of unstructured product descriptions from PLM databases using Natural Language Processing.

## What it does

This script takes raw product descriptions — the kind you'd find in a real PLM database — and automatically groups them into categories without any manual labeling. It does this in three steps:

1. **Text cleaning with spaCy** — extracts only the meaningful words (nouns, verbs, adjectives) and lemmatizes them so that "Bremsung", "bremst" and "Bremse" all become the same word
2. **TF-IDF vectorization** — converts the cleaned texts into numerical vectors, giving more weight to rare domain-specific terms and less weight to common words
3. **K-Means clustering** — groups the vectors into k categories and identifies the most representative keywords per cluster

## Example output

```
Automatische Produktkategorisierung
=============================================

Kategorie 'Bremssystem':
  → Hydraulikpumpe erzeugt Druck im Bremssystem
  → Bremsscheibe aus Stahl für Hochleistungsfahrzeuge
  → Bremsbelag wandelt kinetische Energie in Wärme um
  Schlüsselbegriffe: bremssystem, bremsbelag, hydraulik

Kategorie 'Motor':
  → Temperatursensor misst die Motortemperatur kontinuierlich
  → Steuergerät verarbeitet Sensorsignale und regelt den Motor
  Schlüsselbegriffe: motor, steuergerät, sensor

Kategorie 'Karosserie':
  → Stahlträger verstärkt die Fahrzeugkarosserie strukturell
  → Aluminiumrahmen reduziert das Gesamtgewicht der Karosserie
  Schlüsselbegriffe: karosserie, stahl, verstärken
```

## Installation

```bash
pip install spacy scikit-learn
python -m spacy download de_core_news_lg
```

## Usage

```bash
python nlp_kategorisierung.py
```

To change the number of clusters, edit the `K` variable in the script. In a production setting, the optimal value of k would be determined using the **Elbow Method**.

## Tech stack

- [spaCy](https://spacy.io/) — NLP preprocessing and lemmatization
- [scikit-learn](https://scikit-learn.org/) — TF-IDF vectorization and K-Means clustering
- German language model: `de_core_news_lg`

## Limitations

TF-IDF + K-Means works well as a baseline but has known limitations with small datasets and German compound nouns (e.g. "Bremsscheibe" and "Bremssattel" are treated as completely different words). For production use, sentence embeddings (e.g. `sentence-transformers`) would yield significantly better clusters.
