"""
Automatische Produktkategorisierung mit NLP
============================================
Dieses Skript zeigt wie unstrukturierte Produktbeschreibungen
aus einer PLM-Datenbank automatisch in Kategorien gruppiert werden.

Pipeline:
    1. Texte mit spaCy bereinigen (Lemmatisierung, Stoppwörter entfernen)
    2. TF-IDF: Texte in Zahlenvektoren umwandeln
    3. K-Means: Automatisch Cluster (Kategorien) finden

Installation:
    pip install spacy scikit-learn
    python -m spacy download de_core_news_md
"""

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# ---------------------------------------------------------------------------
# Beispieldaten – rohe Produktbeschreibungen wie sie in einer PLM-DB stehen
# ---------------------------------------------------------------------------
produkte = [
    # Bremssystem
    "Hydraulikpumpe erzeugt Druck im Bremssystem",
    "Bremsscheibe aus Stahl für Hochleistungsfahrzeuge",
    "Bremssattel klemmt die Bremsbeläge an die Scheibe",
    "Bremsflüssigkeit überträgt den Hydraulikdruck auf die Bremsen",
    "Bremsbelag wandelt kinetische Energie in Wärme um",
    "Antiblockiersystem verhindert das Blockieren der Räder beim Bremsen",
    # Sensoren & Elektronik
    "Temperatursensor misst die Motortemperatur kontinuierlich",
    "Drucksensor überwacht den Öldruck im Motor",
    "Steuergerät verarbeitet Sensorsignale und regelt den Motor",
    "Lambdasonde misst den Sauerstoffgehalt im Abgas",
    "Raddrehzahlsensor erfasst die Geschwindigkeit jedes einzelnen Rades",
    "Steuergerät analysiert Fahrdaten und optimiert den Kraftstoffverbrauch",
    # Karosserie & Struktur
    "Stahlträger verstärkt die Fahrzeugkarosserie strukturell",
    "Aluminiumrahmen reduziert das Gesamtgewicht der Karosserie",
    "Schweißnaht verbindet die Karosserieteile dauerhaft",
    "Querträger absorbiert die Aufprallenergie bei einem Frontalcrash",
    "Dachstruktur besteht aus hochfestem Stahl für den Überschlagschutz",
    "Seitenaufprallschutz verstärkt die Türen gegen seitliche Kollisionen",#
]

# ---------------------------------------------------------------------------
# Schritt 1: Texte mit spaCy bereinigen
# ---------------------------------------------------------------------------
nlp = spacy.load("de_core_news_lg")

def bereinige_text(text):
    """Behält nur relevante Wörter: Nomen, Verben, Adjektive – lemmatisiert."""
    doc = nlp(text)
    woerter = [
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ("NOUN", "VERB", "ADJ")
        and not token.is_stop
        and len(token) > 2
    ]
    return " ".join(woerter)

bereinigte_texte = [bereinige_text(p) for p in produkte]

# ---------------------------------------------------------------------------
# Schritt 2: TF-IDF – Texte als Zahlenvektoren darstellen
# ---------------------------------------------------------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(bereinigte_texte)

# ---------------------------------------------------------------------------
# Schritt 3: K-Means – Cluster finden
# ---------------------------------------------------------------------------
K = 3  # Anzahl Kategorien – in der Praxis z.B. per Elbow-Methode bestimmen
modell = KMeans(n_clusters=K, random_state=42, n_init=10)
modell.fit(X)

# ---------------------------------------------------------------------------
# Ergebnis ausgeben
# ---------------------------------------------------------------------------
print("Automatische Produktkategorisierung")
print("=" * 45)

cluster_namen = {}  # wird unten befüllt

for cluster_id in range(K):
    print(f"\nKategorie {cluster_id + 1}:")
    for i, label in enumerate(modell.labels_):
        if label == cluster_id:
            print(f"  → {produkte[i]}")

    # Top-Keywords des Clusters anzeigen
    center = modell.cluster_centers_[cluster_id]
    top_indizes = center.argsort()[-3:][::-1]
    keywords = [vectorizer.get_feature_names_out()[j] for j in top_indizes]
    print(f"  Schlüsselbegriffe: {', '.join(keywords)}")
