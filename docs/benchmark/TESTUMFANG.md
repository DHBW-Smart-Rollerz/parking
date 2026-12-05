# Was der Benchmark testet

Der Benchmark prüft **Modell und klassische Pipeline zusammen**: Er lässt das Netz und danach Rechteck-Fit, Tracking und Planung über annotierte Testfahrten laufen und vergleicht jedes Bild mit der Annotation. Ausführung und Dateien: siehe [README.md](README.md).

## Eingabe

- Testfahrten aus `data/BEV_PARKING/` (CVAT-Export, Parking-BEV 800 × 717 px, 3 mm/px)
- ein Modell (`--model`) und die aktuelle Pipeline-Konfiguration (`config/planning.yaml`)
- Schwellen, Gates und Gewichte aus `config/benchmark.yaml`

Jede Fahrt ist eine Sequenz: Die Pipeline startet pro Fahrt neu und bekommt die Bilder in Aufnahmereihenfolge.

## Die vier Prüfebenen

### L1 Detektion: Findet das Netz die Plätze und erkennt es den Status?

- **Zuordnung:** Eine Detektion gehört zu einer Annotation, wenn sich ihre Vierecke (in mm) zu mindestens 50 % überdecken (Polygon-IoU ≥ 0,5) und beide dieselbe Art haben (90° oder parallel). Jede Annotation bekommt höchstens eine Detektion (Ungarischer Algorithmus).
- **Richtig:** zugeordnet und gleiche Klasse.
- **Falscher Status** (z. B. frei statt gesperrt): zählt als Fehler beider Klassen.
- **Ergebnis:** Precision, Recall und F1 je Klasse, Macro-F1 (Mittel über alle Klassen, seltene zählen gleich viel).

### L2 Geometrie: Wie genau liegen Ecken und Rechteck?

Nur für zugeordnete Paare:

- **Eckenfehler** in mm, getrennt nach sichtbaren und geschätzten Ecken (im schwarzen Bereich). Ecken am Bildrand sind unbekannt und zählen nicht.
- **Rechteck-Fit:** Abstand der Mittelpunkte (mm) und Winkelfehler (°) zwischen dem Fit der Detektion und dem Fit der Annotation.
- **Lokalisiert:** Anteil der Plätze innerhalb einer lockeren (36 mm / 10°) und einer strengen Toleranz (18 mm / 5°), angelehnt an die Parkplatz-Literatur.
- **Zuverlässige Fits:** Anteil der Detektionen, deren Rechteck die Prüfung gegen das Regelwerk besteht.

### L3 System: Wählt die Pipeline das richtige Ziel?

Die komplette Pipeline (Fit, Kalman-Tracking, Planung) läuft über jede Fahrt.

- **Fehlziel:** Das gewählte Ziel liegt (bis 200 mm) auf einem Platz, der als besetzt oder gesperrt annotiert ist. Ziele außerhalb des Bildes sind nicht prüfbar und zählen nicht.
- **Zielabdeckung:** Anteil der Bilder mit einem Ziel, in denen ein freier Platz annotiert ist.
- **Zielwechsel** je 100 Bilder und **Zeit bis zum ersten Ziel**, ab dem ersten annotierten freien Platz.

### L4 Laufzeit: Ist es schnell genug?

Zeit für Netz + Pipeline je Bild (Median und p95), auf dem Rechner, auf dem der Benchmark läuft.

## Bestanden oder nicht

Erst müssen alle Gates erfüllt sein, sonst gilt der Lauf als **nicht gewertet**:

| Gate | Bedingung |
| --- | --- |
| G1 Sicherheit | kein einziges Fehlziel |
| G2 Echtzeit | p95 ≤ 100 ms (nur auf dem NUC aussagekräftig) |
| G3 Keine vergessene Klasse | Recall jeder Klasse ≥ 70 % |

Dann ergibt sich der **Score 0–100**: Jede Metrik wird zwischen einem schlechten und einem guten Referenzwert auf 0–1 abgebildet und gewichtet (Detektion 30 %, Geometrie 25 %, System 30 %, Laufzeit 15 %). Das 95-%-Intervall kommt aus einem Bootstrap über Blöcke von 10 aufeinanderfolgenden Bildern. Ab 85 gilt ein Modell als einsatzbereit, unter 70 als nicht ausreichend.

## Was der Benchmark nicht testet

- **Fahren und Regeln:** keine Regelung, kein echtes Einparken, keine Kollisionen. Geprüft wird nur, ob das richtige Ziel gewählt wird.
- **Tracking mit Pose:** Die Testfahrten haben keine Fahrzeugpose, das Tracking läuft im Fahrzeug-KS.
- **Track-Fragmentierung:** „Tracks je echtem Platz“ braucht Track-IDs in der Annotation und wird noch nicht gemessen.
- **Laufzeit auf dem Fahrzeug:** nur, wenn der Benchmark auf dem NUC läuft.
- **Unabhängige Ground Truth:** Das aktuelle Testset v4 wurde mit dem Modell vorannotiert, Eckenfehler und Geometrie sind dort zu optimistisch.

## Tests der Benchmark-Logik

`test/test_benchmark.py` prüft die Rechenregeln selbst mit konstruierten Beispielen: Polygon-IoU, Zuordnung nur bei gleicher Art, falscher Status als Fehler beider Klassen, Toleranzstufen, 180°-Symmetrie des Winkels, Macro-F1, Erkennung von Fehlzielen, Score mit Begrenzung und Umverteilung fehlender Metriken, Gates, Bewertung sowie die Reproduzierbarkeit des Bootstraps.
