# Training des Parkplatz-Detektors auf der DGX H100 („Deep-Thought“)

Anleitung von den annotierten Daten bis zum Modell auf dem Fahrzeug. Grundlage ist das
„DGX H100 - How To“ der DHBW. Wichtigste Regeln von dort:

- **Auf der DGX nichts direkt ausführen, nur über SLURM** (`sbatch`). Sonst wird der Account gesperrt.
- Jobnamen nach dem Schema `<Benutzername>_<Jobname>`. `upload.sh` setzt den Namen automatisch.
- Am Semesterende wird aufgeräumt. Ergebnisse immer gleich mit `download.sh` herunterladen.

## 0. Einmalig: SSH-Zugang

```bash
ssh-keygen -t ed25519 -C "<LDAP-Benutzername>"
ssh-copy-id <LDAP-Benutzername>@141.31.112.54
```

In `~/.ssh/config` eintragen (die Skripte nutzen den Namen `deep-thought`):

```text
Host deep-thought
    HostName 141.31.112.54
    IdentityFile ~/.ssh/id_ed25519
    User <LDAP-Benutzername>
```

Test: `ssh deep-thought` muss ohne Passwort funktionieren.

## 1. Datensatz exportieren (Laptop/NUC)

Die Bilder müssen zur Parking-BEV des Fahrzeugs passen, also mit der Kalibrierung
**ihres** Tages erzeugt sein. Die CVAT-Exporte in `data/BEV_PARKING` stammen noch aus der alten
Pipeline. `data/BEV_PARKING_calib_2026-10-28` ist die umgerechnete Fassung
(`tools/convert_dataset_calibration.py`). `data/BEV_2026_11_26` ist die Fahrt vom 26.11.
(Kalibrierung `calib_2026-11-26.bin`). Ein Datensatzordner enthält die `annotations.xml` von CVAT und
daneben die Bilder (hier `2026-11-26_parking/`, entpackt aus
`data/cvat_upload/2026-11-26_parking/2026-11-26_parking_images.zip`).

Alle annotierten Fahrten zusammen exportieren:

```bash
cd ~/smarty_workspace && source install/setup.zsh
python3 src/parking/tools/export_dataset.py \
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v* \
    src/parking/data/BEV_2026_11_26 \
    --out src/parking/data/yolo/parking_bev_2026-12-20
```

Stand 2026-12-20: 1141 Trainings- und 299 Validierungsbilder (Blöcke aus jeder Fahrt),
1679 Einträge in `train.txt` (Oversampling). Bilder mit einem Polygon ohne vier Punkte
werden übersprungen (im Log), sie in CVAT korrigieren und neu exportieren.

- Die Testfahrt `rosbag2_2026_10_28-13_36_43` wird nie exportiert (Testset des Benchmarks).
- `--oversample Parking_90_gesperrt=3` ist voreingestellt: Bilder mit gesperrten 90°-Plätzen
  stehen dreimal in `train.txt`. Das ist die seltenste Klasse, und sie wird mit „frei“
  verwechselt.
- `--val-bag <rosbag>` hält eine ganze Fahrt als Validierung zurück (Leave-one-bag-out).
  Das ist ehrlicher als die Blöcke, aber die Fahrt fehlt dann im Training.

Neue Fahrten (z. B. 2026-11-26) in CVAT annotieren. Vorher die Frames mit der
Kalibrierung **ihres** Tages extrahieren:

```bash
python3 src/parking/tools/extract_frames.py <bag> src/parking/data/frames_parking_bev/<name> \
    --view parking_bev --calibration config/parking_bev/calib_2026-11-26.bin --every 3
```

## 2. Hochladen

```bash
src/parking/tools/dgx/upload.sh src/parking/data/yolo/parking_bev_2026-12-20
```

Kopiert nach `~/parking_training` auf der DGX: `train_yolo_pose.py`, `run_training.sh`,
die beiden `.slurm`-Jobs, `sweep.txt` und den Datensatz als `dataset/`.

## 3. Training starten

```bash
ssh deep-thought
cd ~/parking_training
sbatch train_yolo_pose.slurm                 # ein Training (yolo26n-pose, 800 px, alle Augmentierungen)
MODEL=yolo26s-pose.pt sbatch train_yolo_pose.slurm   # anderes Basismodell
sbatch train_yolo_pose_sweep.slurm           # alle Zeilen von sweep.txt (max. 2 gleichzeitig)
```

Überwachen und abbrechen:

```bash
squeue -u $USER                 # Status
tail -f slurm-<Job-ID>.out      # Log (Sweep: slurm-<Job-ID>_<Lauf>.out)
scancel <Job-ID>                # abbrechen
sinfo -o "%P %G %D %T"          # freie GPUs
```

Augmentierungen (Standardwerte von `train_yolo_pose.py`, gelten für jeden Job):

| Augmentierung | Argument | Standard |
| --- | --- | --- |
| Mosaic (4 Bilder gekachelt, aus in den letzten 10 Epochen) | `--mosaic` | 1.0 |
| Rotation | `--degrees` | ±15° |
| Verschiebung | `--translate` | ±10 % |
| Skalierung | `--scale` | ±20 % |
| Helligkeit | `--hsv-v` | ±40 % |
| Rauschen (Gauß, σ 5–15 Grauwerte) | `--noise` | p = 0.3 |
| Unschärfe (Gauß- oder Bewegungsunschärfe) | `--blur` | p = 0.2 |
| Kontrast (±30 %) | `--contrast` | p = 0.3 |
| Spiegeln, Farbton/Sättigung | – | aus (Straßenseite zählt, Graubild) |

Rauschen, Unschärfe und Kontrast laufen über Albumentations. Ohne das Paket würde
Ultralytics sie stillschweigend weglassen, deshalb bricht das Training dann ab. Im Log steht
bei Erfolg eine Zeile `albumentations: GaussNoise(...)`.

Hinweise:

- Der erste Job installiert Ultralytics 8.4.193 (wie lokal) und Albumentations 2.0.8 in
  `~/parking_training/.container_home`. Spätere Jobs starten schneller. Eine ältere
  Installation ohne Albumentations wird automatisch ergänzt.
- Ein Job läuft höchstens 1 h. Das Training beendet sich nach 50 min sauber
  (`HOURS=0.83`) und speichert das beste Modell.
- Einstellungen per Umgebungsvariable: `MODEL`, `IMGSZ` (800), `EPOCHS` (300), `BATCH` (32), `HOURS`.
  Für einen Lauf: `EXTRA_ARGS="--mosaic 0.0 --seed 3" sbatch train_yolo_pose.slurm`.
- `sweep.txt`: eine Zeile pro Lauf mit zusätzlichen Argumenten von `train_yolo_pose.py`
  (`--mosaic`, `--degrees`, `--translate`, `--scale`, `--hsv-v`, `--noise`, `--blur`, `--contrast`,
  `--seed`, `--model`, `--no-cos-lr`, `--train-list`). Jede Zeile braucht einen eigenen `--name`,
  sonst überschreiben sich Läufe. Ohne `--name` enthält der Laufname den Datensatz.
- Der aktuelle Sweep (4 Läufe): alle Augmentierungen mit Seed 0 und 1, Rotation ±5° und ohne
  Rauschen/Unschärfe/Kontrast (zeigt, ob diese helfen).
- `sweep_resolution.txt` (Latenz, 2026-12-23): Training mit kleinerer Eingangsgröße (640/576/512)
  für ein schnelleres Netz auf dem Hailo-8. Vor dem Upload als `sweep.txt` kopieren. Ohne
  Retraining verliert das Modell bei kleinerer Eingabe zu viel (576×640: Macro-F1 0,926 und
  10 Fehlziele statt 0,943 und 0). Danach exportieren mit `imgsz=[H, W]` passend zur Größe
  (z. B. 576×640) und erneut `tools/hailo/` kompilieren.
- Einzelne Zeilen neu starten: `sbatch --array=1,3 train_yolo_pose_sweep.slurm`.
- Mosaic (vier Bilder zu einem gekachelt) 1.0 ist Standard: auf der Testfahrt Macro-F1 0,911 statt 0,857 mit 0.5.
- `train_gesperrt5.txt` im Datensatz: gesperrte 90°-Plätze 5-fach statt 3-fach (`export_dataset.py --oversample Parking_90_gesperrt=5`, `train.txt` daraus umbenennen).
- Andere Basismodelle (z. B. `yolo26s-pose.pt`) vorher nach `~/parking_training/` kopieren, die DGX lädt aus dem Netz oft zu langsam.
  `--array=0-N%2` im Sweep-Job an die Zeilenzahl anpassen (N = Zeilen − 1).

## 4. Ergebnisse herunterladen und vergleichen (Laptop/NUC)

```bash
src/parking/tools/dgx/download.sh          # -> src/parking/runs/dgx/<lauf>/
```

Ausgewählt wird mit dem Benchmark auf der Testfahrt, nicht mit mAP. Der Benchmark prüft
auch die Fehlziele und die Gates:

```bash
python3 src/parking/tools/benchmark.py \
    src/parking/data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
    --model src/parking/runs/dgx/<lauf>/weights/best.pt --name <lauf>
```

Die Rangliste steht in `docs/benchmark/leaderboard.md`.

## 5. Modell auf das Fahrzeug bringen

```bash
cp src/parking/runs/dgx/<lauf>/weights/best.pt src/parking/models/yolo_pose_parking_bev.pt
python3 src/parking/tools/export_openvino.py src/parking/models/yolo_pose_parking_bev.pt --imgsz 736 800
```

In `config/model.yaml` (Abschnitt `yolo_pose.parking_bev`) eintragen:

```yaml
model_path: 'models/yolo_pose_parking_bev_openvino_model'
image_size: [736, 800]
```

Danach `make build PKG=parking`.
