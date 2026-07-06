# Real-Time Face Recognition

Real-time face recognition from your laptop webcam, powered by
[InsightFace](https://github.com/deepinsight/insightface) (SCRFD detection +
ArcFace embeddings — state-of-the-art open-source face recognition), served as
a local web dashboard.

Point your browser at the app and you get a live annotated video stream:
**green boxes with names** for people it knows, **red boxes** for unknowns.

## Features

- **Live browser dashboard** — annotated MJPEG stream, status pills (engine,
  FPS, camera), no page reloads needed.
- **Two ways to enroll people**
  1. Drop photos into `known_faces/<PersonName>/` and click *Rescan* (or just
     start the app — it indexes automatically on first run).
  2. Click *Enroll from webcam* — the app captures 5 samples of the person in
     front of the camera and saves them into their folder.
- **Unknown-face snapshots** — when an unrecognized person appears, a cropped
  snapshot is saved to `snapshots/unknown/` and shown in the dashboard, where
  you can **name it and enroll it in one click**. The same stranger isn't
  saved again for 15 minutes (embedding-based dedupe), so the gallery doesn't
  flood with duplicates.
- **Recognition event log** — every sighting (who, when, similarity) is stored
  in SQLite (`data/events.db`), viewable in the dashboard and exportable as CSV.
- **GPU auto-detect** — uses CUDA if `onnxruntime-gpu` + an NVIDIA GPU are
  available, otherwise runs fine on CPU.
- **Resilient camera handling** — the camera reconnects automatically if it
  drops; the model loads in the background so the UI is up instantly.

## Quick start

```powershell
# 1. Create a virtual environment (Python 3.10-3.12 recommended)
python -m venv .venv

# 2. Install dependencies (see "Windows note" below if insightface fails)
.venv\Scripts\pip install -r requirements.txt

# 3. Run
.venv\Scripts\python run.py
```

Then open **http://127.0.0.1:8000** in your browser.

> **First run:** InsightFace downloads the `buffalo_l` model pack (~300 MB) to
> `~/.insightface/models/`. The video stream shows a banner while this happens.

### Windows note: installing insightface

`pip install insightface` compiles a small C extension. If it fails with
*"Microsoft Visual C++ 14.0 or greater is required"*, either:

- Install the [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  (select "Desktop development with C++"), then re-run the install, **or**
- Use a prebuilt community wheel (matching your Python version):

  ```powershell
  .venv\Scripts\pip install https://github.com/Gourieff/Assets/raw/main/Insightface/insightface-0.7.3-cp312-cp312-win_amd64.whl
  ```

## Enrolling people

### Option A — photo folders

```
known_faces/
├── Alice/
│   ├── alice_1.jpg      ← one or more clear photos per person
│   └── alice_2.png
└── Bob/
    └── bob.jpg
```

- Use clear, well-lit photos where the face is at least ~100 px wide.
- 2–5 photos per person (different angles/lighting) work noticeably better
  than one.
- If a photo contains several faces, the **largest** face is used.
- Click **Rescan photo folders** in the dashboard (or restart with an empty
  database) to index them. Photos where no face is detected are reported as
  skipped.

### Option B — webcam enrollment

Type a name in the dashboard and click **Enroll from webcam**. The app captures
5 samples (one every ~0.5 s) of the largest face in view and stores the crops
in `known_faces/<Name>/`, so the folder stays the single source of truth.

### Option C — promote an unknown snapshot

When someone unknown was seen, their snapshot appears under **Unknown faces**.
Type their name on the card and click **Enroll** — the snapshot moves into
their `known_faces/` folder and they're recognized from then on.

### Removing someone

Click **Remove** next to their name. Their embeddings are deleted from the
database and their photo folder is renamed to `_removed_<name>_<timestamp>`
(folders starting with `_` are ignored by rescans) — no photos are deleted.

## Configuration

All tunables live in [`config.json`](config.json) (created with defaults on
first run — edit and restart to apply):

| Key | Default | Meaning |
|---|---|---|
| `camera_index` | `0` | Which camera to use (try `1` if you have several) |
| `camera_backend` | `"dshow"` | `dshow` is most reliable on Windows; try `msmf` or `any` if the camera won't open |
| `frame_width` / `frame_height` | `1280` / `720` | Requested capture resolution |
| `model_pack` | `"buffalo_l"` | `buffalo_s` is ~3x faster on CPU, slightly less accurate |
| `detection_size` | `640` | Detector input size; `480` or `320` is faster but misses small/far faces |
| `providers` | `"auto"` | `auto` / `cpu` / `cuda` |
| `similarity_threshold` | `0.40` | Cosine-similarity cutoff for a match (see below) |
| `event_cooldown_seconds` | `30` | Min gap between logged sightings of the same person |
| `unknown_snapshot_cooldown_seconds` | `10` | Min gap between saved unknown snapshots |
| `unknown_dedupe_minutes` | `15` | Window in which the same unknown face is not saved twice |
| `enroll_samples` | `5` | Webcam samples captured per enrollment |
| `stream_fps`, `jpeg_quality` | `20`, `80` | Browser stream smoothness/size |
| `host`, `port` | `127.0.0.1`, `8000` | Server bind address |

### Tuning the similarity threshold

The match score is the cosine similarity between ArcFace embeddings
(shown next to each name in the stream):

- **False matches** (a stranger labeled as someone known): raise the threshold
  toward `0.45–0.5`.
- **Missed matches** (a known person shown as Unknown): lower it toward
  `0.35`, and add more/better photos of that person.

Typical same-person scores are 0.5–0.8 with decent photos; different people
usually score below 0.3.

## GPU acceleration (optional)

```powershell
.venv\Scripts\pip uninstall onnxruntime
.venv\Scripts\pip install onnxruntime-gpu
```

Requires an NVIDIA GPU with a CUDA 12.x runtime and cuDNN 9 (see the
[onnxruntime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)).
With `"providers": "auto"` the app picks CUDA automatically; the active
provider is shown in the dashboard header.

## Project layout

```
run.py               entry point (python run.py)
config.json          all tunables (auto-created)
app/
  main.py            FastAPI server: MJPEG stream + JSON API
  engine.py          InsightFace wrapper (detection + embeddings)
  worker.py          recognition loop, webcam enrollment, snapshots, event log
  camera.py          threaded webcam reader with auto-reconnect
  facedb.py          embedding store (data/face_db.npz) + cosine matching
  enrollment.py      folder scanning + snapshot promotion
  events.py          SQLite event log (data/events.db)
  annotate.py        drawing (boxes, labels, banners)
  web/               dashboard (vanilla HTML/CSS/JS)
known_faces/         one folder per person with their photos
data/                face_db.npz + events.db  (auto-created, gitignored)
snapshots/unknown/   auto-saved snapshots of unknown faces (gitignored)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera won't open | Close other apps using it (Zoom/Teams); check Windows **Settings → Privacy → Camera**; try `camera_backend: "msmf"` or another `camera_index` |
| Low FPS on CPU | Set `model_pack: "buffalo_s"` and/or `detection_size: 480`; close other heavy apps. Measured on a mid-range laptop CPU: `buffalo_l` ≈ 2–4 recognition fps, `buffalo_s` ≈ 5–6× faster with slightly lower accuracy. (The video stream itself always runs at `stream_fps`; only the box updates are slower.) |
| `insightface` install fails | See "Windows note" above |
| Model download fails | Check internet/proxy; delete `~/.insightface/models/buffalo_l` and retry |
| Known person shows as Unknown | Add more photos (frontal, good light), or lower `similarity_threshold` |
| Stranger matched as known | Raise `similarity_threshold`; remove low-quality enrollment photos |

## Limitations & privacy

- **No liveness detection**: a printed photo or a phone screen held up to the
  camera can be recognized as the person. Don't use this as a sole
  authentication factor.
- Recognition quality drops with strong side poses, heavy occlusion (masks),
  and poor lighting.
- Everything runs **locally** — no cloud calls after the one-time model
  download. Still, `known_faces/`, `snapshots/` and `data/` contain biometric
  data of real people: they are gitignored by default, and you should collect
  photos only with the person's consent.
