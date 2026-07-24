# E-scooter detection

Upload a photo, get it back with e-scooters boxed and scored. Runs entirely on
your machine, on CPU, with no training and no labelled data.

![Three e-scooters detected in a street photo](docs/demo.jpg)

Detection uses [YOLO-World](https://docs.ultralytics.com/models/yolo-world/), an
open-vocabulary detector that takes its class list as **plain text at inference
time**. That is what makes this possible: standard COCO-trained models have no
e-scooter class at all — only `motorcycle` and `bicycle` — so the usual approach
would be collecting and labelling a dataset. YOLO-World can simply be asked for
`"electric scooter"`.

Because the classes are text, the app is not really scooter-specific. Type
`traffic cone, delivery van` into the classes box and it detects those instead.

---

## Run it with Docker

```bash
docker compose up --build
```

Then open **<http://localhost:8000>**.

If port 8000 is already in use, pick another — the container port stays 8000:

```bash
PORT=8010 docker compose up --build     # http://localhost:8010
```

The first build takes several minutes and produces a 1.27 GB image: it installs
CPU-only PyTorch and bakes in both the detector weights and the CLIP text
encoder. That is deliberate — a started container needs **no network access**
and serves its first detection immediately, with no cold-start download.

Subsequent starts are fast:

```bash
docker compose up          # reuses the built image
docker compose down        # stop
```

Plain Docker works too, if you prefer:

```bash
docker build -t escooter-detection .
docker run --rm -p 8000:8000 escooter-detection
```

## Run it without Docker

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync
uv run main.py
```

Open <http://127.0.0.1:8000>. Here the first run downloads ~25 MB of weights,
and the first detection additionally pulls the CLIP text encoder (~340 MB).
Both are cached afterwards.

`HOST` and `PORT` override the bind address in either mode.

## Using it

Drop, paste, or browse to an image. Two controls:

- **Classes** — comma-separated text prompts. Each gets its own colour.
- **Confidence** — minimum score to report.

**Re-run** applies changed settings to the same image without re-uploading.

## Accuracy, honestly

This is a zero-training detector. It is decent, not production-grade. Measured
on real street photos:

- A clearly visible scooter, ridden or parked, scores roughly **0.15–0.40**.
- **Recall is the weak spot.** On a rack of ~10 tightly packed scooters it finds
  about one.
- Bicycles are the recurring false positive, usually at low confidence.

The defaults in [app/detector.py](app/detector.py) were tuned against real
photos rather than guessed, and most of the results were counter-intuitive
enough to be worth writing down:

| Choice | Why |
| --- | --- |
| `["electric scooter"]` alone | Beats a list of synonyms. Extra near-identical prompts **split confidence** across classes — adding `bicycle`/`moped` dropped a scooter from 0.39 to 0.18 and relabelled it `bicycle`. |
| `yolov8s-worldv2` | Outscored the larger `yolov8m-worldv2` on this class at every threshold tested, and is faster. Bigger was not better. |
| `conf = 0.10` | The usual 0.25 default silently discards real scooters, since true positives often land at 0.15–0.25. |
| `iou = 0.5` | Stock 0.7 NMS left a second, offset box on a single scooter. |
| `imgsz = 640` | Raising it did not help, and lost detections entirely on one image. |

Adding `"person riding an electric scooter"` as a class is actively harmful: it
wins assignments over `"electric scooter"` and labels *parked* scooters as
ridden ones.

If you need better than this, fine-tuning on a labelled e-scooter dataset is the
real answer — point `DEFAULT_WEIGHTS` at your own `.pt` file and drop the prompt
UI.

## API

`POST /api/detect` — multipart: `file`, `prompts` (comma-separated),
`confidence`.

```jsonc
{
  "detections": [
    { "label": "electric scooter", "confidence": 0.39, "box": [571.6, 462.3, 838.9, 833.1] }
  ],
  "prompts": ["electric scooter"],
  "confidence": 0.1,
  "width": 1280,
  "height": 869,
  "image": "data:image/jpeg;base64,..."
}
```

`GET /api/health` — `{"status": "loading" | "ready" | "error", ...}`. The model
loads on a background thread at startup, so the page is usable immediately and
reports load state in the header.

Uploads are capped at 15 MB, and images longer than 1600 px on either edge are
downscaled before inference.

## Project layout

| Path | Role |
| --- | --- |
| [app/detector.py](app/detector.py) | Model lifecycle, prompt caching, tuned defaults |
| [app/render.py](app/render.py) | Box and label drawing, with label collision avoidance |
| [app/server.py](app/server.py) | FastAPI routes, upload validation, image prep |
| [app/static/](app/static/) | Frontend — no build step, no JS dependencies |
| [Dockerfile](Dockerfile) | CPU-only torch, weights baked in at build time |

## Licence

Code is [MIT](LICENSE).

The demo image above is a derivative of a Wikimedia Commons photo by Ilkka
Jukarainen, used under CC BY-SA 2.0 and therefore itself CC BY-SA 2.0 — see
[docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). No photographs ship with the
application itself.
