# pythonescript - distance from a single image

Detects objects with YOLO, estimates metric depth with Depth Anything V2, and
returns distances (camera to object, and object to object) as an annotated image
plus a JSON file.

## Files

| File | Purpose |
|---|---|
| `measure.py` | Main script. Run this. |
| `config.py` | Default settings (model, field of view, warning distance). |
| `depth_estimator.py` | Depth Anything V2 wrapper (meters). |
| `detector.py` | YOLO wrapper. |
| `geometry.py` | Pixel + depth to 3D point and distance math. |
| `requirements.txt` | Python packages. |

## Setup (Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

The first run downloads the YOLO and depth models, so it needs internet once.

## Run

```bash
python measure.py photo.jpg
```

Useful options:

```bash
# outdoor scene, warn when a person is within 1.5 m of another object
python measure.py photo.jpg --scene outdoor --warn-distance 1.5

# add an object YOLO does not know (x1,y1,x2,y2 in pixels)
python measure.py photo.jpg --extra "cutting_machine=300,330,520,520"

# use your own PPE / construction YOLO model
python measure.py photo.jpg --yolo-model models/ppe.pt

# more accurate depth, slower on CPU
python measure.py photo.jpg --size base
```

Results go to the `output/` folder:

- `<name>_annotated.jpg` - boxes, distances, lines between objects
- `<name>_depth.png` - depth map (bright = near), useful to check if depth looks sane
- `<name>_distances.json` - numbers to send to Gemini

## Accuracy tips

- Expect roughly +/-15-20% error. Good for flagging unsafe closeness, not for surveying.
- Set `DEFAULT_HFOV_DEG` in `config.py` to your camera's real horizontal field of view.
  Wide-angle lenses need a larger value (100+).
- Use `--scene outdoor` for open sites and `--scene indoor` for covered or indoor ones.
- The standard YOLO model does not know "cutting machine". Use `--extra` or train a custom model.
- Check `_depth.png` first. If the depth map looks wrong, the distances will be wrong.

## Sending the result to Gemini

Include the JSON text in your prompt next to the image, for example:

```
Here is the site photo and measured distances (meters, estimated by a depth model).
Use these values for all distance fields. Do not estimate distances yourself.

<paste contents of <name>_distances.json>
```
