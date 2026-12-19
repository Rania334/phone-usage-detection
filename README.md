# Phone usage detection

Finds when a person in a video is actively using a phone, and reports each period of use in seconds.

![Demo: a phone marked as in use](docs/demo.gif)

## How it works

1. **YOLOv8** finds phones and **ByteTrack** gives each one a stable ID.
2. **YOLOv8-pose** finds 17 body keypoints for every person.
3. A phone counts as *in use* when it is close to a wrist or the face. The distance limit scales with the
   size of the person, so it works at any resolution and distance from the camera.
4. Frames are joined into time spans. Short gaps, such as a hand passing in front, do not split a span.

## Run it

```
pip install -r requirements.txt
python -m phone_usage --input video.mp4 --output result.mp4 --csv usage.csv --blur-faces
```

Model weights download on the first run. `--blur-faces` hides faces in the output video.

```
track_id,start_frame,end_frame,start_sec,end_sec,duration_sec
1,0,79,0.0,5.0,5.0
```

## What I learned

The first version found no phones at all in 2560 x 1936 CCTV footage. The detector shrinks each frame to
640 px, so a 90 px phone became about 22 px. In a sample of 10 frames, YOLOv8n found the phone in **0 of 10
at 640 px and 10 of 10 at 1280 px**, for about 3 times the detection time per frame. 1280 is now the default.

## Limits

- Tested on one short clip with one person. There is no labelled test set yet, so there are no accuracy figures.
- "In use" is a distance rule: a phone lying next to a resting hand also counts.

## Tests

`python -m pytest` runs without model weights or video.

---

More of my work: [rania334.github.io/portfolio](https://rania334.github.io/portfolio/)
