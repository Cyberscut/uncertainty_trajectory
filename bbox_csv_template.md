# ByteTrack BBox CSV Template

`video_feature_background.py` supports two common bbox csv formats.

## Format A: explicit top-left + size

```csv
video_name,frame_index,bbox_x,bbox_y,w,h
01_0027,0,587.4,66.75,29.4,55.35
01_0027,1,586.8,67.10,29.6,55.10
```

## Format B: explicit corners

```csv
video_name,frame_index,x1,y1,x2,y2
01_0027,0,572.7,39.1,602.1,94.45
01_0027,1,572.0,39.55,601.6,94.65
```

## Notes

- `video_name` should match the video stem, e.g. `01_0027` for `01_0027.mp4`.
- `frame_index` is zero-based.
- If a frame contains multiple person boxes, write one row per box.
- This csv is only used to suppress foreground regions that overlap human boxes.
- The script computes IoU between each connected foreground component and all person boxes in the same frame. If the maximum IoU is greater than or equal to `--person_iou_threshold`, that region is marked as person-overlap and filtered from anomaly candidates.
