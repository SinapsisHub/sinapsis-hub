"""Numerical output parity and explicit class-aware YOLO detection agreement."""
import json
from pathlib import Path

import numpy as np


def read_snapshot(path: Path):
    with np.load(path, allow_pickle=False) as f:
        manifest = json.loads(f["manifest"].tobytes())
        if manifest["schema_version"] != 1 or manifest["kind"] != "packet_array_snapshot":
            raise ValueError("Unsupported packet snapshot")
        keys = manifest["keys"]
        if not keys or len(keys) != len(set(keys)) or set(f.files) != {"manifest", *keys}:
            raise ValueError("Invalid packet snapshot entries")
        arrays = [f[k] for k in keys]
    return manifest, arrays


def array_metrics(reference, candidate, rtol, atol, classification=False):
    if reference.shape != candidate.shape or reference.size == 0:
        raise ValueError(f"Output shape mismatch: {reference.shape} vs {candidate.shape}")
    if reference.dtype.kind not in "biuf" or candidate.dtype.kind not in "biuf":
        raise TypeError("Expected real numeric outputs")
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Output contains nonfinite values")
    delta = np.abs(a-b)
    approx = np.isclose(b, a, rtol=rtol, atol=atol)
    norm = np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel())
    result = {
        "shape": list(a.shape), "reference_dtype": str(reference.dtype), "candidate_dtype": str(candidate.dtype),
        "mae": float(delta.mean()), "rmse": float(np.sqrt(np.mean(delta**2))),
        "max_abs_error": float(delta.max()), "within_tolerance_fraction": float(approx.mean()),
        "allclose": bool(approx.all()), "cosine": float(np.dot(a.ravel(), b.ravel()) / norm) if norm else None,
    }
    if classification:
        if a.ndim != 2 or a.shape[0] != 1:
            raise ValueError("Classification smoke expects [1, classes] logits")
        k = min(5, a.shape[1])
        result.update(reference_top1=int(a.argmax()), candidate_top1=int(b.argmax()),
                      top_k=k, top_k_overlap=len(set(a[0].argsort()[-k:]) & set(b[0].argsort()[-k:])))
    return result


def iou(box, boxes):
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
    area_box = np.prod(np.maximum(box[2:] - box[:2], 0))
    area_boxes = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    union = area_box + area_boxes - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def yolo_detections(output, confidence, nms, max_detections):
    """Decode one raw YOLO [1,4+C,N] xywh + class-probability tensor.

    Coordinates are in model-input pixels; no letterbox reversal or objectness
    channel is inferred. This is explicitly the YOLO11 export convention.
    """
    x = np.asarray(output, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] <= 4:
        raise ValueError("Expected raw YOLO [1,4+classes,candidates] output")
    cols = x[0].T
    probabilities = cols[:, 4:]
    if not np.isfinite(x).all() or (probabilities < -1e-5).any() or (probabilities > 1+1e-5).any():
        raise ValueError("Expected finite boxes and post-sigmoid class probabilities")
    if (cols[:, 2:4] < 0).any():
        raise ValueError("Negative YOLO box dimensions")
    classes = probabilities.argmax(axis=1)
    scores = probabilities.max(axis=1)
    eligible = np.flatnonzero(scores >= confidence)
    boxes = np.column_stack((cols[:, :2]-cols[:, 2:4]/2, cols[:, :2]+cols[:, 2:4]/2))
    order = eligible[np.argsort(-scores[eligible], kind="stable")]
    keep = []
    while len(order) and len(keep) < max_detections:
        index = int(order[0]); keep.append(index)
        tail = order[1:]
        suppressed = (classes[tail] == classes[index]) & (iou(boxes[index], boxes[tail]) > nms)
        order = tail[~suppressed]
    return boxes[keep], scores[keep], classes[keep]


def detection_agreement(reference, candidate, confidence, nms, match_iou, max_detections):
    rbox, rs, rcls = yolo_detections(reference, confidence, nms, max_detections)
    cbox, cs, ccls = yolo_detections(candidate, confidence, nms, max_detections)
    candidates = []
    for i, box in enumerate(rbox):
        for j, overlap in enumerate(iou(box, cbox)):
            if rcls[i] == ccls[j] and overlap >= match_iou:
                candidates.append((float(overlap), i, j))
    used_r, used_c, matches = set(), set(), []
    for overlap, i, j in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        if i not in used_r and j not in used_c:
            used_r.add(i); used_c.add(j); matches.append((overlap, i, j))
    return {
        "reference_detections": len(rs), "candidate_detections": len(cs), "matched": len(matches),
        "agreement_recall": len(matches)/len(rs) if len(rs) else None,
        "agreement_precision": len(matches)/len(cs) if len(cs) else None,
        "min_matched_iou": min((m[0] for m in matches), default=None),
        "max_matched_confidence_error": max((float(abs(rs[i]-cs[j])) for _, i, j in matches), default=None),
        "raw_coordinate_mae_px": float(np.abs(reference[:, :4].astype(np.float64)-candidate[:, :4]).mean()),
        "raw_score_mae": float(np.abs(reference[:, 4:].astype(np.float64)-candidate[:, 4:]).mean()),
    }


def compare_snapshots(reference_path, candidate_path, *, mode, rtol, atol, confidence, nms,
                      match_iou, max_detections, allow_unverified):
    a, baseline = read_snapshot(reference_path)
    b, candidate = read_snapshot(candidate_path)
    for key in ("workload_id", "collection", "keys"):
        if a[key] != b[key]:
            raise ValueError(f"Snapshot {key} differs")
    matched = bool(a["input_fingerprint"] and b["input_fingerprint"])
    if matched and a["input_fingerprint"] != b["input_fingerprint"]:
        raise ValueError("Different model input fingerprints")
    if not matched and not allow_unverified:
        raise ValueError("Unverified input content; explicitly allow only for known equivalent fixtures")
    rows = []
    for index, (ref, cand) in enumerate(zip(baseline, candidate, strict=True)):
        row = {"packet_index": index, **array_metrics(ref, cand, rtol, atol, classification=mode=="classification")}
        if mode == "yolo11_raw":
            row["detection_agreement"] = detection_agreement(ref, cand, confidence, nms, match_iou, max_detections)
        rows.append(row)
    return {"schema_version": 1, "kind": "packet_array_comparison", "mode": mode,
            "reference": str(reference_path), "candidate": str(candidate_path),
            "workload_id": a["workload_id"], "content_fingerprints_matched": matched,
            "settings": {"rtol": rtol, "atol": atol, "confidence": confidence, "nms_iou": nms,
                         "match_iou": match_iou, "max_detections": max_detections}, "packets": rows}
