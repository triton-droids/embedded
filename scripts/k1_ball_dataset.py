#!/usr/bin/env python3
"""Collect and pre-label Booster K1 head-camera images for ball-detector training.

capture  Subscribe (read-only) to the LOCAL bridged RGB topic and save lossless PNGs.
         Never joins DOMAIN 42: k1_local_bridge.py must stay the only Wi-Fi peer, so
         start_local_k1.sh {vision|hud|dry} has to be running. Those frames were JPEG
         compressed by the K1 relay; the PNGs preserve what the detector sees, not the
         camera's original NV12.
label    Offline proposals from an existing ONNX model, full image + 2x tiles.
         Written to labels_auto/, NOT labels/: they need human review before training.

Session layout (YOLO txt: "class cx cy w h", normalised):
    <root>/<time>_<tag>/images/*.png  frames.csv  session.json
                        labels/       empty files, only for --negative sessions
                        labels_auto/  preview/  auto_scores.csv   (from "label")

Split train/val by session, never by frame: neighbouring frames are near duplicates.

    source scripts/rosenv_paths.sh   # or /opt/ros/jazzy/setup.bash
    python3 scripts/k1_ball_dataset.py capture --tag outdoor_dusk_3m --distance-m 3
    python3 scripts/k1_ball_dataset.py capture --tag lab_no_ball --negative
    python3 scripts/k1_ball_dataset.py label ~/datasets/k1_ball/<session>
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
BALL_CHASE = REPO / "perception" / "humanoid_ball_chase"
DEFAULT_ROOT = Path.home() / "datasets" / "k1_ball"
RGB_TOPIC = "/boostercamera/head/raw/rgb"
TILE = 320  # upscaled to the 640 network input = 2x


def decode_bgr(data, width, height, step, encoding):
    """ROS Image buffer -> HxWx3 BGR. Raises ValueError on anything unexpected."""
    buf = np.frombuffer(data, dtype=np.uint8)
    encoding = encoding.lower()
    if encoding == "nv12":
        if buf.size != width * height * 3 // 2:
            raise ValueError("bad nv12 buffer size")
        return cv2.cvtColor(buf.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
    if encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported encoding {encoding}")
    if step < width * 3 or buf.size != step * height:
        raise ValueError("bad colour buffer size")
    image = buf.reshape(height, step)[:, :width * 3].reshape(height, width, 3)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if encoding == "rgb8" else image.copy()


def thumbnail(bgr):
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (68, 56),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def tile_origins(size, tile=TILE):
    """Tile starts covering [0, size) with at least 25% overlap."""
    if size <= tile:
        return [0]
    count = int(np.ceil((size - tile) / (tile * 0.75))) + 1
    return [round(i * (size - tile) / (count - 1)) for i in range(count)]


def propose(detect_boxes, rgb, nms_iou=0.45):
    """Merge full-image and 2x-tile detections: [(conf, cx, cy, w, h)] in pixels."""
    height, width = rgb.shape[:2]
    found = list(detect_boxes(rgb))
    for y0 in tile_origins(height):
        for x0 in tile_origins(width):
            crop = rgb[y0:y0 + TILE, x0:x0 + TILE]
            ch, cw = crop.shape[:2]
            for conf, cx, cy, w, h in detect_boxes(np.ascontiguousarray(crop)):
                # A box on an inner tile edge is a cut-off ball; a neighbour or the
                # full image has the whole one.
                if ((x0 > 0 and cx - w / 2 < 2) or (y0 > 0 and cy - h / 2 < 2)
                        or (x0 + cw < width and cx + w / 2 > cw - 2)
                        or (y0 + ch < height and cy + h / 2 > ch - 2)):
                    continue
                found.append((conf, cx + x0, cy + y0, w, h))
    if not found:
        return []
    boxes = [[cx - w / 2, cy - h / 2, w, h] for _, cx, cy, w, h in found]
    keep = cv2.dnn.NMSBoxes(boxes, [f[0] for f in found], 0.0, nms_iou)
    return [found[int(i)] for i in np.asarray(keep).reshape(-1)]


def yolo_line(box, width, height):
    _, cx, cy, w, h = box
    x1, x2 = np.clip([cx - w / 2, cx + w / 2], 0, width)
    y1, y2 = np.clip([cy - h / 2, cy + h / 2], 0, height)
    return (f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def capture(args):
    # Set before rclpy loads the middleware: stay on this machine.
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ.pop("ROS_STATIC_PEERS", None)
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    if not re.fullmatch(r"[\w.-]+", args.tag):
        sys.exit("--tag: use letters, digits, '_', '-' and '.' only")
    session = args.root.expanduser() / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}"
    images = session / "images"
    images.mkdir(parents=True)
    if args.negative:
        (session / "labels").mkdir()
    meta = {
        "tag": args.tag, "negative": args.negative, "distance_m": args.distance_m,
        "ball_diameter_m": args.ball_diameter_m, "topic": args.topic, "domain": args.domain,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "PNG of the frame as bridged; JPEG-compressed upstream by the K1 relay",
        "camera_info": None,
    }

    def write_meta():
        (session / "session.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    write_meta()
    rclpy.init(domain_id=args.domain)
    node = rclpy.create_node("k1_ball_dataset_capture")
    qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    state = {"received": 0, "saved": 0, "duplicate": 0, "bad": 0,
             "last_save": -1e9, "thumb": None, "last_rx": time.monotonic()}

    frames_file = open(session / "frames.csv", "w", newline="")
    frames = csv.writer(frames_file)
    frames.writerow(["file", "stamp_s", "width", "height", "sharpness", "change"])

    def on_info(msg):
        if meta["camera_info"] is None:
            meta["camera_info"] = {
                "width": msg.width, "height": msg.height, "k": list(msg.k), "d": list(msg.d),
                "distortion_model": msg.distortion_model, "frame_id": msg.header.frame_id}
            write_meta()

    def on_image(msg):
        now = time.monotonic()
        state["received"] += 1
        state["last_rx"] = now
        if now - state["last_save"] < 1.0 / args.hz or state["saved"] >= args.max_frames:
            return
        try:
            bgr = decode_bgr(msg.data, msg.width, msg.height, msg.step, msg.encoding)
        except ValueError as exc:
            state["bad"] += 1
            print(f"rejected frame: {exc}", file=sys.stderr)
            return
        thumb = thumbnail(bgr)
        change = float(np.abs(thumb - state["thumb"]).max()) if state["thumb"] is not None else 255.0
        if change < args.min_change:
            state["duplicate"] += 1
            return
        name = f"{session.name}_{state['saved']:05d}"
        if not cv2.imwrite(str(images / f"{name}.png"), bgr):
            raise OSError(f"could not write {images / name}.png")
        if args.negative:
            (session / "labels" / f"{name}.txt").touch()
        # Low sharpness is recorded, not rejected: motion blur is wanted in the set.
        sharpness = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        frames.writerow([f"{name}.png", f"{stamp:.6f}", msg.width, msg.height,
                         f"{sharpness:.1f}", f"{change:.1f}"])
        frames_file.flush()
        state.update(saved=state["saved"] + 1, last_save=now, thumb=thumb)

    node.create_subscription(Image, args.topic, on_image, qos)
    node.create_subscription(CameraInfo, args.topic + "/camera_info", on_info, qos)
    print(f"Saving to {session} (Ctrl-C to stop)", flush=True)
    start = last_print = time.monotonic()
    try:
        while state["saved"] < args.max_frames:
            rclpy.spin_once(node, timeout_sec=0.2)
            now = time.monotonic()
            if args.duration and now - start >= args.duration:
                break
            if now - last_print >= 2.0:
                last_print = now
                stale = now - state["last_rx"]
                warn = (f"  NO FRAMES for {stale:.0f}s: is start_local_k1.sh and the K1 relay running?"
                        if stale > 3 else "")
                print(f"saved {state['saved']}  received {state['received']}  "
                      f"near-duplicates {state['duplicate']}{warn}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        frames_file.close()
        meta["counts"] = {k: state[k] for k in ("received", "saved", "duplicate", "bad")}
        write_meta()
        node.destroy_node()
        rclpy.try_shutdown()
    print(f"Done: {meta['counts']} in {session}")
    return 0 if state["saved"] else 1


def label(args):
    sys.path.insert(0, str(BALL_CHASE))
    from humanoid_ball_chase.football_detector import FootballDetector

    session = args.session.expanduser()
    files = sorted((session / "images").glob("*.png"))
    if not files:
        sys.exit(f"no images in {session / 'images'}")
    detector = FootballDetector(args.model, confidence=args.confidence, device="cpu")
    out, preview = session / "labels_auto", session / "preview"
    out.mkdir(exist_ok=True)
    preview.mkdir(exist_ok=True)
    hits = 0
    with open(session / "auto_scores.csv", "w", newline="") as handle:
        scores = csv.writer(handle)
        scores.writerow(["file", "model", "confidence", "cx", "cy", "w", "h"])
        for path in files:
            bgr = cv2.imread(str(path))
            if bgr is None:
                sys.exit(f"unreadable image {path}")
            height, width = bgr.shape[:2]
            boxes = propose(detector._detect_boxes, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            hits += bool(boxes)
            (out / f"{path.stem}.txt").write_text(
                "".join(yolo_line(b, width, height) + "\n" for b in boxes))
            for conf, cx, cy, w, h in boxes:
                scores.writerow([path.name, Path(args.model).name, f"{conf:.3f}",
                                 f"{cx:.1f}", f"{cy:.1f}", f"{w:.1f}", f"{h:.1f}"])
                cv2.rectangle(bgr, (round(cx - w / 2), round(cy - h / 2)),
                              (round(cx + w / 2), round(cy + h / 2)), (0, 0, 255), 1)
                cv2.putText(bgr, f"{conf:.2f}", (round(cx - w / 2), max(10, round(cy - h / 2) - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.imwrite(str(preview / f"{path.stem}.jpg"), bgr)
    print(f"{hits}/{len(files)} images have proposals. Review {preview}, correct the txt files, "
          f"then move them to {session / 'labels'}.")
    return 0


def positive(text):
    value = float(text)
    if not (np.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="save PNGs from the local RGB topic")
    cap.add_argument("--tag", required=True, help="scene name, e.g. outdoor_dusk_3m")
    cap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    cap.add_argument("--topic", default=RGB_TOPIC)
    cap.add_argument("--domain", type=int, default=0, choices=[0], help="local bus only")
    cap.add_argument("--hz", type=positive, default=2.0, help="maximum save rate")
    cap.add_argument("--max-frames", type=int, default=600)
    cap.add_argument("--duration", type=positive, help="stop after this many seconds")
    cap.add_argument("--min-change", type=float, default=12.0,
                     help="skip a frame unless some thumbnail cell changed this much (0-255); 0 keeps all")
    cap.add_argument("--negative", action="store_true", help="no ball in view: write empty labels")
    cap.add_argument("--distance-m", type=positive, help="ball distance, stored in session.json")
    cap.add_argument("--ball-diameter-m", type=positive, default=0.19)
    cap.set_defaults(run=capture)
    lab = sub.add_parser("label", help="offline label proposals")
    lab.add_argument("session", type=Path)
    lab.add_argument("--model", default=str(BALL_CHASE / "assets" / "nubot-yolo.onnx"))
    lab.add_argument("--confidence", type=positive, default=0.25)
    lab.set_defaults(run=label)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
