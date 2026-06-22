import os
import time
from collections import deque

import cv2
import numpy as np
import copy
from flask import Flask, render_template, url_for, redirect, request, flash
from flask_cors import CORS
from werkzeug.utils import secure_filename
import mediapipe as mp
import json

# ================== Config ==================
SELFIE_VIEW = True
UPLOAD_DIR = os.path.join("static", "uploads")
ALLOWED_EXTS = {"png", "jpg", "jpeg"}
DEBUG_DRAW_POINTS=False

# ============== Flask ==============
app = Flask(__name__)
app.secret_key = "dev-secret"  # for flash messages
CORS(app)

# Transparent, front-view PNGs in static/shirts/ and static/women/
CATALOG_MEN = [
    {"id": 1, "name": "Blue Shirt", "image": "shirt1.png"},
    {"id": 2, "name": "Light Blue Shirt", "image": "shirt2.png"},
    {"id": 3, "name": "Casual Shirt", "image": "shirt3.png"},
    {"id": 4, "name": "Blue Formal Shirt",     "image": "shirt4.png"},
    {"id": 5, "name": "Dark Blue Shirt",     "image": "shirt5.png"},
    {"id": 6, "name": "Dark Blue Shirt",     "image": "shirt6.png"},
    {"id": 7, "name": "Dark Blue Shirt",     "image": "shirt7.png"},
    {"id": 8, "name": "White Shirt",    "image": "shirt8.png"},
  ]
CATALOG_WOMEN = [
    {"id": 101, "name": "Black Top", "image": "top1.png"},
    {"id": 102, "name": "Orange Top", "image": "top2.png"},
    {"id": 103, "name": "White Top",    "image": "top3.png"},
    {"id": 104, "name": "White Tshirt",  "image": "top4.png"},
    {"id": 108, "name": "White Formal",   "image": "top5.png"},
    {"id": 110, "name": "White Formal",   "image": "top6.png"},
    {"id": 112, "name": "party top", "image":"top7.png"},
    {"id": 113, "name": "Floral Top", "image":"top8.png"},
     ]
SIZES = ["XS", "S", "M", "L", "XL", "XXL", "XXXL"]
# App state for live try-on
size_index = 2          # default M
selected_index = 0      # index within current catalog
active_catalog = "men"  # "men" or "women"
# Per-garment collar offsets (pixels). Key = garment filename, value = pixels to move
# collar UP from shoulder midpoint. Default is 40 px when not specified.
COLLAR_OFFSETS = {
    # men
    
    "shirt4.png": 00,
    "shirt5.png": 00,
    "shirt6.png": 00,
    "shirt8.png": 00,
    "shirt10.png": 00,
    "shirt11.png": 00,
    # women
    "top1.png": 40,
    "top2.png": 40,
    "top3.png": 200,
    "top4.png": 40,
    "top5.png": 40,
    "top6.png": 46,
    "top7.png": 55,  # example: this top needs a larger offset; tune as needed
    "top8.png": 40,
    "top9.png": 40,
    "top10.png": 10,
    "top13.png": 50,
}


# ============== MediaPipe ==============
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

pose = mp_pose.Pose(min_detection_confidence=0.6,
                    min_tracking_confidence=0.6,
                    model_complexity=1)
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)
# FaceMesh (optional; used only when DEBUG_DRAW_POINTS is enabled)
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# ============== Size pills + smoothing ==============
PILL_X, PILL_Y0, PILL_R, PILL_PAD = 54, 60, 28, 18
pill_centers = []
SIZE_CLICK_COOLDOWN = 250
last_size_click_ms = 0

smooth_size_factor = 1.0
SMOOTH_ALPHA = 0.15

# Auto-size mode: when True, the app will automatically pick and apply sizes (no manual selection)
AUTO_SIZE_MODE = True
ASSUMED_HEIGHT_CM = 170.0  # global default assumed height for no-reference estimation

# Landmark smoothing for L/R/Collar anchors
_prev_pts = None
SMOOTH_LANDMARK_ALPHA = 0.22

# ============== Hover selection timing ==============
HOVER_RADIUS_PX = 42
HOVER_DWELL_MS = 550
last_hover_idx = None
hover_start_ms = 0

# ============== Nav buttons ==============
button_rects = {}  # {"prev": (x0,y0,x1,y1), "next": (x0,y0,x1,y1)}
BTN_HOVER_DWELL_MS = 600
last_btn_hover_key = None
btn_hover_start_ms = 0

# ================== Helpers ==================
def catalog_for(kind: str):
    return CATALOG_MEN if kind == "men" else CATALOG_WOMEN

def image_path_for(kind: str, filename: str):
    folder = "shirts" if kind == "men" else "women"
    return os.path.join("static", folder, filename)

def load_png_with_alpha(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[2] == 3:
        alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    return img

def size_multiplier(idx):
    # XS..XXXL (0..6) — tune if needed
    table = [0.88, 0.95, 1.00, 1.06, 1.12, 1.20, 1.28]
    return table[max(0, min(idx, len(table)-1))]

def draw_nav_buttons(frame):
    """Draw 'Previous' & 'Next' buttons and record rectangles for hit-test."""
    global button_rects
    H, W = frame.shape[:2]

    # button sizes relative to frame
    bw = int(0.16 * W)
    bh = int(0.08 * H)
    pad = int(0.02 * W)

    # place them bottom right
    x_next = W - pad - bw
    y_next = H - pad - bh
    x_prev = x_next - pad - bw
    y_prev = y_next

    # add a small toggle button to the left of 'Previous' for Auto/Manual mode
    x_mode = x_prev - pad - bw
    y_mode = y_prev

    def _btn(x0, y0, w, h, label):
        x1, y1 = x0 + w, y0 + h
        cv2.rectangle(frame, (x0, y0), (x1, y1), (45, 45, 45), -1)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cx = x0 + w // 2 - tw // 2
        cy = y0 + h // 2 + th // 3
        cv2.putText(frame, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return (x0, y0, x1, y1)

    # Mode label reflects current AUTO_SIZE_MODE state
    mode_label = "Auto" if AUTO_SIZE_MODE else "Manual"
    button_rects["mode"] = _btn(x_mode, y_mode, bw, bh, mode_label)
    button_rects["prev"] = _btn(x_prev, y_prev, bw, bh, "Previous")
    button_rects["next"] = _btn(x_next, y_next, bw, bh, "Next")

def draw_size_pills(frame, active_idx):
    """Draw vertical size pills on left side, return centers for hit-test."""
    centers = []
    for i, s in enumerate(SIZES):
        cy = PILL_Y0 + i * (2 * PILL_R + PILL_PAD)
        centers.append((PILL_X, cy))
        fill  = (50, 205, 50) if i == active_idx else (210, 255, 255)
        border = (255, 255, 255) if i == active_idx else (210, 210, 210)
        cv2.circle(frame, (PILL_X, cy), PILL_R, fill, -1)
        cv2.circle(frame, (PILL_X, cy), PILL_R, border, 2)
        cv2.putText(frame, s, (PILL_X - 18, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 40, 40), 2)
    return centers

def on_mouse(event, x, y, flags, userdata):
    """Mouse fallback: click on size pills OR on Previous/Next buttons."""
    global size_index, last_size_click_ms, smooth_size_factor, selected_index, shirt_rgba, _prev_pts, AUTO_SIZE_MODE
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Buttons
    for key, (x0, y0, x1, y1) in button_rects.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            if key == "prev":
                selected_index = (selected_index - 1) % len(userdata["CATALOG"])
            elif key == "next":
                selected_index = (selected_index + 1) % len(userdata["CATALOG"])
            elif key == "mode":
                # toggle auto/manual sizing
                AUTO_SIZE_MODE = not AUTO_SIZE_MODE
                print(f"AUTO_SIZE_MODE set to {AUTO_SIZE_MODE}")
                return
            product = userdata["CATALOG"][selected_index]
            shirt_rgba = load_png_with_alpha(image_path_for(userdata["kind"], product["image"]))
            _prev_pts = None
            return

    # Size pills
    # If auto-size mode is on, ignore manual selection
    if AUTO_SIZE_MODE:
        return
    now = int(time.time() * 1000)
    if (now - last_size_click_ms) < SIZE_CLICK_COOLDOWN:
        return
    for i, (cx, cy) in enumerate(pill_centers):
        if (x - cx) ** 2 + (y - cy) ** 2 <= (PILL_R + 4) ** 2:
            size_index = i
            smooth_size_factor = size_multiplier(size_index)
            last_size_click_ms = now
            break

def count_extended_fingers(hand_landmarks):
    """Simple 4-finger counter (ignores thumb)."""
    if hand_landmarks is None or len(hand_landmarks) < 21:
        return 0
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    cnt = 0
    for t, p in zip(tips, pips):
        if hand_landmarks[t].y < hand_landmarks[p].y:
            cnt += 1
    return cnt

def shoulder_metrics(lms, W, H):
    """Return ((Lx,Ly),(Rx,Ry),(mid_x,mid_y), dist, angle)."""
    L = mp_pose.PoseLandmark.LEFT_SHOULDER.value
    R = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
    l = lms[L]; r = lms[R]
    lx, ly = int(l.x * W), int(l.y * H)
    rx, ry = int(r.x * W), int(r.y * H)
    cx, cy = (lx + rx) // 2, (ly + ry) // 2
    dist = float(np.hypot(rx - lx, ry - ly))
    angle = np.arctan2(ry - ly, rx - lx)  # radians
    if angle > np.pi/2: angle -= np.pi
    elif angle < -np.pi/2: angle += np.pi
    return (lx, ly), (rx, ry), (cx, cy), dist, angle

def ema_smooth(points):
    """EMA smoothing for a list of (x,y) pixel points."""
    global _prev_pts
    pts = np.array(points, dtype=np.float32)
    if _prev_pts is None or _prev_pts.shape != pts.shape:
        _prev_pts = pts.copy()
        return pts
    _prev_pts = (1 - SMOOTH_LANDMARK_ALPHA) * _prev_pts + SMOOTH_LANDMARK_ALPHA * pts
    return _prev_pts

def shirt_affine_warp_to_torso(canvas_bgr, shirt_rgba, L, R, C):
    """
    Affine-warp the shirt image to match three destination points:
    L: left shoulder (x,y), R: right shoulder (x,y), C: collar center (x,y)
    RESTORED FROM OLD VERSION - proper alignment
    """
    Hc, Wc = canvas_bgr.shape[:2]
    Hs, Ws = shirt_rgba.shape[:2]

    # Source reference points inside the PNG (fractions of W/H)
    # Determine category to select source points
    if active_catalog == "men":
        src_L = (0.25 * Ws, 0.25 * Hs)  # men original
        src_R = (0.75 * Ws, 0.25 * Hs)
        src_C = (0.50 * Ws, 0.14 * Hs)  # adjust Y to make shirt longer
    else:  # women
        src_L = (0.23 * Ws, 0.25 * Hs)
        src_R = (0.77 * Ws, 0.25 * Hs)
        src_C = (0.50 * Ws, 0.14 * Hs)

    src = np.float32([src_L, src_R, src_C])

    dst = np.float32([L, R, C])

    M = cv2.getAffineTransform(src, dst)
    warped = cv2.warpAffine(shirt_rgba, M, (Wc, Hc),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT
    )

    if warped.shape[2] == 3:
        alpha = np.ones((Hc, Wc, 1), dtype=np.float32)
        warped = np.concatenate([warped, (alpha * 255).astype(np.uint8)], axis=2)
    a = warped[:, :, 3:4].astype(np.float32) / 255.0
    canvas_bgr[:] = (a * warped[:, :, :3] + (1 - a) * canvas_bgr).astype(np.uint8)
    return canvas_bgr

def screen_left_right_centroids(hands_res, W, H):
    """
    Returns (left_xy, right_xy) as screen-side centroids, ignoring handedness labels.
    If only one hand is detected, both left_xy and right_xy will be that same hand.
    """
    if not (hands_res and hands_res.multi_hand_landmarks):
        return None, None

    cents = []
    for lm in hands_res.multi_hand_landmarks:
        xs = [p.x for p in lm.landmark]
        ys = [p.y for p in lm.landmark]
        cents.append((int(np.mean(xs) * W), int(np.mean(ys) * H)))

    if not cents:
        return None, None

    cents.sort(key=lambda c: c[0])          # smaller x = screen-left
    left_xy  = cents[0]
    right_xy = cents[-1] if len(cents) >= 2 else cents[0]
    return left_xy, right_xy

def get_size_from_landmarks(lms, W, H) -> str:
    """Map landmarks to S/M/L using shoulder-to-torso ratios (no absolute scale required)."""
    try:
        # shoulders
        L = lms[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        R = lms[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        Lx, Ly = L.x * W, L.y * H
        Rx, Ry = R.x * W, R.y * H
        shoulder_px = float(np.hypot(Rx - Lx, Ry - Ly))

        # torso height (shoulder midpoint -> hip midpoint)
        HL = lms[mp_pose.PoseLandmark.LEFT_HIP.value]
        HR = lms[mp_pose.PoseLandmark.RIGHT_HIP.value]
        HLx, HLy = HL.x * W, HL.y * H
        HRx, HRy = HR.x * W, HR.y * H
        mid_sh_y = (Ly + Ry) / 2.0
        mid_hip_y = (HLy + HRy) / 2.0
        torso_h = abs(mid_hip_y - mid_sh_y)
        if torso_h <= 1e-3:
            return "M"

        ratio = shoulder_px / torso_h
        # Empirical thresholds — tune as needed
        if ratio < 0.75:
            return "XS"
        elif ratio < 0.85:
            return "S"
        elif ratio < 0.95:
            return "M"
        elif ratio < 1.05:
            return "L"
        elif ratio < 1.15:
            return "XL"
        elif ratio < 1.25:
            return "XXL"
        else:
            return "XXXL"
    except Exception:
        return "M"

def size_label_to_index(label: str) -> int:
    """Convert size label ("XS","S",...,"XXXL") to index into SIZES list. Default to index 2 (M)."""
    try:
        return SIZES.index(label)
    except ValueError:
        return 2

# ================== Live Try-on Loop ==================
def tryon_loop(initial_pid: int):
    global selected_index, size_index, smooth_size_factor, pill_centers, _prev_pts, AUTO_SIZE_MODE
    global last_hover_idx, hover_start_ms, button_rects, shirt_rgba
    global last_btn_hover_key, btn_hover_start_ms, active_catalog

    # pick the currently active catalog
    CATALOG = catalog_for(active_catalog)
    ids = [p["id"] for p in CATALOG]
    if initial_pid in ids:
        selected_index = ids.index(initial_pid)
    else:
        selected_index = 0

    def load_current():
        p = CATALOG[selected_index]
        return load_png_with_alpha(image_path_for(active_catalog, p["image"]))
    shirt_rgba = load_current()

    smooth_size_factor = size_multiplier(size_index)
    _prev_pts = None  # reset EMA when starting
    last_hover_idx = None
    hover_start_ms = 0
    last_btn_hover_key = None
    btn_hover_start_ms = 0
    
    # Auto-size tracking
    prev_live_size = None
    live_show_until = 0
    frame_idx = 0
    last_auto_size_ms = 0
    SUGGESTED_STREAK_REQUIRED = 3
    SUGGESTED_STABILITY_MS = 900
    suggested_streak = 0
    suggested_last_label = None
    suggested_first_ms = 0
    suggested_live = None

    # --- Camera & Window size ---
    CAM_W, CAM_H = 1280, 720
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    WIN = "Virtual Fitting Room"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, CAM_W, CAM_H)
    cv2.setMouseCallback(WIN, on_mouse, {"CATALOG": CATALOG, "kind": active_catalog})

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # selfie view
            frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pose_res = pose.process(rgb)
            hands_res = hands.process(rgb)
            lh_xy, rh_xy = screen_left_right_centroids(hands_res, W, H)

            # (optional) draw pose for debugging
            if pose_res.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_style.get_default_pose_landmarks_style()
                )

            # --- Real-time size suggestion (throttled) ---
            now_ms = int(time.time() * 1000)
            frame_idx += 1
            if pose_res.pose_landmarks and (frame_idx % 2) == 0:
                try:
                    lms = pose_res.pose_landmarks.landmark
                    suggested_live = get_size_from_landmarks(lms, W, H)
                except Exception:
                    suggested_live = None
            else:
                if frame_idx % 2 != 0:
                    suggested_live = None

            # Stabilize suggested size
            if suggested_live:
                if suggested_live == suggested_last_label:
                    suggested_streak += 1
                else:
                    suggested_last_label = suggested_live
                    suggested_streak = 1
                    suggested_first_ms = now_ms

                # refresh transient badge
                if suggested_live != prev_live_size:
                    prev_live_size = suggested_live
                live_show_until = now_ms + 2200

                # Auto-apply only when in AUTO_SIZE_MODE and suggestion is stable enough
                if AUTO_SIZE_MODE:
                    cooldown_ms = 1500
                    stable_enough = (suggested_streak >= SUGGESTED_STREAK_REQUIRED) or ((now_ms - suggested_first_ms) >= SUGGESTED_STABILITY_MS)
                    if stable_enough and (now_ms - last_auto_size_ms) >= cooldown_ms:
                        last_auto_size_ms = now_ms
                        try:
                            idx = size_label_to_index(suggested_live)
                            size_index = idx
                            smooth_size_factor = size_multiplier(size_index)
                        except Exception:
                            pass
            else:
                suggested_last_label = None
                suggested_streak = 0
                suggested_first_ms = 0

            # Show the overlay only while the timeout hasn't expired.
            if AUTO_SIZE_MODE and prev_live_size is not None and now_ms <= live_show_until:
                phrase_pool = {
                    "S": ["S suits you! 👌", "Small and sharp — S looks great! ✨"],
                    "M": ["M — a classic fit for you. 👍", "Medium & mighty — M fits well! 💪"],
                    "L": ["L looks comfortable and confident on you. 🔥", "Large & Luxe — L fits you! ⭐"],
                    "XL": ["XL — cozy and confident! 💼"],
                    "XXL": ["XXL — roomy and relaxed! 🛋️", "XXL looks great for a relaxed fit! 😌"],
                    "XXXL": ["XXXL — extra room, extra style! ✨", "XXXL gives a relaxed, comfortable look! 👍"],
                }
                pool = phrase_pool.get(prev_live_size, [prev_live_size + " looks good!"])
                phrase = pool[(now_ms // 800) % len(pool)]

                # draw rounded rectangle background
                bw = 320
                bh = 80
                bx1 = W - 18
                by1 = 18 + bh
                bx0 = bx1 - bw
                by0 = 18
                overlay = frame.copy()
                cv2.rectangle(overlay, (bx0 + 10, by0), (bx1 - 10, by1), (15, 110, 200), -1)
                cv2.ellipse(overlay, (bx0 + 10, by0 + bh // 2), (10, bh // 2), 90, 270, 90, (15, 110, 200), -1)
                cv2.ellipse(overlay, (bx1 - 10, by0 + bh // 2), (10, bh // 2), 90, 90, 270, (15, 110, 200), -1)
                alpha = 0.7
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

                cv2.putText(frame, prev_live_size, (bx0 + 22, by0 + 42), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3)
                cv2.putText(frame, phrase, (bx0 + 22, by0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
            else:
                prev_live_size = None

            # === Affine overlay anchored to torso (RESTORED FROM OLD VERSION) ===
            if pose_res.pose_landmarks:
                lms = pose_res.pose_landmarks.landmark
                try:
                    (Lx, Ly), (Rx, Ry), (midx, midy), dist, _ = shoulder_metrics(lms, W, H)
                    mid = (midx, midy)
                    
                    # RESTORED: Men's offset adjustment from old version
                    if active_catalog == "men":
                        men_offset = 0.05 * H 
                        Ly += 0
                        Ry += 0
                        midy += 0
                    else:
                        men_offset = 0
                    
                    current_img = CATALOG[selected_index]["image"]
                    collar_up_offset_px = COLLAR_OFFSETS.get(current_img, 40)
                    
                    # RESTORED: Men's collar offset multiplier from old version
                    if active_catalog == "men":
                        collar_up_offset_px = int(collar_up_offset_px * 0.0)
                    
                    cx = mid[0]
                    cy = int(mid[1] - collar_up_offset_px)
                    # REMOVED: cy = cy + 50  (This was pushing collar down!)
                    c = (int(cx), int(cy))

                    # Collar using nose -> shoulder-mid direction
                    nose = lms[mp_pose.PoseLandmark.NOSE.value]
                    nose_px = (int(nose.x * W), int(nose.y * H))
                    v_up = np.array([nose_px[0] - mid[0], nose_px[1] - mid[1]], dtype=np.float32)
                    shoulder_width = abs(Rx - Lx)
                    
                    # RESTORED: Original t-values and offset limits from old version
                    if active_catalog == "men":
                        if shoulder_width > 180: 
                            t = 0.46 
                        else:
                            t = 0.38
                        min_off = -0.20 * dist  # RESTORED from old version
                        max_off = -0.10 * dist  # RESTORED from old version
                    else:
                        if shoulder_width > 180:
                            t = 0.46 
                        else:
                            t = 0.38
                        min_off = -0.50 * dist
                        max_off = -0.15 * dist
                    
                    C_guess = np.array(mid, dtype=np.float32) + t * v_up
                    dy = C_guess[1] - mid[1]
                    dy = np.clip(dy, min_off, max_off)
                    C = (int(mid[0]), int(mid[1] + dy))

                    L = (Lx, Ly)
                    R = (Rx, Ry)

                    # Smooth anchors
                    LRC = ema_smooth([L, R, C])
                    Ls_px = (float(LRC[0][0]), float(LRC[0][1]))
                    Rs_px = (float(LRC[1][0]), float(LRC[1][1]))
                    Cs_px = (float(LRC[2][0]), float(LRC[2][1]))

                    # Apply size scaling around collar
                    target = size_multiplier(size_index)
                    smooth_size_factor = (1 - SMOOTH_ALPHA) * smooth_size_factor + SMOOTH_ALPHA * target

                    vL = np.array([Ls_px[0] - Cs_px[0], Ls_px[1] - Cs_px[1]], dtype=np.float32)
                    vR = np.array([Rs_px[0] - Cs_px[0], Rs_px[1] - Cs_px[1]], dtype=np.float32)
                    Ls_px = (Cs_px[0] + vL[0] * smooth_size_factor, Cs_px[1] + vL[1] * smooth_size_factor)
                    Rs_px = (Cs_px[0] + vR[0] * smooth_size_factor, Cs_px[1] + vR[1] * smooth_size_factor)

                    # Warp & blend (using RESTORED old version function)
                    frame = shirt_affine_warp_to_torso(frame, shirt_rgba, Ls_px, Rs_px, Cs_px)

                except Exception:
                    pass

            # Draw size pills (updates centers for hit-testing)
            if not AUTO_SIZE_MODE:
                pill_centers = draw_size_pills(frame, size_index)
            else:
                pill_centers = []

            now_ms = int(time.time() * 1000)
            # --- LEFT hand hover-to-select SIZE (no click) ---
            if lh_xy and pill_centers:
                hx, hy = lh_xy
                nearest_idx = None
                nearest_d2 = 1e9
                for i, (cx, cy) in enumerate(pill_centers):
                    d2 = (hx - cx) ** 2 + (hy - cy) ** 2
                    if d2 < nearest_d2:
                        nearest_d2 = d2
                        nearest_idx = i
                if nearest_idx is not None and nearest_d2 <= (HOVER_RADIUS_PX ** 2):
                    if last_hover_idx != nearest_idx:
                        last_hover_idx = nearest_idx
                        hover_start_ms = now_ms
                    else:
                        if (now_ms - hover_start_ms) >= HOVER_DWELL_MS:
                            if size_index != nearest_idx:
                                size_index = nearest_idx
                                smooth_size_factor = size_multiplier(size_index)
                            hover_start_ms = now_ms
                    # visual feedback ring
                    cx, cy = pill_centers[nearest_idx]
                    cv2.circle(frame, (cx, cy), PILL_R + 8, (40, 200, 255), 2)
                else:
                    last_hover_idx = None
            else:
                last_hover_idx = None

            # Draw navigation buttons
            draw_nav_buttons(frame)

            # --- RIGHT hand hover-to-trigger PREV/NEXT ---
            if rh_xy and button_rects:
                hx, hy = rh_xy
                hover_key = None
                for key, (x0, y0, x1, y1) in button_rects.items():
                    if x0 <= hx <= x1 and y0 <= hy <= y1:
                        hover_key = key
                        break

                if hover_key is not None:
                    if last_btn_hover_key != hover_key:
                        last_btn_hover_key = hover_key
                        btn_hover_start_ms = now_ms
                    else:
                        if (now_ms - btn_hover_start_ms) >= BTN_HOVER_DWELL_MS:
                            if hover_key == "prev":
                                selected_index = (selected_index - 1) % len(CATALOG)
                            elif hover_key == "next":
                                selected_index = (selected_index + 1) % len(CATALOG)
                            elif hover_key == "mode":
                                AUTO_SIZE_MODE = not AUTO_SIZE_MODE
                                print(f"AUTO_SIZE_MODE set to {AUTO_SIZE_MODE}")
                            product = CATALOG[selected_index]
                            shirt_rgba = load_png_with_alpha(image_path_for(active_catalog, product["image"]))
                            _prev_pts = None
                            btn_hover_start_ms = now_ms
                    # highlight hovered button
                    (x0, y0, x1, y1) = button_rects[hover_key]
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (40, 200, 255), 3)
                else:
                    last_btn_hover_key = None
            else:
                last_btn_hover_key = None

            cv2.putText(frame, "Screen-left hand: sizes • Screen-right hand: Prev/Next",
                        (30, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC or q
                break
            if key == ord('m'):
                AUTO_SIZE_MODE = not AUTO_SIZE_MODE
                print(f"AUTO_SIZE_MODE set to {AUTO_SIZE_MODE}")
            if key == ord(']') or key == ord('n'):  # keyboard next
                selected_index = (selected_index + 1) % len(CATALOG)
                product = CATALOG[selected_index]
                shirt_rgba = load_png_with_alpha(image_path_for(active_catalog, product["image"]))
                _prev_pts = None
            if key == ord('[') or key == ord('p'):  # keyboard prev
                selected_index = (selected_index - 1) % len(CATALOG)
                product = CATALOG[selected_index]
                shirt_rgba = load_png_with_alpha(image_path_for(active_catalog, product["image"]))
                _prev_pts = None
            if key in [ord(ch) for ch in "0123456"]:  # 0..6 sizes
                size_index = int(chr(key))
                smooth_size_factor = size_multiplier(size_index)

    finally:
        cap.release()
        cv2.destroyAllWindows()

# ================== Photo Upload Try-on ==================
def allowed_file(fname: str):
    return "." in fname and fname.rsplit(".", 1)[1].lower() in ALLOWED_EXTS

def overlay_on_photo(bgr_img: np.ndarray, shirt_rgba: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pose_res = pose.process(rgb)
    if not pose_res.pose_landmarks:
        raise RuntimeError("Could not detect a person/pose in the photo.")

    lms = pose_res.pose_landmarks.landmark
    H, W = bgr_img.shape[:2]
    (Lx, Ly), (Rx, Ry), (midx, midy), dist, _ = shoulder_metrics(lms, W, H)
    mid = (midx, midy)

    nose = lms[mp_pose.PoseLandmark.NOSE.value]
    nose_px = (int(nose.x * W), int(nose.y * H))
    v_up = np.array([nose_px[0] - mid[0], nose_px[1] - mid[1]], dtype=np.float32)

    t = 0.34
    min_off = -0.50 * dist
    max_off = -0.15 * dist
    C_guess = np.array(mid, dtype=np.float32) + t * v_up
    dy = C_guess[1] - mid[1]
    dy = np.clip(dy, min_off, max_off)
    C = (int(mid[0]), int(mid[1] + dy))

    L = (Lx, Ly)
    R = (Rx, Ry)
    LRC = ema_smooth([L, R, C])
    Ls_px = (float(LRC[0][0]), float(LRC[0][1]))
    Rs_px = (float(LRC[1][0]), float(LRC[1][1]))
    Cs_px = (float(LRC[2][0]), float(LRC[2][1]))

    # M size by default for photos
    target = size_multiplier(2)
    vL = np.array([Ls_px[0] - Cs_px[0], Ls_px[1] - Cs_px[1]], dtype=np.float32)
    vR = np.array([Rs_px[0] - Cs_px[0], Rs_px[1] - Cs_px[1]], dtype=np.float32)
    Ls_px = (Cs_px[0] + vL[0] * target, Cs_px[1] + vL[1] * target)
    Rs_px = (Cs_px[0] + vR[0] * target, Cs_px[1] + vR[1] * target)

    return shirt_affine_warp_to_torso(bgr_img, shirt_rgba, Ls_px, Rs_px, Cs_px)

# ================== Routes ==================
@app.route("/")
def home():
    return render_template("index.html", active="home")

@app.route("/men")
def men():
    return render_template("men.html", products=CATALOG_MEN, active="men")

@app.route("/women")
def women():
    return render_template("women.html", products=CATALOG_WOMEN, active="women")

@app.route("/men/tryon/<int:pid>")
def try_on_men(pid):
    global active_catalog
    active_catalog = "men"
    tryon_loop(pid)
    return redirect(url_for("men"))

@app.route("/women/tryon/<int:pid>")
def try_on_women(pid):
    global active_catalog
    active_catalog = "women"
    tryon_loop(pid)
    return redirect(url_for("women"))

@app.route("/upload", methods=["GET", "POST"])
def upload_page():
    kind = request.args.get("kind", "men")
    cat = catalog_for(kind)
    pid = request.args.get("pid", type=int) or cat[0]["id"]

    if request.method == "POST":
        kind = request.form.get("kind", kind)
        cat = catalog_for(kind)
        pid = int(request.form.get("pid", pid))
        file = request.files.get("photo")
        if not file or file.filename == "":
            flash("Please choose an image file.")
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash("Allowed file types: PNG/JPG/JPEG")
            return redirect(request.url)

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        fname = secure_filename(file.filename)
        raw_path = os.path.join(UPLOAD_DIR, f"raw_{int(time.time())}_{fname}")
        file.save(raw_path)

        bgr = cv2.imread(raw_path)
        product = next((p for p in cat if p["id"] == pid), cat[0])
        garment_path = image_path_for(kind, product["image"])
        shirt_rgba = load_png_with_alpha(garment_path)

        try:
            out = overlay_on_photo(bgr, shirt_rgba)
        except Exception as e:
            flash(str(e))
            return redirect(request.url)

        out_name = f"tryon_{int(time.time())}.png"
        out_path = os.path.join(UPLOAD_DIR, out_name)
        cv2.imwrite(out_path, out)
        return redirect(url_for("upload_result", filename=out_name))

    return render_template("upload.html",
                           kind=kind,
                           catalogs={"men": CATALOG_MEN, "women": CATALOG_WOMEN},
                           pid=pid, active="upload")

@app.route("/upload/result/<filename>")
def upload_result(filename):
    return render_template("upload_result.html",
                           image_url=url_for('static', filename=f"uploads/{filename}"),
                           active="upload")

# ============== Main ==============
if __name__ == "__main__":
    os.makedirs("static/shirts", exist_ok=True)
    os.makedirs("static/women", exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    app.run(host="127.0.0.1", port=5003, debug=True)