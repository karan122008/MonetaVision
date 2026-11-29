"""
MonetaVision v2 - automatic Indian coin recognition, counting and totals.

How recognition works (no trained AI model needed):
  1. Find every round coin in the picture (Hough circles + edge check).
  2. Two-colour coins (gold ring + silver centre) are the Rs 10 coin.
     Their size also tells the app how big "1 mm" is in the picture.
  3. Every other coin is matched to Rs 1 / Rs 2 / Rs 5 by its real size in mm.
  4. You can correct any value in the table and the totals update at once.
"""
import base64
import collections
import hashlib
import io
import json
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

# Live video needs the optional package "streamlit-webrtc".
# If it is not installed the app still works (upload + camera photo modes).
try:
    import av
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

    WEBRTC_OK = True
except Exception:  # pragma: no cover
    WEBRTC_OK = False

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
DENOMS = [1, 2, 5, 10]
# Coin diameters in millimetres. Check these against YOUR coins (older coins
# differ) and change them in the sidebar if needed.
DEFAULT_MM = {1: 20.0, 2: 25.0, 5: 23.0, 10: 27.0}

OPTIONS = ["₹1", "₹2", "₹5", "₹10", "Unknown"]
LABEL_TO_VALUE = {"₹1": 1, "₹2": 2, "₹5": 5, "₹10": 10, "Unknown": 0}
VALUE_TO_LABEL = {v: k for k, v in LABEL_TO_VALUE.items()}

# Drawing colours (RGB) for each value; 0 = unknown.
COLORS = {
    1: (30, 136, 229),
    2: (67, 160, 71),
    5: (142, 36, 170),
    10: (251, 140, 0),
    20: (0, 172, 193),
    0: (229, 57, 53),
}

# AI mode can also recognise the Rs 20 coin.
AI_DENOMS = [1, 2, 5, 10, 20]
AI_OPTIONS = ["₹1", "₹2", "₹5", "₹10", "₹20", "Unknown"]
AI_LABEL_TO_VALUE = {"₹1": 1, "₹2": 2, "₹5": 5, "₹10": 10, "₹20": 20, "Unknown": 0}
AI_VALUE_TO_LABEL = {v: k for k, v in AI_LABEL_TO_VALUE.items()}
AI_MODELS = {
    "Standard (faster, lower cost)": "claude-sonnet-5-5",
    "Most accurate (slower, higher cost)": "claude-opus-5-5",
}
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

# ===== ENGINE (no Streamlit calls below this line until "UI") =====


def prepare(rgb, max_side=1000):
    """Shrink big photos so detection is fast and radius settings stay stable."""
    h, w = rgb.shape[:2]
    k = max_side / max(h, w)
    if k < 1:
        rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def auto_param1(img, start=28, max_density=0.04):
    """Pick the lowest edge threshold that does not flood the picture with noise edges.

    Low-contrast silver coins need a low threshold; noisy or textured backgrounds
    need a higher one. We raise the threshold until the edge map is clean enough.
    """
    p1 = start
    while p1 < 250:
        edges = cv2.Canny(img, p1 // 2, p1)
        if float((edges > 0).mean()) <= max_density:
            break
        p1 += 10
    return p1


def refine_circle(blur, x, y, r_h, n=90):
    """Measure a coin's true outline from its centre.

    The circle finder is good at centres but often picks the inner rim line as the
    radius. Here we look along many rays from the centre, collect edge positions,
    and let the rays vote: the outermost radius backed by many rays is the outline.
    Returns (radius, support) where support is the share of rays that agree (0 to 1).
    """
    h, w = blur.shape
    g = cv2.GaussianBlur(blur, (0, 0), 1.2).astype(np.float32)
    rs = np.arange(max(r_h * 0.9, 4.0), r_h * 1.25, 0.5)
    if len(rs) < 12:
        return float(r_h), 0.0
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = x + np.outer(np.cos(ang), rs)
    Y = y + np.outer(np.sin(ang), rs)
    inside = (X >= 1) & (X < w - 1) & (Y >= 1) & (Y < h - 1)
    ray_ok = inside.all(axis=1)
    nv = int(ray_ok.sum())
    if nv < n // 3:
        return float(r_h), 0.0
    vals = g[np.round(Y[ray_ok]).astype(int), np.round(X[ray_ok]).astype(int)]
    grad = np.abs(np.diff(vals, axis=1))
    radii = rs[1:-2] + 0.25
    core = grad[:, 1:-1]
    thr = np.maximum(8.0, 0.5 * grad.max(axis=1, keepdims=True))
    peaks = (core >= grad[:, :-2]) & (core >= grad[:, 2:]) & (core >= thr)
    rays, ks = np.nonzero(peaks)
    if len(rays) == 0:
        return float(r_h), 0.0
    nb = int((rs[-1] - rs[0]) / 1.0) + 2
    pres = np.zeros((nv, nb), dtype=bool)
    pres[rays, np.clip((radii[ks] - rs[0]).astype(int), 0, nb - 1)] = True
    pres3 = pres.copy()
    pres3[:, 1:] |= pres[:, :-1]
    pres3[:, :-1] |= pres[:, 1:]
    votes = pres3.sum(axis=0)
    vmax = int(votes.max())
    if vmax < 0.2 * nv:
        return float(r_h), vmax / nv
    best = int(np.where(votes >= 0.8 * vmax)[0][-1])  # outermost well-supported ring
    centre = rs[0] + best + 0.5
    sel = radii[ks][np.abs(radii[ks] - centre) <= 1.5]
    est = float(np.median(sel)) if len(sel) else float(centre)
    return est, float(votes[best]) / nv


def centre_ring_chroma(lab, x, y, r):
    """Colour difference between the coin centre and its outer ring (a*, b*)."""
    h, w = lab.shape[:2]
    x0, x1 = max(int(x - r), 0), min(int(x + r) + 1, w)
    y0, y1 = max(int(y - r), 0), min(int(y + r) + 1, h)
    sub = lab[y0:y1, x0:x1]
    if sub.size == 0:
        return 0.0
    Y, X = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(X - x, Y - y) / r
    cm = d < 0.4
    rm = (d > 0.72) & (d < 0.92)
    if cm.sum() < 20 or rm.sum() < 20:
        return 0.0
    c = np.median(sub[cm][:, 1:].astype(np.float32), axis=0)
    rr = np.median(sub[rm][:, 1:].astype(np.float32), axis=0)
    return float(np.hypot(*(c - rr)))


def measure(rgb, S):
    """Find coins and measure radius + two-colour score. Returns list of dicts."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.medianBlur(gray, 5)
    short = min(gray.shape[:2])
    min_r = max(int(short * S["min_r"] / 100), 6)
    max_r = max(int(short * S["max_r"] / 100), min_r + 4)

    p1 = int(S["param1"]) if S["param1"] else auto_param1(blur)
    found = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min_r * 1.5),
        param1=p1,
        param2=S["param2"],
        minRadius=min_r,
        maxRadius=max_r,
    )
    if found is None:
        return []

    cands = []
    for x, y, r in np.round(found[0]).astype(int):
        r2, sup = refine_circle(blur, int(x), int(y), float(r))
        if sup >= S["min_support"] and r2 >= min_r * 0.8:
            cands.append((int(x), int(y), float(r2)))

    # Remove duplicates and circles inside a coin (rings, engravings): larger circles win.
    cands.sort(key=lambda c: c[2], reverse=True)
    kept = []
    for x, y, r in cands:
        if all((x - kx) ** 2 + (y - ky) ** 2 > (0.9 * kr) ** 2 for kx, ky, kr in kept):
            kept.append((x, y, r))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    coins = []
    for x, y, r in kept:
        coins.append({"x": x, "y": y, "r": r, "chroma": centre_ring_chroma(lab, x, y, r)})
    # Number coins from top-left to bottom-right so numbering is stable.
    coins.sort(key=lambda c: (round(c["y"] / max(short / 8, 1)), c["x"]))
    return coins


def fit_scale(d_px, allowed_mm):
    """Find pixels-per-mm so that all sizes land near allowed coin diameters."""
    allowed = np.array(allowed_mm, dtype=float)
    lo = d_px.min() / allowed.max() * 0.9
    hi = d_px.max() / allowed.min() * 1.1
    grid = np.linspace(lo, hi, 700)
    mm = d_px[None, :] / grid[:, None]
    err = np.abs(mm[:, :, None] - allowed[None, None, :]).min(axis=2)
    tot = err.mean(axis=1)
    i = int(tot.argmin())
    return float(grid[i]), float(tot[i])


def classify(coins, S, anchor=None):
    """Give each coin a value (0 = unknown), a confidence and a size in mm."""
    mm_tab = S["mm"]
    info = {"scale": None, "method": "not found"}
    if not coins:
        return info
    for c in coins:
        c["bimetal"] = c["chroma"] >= S["bimetal"]
        c["value"] = 0
        c["conf"] = "Check"
        c["mm"] = None
    d_px = np.array([2 * c["r"] for c in coins])
    bi = np.array([c["bimetal"] for c in coins])

    scale = None
    if anchor is not None and 0 <= anchor[0] < len(coins):
        scale = d_px[anchor[0]] / mm_tab[anchor[1]]
        info["method"] = "your reference coin"
    elif bi.any():
        scale = float(np.median(d_px[bi]) / mm_tab[10])
        info["method"] = "the two-colour ₹10 coin"
    else:
        plain = d_px
        if len(plain) >= 2 and plain.max() / plain.min() > 1.06:
            s_fit, e_fit = fit_scale(plain, [mm_tab[1], mm_tab[2], mm_tab[5]])
            if e_fit <= 0.9:
                scale = s_fit
                info["method"] = "the different coin sizes"
        if scale is None and S["fallback"] in DENOMS:
            scale = float(np.median(plain) / mm_tab[S["fallback"]])
            info["method"] = f"your assumption (all coins are ₹{S['fallback']})"

    info["scale"] = scale
    if scale is None:
        return info

    plain_vals = [1, 2, 5]
    for i, c in enumerate(coins):
        c["mm"] = d_px[i] / scale
        if anchor is not None and i == anchor[0]:
            c["value"], c["conf"] = anchor[1], "Reference"
            continue
        if c["bimetal"]:
            c["value"] = 10
            c["conf"] = "OK" if abs(c["mm"] - mm_tab[10]) <= 2.0 else "Check"
            continue
        errs = sorted((abs(c["mm"] - mm_tab[v]), v) for v in plain_vals)
        (e1, v1), (e2, _v2) = errs[0], errs[1]
        c["value"] = v1
        c["conf"] = "OK" if (e1 <= 1.4 and (e2 - e1) >= 1.0) else "Check"
        if info["method"].startswith("your assumption"):
            c["conf"] = "Assumed"
    return info


def draw(rgb, coins):
    """Return an RGB picture with coloured circles and value labels."""
    out = rgb.copy()
    for i, c in enumerate(coins, start=1):
        col = COLORS.get(c["value"], COLORS[0])
        x, y, r = int(c["x"]), int(c["y"]), int(c["r"])
        cv2.circle(out, (x, y), r, col, max(2, r // 14))
        text = f"Rs{c['value']}" if c["value"] else "?"
        fs = max(r / 38.0, 0.5)
        th = max(int(fs * 2), 1)
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        org = (x - tw // 2, y + tht // 2)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        cv2.putText(out, str(i), (x - r + 2, y - r + int(18 * fs) + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    max(fs * 0.6, 0.45), col, 2, cv2.LINE_AA)
    return out


def summarise(values, denoms=None):
    """values: list of ints (0 = unknown) -> (summary DataFrame, total, unknown_count).

    The summary table ends with a TOTAL row, so the final total is always visible.
    """
    denoms = denoms or DENOMS
    counts = {d: sum(1 for v in values if v == d) for d in denoms}
    total = int(sum(counts[d] * d for d in denoms))
    rows = [
        {"Denomination": f"₹{d}", "Quantity": counts[d], "Subtotal (₹)": counts[d] * d}
        for d in denoms
        if counts[d] > 0 or d in DENOMS
    ]
    rows.append({"Denomination": "TOTAL", "Quantity": int(sum(counts.values())), "Subtotal (₹)": total})
    unknown = sum(1 for v in values if v == 0)
    return pd.DataFrame(rows), total, unknown


# ---------------------------------------------------------------------------
# Photo enhancement
# ---------------------------------------------------------------------------
def enhance_photo(rgb, strength=1.0):
    """Clean up a coin photo so detection and AI see it better.

    Steps: remove camera noise, fix the colour cast (white balance), boost local
    contrast (so coin edges and engravings stand out) and sharpen.
    strength: 0.5 (gentle) .. 1.5 (strong).
    """
    img = np.ascontiguousarray(rgb)
    # 1) Denoise (colour-aware, keeps edges)
    h = float(np.clip(3 * strength, 1, 8))
    img = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    # 2) Gray-world white balance, limited so it never goes wild
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = np.clip(means.mean() / np.maximum(means, 1e-3), 0.75, 1.35)
    img = np.clip(f * gain, 0, 255).astype(np.uint8)
    # 3) Local contrast on brightness only (colours stay natural)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.5 + 1.0 * strength, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    # 4) Unsharp mask
    soft = cv2.GaussianBlur(img, (0, 0), 2.0)
    amount = 0.6 * strength
    img = cv2.addWeighted(img, 1 + amount, soft, -amount, 0)
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------------------
# AI recognition (Claude vision, called over plain HTTPS)
# ---------------------------------------------------------------------------
AI_TOOL = {
    "name": "report_coins",
    "description": "Report every Indian coin visible in the photo, including partly hidden and overlapping coins.",
    "input_schema": {
        "type": "object",
        "properties": {
            "coins": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "integer",
                            "enum": [0, 1, 2, 5, 10, 20],
                            "description": "Face value in rupees. Use 0 only if it truly cannot be told.",
                        },
                        "x": {"type": "number", "description": "Centre x in pixels of the image you were given."},
                        "y": {"type": "number", "description": "Centre y in pixels of the image you were given."},
                        "radius": {"type": "number", "description": "Radius in pixels, estimated from the full outline."},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                        "overlapping": {
                            "type": "boolean",
                            "description": "True if this coin is partly covered by, or covers, another coin.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Short reason: the markings, colours or features that decided the value.",
                        },
                    },
                    "required": ["value", "x", "y", "radius", "confidence", "overlapping"],
                },
            },
            "notes": {"type": "string", "description": "Anything the user should know (blur, glare, uncertain coins)."},
        },
        "required": ["coins"],
    },
}

AI_PROMPT = (
    "This photo shows Indian rupee coins. Find EVERY coin, including coins that overlap or are partly hidden "
    "under others, and call report_coins once.\n"
    "For each coin give its face value (1, 2, 5, 10 or 20 rupees), the centre (x, y) and radius in pixels of "
    "THIS image, your confidence, and whether it overlaps another coin.\n"
    "How to decide the value: read the number and design on the coin when visible; the Rs 10 is bimetallic "
    "(a different-coloured ring and centre); compare sizes of coins in the same photo (Rs 1 is the smallest "
    "of the plain coins; Rs 2, Rs 5 and Rs 20 are larger; the Rs 20 has 12 sides); consider colour and edge "
    "(milled or plain). For a partly hidden coin, estimate the centre and radius from its visible arc and "
    "use value 0 only if its value really cannot be told. Never invent coins that are not there, and do not "
    "count the same coin twice. In `reason`, name the evidence you used."
)


def _image_to_b64(rgb, max_side=1280):
    h, w = rgb.shape[:2]
    k = min(1.0, max_side / max(h, w))
    if k < 1:
        rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Could not encode the image.")
    return base64.b64encode(buf.tobytes()).decode("ascii"), rgb.shape[1], rgb.shape[0]


def parse_ai_reply(data, width, height):
    """Turn the API's JSON reply into a clean list of coin dicts. Raises ValueError if unusable."""
    payload = None
    for block in data.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == "report_coins":
            payload = block.get("input")
            break
    if payload is None:  # fall back to JSON written as text
        for block in data.get("content", []):
            if block.get("type") == "text":
                m = re.search(r"\{.*\}", block.get("text", ""), re.S)
                if m:
                    try:
                        payload = json.loads(m.group(0))
                        break
                    except json.JSONDecodeError:
                        pass
    if not isinstance(payload, dict) or not isinstance(payload.get("coins"), list):
        raise ValueError("The AI reply did not contain a coin list.")

    coins = []
    for item in payload["coins"]:
        try:
            v = int(item.get("value", 0))
            x, y, r = float(item["x"]), float(item["y"]), float(item["radius"])
        except (KeyError, TypeError, ValueError):
            continue
        if v not in AI_DENOMS:
            v = 0
        if not (0 <= x <= width and 0 <= y <= height) or r < 4:
            continue
        r = min(r, max(width, height) / 2)
        conf = item.get("confidence", "medium")
        coins.append(
            {
                "x": x, "y": y, "r": r, "value": v,
                "conf": {"high": "High", "medium": "Medium", "low": "Low"}.get(conf, "Medium"),
                "overlap": bool(item.get("overlapping", False)),
                "reason": str(item.get("reason", ""))[:160],
                "mm": None,
            }
        )
    # Drop exact duplicates the model may have listed twice.
    coins.sort(key=lambda c: (round(c["y"] / max(height / 8, 1)), c["x"]))
    kept = []
    for c in coins:
        dup = any(
            np.hypot(c["x"] - k["x"], c["y"] - k["y"]) < 0.35 * min(c["r"], k["r"]) and abs(c["r"] - k["r"]) < 0.3 * k["r"]
            for k in kept
        )
        if not dup:
            kept.append(c)
    return kept, str(payload.get("notes", ""))[:400]


def explain_api_error(status, body):
    msg = ""
    try:
        msg = body.get("error", {}).get("message", "")
    except Exception:
        pass
    if status == 401:
        return "The API key was not accepted. Please check the key and try again."
    if status == 403:
        return "This API key is not allowed to use that model."
    if status == 404:
        return "That AI model was not found for this key. Try the other model choice in the sidebar."
    if status == 413:
        return "The picture is too large to send. Try a smaller photo."
    if status == 429:
        return "Too many requests or the usage limit was reached. Wait a minute and try again."
    if status in (500, 502, 503, 529):
        return "The AI service is busy right now. Please try again in a moment."
    return f"The AI service returned an error ({status}). {msg}".strip()


def ai_detect_coins(rgb, api_key, model, timeout=90):
    """Send the picture to Claude and return (coins, notes, width, height, rgb_sent).

    Coordinates in `coins` are in the pixel space of the returned `rgb_sent`.
    """
    b64, w, h = _image_to_b64(rgb)
    k = min(1.0, 1280 / max(rgb.shape[:2]))
    sent = rgb if k >= 1 else cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    body = {
        "model": model,
        "max_tokens": 4000,
        "tools": [AI_TOOL],
        "tool_choice": {"type": "tool", "name": "report_coins"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": AI_PROMPT + f"\nThe image is {w} x {h} pixels."},
                ],
            }
        ],
    }
    headers = {"x-api-key": api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}
    try:
        resp = requests.post(API_URL, headers=headers, json=body, timeout=timeout)
    except requests.exceptions.Timeout:
        raise RuntimeError("The AI took too long to answer. Please try again.")
    except requests.exceptions.RequestException:
        raise RuntimeError("Could not reach the AI service. Check the internet connection and try again.")
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code != 200:
        raise RuntimeError(explain_api_error(resp.status_code, data))
    try:
        coins, notes = parse_ai_reply(data, w, h)
    except ValueError as e:
        raise RuntimeError(str(e))
    return coins, notes, w, h, sent


def analyse_frame(rgb, S, max_side=1000, anchor=None):
    rgb = prepare(rgb, max_side)
    coins = measure(rgb, S)
    info = classify(coins, S, anchor)
    return rgb, coins, info


# ===== UI =====

st.set_page_config(page_title="MonetaVision", page_icon="🪙", layout="wide")
st.title("🪙 MonetaVision")
st.subheader("Automatic Indian coin recognition, counting & totals")
st.caption("Computer vision with Python, OpenCV and NumPy. Upload a photo, take a photo, or use the live camera.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    st.write("The defaults work for most photos. Change them only if coins are missed or extra circles appear.")

    with st.expander("Coin sizes (mm)", expanded=False):
        st.caption("Real diameters of your coins. Please check them against your coins; older coins can differ.")
        mm = {}
        for d in DENOMS:
            mm[d] = st.number_input(f"₹{d} diameter (mm)", 10.0, 40.0, DEFAULT_MM[d], 0.5, key=f"mm_{d}")

    with st.expander("Detection settings", expanded=False):
        param2 = st.slider("Circle sensitivity (lower finds more circles)", 10, 100, 30, 1)
        min_r = st.slider("Smallest coin (% of picture height)", 1.0, 20.0, 3.0, 0.5)
        max_r = st.slider("Biggest coin (% of picture height)", 5.0, 50.0, 22.0, 0.5)
        param1 = st.slider("Edge strength (0 = automatic)", 0, 250, 0, 5)
        min_support = st.slider("Round-edge check (higher removes false circles)", 0.1, 0.9, 0.25, 0.05)
        bimetal = st.slider("Two-colour (₹10) sensitivity: lower = easier to detect", 3.0, 30.0, 9.0, 0.5)

    fallback_label = st.selectbox(
        "If all coins look the same size and there is no ₹10, assume they are:",
        ["Unknown", "₹1", "₹2", "₹5", "₹10"],
        help="With one size only, the app cannot know the scale by itself.",
    )

S = {
    "param1": param1,
    "param2": param2,
    "min_r": min_r,
    "max_r": max_r,
    "min_support": min_support,
    "bimetal": bimetal,
    "mm": mm,
    "fallback": LABEL_TO_VALUE[fallback_label],
}


def build_excel(df, summary, total, source_name):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        df.to_excel(writer, sheet_name="Detected Coins", index=False)
        pd.DataFrame(
            [
                {
                    "Source": source_name,
                    "Generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Total coins": len(df),
                    "Total value (₹)": total,
                }
            ]
        ).to_excel(writer, sheet_name="Session", index=False)
    return out.getvalue()


def render_results(rgb_full, key, source_name):
    """Detect, classify, show editable table, totals, picture and Excel download."""
    rgb = prepare(rgb_full)
    coins = measure(rgb, S)

    if not coins:
        st.image(rgb, width="stretch")
        st.warning(
            "No coins found. Try a brighter, sharper photo taken from straight above, with coins on a plain "
            "surface and not touching. You can also lower 'Circle sensitivity' in the sidebar."
        )
        return

    with st.expander("Values look wrong? Tell me one coin you are sure about"):
        st.caption("Pick a coin number from the picture and its real value. The app will re-calculate all other coins from it.")
        use_ref = st.checkbox("Use a reference coin", key=f"useref_{key}")
        c1, c2 = st.columns(2)
        if len(coins) > 1:
            ref_no = c1.number_input("Coin number", 1, len(coins), 1, key=f"refno_{key}_{len(coins)}")
        else:
            ref_no = 1
            c1.write("Coin number: 1")
        ref_val = c2.selectbox("This coin is", ["₹1", "₹2", "₹5", "₹10"], key=f"refval_{key}")
    anchor = (int(ref_no) - 1, LABEL_TO_VALUE[ref_val]) if use_ref else None

    info = classify(coins, S, anchor)

    df = pd.DataFrame(
        {
            "Coin": list(range(1, len(coins) + 1)),
            "Value": [VALUE_TO_LABEL[c["value"]] for c in coins],
            "Confidence": [c["conf"] for c in coins],
            "Diameter (mm)": [round(c["mm"], 1) if c["mm"] else None for c in coins],
            "Size (px)": [int(2 * c["r"]) for c in coins],
        }
    )
    sig = hashlib.md5(
        repr([(c["x"], c["y"], round(c["r"]), c["value"]) for c in coins]).encode()
    ).hexdigest()[:8]

    left, right = st.columns([3, 2])

    with right:
        st.markdown("#### Results (you can change any value)")
        edited = st.data_editor(
            df,
            key=f"editor_{key}_{sig}",
            hide_index=True,
            width="stretch",
            disabled=["Coin", "Confidence", "Diameter (mm)", "Size (px)"],
            column_config={
                "Value": st.column_config.SelectboxColumn("Value", options=OPTIONS, required=True),
            },
        )

    values = [LABEL_TO_VALUE[v] for v in edited["Value"]]
    for c, v in zip(coins, values):
        c["value"] = v
    summary, total, unknown = summarise(values)

    with left:
        st.image(draw(rgb, coins), caption="Detected coins with recognised values", width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("Coins found", len(coins))
    m2.metric("Total value", f"₹{total}")
    m3.metric("Not recognised", unknown)

    if info["scale"] is None:
        st.warning(
            "All coins look the same size, so the app cannot tell their value by itself. "
            "Choose the values in the table, or use 'Values look wrong?' above to give one reference coin."
        )
    else:
        st.caption(f"Scale found from: {info['method']}.")
    n_check = int((edited["Confidence"] == "Check").sum())
    if n_check:
        st.info(f"{n_check} coin(s) are marked 'Check'. Their sizes are close to two values, so please confirm them in the table.")

    st.markdown("#### Calculation")
    st.dataframe(summary, hide_index=True, width="stretch")
    out_df = edited.copy()
    st.download_button(
        "⬇️ Download Excel report",
        data=build_excel(out_df, summary, total, source_name),
        file_name="monetavision_coin_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"dl_{key}",
    )


def load_image(file):
    img = Image.open(file)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img)


# ---------------- Live video processor ----------------
if WEBRTC_OK:

    class CoinProcessor(VideoProcessorBase):
        def __init__(self):
            self.settings = None
            self.lock = threading.Lock()
            self.history = collections.deque(maxlen=9)
            self.latest = None

        def recv(self, frame):
            img = frame.to_ndarray(format="rgb24")
            S_now = self.settings
            if S_now is None:
                return frame
            rgb, coins, _info = analyse_frame(img, S_now, max_side=640)
            counts = tuple(sum(1 for c in coins if c["value"] == d) for d in DENOMS)
            unknown = sum(1 for c in coins if c["value"] == 0)
            with self.lock:
                self.history.append(counts + (unknown,))
                stable = collections.Counter(self.history).most_common(1)[0][0]
                self.latest = stable
            out = draw(rgb, coins)
            return av.VideoFrame.from_ndarray(out, format="rgb24")


# ---------------- Main modes ----------------
mode = st.radio(
    "How do you want to show the coins?",
    ["📁 Upload photo", "📸 Take a photo", "🎥 Live camera"],
    horizontal=True,
)

if mode == "📁 Upload photo":
    uploaded = st.file_uploader("Upload a clear, top-view photo of Indian coins", type=["jpg", "jpeg", "png"])
    if uploaded:
        render_results(load_image(uploaded), "upload", uploaded.name)
    else:
        st.info("Upload a photo to begin. Place coins flat on a plain surface, not touching, and photograph them from straight above.")

elif mode == "📸 Take a photo":
    st.write("Allow camera access in your browser, point it at the coins and press the photo button.")
    shot = st.camera_input("Camera")
    if shot:
        render_results(load_image(shot), "camera", "camera photo")

else:
    if not WEBRTC_OK:
        st.warning(
            "Live video needs one extra package. Add the line `streamlit-webrtc` to your `requirements.txt` "
            "on GitHub and the app will restart with live video. Until then, use 'Take a photo'."
        )
    else:
        st.write("Press **START**, allow the camera, and hold the coins flat in view. Totals update every moment.")
        ctx = webrtc_streamer(
            key="monetavision-live",
            video_processor_factory=CoinProcessor,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": {"width": {"ideal": 640}}, "audio": False},
            async_processing=True,
        )
        box = st.empty()
        if ctx.video_processor:
            ctx.video_processor.settings = S
            while ctx.state.playing:
                with ctx.video_processor.lock:
                    res = ctx.video_processor.latest
                if res:
                    counts, unknown = res[:4], res[4]
                    total = sum(c * d for c, d in zip(counts, DENOMS))
                    with box.container():
                        a, b, c_ = st.columns(3)
                        a.metric("Coins found", int(sum(counts) + unknown))
                        b.metric("Total value", f"₹{total}")
                        c_.metric("Not recognised", int(unknown))
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Denomination": [f"₹{d}" for d in DENOMS],
                                    "Quantity": list(counts),
                                    "Subtotal (₹)": [n * d for n, d in zip(counts, DENOMS)],
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )
                time.sleep(0.5)

st.divider()
st.caption(
    "Prototype note: values are estimated from coin colour and size, so lighting, camera angle, overlapping coins "
    "and old or worn coins can cause mistakes. Always check the table. This is not a certified currency verifier."
)
