"""Draw the tileable facade textures the buildings use (assets/textures/facade_*.jpg).

    python assets/tools/make_facades.py

Every texture is a block of 4 x 4 window bays (one bay = 3.2 m wide, one floor = 3.4 m high), so a wall
of any size is covered by repeating it: build_city.py gives a wall `bays / 4` and `floors / 4` texture
repeats. Two files per style: base colour and roughness (glass is smooth, wall is rough).
Needs numpy and opencv-python. The result is deterministic (fixed seed).
"""
import os

import cv2
import numpy as np

SIZE, BAYS = 1024, 4
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "textures")
STYLES = {  # wall colour (RGB 0-255), window size as a fraction of the bay (w, h), sill height, glass tint, extras
    "tile_beige": dict(wall=(196, 178, 150), win=(0.46, 0.42), sill=0.30, glass=(52, 66, 78), ac=True, grid=16),
    "tile_white": dict(wall=(214, 214, 206), win=(0.56, 0.44), sill=0.28, glass=(48, 70, 92), ac=True, grid=12),
    "concrete_grey": dict(wall=(138, 138, 134), win=(0.74, 0.46), sill=0.26, glass=(40, 52, 62), ac=False, grid=0),
    "brick_brown": dict(wall=(136, 92, 70), win=(0.42, 0.46), sill=0.28, glass=(56, 64, 70), ac=True, grid=24),
    "curtain_glass": dict(wall=(70, 78, 84), win=(0.90, 0.80), sill=0.10, glass=(46, 78, 104), ac=False, grid=0),
}


def draw(style, rng):
    s = STYLES[style]
    cell = SIZE // BAYS
    col = np.zeros((SIZE, SIZE, 3), np.float32)
    col[:] = s["wall"]
    rough = np.full((SIZE, SIZE), 205, np.float32)
    col += rng.normal(0, 3.0, (SIZE, SIZE, 1)).astype(np.float32)                 # fine grain
    col += cv2.GaussianBlur(rng.normal(0, 22.0, (SIZE, SIZE)).astype(np.float32), (0, 0), 40)[..., None]  # stains
    if s["grid"]:                                                               # tile / brick joints
        step = cell // s["grid"]
        dark = np.array(s["wall"], np.float32) * 0.78
        for y in range(0, SIZE, step):
            col[y:y + 1] = dark
        for row, y in enumerate(range(0, SIZE, step)):
            for x in range((step if row % 2 else 0), SIZE, step * 2):
                col[y:y + step, x:x + 1] = dark
    for y in range(BAYS):                                                       # floor slab line
        col[y * cell + cell - 3:y * cell + cell] *= 0.82
    for by in range(BAYS):
        for bx in range(BAYS):
            w, h = int(s["win"][0] * cell), int(s["win"][1] * cell)
            x0 = bx * cell + (cell - w) // 2
            y1 = by * cell + cell - int(s["sill"] * cell)                       # image y grows downward
            y0 = y1 - h
            g = np.array(s["glass"], np.float32) * rng.uniform(0.75, 1.15)
            grad = np.linspace(1.25, 0.8, h, dtype=np.float32)[:, None, None]   # sky reflected at the top
            col[y0:y1, x0:x0 + w] = g * grad
            rough[y0:y1, x0:x0 + w] = 28
            if rng.random() < 0.35:                                             # curtain or blind
                cw = int(w * rng.uniform(0.3, 1.0))
                shade = np.array(rng.choice([(205, 198, 182), (170, 176, 180), (188, 170, 150)]), np.float32)
                col[y0:y0 + int(h * rng.uniform(0.35, 1.0)), x0:x0 + cw] = shade * rng.uniform(0.7, 0.95)
                rough[y0:y1, x0:x0 + cw] = 120
            frame = np.array(s["wall"], np.float32) * 0.55
            cv2.rectangle(col, (x0, y0), (x0 + w, y1), frame.tolist(), 3)
            cv2.line(col, (x0 + w // 2, y0), (x0 + w // 2, y1), frame.tolist(), 2)
            col[y1:y1 + 5, x0 - 4:x0 + w + 4] = np.array(s["wall"], np.float32) * 1.08   # sill
            if s["ac"] and rng.random() < 0.6:                                  # air conditioner under the window
                ax, ay = x0 + int(w * rng.uniform(0.05, 0.55)), y1 + 9
                aw, ah = int(cell * 0.2), int(cell * 0.12)
                col[ay:ay + ah, ax:ax + aw] = (198, 198, 192)
                cv2.rectangle(col, (ax, ay), (ax + aw, ay + ah), (120, 120, 118), 1)
                cv2.circle(col, (ax + aw // 2, ay + ah // 2), ah // 3, (90, 90, 90), 1)
                rough[ay:ay + ah, ax:ax + aw] = 110
    return np.clip(col, 0, 255).astype(np.uint8), np.clip(rough, 0, 255).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    for style in STYLES:
        col, rough = draw(style, rng)
        cv2.imwrite(os.path.join(OUT, f"facade_{style}.jpg"), cv2.cvtColor(col, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(OUT, f"facade_{style}_roughness.jpg"), rough, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(style, "written")


if __name__ == "__main__":
    main()
