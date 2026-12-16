"""Air Sketch — draw and track hand and face landmarks from CSC4230 Lab 7."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import dist
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageOps

SIZE = (860, 484)
PAPER = "#131b2e"
COLORS = ("#ffd269", "#6ae1d8", "#ff8eab", "#ffffff")
MODEL = Path(__file__).resolve().parent / "Models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_MODEL = MODEL.with_name("face_landmarker.task")
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# MediaPipe hand landmark indices.
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17


def pinch_ratio(hand, frame_width, frame_height):
    """Use pixel-scaled distances so wide frames preserve the real proportions."""
    def point(index):
        return hand[index].x * frame_width, hand[index].y * frame_height

    palm_size = max(
        dist(point(WRIST), point(MIDDLE_MCP)),
        dist(point(INDEX_MCP), point(PINKY_MCP)),
    )
    if palm_size < 1:
        return float("inf")
    return dist(point(THUMB_TIP), point(INDEX_TIP)) / palm_size


def finger_straightness(hand, base, frame_width, frame_height):
    joints = [
        (lm.x * frame_width, lm.y * frame_height, lm.z * frame_width)
        for lm in hand[base:base + 4]
    ]
    length = sum(dist(a, b) for a, b in zip(joints, joints[1:]))
    return dist(joints[0], joints[-1]) / length if length >= 1 else 0.0


class Drawing:
    CLOSE_RATIO = 0.27
    OPEN_RATIO = 0.40

    def __init__(self):
        self.ink = Image.new("RGBA", SIZE)
        self.color = COLORS[0]
        self.previous = None
        self.pen_down = False
        self.gesture = "Point"

    def set_gesture(self, gesture):
        self.gesture = gesture
        self.pen_down = False
        self.previous = None

    def move(self, point, drawing):
        if not drawing:
            self.previous = None
            return
        x, y = point
        brush = ImageDraw.Draw(self.ink)
        if self.previous is not None:
            brush.line((self.previous, point), fill=self.color, width=6)
        brush.ellipse((x - 3, y - 3, x + 3, y + 3), fill=self.color)
        self.previous = point

    def track(self, hand, source_size, view_box):
        if hand is None:
            self.pen_down = False
            self.move(None, False)
            return None

        if self.gesture == "Pinch":
            threshold = self.OPEN_RATIO if self.pen_down else self.CLOSE_RATIO
            self.pen_down = pinch_ratio(hand, *source_size) < threshold
        else:
            index = finger_straightness(hand, INDEX_MCP, *source_size)
            middle = finger_straightness(hand, MIDDLE_MCP, *source_size)
            # Separate start and stop thresholds prevent flicker near a bent joint.
            index_min, middle_max = (0.82, 0.87) if self.pen_down else (0.88, 0.80)
            self.pen_down = index >= index_min and middle < middle_max

        x, y, width, height = view_box
        tip = hand[INDEX_TIP]
        cursor = (
            round(x + tip.x * (width - 1)),
            round(y + tip.y * (height - 1)),
        )
        self.move(cursor, self.pen_down)
        return cursor

    def clear(self):
        self.ink = Image.new("RGBA", SIZE)
        self.previous = None

    def composite(self, background=None):
        if background is None:
            background = Image.new("RGBA", SIZE, PAPER)
        return Image.alpha_composite(background, self.ink)

    def save(self, path):
        self.composite().convert("RGB").save(path)


def download_model(path, url):
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download")
    try:
        with urlopen(url, timeout=25) as response:
            payload = response.read()
        if len(payload) < 1_000_000:
            raise OSError(f"The download for {path.name} was incomplete.")
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class HandCamera:
    def __init__(self, camera_index):
        if not MODEL.is_file() or MODEL.stat().st_size == 0:
            raise RuntimeError("Download the model with python air_sketch.py --download-model.")
        try:
            import cv2
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError("Install the webcam dependencies from requirements.txt.") from error

        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.cv2, self.mp = cv2, mp
        self.connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
        self.face_landmarker = None
        self.face_connections = ()
        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Could not open camera {camera_index}. Check camera access for the app running Python, or select another camera.")
        try:
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception:
            self.capture.release()
            raise
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.last_timestamp = -1

    def set_face_tracking(self, enabled):
        if enabled and self.face_landmarker is None:
            if not FACE_MODEL.is_file() or FACE_MODEL.stat().st_size == 0:
                raise RuntimeError("Download the models with python air_sketch.py --download-model.")
            vision = self.mp.tasks.vision
            self.face_connections = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
            options = vision.FaceLandmarkerOptions(
                base_options=self.mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
            )
            self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        elif not enabled and self.face_landmarker is not None:
            self.face_landmarker.close()
            self.face_landmarker = None

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            return None, None, None
        height, width = frame.shape[:2]
        scale = min(SIZE[0] / width, SIZE[1] / height)
        if scale < 1:
            frame = self.cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                    interpolation=self.cv2.INTER_AREA)
        # Mirror first so the landmarks and the on-screen cursor share coordinates.
        rgb = self.cv2.cvtColor(self.cv2.flip(frame, 1), self.cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        # Consecutive calls can occur within the same millisecond.
        self.last_timestamp = max(monotonic_ns() // 1_000_000, self.last_timestamp + 1)
        # Both models read the same immutable frame. Join before accepting another frame.
        pending_face = None
        if self.face_landmarker is not None:
            pending_face = self.worker.submit(self.face_landmarker.detect_for_video, image, self.last_timestamp)
        result = self.landmarker.detect_for_video(image, self.last_timestamp)
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        face = pending_face.result() if pending_face is not None else None
        return Image.fromarray(rgb), hand, face

    def close(self):
        self.capture.release()
        self.worker.shutdown(wait=True)
        try:
            self.set_face_tracking(False)
        finally:
            self.landmarker.close()


def draw_connections(overlay, landmarks, connections, view_box, color, width=1):
    x, y, w, h = view_box
    points = [(x + lm.x * (w - 1), y + lm.y * (h - 1)) for lm in landmarks]
    for connection in connections:
        overlay.line((points[connection.start], points[connection.end]), fill=color, width=width)
    return points


def face_status(result):
    if not result.face_landmarks:
        return "Face: searching"
    scores = {
        entry.category_name: entry.score
        for entry in (result.face_blendshapes[0] if result.face_blendshapes else ())
    }
    details = [f"Face: {len(result.face_landmarks[0])} points"]
    if min(scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0)) >= 0.55:
        details.append("Blink")
    if (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2 >= 0.55:
        details.append("Smile")
    return "  ·  ".join(details)


def run_window(camera_index):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import ImageTk

    root = tk.Tk()
    root.title("Air Sketch")
    root.configure(bg="#0d1322")
    root.resizable(False, False)

    drawing = Drawing()
    camera = None
    active_camera_index = camera_index
    camera_choice = tk.StringVar(value=str(camera_index))
    gesture_choice = tk.StringVar(value=drawing.gesture)
    show_face = tk.BooleanVar(value=True)
    mouse_down = False
    preview = None
    job = None
    status = tk.StringVar(value="Mouse mode · click and drag to draw.")

    header = tk.Frame(root, bg="#0d1322")
    header.pack(fill="x", padx=18, pady=(14, 10))
    tk.Label(header, text="Air Sketch", fg="white", bg="#0d1322",
             font=("TkDefaultFont", 21, "bold")).pack(side="left")
    tk.Label(header, textvariable=status, fg="#cbdaee", bg="#0d1322",
             font=("TkDefaultFont", 12)).pack(side="right")
    canvas = tk.Canvas(root, width=SIZE[0], height=SIZE[1],
                       bg=PAPER, highlightthickness=0)
    canvas.pack(padx=18)
    image_item = canvas.create_image(0, 0, anchor="nw")

    def render(background=None, cursor=None):
        nonlocal preview
        image = drawing.composite(background)
        if cursor is not None:
            x, y = cursor
            overlay = ImageDraw.Draw(image)
            color = drawing.color if drawing.pen_down else "white"
            overlay.ellipse((x - 9, y - 9, x + 9, y + 9), outline=color, width=2)
        if preview is None:
            preview = ImageTk.PhotoImage(image, master=root)
            canvas.itemconfigure(image_item, image=preview)
        else:
            preview.paste(image)

    def stop_camera():
        nonlocal camera, job
        if job is not None:
            root.after_cancel(job)
            job = None
        if camera is not None:
            camera.close()
            camera = None
        drawing.track(None, SIZE, (0, 0, *SIZE))
        camera_button.configure(text="Start camera")
        status.set("Mouse mode · click and drag to draw.")

    def update_camera():
        nonlocal job
        job = None
        if camera is None:
            return
        started = monotonic_ns()
        try:
            source, hand, face = camera.read()
        except (RuntimeError, OSError, ValueError) as error:
            stop_camera()
            render()
            messagebox.showerror("Camera error", str(error))
            return
        if source is None:
            drawing.track(None, SIZE, (0, 0, *SIZE))
            status.set(f"Camera {active_camera_index} · waiting for a frame.")
            render()
            job = root.after(100, update_camera)
            return

        background = Image.new("RGBA", SIZE, PAPER)
        video = source if source.width == SIZE[0] or source.height == SIZE[1] else ImageOps.contain(source, SIZE)
        x = (SIZE[0] - video.width) // 2
        y = (SIZE[1] - video.height) // 2
        background.paste(video, (x, y))
        view_box = (x, y, *video.size)
        overlay = ImageDraw.Draw(background)
        if face is not None:
            for landmarks in face.face_landmarks:
                draw_connections(overlay, landmarks, camera.face_connections, view_box, "#ff8eab")
            overlay.rectangle((10, 9, 315, 35), fill=PAPER)
            overlay.text((18, 15), face_status(face), fill="white")
        cursor = drawing.track(hand, source.size, view_box)
        if hand is None:
            gesture_status = "Show one hand, palm facing the camera."
        else:
            points = draw_connections(overlay, hand, camera.connections, view_box, "#6ae1d8", width=2)
            for px, py in points:
                overlay.ellipse((px - 2, py - 2, px + 2, py + 2), fill="white")
            if drawing.gesture == "Point":
                gesture_status = "Drawing · extend your middle finger to lift." if drawing.pen_down else "Pen up · point with your index to draw."
            else:
                gesture_status = "Drawing · release to lift." if drawing.pen_down else "Pen up · pinch to draw."
        status.set(f"Camera {active_camera_index} · {gesture_status}")
        render(background, cursor)
        elapsed_ms = (monotonic_ns() - started) // 1_000_000
        job = root.after(max(1, 33 - elapsed_ms), update_camera)

    def toggle_face():
        if camera is None:
            return
        try:
            camera.set_face_tracking(show_face.get())
        except (RuntimeError, OSError, ValueError) as error:
            show_face.set(False)
            messagebox.showerror("Face tracking unavailable", str(error))

    def start_camera(index):
        nonlocal camera, mouse_down, active_camera_index
        camera = HandCamera(index)
        active_camera_index = index
        mouse_down = False
        drawing.move(None, False)
        camera_button.configure(text="Stop camera")
        toggle_face()
        update_camera()

    def toggle_camera():
        if camera is not None:
            stop_camera()
            render()
            return
        try:
            start_camera(int(camera_choice.get()))
        except (RuntimeError, OSError, ValueError) as error:
            messagebox.showerror("Camera unavailable", str(error))

    def switch_camera(_event):
        index = int(camera_choice.get())
        if camera is None or index == active_camera_index:
            return
        previous = active_camera_index
        stop_camera()
        try:
            start_camera(index)
        except (RuntimeError, OSError, ValueError) as error:
            camera_choice.set(str(previous))
            try:
                start_camera(previous)
            except (RuntimeError, OSError, ValueError):
                render()
            messagebox.showerror("Could not switch camera", f"Camera {index}. {error}")

    def mouse_press(event):
        nonlocal mouse_down
        if camera is None:
            mouse_down = True
            mouse_move(event)

    def mouse_move(event):
        if camera is None and mouse_down:
            drawing.move((event.x, event.y), True)
            render()

    def mouse_release(_event):
        nonlocal mouse_down
        if camera is None:
            mouse_down = False
            drawing.move(None, False)

    def clear(_event=None):
        drawing.clear()
        if camera is None:
            render()

    def save(_event=None):
        filename = filedialog.asksaveasfilename(
            title="Save sketch", defaultextension=".png",
            initialfile=f"air-sketch-{datetime.now():%Y%m%d-%H%M%S}.png",
            filetypes=[("PNG image", "*.png")],
        )
        if filename:
            try:
                drawing.save(filename)
            except OSError as error:
                messagebox.showerror("Could not save sketch", str(error))
            else:
                status.set(f"Saved {Path(filename).name}")

    def quit_app(_event=None):
        stop_camera()
        root.destroy()

    toolbar = tk.Frame(root, bg="#0d1322")
    toolbar.pack(fill="x", padx=18, pady=12)
    camera_button = tk.Button(toolbar, text="Start camera", command=toggle_camera)
    camera_button.pack(side="left")
    tk.Label(toolbar, text="Camera", fg="#cbdaee", bg="#0d1322").pack(side="left", padx=(9, 4))
    camera_ids = sorted({0, 1, 2, 3, 4, camera_index})
    selector = ttk.Combobox(toolbar, textvariable=camera_choice, values=camera_ids,
                            state="readonly", width=3)
    selector.pack(side="left", padx=(0, 9))
    selector.bind("<<ComboboxSelected>>", switch_camera)
    for i, color in enumerate(COLORS, 1):
        tk.Button(toolbar, text=str(i), highlightbackground=color,
                  command=lambda ink=color: setattr(drawing, "color", ink)).pack(side="left")
        root.bind(str(i), lambda _event, ink=color: setattr(drawing, "color", ink))
    ttk.Checkbutton(toolbar, text="Face tracking", variable=show_face,
                    command=toggle_face).pack(side="left", padx=8)
    tk.Label(toolbar, text="Draw with", fg="#cbdaee", bg="#0d1322").pack(side="left")
    gesture_selector = ttk.Combobox(toolbar, textvariable=gesture_choice,
                                    values=("Point", "Pinch"), state="readonly", width=6)
    gesture_selector.pack(side="left", padx=(4, 0))
    gesture_selector.bind("<<ComboboxSelected>>", lambda _event: drawing.set_gesture(gesture_choice.get()))
    tk.Button(toolbar, text="Save PNG", command=save).pack(side="right")
    tk.Button(toolbar, text="Clear", command=clear).pack(side="right", padx=5)

    canvas.bind("<ButtonPress-1>", mouse_press)
    canvas.bind("<B1-Motion>", mouse_move)
    canvas.bind("<ButtonRelease-1>", mouse_release)
    canvas.bind("<Leave>", mouse_release)
    root.bind("c", clear)
    root.bind("s", save)
    root.bind("<Escape>", quit_app)
    root.protocol("WM_DELETE_WINDOW", quit_app)
    render()
    root.mainloop()


def run_demo(path):
    """Exercise the landmark-to-ink pipeline with synthetic pointing gestures."""
    drawing = Drawing()
    strokes = [
        [(170, 150), (170, 330), (278, 330)],
        [(314, 330), (370, 150), (426, 330)],
        [(335, 265), (405, 265)],
        [(472, 330), (472, 150), (536, 150), (566, 176), (566, 214), (532, 236),
         (472, 236), (540, 236), (574, 260), (574, 304), (544, 330), (472, 330)],
        [(628, 150), (742, 150), (660, 330)],
    ]

    def hand_at(x, y, pointing):
        hand = [SimpleNamespace(x=x / SIZE[0], y=y / SIZE[1], z=0.0) for _ in range(21)]
        for lm, offset in zip(hand[INDEX_MCP:INDEX_TIP + 1], (45, 30, 15, 0)):
            lm.y = (y + offset) / SIZE[1]
        middle_offsets = ((45, 0), (32, 0), (32, -10), (40, -14)) if pointing else (
            (45, 0), (30, 0), (15, 0), (0, 0)
        )
        for lm, (dy, dz) in zip(hand[MIDDLE_MCP:MIDDLE_MCP + 4], middle_offsets):
            lm.x = (x + 16) / SIZE[0]
            lm.y = (y + dy) / SIZE[1]
            lm.z = dz / SIZE[0]
        return hand

    for stroke, color in zip(strokes, (COLORS[0], COLORS[1], COLORS[1], COLORS[2], COLORS[3])):
        drawing.color = color
        for x, y in stroke:
            drawing.track(hand_at(x, y, True), SIZE, (0, 0, *SIZE))
        drawing.track(hand_at(*stroke[-1], False), SIZE, (0, 0, *SIZE))
    drawing.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--download-model", action="store_true", help="download the hand and face models")
    commands.add_argument("--demo", type=Path, metavar="PNG")
    parser.add_argument("--camera", type=int, default=0, metavar="INDEX")
    args = parser.parse_args()

    try:
        if args.download_model:
            for path, url in ((MODEL, MODEL_URL), (FACE_MODEL, FACE_MODEL_URL)):
                download_model(path, url)
                print(f"Model ready at {path}")
        elif args.demo is not None:
            run_demo(args.demo)
            print(f"Demo saved to {args.demo}")
        else:
            run_window(args.camera)
    except (OSError, ImportError) as error:
        parser.exit(1, f"Air Sketch: {error}\n")


if __name__ == "__main__":
    main()
