import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# =========================
# Parameters (tune as needed)
# =========================
SMOOTH_N        = 7          # moving average for S_yaw, S_pitch
YAW_THRESH      = 0.12       # threshold for LEFT/RIGHT (0..1 scale)
PITCH_THRESH    = 0.10       # threshold for UP/DOWN (0..1 scale)
HYSTERESIS      = 0.02
CENTER_BAND_X   = 0.18       # central band width (fraction of face width, half-side)
CENTER_BAND_Y   = 0.18       # central band height (fraction of face height, half-side)
DRAW_TESSELLATION = True     # draw grey wireframe
POINT_SIZE      = 1
POINT_THICK     = -1

# Colors: BGR
COL_UP     = (255,  0,  0)   # blue
COL_DOWN   = (  0,255,  0)   # green
COL_LEFT   = (  0,  0,255)   # red
COL_RIGHT  = (  0,255,255)   # yellow
COL_CENTER = (255,255,255)   # white
COL_GRID   = (160,160,160)
COL_TEXT   = (255,255,0)

def put_text(img, text, org, scale=0.8, color=(255,255,255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

class Smoother:
    def __init__(self, n=5):
        self.qx = deque(maxlen=n)
        self.qy = deque(maxlen=n)
    def push(self, sx, sy):
        self.qx.append(sx); self.qy.append(sy)
    def get(self):
        if not self.qx:
            return 0.0, 0.0
        return float(np.mean(self.qx)), float(np.mean(self.qy))

def main():
    mp_face_mesh = mp.solutions.face_mesh
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    smoother = Smoother(SMOOTH_N)
    last_label = "CENTER"

    # Offsets captured on 'C'
    yaw_off = 0.0
    pitch_off = 0.0

    # For optional wireframe
    tess_conn = mp_face_mesh.FACEMESH_TESSELATION

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            label = "CENTER"
            S_yaw = 0.0
            S_pitch = 0.0

            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                pts_xy = np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float32)

                # Face ROI and center
                x_min = int(max(0, np.min(pts_xy[:,0])))
                x_max = int(min(w-1, np.max(pts_xy[:,0])))
                y_min = int(max(0, np.min(pts_xy[:,1])))
                y_max = int(min(h-1, np.max(pts_xy[:,1])))

                cx = 0.5 * (x_min + x_max)
                cy = 0.5 * (y_min + y_max)
                fw = max(1.0, x_max - x_min)
                fh = max(1.0, y_max - y_min)

                # Central band sizes
                bx = CENTER_BAND_X * fw
                by = CENTER_BAND_Y * fh

                # Count per region and paint per-point color
                N_L=N_R=N_U=N_D=N_C=0
                colors = []

                for (x,y) in pts_xy:
                    dx = x - cx
                    dy = y - cy

                    # Inside the central rectangle?
                    if abs(dx) <= bx and abs(dy) <= by:
                        region = "CENTER"; N_C += 1; colors.append(COL_CENTER)
                    else:
                        # Choose primary axis by larger normalized displacement
                        nx = abs(dx) / fw
                        ny = abs(dy) / fh
                        if nx >= ny:
                            if dx < 0:
                                region = "LEFT"; N_L += 1; colors.append(COL_LEFT)
                            else:
                                region = "RIGHT"; N_R += 1; colors.append(COL_RIGHT)
                        else:
                            if dy < 0:
                                region = "UP"; N_U += 1; colors.append(COL_UP)
                            else:
                                region = "DOWN"; N_D += 1; colors.append(COL_DOWN)

                # Draw optional grey wireframe first (under the colored dots)
                if DRAW_TESSELLATION:
                    mp_draw.draw_landmarks(
                        frame, res.multi_face_landmarks[0], tess_conn,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                    )

                # Draw colored points
                for (x,y), c in zip(pts_xy.astype(int), colors):
                    cv2.circle(frame, (int(x),int(y)), POINT_SIZE, c, POINT_THICK, lineType=cv2.LINE_AA)

                # Grid overlay
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), COL_GRID, 1)
                cv2.line(frame, (int(cx), y_min), (int(cx), y_max), COL_GRID, 1)
                cv2.line(frame, (x_min, int(cy)), (x_max, int(cy)), COL_GRID, 1)
                cv2.rectangle(frame,
                              (int(cx-bx), int(cy-by)),
                              (int(cx+bx), int(cy+by)),
                              (200,200,200), 1)

                # Compute normalized asymmetry scores (exclude center for direction)
                lr_total = max(1, (N_L + N_R))
                ud_total = max(1, (N_U + N_D))
                S_yaw_raw   = (N_R - N_L) / lr_total
                S_pitch_raw = (N_U - N_D) / ud_total   # up positive

                # Calibrated + smoothed
                S_yaw   = S_yaw_raw   - yaw_off
                S_pitch = S_pitch_raw - pitch_off
                smoother.push(S_yaw, S_pitch)
                S_yaw_s, S_pitch_s = smoother.get()

                # Decision with hysteresis
                yaw_thr_pos = YAW_THRESH + (HYSTERESIS if last_label == "RIGHT" else 0)
                yaw_thr_neg = -(YAW_THRESH + (HYSTERESIS if last_label == "LEFT"  else 0))
                pit_thr_pos = PITCH_THRESH + (HYSTERESIS if last_label == "UP"    else 0)
                pit_thr_neg = -(PITCH_THRESH + (HYSTERESIS if last_label == "DOWN" else 0))

                if S_yaw_s >= yaw_thr_pos:
                    label = "RIGHT"
                elif S_yaw_s <= yaw_thr_neg:
                    label = "LEFT"
                elif S_pitch_s >= pit_thr_pos:
                    label = "UP"
                elif S_pitch_s <= pit_thr_neg:
                    label = "DOWN"
                else:
                    label = "CENTER"

                last_label = label

                # Debug text
                put_text(frame, f"S_yaw: {S_yaw:+.3f}",   (10, 28), 0.7, COL_TEXT)
                put_text(frame, f"S_pitch: {S_pitch:+.3f}", (10, 52), 0.7, COL_TEXT)
                put_text(frame, f"L:{N_L} R:{N_R} U:{N_U} D:{N_D} C:{N_C}", (10, 76), 0.6, (220,220,220), 1)

            # Big label
            put_text(frame, label, (10, h - 20), 1.2, (0,255,255), 3)
            put_text(frame, "C: calibrate center   Q: quit", (w-360, 24), 0.55, (200,200,200), 1)

            cv2.imshow("Colored FaceMesh Direction (OpenCV + MediaPipe)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('c'):
                yaw_off, pitch_off = smoother.get()
                print(f"[Calibrated] yaw_offset={yaw_off:+.3f}, pitch_offset={pitch_off:+.3f}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
