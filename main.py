import cv2
import mediapipe as mp
import time
import threading
from directkeys import right_pressed, left_pressed, PressKey, ReleaseKey

# -------- CONFIG --------
CAM_SRC = 0
CAM_WIDTH, CAM_HEIGHT = 320, 240   # lower -> faster
MAX_HANDS = 1
MODEL_COMPLEXITY = 0               # 0 = fastest, 2 = most accurate
MIN_DETECT_CONF = 0.5
MIN_TRACK_CONF = 0.5
# ------------------------

brake_key = left_pressed
accelerator_key = right_pressed

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
tipIds = [4, 8, 12, 16, 20]

class ThreadedCamera:
    """Simple thread that continuously reads frames from the camera."""
    def __init__(self, src=0, width=320, height=240):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.grabbed, self.frame = self.stream.read()
        self.lock = threading.Lock()
        self.stopped = False

    def start(self):
        t = threading.Thread(target=self.update, daemon=True)
        t.start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
            # tiny sleep reduces 100% CPU spin
            time.sleep(0.001)

    def read(self):
        with self.lock:
            if self.frame is None:
                return self.grabbed, None
            return self.grabbed, self.frame.copy()

    def stop(self):
        self.stopped = True
        try:
            self.stream.release()
        except:
            pass

def main():
    cam = ThreadedCamera(src=CAM_SRC, width=CAM_WIDTH, height=CAM_HEIGHT).start()
    time.sleep(0.05)  # let camera warm up

    current_keys = set()
    fps = 0.0
    last_time = time.time()

    hands_proc = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECT_CONF,
        min_tracking_confidence=MIN_TRACK_CONF
    )

    try:
        while True:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                time.sleep(0.01)
                continue

            # Optional: flip if your camera is mirrored, uncomment:
            # frame = cv2.flip(frame, 1)

            # convert and process
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands_proc.process(rgb)
            rgb.flags.writeable = True

            lmList = []
            if results.multi_hand_landmarks:
                # only use first detected hand (faster)
                hand_landmarks = results.multi_hand_landmarks[0]
                h, w, _ = frame.shape
                for idx, lm in enumerate(hand_landmarks.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append((idx, cx, cy))
                # Drawing is handy but slower; comment out to save cpu if needed:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # finger detection
            if lmList:
                fingers = []
                # thumb (horizontal compare)
                if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)
                # other fingers (vertical compare)
                for i in range(1, 5):
                    if lmList[tipIds[i]][2] < lmList[tipIds[i] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                total = fingers.count(1)

                # BRAKE (0 fingers)
                if total == 0:
                    # only press if not already pressed
                    if brake_key not in current_keys:
                        PressKey(brake_key)
                        current_keys.add(brake_key)
                    # ensure accelerator is released
                    if accelerator_key in current_keys:
                        ReleaseKey(accelerator_key)
                        current_keys.discard(accelerator_key)
                    cv2.rectangle(frame, (10, 200), (200, 240), (0, 255, 0), cv2.FILLED)
                    cv2.putText(frame, "BRAKE", (15, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                # GAS (5 fingers)
                elif total == 5:
                    if accelerator_key not in current_keys:
                        PressKey(accelerator_key)
                        current_keys.add(accelerator_key)
                    if brake_key in current_keys:
                        ReleaseKey(brake_key)
                        current_keys.discard(brake_key)
                    cv2.rectangle(frame, (10, 200), (200, 240), (0, 255, 0), cv2.FILLED)
                    cv2.putText(frame, "GAS", (15, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                # Any other finger state -> release keys
                else:
                    if current_keys:
                        for k in list(current_keys):
                            ReleaseKey(k)
                            current_keys.discard(k)

            else:
                # no hand detected -> release keys
                if current_keys:
                    for k in list(current_keys):
                        ReleaseKey(k)
                        current_keys.discard(k)

            # FPS calc & show
            now = time.time()
            dt = now - last_time if last_time else 1.0
            last_time = now
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps = 0.9 * fps + 0.1 * inst_fps
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Hand Control (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print("Error:", e)

    finally:
        # ensure all pressed keys are released
        for k in list(current_keys):
            try:
                ReleaseKey(k)
            except:
                pass
        hands_proc.close()
        cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
