"""LIVE_STREAM gestures: one-shot commands plus held-state heartbeats; local only."""
import argparse
import csv
import json
import sys
import time
import uuid
from collections import deque
from threading import Lock
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/gesture_recognizer/'
             'gesture_recognizer/float16/1/gesture_recognizer.task')
CONNECTIONS = ((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
               (15,16),(13,17),(0,17),(17,18),(18,19),(19,20))


class GestureSmoother:
    """Stability and confidence over the last window_ms of frames.

    A label is stable when >= 70% of the frames in the window carry it.
    Its confidence is the mean recognizer score of THOSE frames: stability is
    decided by the ratio, so non-matching frames must not lower the score too
    (that made a stable 0.9 gesture look like 0.63).
    """
    def __init__(self, window_ms=400):
        self.window_ms = window_ms
        self.items = deque(maxlen=128)
    def update(self, label, score, present, now):
        if self.items and now-self.items[-1][0] > 250:
            self.items.clear()
        self.items.append((now, label if present else None, score))
        while self.items and now-self.items[0][0] > self.window_ms:
            self.items.popleft()
        if not present or label is None or len(self.items)<3:
            return None, 0.0
        matches = [c for _, l, c in self.items if l == label]
        ratio = len(matches)/len(self.items)
        confidence = sum(matches)/len(matches)
        return (label, confidence) if ratio >= 0.70 else (None, confidence)


class ResultInbox:
    """Bounded callback-to-UI queue. Overflow invalidates dwell continuity."""
    def __init__(self, capacity=8):
        self.items = deque(maxlen=capacity)
        self.lock = Lock()
        self.overflow = False

    def put(self, item):
        with self.lock:
            if len(self.items) == self.items.maxlen:
                self.overflow = True
            self.items.append(item)

    def drain(self):
        with self.lock:
            items, overflow = list(self.items), self.overflow
            self.items.clear()
            self.overflow = False
        return items, overflow


class GestureGate:
    """Emit on stable gesture changes; suppress a held gesture indefinitely."""
    def __init__(self, hold_ms=300, release_ms=400, min_frames=3, max_gap_ms=250):
        self.hold_ms, self.release_ms = hold_ms, release_ms
        self.min_frames, self.max_gap_ms = min_frames, max_gap_ms
        self.last_emitted = None
        self.candidate = None
        self.since = None
        self.frames = 0
        self.absent_since = None
        self.last = None

    def clear_candidate(self):
        self.candidate, self.since, self.frames = None, None, 0

    def pause(self):
        self.absent_since = None
        self.last = None
        self.clear_candidate()

    def update(self, label, hand_present, now_ms):
        if self.last is not None and now_ms - self.last > self.max_gap_ms:
            self.clear_candidate()
            self.absent_since = None
        self.last = now_ms
        if not hand_present:
            self.clear_candidate()
            if self.absent_since is None:
                self.absent_since = now_ms
            if now_ms - self.absent_since >= self.release_ms:
                self.last_emitted = None
            return None
        self.absent_since = None
        if label is None or label == self.last_emitted:
            self.clear_candidate()
            return None
        if label != self.candidate:
            self.candidate, self.since, self.frames = label, now_ms, 1
        else:
            self.frames += 1
        dwell = now_ms - self.since
        if dwell >= self.hold_ms and self.frames >= self.min_frames:
            self.last_emitted = label
            self.absent_since = None
            self.clear_candidate()
            return dwell
        return None


class HeldGesturePublisher:
    """Stable hold state, 150 ms heartbeat; no repeated actuator commands."""
    def __init__(self, hold_ms=300, heartbeat_ms=150, min_frames=3, max_gap_ms=250):
        self.hold_ms, self.heartbeat_ms = hold_ms, heartbeat_ms
        self.min_frames, self.max_gap_ms = min_frames, max_gap_ms
        self.candidate = self.active = None
        self.since = self.last = self.emitted = None
        self.frames = 0

    def clear(self, now):
        had_active = self.active is not None
        self.candidate = self.active = self.since = self.last = self.emitted = None
        self.frames = 0
        return [dict(active=False, label=None, observed=now)] if had_active else []

    def update(self, label, now):
        states = []
        if self.last is not None and now - self.last > self.max_gap_ms:
            states.extend(self.clear(now))
        self.last = now
        if label is None or label != self.candidate:
            states.extend(self.clear(now))
            self.last = now
            if label is None:
                return states
            self.candidate, self.since, self.frames = label, now, 1
        else:
            self.frames += 1
        if now - self.since >= self.hold_ms and self.frames >= self.min_frames:
            self.active = label
            if self.emitted is None or now - self.emitted >= self.heartbeat_ms:
                self.emitted = now
                states.append(dict(active=True, label=label, observed=now))
        return states


def self_test():
    s = GestureSmoother()
    # 7 of 10 frames at 0.9 (70%): stable, confidence 0.9 (not 0.63).
    frames = ['Thumb_Up'] * 7 + [None] * 3
    for i, label in enumerate(frames):
        out = s.update(label, 0.9 if label else 0.0, True, i * 30)
    assert out[0] is None  # current frame has no label
    out = s.update('Thumb_Up', 0.9, True, 300)
    assert out[0] == 'Thumb_Up' and abs(out[1] - 0.9) < 1e-9
    s = GestureSmoother()
    for i in range(10):  # only 50% of frames agree: not stable
        out = s.update('Victory' if i % 2 else None, 0.95 if i % 2 else 0.0, True, i * 30)
    assert out[0] is None
    inbox = ResultInbox(2)
    for item in (1, 2, 3):
        inbox.put(item)
    assert inbox.drain() == ([2, 3], True)
    assert inbox.drain() == ([], False)
    g = GestureGate()
    assert g.update('Thumb_Up', True, 0) is None
    assert g.update('Thumb_Up', True, 150) is None
    assert g.update('Thumb_Up', True, 300) == 300
    for t in range(400, 1501, 100):
        assert g.update('Thumb_Up', True, t) is None
    for t in (1600, 1750):
        assert g.update('Thumb_Down', True, t) is None
    assert g.update('Thumb_Down', True, 1900) == 300
    for t in (2000, 2150):
        assert g.update('Thumb_Up', True, t) is None
    assert g.update('Thumb_Up', True, 2300) == 300
    # Unknown labels and brief hand loss must not repeat the last command.
    assert g.update(None, True, 2400) is None
    assert g.update(None, False, 2500) is None
    assert g.update('Thumb_Up', True, 2600) is None
    for t in range(2700, 3101, 100):
        assert g.update(None, False, t) is None
    assert g.last_emitted is None
    for t in (3200, 3350):
        assert g.update('Thumb_Up', True, t) is None
    assert g.update('Thumb_Up', True, 3500) == 300
    # A short transition to another gesture must not emit or reset the latch.
    assert g.update('Victory', True, 3600) is None
    assert g.update('Thumb_Up', True, 3700) is None
    assert g.last_emitted == 'Thumb_Up'
    g.pause()
    assert g.update('Thumb_Up', True, 3800) is None
    g = GestureGate()
    g.update('Thumb_Up', True, 0)
    g.update(None, True, 150)
    assert g.update('Thumb_Up', True, 300) is None
    assert g.update('Thumb_Up', True, 450) is None
    assert g.update('Thumb_Up', True, 600) == 300
    g = GestureGate()
    g.update('Thumb_Up', True, 0)
    assert g.update('Thumb_Up', True, 1000) is None
    g.pause()
    for t in range(1100, 1600, 100):
        g.update(None, True, t)
    assert g.last_emitted is None
    print('PASS: smoother confidence, inbox, direct changes, no repeat, brief/full release, unknown, flicker, gap, pause.')


def download_model(path):
    import urllib.request
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.download')
    print('Downloading official model:', MODEL_URL, flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, temp)
        if temp.stat().st_size < 1_000_000:
            raise RuntimeError('Downloaded model is unexpectedly small.')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--camera', type=int, default=None)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--download-model', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    model = ROOT / cfg['model_path']
    if args.download_model:
        download_model(model)
        return
    if not model.is_file():
        raise RuntimeError('Missing model. Run: python gesture.py --download-model')
    threshold = float(cfg['score_threshold'])
    if not 0 <= threshold <= 1 or cfg['hold_ms'] <= 0 or cfg['release_ms'] <= 0:
        raise ValueError('Invalid confidence/hold/release configuration.')
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    camera = cfg['camera_index'] if args.camera is None else args.camera
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open webcam. Close other camera apps or try --camera 1.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg['width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg['height'])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6]
    outdir = ROOT / cfg['results_dir'] / ('run_' + session)
    outdir.mkdir(parents=True, exist_ok=False)
    (outdir / 'config.json').write_text(json.dumps({**cfg, 'camera_index': camera, 'running_mode': 'LIVE_STREAM'}, indent=2), encoding='utf-8')
    fields = ['command_id', 'source', 'gesture', 'device_id', 'action', 'confidence',
              'capture_monotonic_ms', 'recognized_monotonic_ms', 'confirmed_monotonic_ms',
              'frame_to_callback_ms', 'stable_hold_ms', 'utc']
    inbox = ResultInbox()

    def on_result(result, output_image, timestamp_ms):
        # No GUI, disk writes, network or command decisions on this callback thread.
        received = time.monotonic_ns() / 1e6
        inbox.put((timestamp_ms, received, result, output_image.numpy_view().copy()))

    options = vision.GestureRecognizerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=on_result,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    gate = GestureGate(cfg['hold_ms'], cfg['release_ms'])
    held = HeldGesturePublisher(cfg['hold_ms'])
    smoother = GestureSmoother()
    state_count = 0

    def publish_states(states, confidence=0.0):
        nonlocal state_count
        for state in states:
            state_count += 1
            event = dict(event_kind='gesture_state', source='gesture', active=state['active'],
                         command_id=f'gesture-state-{session}-{state_count:06d}',
                         observed_monotonic_ms=state['observed'])
            if state['active']:
                mapping = cfg['commands'][state['label']]
                event.update(gesture=state['label'], device_id=mapping['device_id'],
                             action=mapping['action'], confidence=round(confidence, 4),
                             confirmed_monotonic_ms=state['observed'])
            print(json.dumps(event), flush=True)
    paused, count, prev_stamp = False, 0, -1
    cutoff_stamp = -1
    last_processed = -1
    latest = None
    raw, score, callback_ms = 'None', 0.0, 0.0
    last_command = 'No command yet'
    failures = 0
    print('Q/ESC: quit; P: pause. Recognized gestures go to main.py, which decides and sends.')
    print('Event log:', outdir / 'gesture_events.csv', flush=True)
    try:
        with (outdir / 'gesture_events.csv').open('w', newline='', encoding='utf-8') as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            log.flush()
            with vision.GestureRecognizer.create_from_options(options) as recognizer:
                while True:
                    ok, frame = cap.read()
                    captured = time.monotonic_ns() / 1e6
                    if not ok:
                        failures += 1
                        publish_states(held.clear(captured))
                        gate.pause()
                        if failures >= 10:
                            raise RuntimeError('Webcam stopped returning frames.')
                        continue
                    failures = 0
                    if cfg['mirror']:
                        frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    stamp = max(int(captured), prev_stamp + 1)
                    prev_stamp = stamp
                    recognizer.recognize_async(image, stamp)
                    completed, overflow = inbox.drain()
                    if overflow:
                        publish_states(held.clear(time.monotonic_ns() / 1e6))
                        gate.pause()
                    for result_stamp, recognized, result, result_rgb in completed:
                        if result_stamp <= last_processed:
                            continue
                        last_processed = result_stamp
                        age = time.monotonic_ns() / 1e6 - result_stamp
                        if age > cfg.get('max_result_age_ms', 500):
                            publish_states(held.clear(time.monotonic_ns() / 1e6))
                            gate.pause()
                            smoother.items.clear()
                            continue
                        latest = (result_stamp, result, result_rgb)
                        callback_ms = recognized - result_stamp
                        hand_present = bool(result.hand_landmarks)
                        raw, score = 'None', 0.0
                        if result.gestures and result.gestures[0]:
                            best = max(result.gestures[0], key=lambda c: c.score)
                            raw, score = best.category_name, float(best.score)
                        if paused or result_stamp <= cutoff_stamp:
                            continue
                        candidate = raw if raw in cfg['commands'] and score >= threshold else None
                        accepted, score = smoother.update(candidate, score, hand_present, result_stamp)
                        # Consume each callback only once; dwell follows input frame time.
                        dwell = gate.update(accepted, hand_present, result_stamp)
                        if dwell is not None:
                            count += 1
                            mapping = cfg['commands'][accepted]
                            event = dict(command_id=f'gesture-{session}-{count:04d}', source='gesture',
                                         gesture=accepted, device_id=mapping['device_id'], action=mapping['action'],
                                         confidence=round(score, 4), capture_monotonic_ms=result_stamp,
                                         recognized_monotonic_ms=round(recognized, 3),
                                         confirmed_monotonic_ms=round(time.monotonic_ns() / 1e6, 3),
                                         frame_to_callback_ms=round(callback_ms, 3), stable_hold_ms=round(dwell, 3),
                                         utc=datetime.now(timezone.utc).isoformat())
                            writer.writerow(event)
                            log.flush()
                            print(json.dumps(event), flush=True)
                            last_command = f'Device {mapping["device_id"]}: {mapping["action"]}'
                        publish_states(held.update(accepted if hand_present else None, result_stamp), score)
                    fresh = latest is not None and time.monotonic_ns() / 1e6 - latest[0] <= cfg.get('max_result_age_ms', 500)
                    if fresh:
                        # Draw landmarks on the exact frame returned by this callback.
                        frame = cv2.cvtColor(latest[2], cv2.COLOR_RGB2BGR)
                        hands = latest[1].hand_landmarks
                    else:
                        hands = []
                        raw, score = 'Waiting', 0.0
                        publish_states(held.clear(time.monotonic_ns() / 1e6))
                        gate.pause()
                    h, w = frame.shape[:2]
                    for hand in hands:
                        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
                        for a, b in CONNECTIONS:
                            cv2.line(frame, pts[a], pts[b], (0, 220, 0), 2)
                        for pt in pts:
                            cv2.circle(frame, pt, 3, (0, 0, 255), -1)
                    status = 'PAUSED' if paused else (f'HOLD ACTIVE: {held.active}' if held.active else 'READY')
                    panel = cv2.copyMakeBorder(frame, 0, 125, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
                    lines = [f'Gesture: {raw}  score: {score:.2f}  callback: {callback_ms:.1f} ms',
                             f'Status: {status}  | commands: {count}',
                             f'Last recognized: {last_command} (decision: main.py)', 'LIVE_STREAM | Q/ESC: quit | P: pause']
                    for i, line in enumerate(lines):
                        cv2.putText(panel, line, (10, h + 24 + 28*i), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55, (230, 230, 230), 1, cv2.LINE_AA)
                    cv2.imshow('Gesture Control - Stage 1', panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        break
                    if key == ord('p'):
                        paused = not paused
                        publish_states(held.clear(time.monotonic_ns() / 1e6))
                        gate.pause()
                        cutoff_stamp = int(time.monotonic_ns() / 1e6)
                    if cv2.getWindowProperty('Gesture Control - Stage 1', cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        publish_states(held.clear(time.monotonic_ns() / 1e6))
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
