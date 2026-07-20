import queue
import threading

import cv2


def main(argc: int, *argv: str) -> int:
    camera_index = int(argv[1]) if argc > 1 else 0

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open webcam at index {camera_index}")
        return 1

    window_name = "Webcam - Threaded NL Means Every 4th Frame"

    stop_event = threading.Event()
    frame_queue: queue.Queue = queue.Queue(maxsize=1)

    def put_latest(frame) -> None:
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass
        frame_queue.put_nowait(frame)

    def capture_and_denoise() -> None:
        frame_index = 0

        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                print("Could not read frame from webcam")
                stop_event.set()
                break

            if frame_index % 4 == 0:
                frame = cv2.fastNlMeansDenoisingColored(
                    frame,
                    None,
                    h=10,
                    hColor=10,
                    templateWindowSize=7,
                    searchWindowSize=21,
                )
                pass

            put_latest(frame)
            frame_index += 1

    def render_window() -> None:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while not stop_event.is_set():
            try:
                frame = frame_queue.get(timeout=0.05)
            except queue.Empty:
                frame = None

            if frame is not None:
                cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # q or Esc
                stop_event.set()
                break

    worker = threading.Thread(target=capture_and_denoise, daemon=True)
    worker.start()

    try:
        render_window()
    finally:
        stop_event.set()
        worker.join(timeout=1.0)
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    argv = __import__("sys").argv
    exit(main(len(argv), *argv))
