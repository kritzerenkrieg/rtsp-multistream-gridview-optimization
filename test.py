# stream multiple "rtsp://inovasi123:inovasi123@192.168.1.XXX/stream1"
# into a single stream showing grid and camera ip on each stream
# the camera ip are 105-110

import os
# Point cv2's bundled Qt to system fonts to suppress font directory warnings
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import numpy as np
import threading

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst

Gst.init(None)

# Camera configuration
CAMERA_IPS = [f"192.168.1.{i}" for i in range(105, 111)]
RTSP_URLS = [f"rtsp://inovasi123:inovasi123@{ip}/stream1" for ip in CAMERA_IPS]

# Grid layout: 6 cameras in a 3-column x 2-row grid
GRID_COLS = 3
GRID_ROWS = 2
CELL_WIDTH = 640
CELL_HEIGHT = 480
TARGET_FPS = 15


def _best_h264_decoder() -> str:
    """Return the best available H264 decoder element name."""
    registry = Gst.Registry.get()
    for element in ("nvh264dec", "vaapih264dec", "vaapidecodebin", "avdec_h264"):
        if registry.find_plugin(element) or registry.lookup_feature(element):
            return element
    return "avdec_h264"  # always available as fallback


_H264_DECODER = _best_h264_decoder()
print(f"Using H264 decoder: {_H264_DECODER}")


def make_pipeline_str(url: str, width: int, height: int) -> str:
    # Correct order: rtspsrc -> depay -> parse -> decode -> convert/scale -> appsink
    decode_part = (
        f"rtph264depay ! h264parse ! {_H264_DECODER} ! "
        if _H264_DECODER != "vaapidecodebin"
        else "rtph264depay ! h264parse ! vaapidecodebin ! "
    )
    return (
        f"rtspsrc location={url} latency=100 protocols=tcp ! "
        + decode_part +
        f"videoconvert ! videoscale ! "
        f"videorate ! "
        f"video/x-raw,format=BGR,width={width},height={height},framerate={TARGET_FPS}/1 ! "
        f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
    )


class CameraStream:
    def __init__(self, url: str, ip: str):
        self.url = url
        self.ip = ip
        self.frame: np.ndarray | None = None
        self.lock = threading.Lock()
        self.pipeline = None

    # GStreamer calls this from its own thread whenever a new frame is ready
    def _on_new_sample(self, sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        caps = sample.get_caps().get_structure(0)
        w = caps.get_int("width").value
        h = caps.get_int("height").value
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if ok:
            arr = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((h, w, 3)).copy()
            buf.unmap(mapinfo)
            with self.lock:
                self.frame = arr
        return Gst.FlowReturn.OK

    def start(self):
        pipe_str = make_pipeline_str(self.url, CELL_WIDTH, CELL_HEIGHT)
        self.pipeline = Gst.parse_launch(pipe_str)
        sink = self.pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_new_sample)
        self.pipeline.set_state(Gst.State.PLAYING)

    def get_frame(self) -> np.ndarray | None:
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)


def build_grid(streams, cell_w, cell_h, cols, rows):
    cells = []
    for s in streams:
        frame = s.get_frame()
        if frame is not None:
            cell = frame  # already scaled to CELL_WIDTH x CELL_HEIGHT by the pipeline
        else:
            cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            cv2.putText(cell, "No Signal", (cell_w // 4, cell_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)

        # Camera IP overlay
        label = s.ip
        cv2.rectangle(cell, (5, 5), (len(label) * 14 + 10, 38), (0, 0, 0), -1)
        cv2.putText(cell, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cells.append(cell)

    while len(cells) < cols * rows:
        cells.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))

    rows_img = [np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)]
    return np.vstack(rows_img)


def main():
    streams = [CameraStream(url, ip) for url, ip in zip(RTSP_URLS, CAMERA_IPS)]

    print("Starting GStreamer pipelines...")
    for s in streams:
        s.start()
        print(f"  Pipeline started: {s.url}")

    print("Displaying grid — press 'q' to quit.")
    while True:
        grid = build_grid(streams, CELL_WIDTH, CELL_HEIGHT, GRID_COLS, GRID_ROWS)
        cv2.imshow("RTSP Grid Viewer", grid)
        if cv2.waitKey(1000 // TARGET_FPS) & 0xFF == ord('q'):
            break

    print("Stopping pipelines...")
    for s in streams:
        s.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
