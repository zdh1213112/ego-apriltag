"""Read four H.264 camera streams and their acquisition timestamps from MCAP."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import weakref

import cv2
import numpy as np
import yaml


HEAD_POSITIONS = {"left": "front_left", "right": "front_right",
                  "right_side": "side_right", "left_side": "side_left"}


class McapMetadata(dict):
    """Keep seekable video files available for the lifetime of the returned metadata."""

    def __init__(self, metadata):
        super().__init__(metadata, files=metadata["files"].copy())
        workspace = TemporaryDirectory(prefix="ego-mcap-")
        self.media_dir = Path(workspace.name)
        self.cleanup = weakref.finalize(self, workspace.cleanup)


def recording_parts(directory, filename):
    declared = directory / filename
    if declared.is_file():
        return [declared]
    # EGOViewer lists a logical filename even when all media is in partNNNN/.
    parts = sorted(directory.glob(f"part[0-9][0-9][0-9][0-9]/{declared.stem}_part*.mcap"))
    if not parts:
        raise ValueError(f"Cannot find {declared} or its partNNNN segments")
    for index, path in enumerate(parts, 1):
        part = f"part{index:04d}"
        if path != directory / part / f"{declared.stem}_{part}.mcap":
            raise ValueError(f"Missing or misnumbered MCAP segment {part} in {directory}")
    return parts


def mcap_reader(source):
    try:
        from mcap.reader import make_reader
        from mcap_protobuf.decoder import DecoderFactory
    except ImportError as error:
        raise ValueError("MCAP recording requires mcap and mcap-protobuf-support "
                         "in the Python environment running the tracker") from error

    return make_reader(source, decoder_factories=[DecoderFactory()])


def read_mcap_recording(directory, metadata, streams):
    topics = {f"/camera/{stream}": camera for camera, stream in streams.items()}
    parts = recording_parts(directory, metadata["files"]["recording"])
    return read_mcap_cameras(parts, metadata, streams, topics)


def inspect_standalone_mcap(path, streams):
    """Read the channel catalog and camera calibration from a Taccap recording."""
    legacy_topics = {f"/camera/ego/{camera.replace('_', '')}/h264": camera for camera in streams}
    head_topics = {f"/camera/head/{HEAD_POSITIONS[stream]}/video": camera
                   for camera, stream in streams.items()}
    metadata = {"files": {"recording": str(path)}, "streams": {}, "statistics": {}}
    with path.open("rb") as source:
        reader = mcap_reader(source)
        summary = reader.get_summary()
        if summary is None:
            raise ValueError(f"MCAP file has no summary with camera channels: {path}")
        named_head = any(channel.topic in head_topics for channel in summary.channels.values())
        topics = head_topics if named_head else legacy_topics
        channels = {}
        for channel in summary.channels.values():
            if channel.topic not in topics:
                continue
            camera = topics[channel.topic]
            if camera in channels or (not named_head and channel.metadata.get("calibration_id") != camera):
                raise ValueError(f"Invalid or ambiguous calibration mapping for {channel.topic} in {path}")
            channels[camera] = channel
        for camera, stream in streams.items():
            channel = channels.get(camera)
            if channel is None:
                raise ValueError(f"Missing head camera {camera} in {path}")
            fps_key = "nominal_fps" if named_head else "fps"
            try:
                fps = float(channel.metadata.get(fps_key, "nan"))
            except ValueError:
                fps = math.nan
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid frame rate on {channel.topic} in {path}")
            metadata["streams"][f"color_{stream}"] = {"fps": fps}
            if summary.statistics is not None:
                count = summary.statistics.channel_message_counts.get(channel.id)
                metadata["statistics"][f"video_{stream}_frame_count"] = count
        calibrations = [entry.data for entry in reader.iter_attachments() if entry.name == "calib_result_cam.yaml"]
        if len(calibrations) != 1:
            raise ValueError(f"Expected one calib_result_cam.yaml attachment in {path}")
        calibration = yaml.safe_load(calibrations[0])
        if named_head:
            apply_head_intrinsics(reader, calibration, channels)
            serial = head_device_serial(reader, channels)
            if serial:
                metadata["device"] = {"serial_number": serial}
    return calibration, metadata, topics


def head_device_serial(reader, channels):
    """Bind the optional device catalog to the head that supplied all four streams."""
    device_ids = {channel.metadata.get("device_id") for channel in channels.values()}
    if len(device_ids) != 1:
        return None
    device_id = device_ids.pop()
    if not device_id:
        return None
    serials = set()
    for entry in reader.iter_metadata():
        if entry.name != "xhe.devices":
            continue
        try:
            devices = json.loads(entry.metadata.get("devices", "[]"))
        except (TypeError, ValueError):
            continue
        if isinstance(devices, list):
            serials.update(d["serial_number"] for d in devices if isinstance(d, dict)
                           and d.get("device_id") == device_id and isinstance(d.get("serial_number"), str))
    return serials.pop() if len(serials) == 1 else None


def apply_head_intrinsics(reader, calibration, channels):
    """Use the calibration message for the video pixels and the YAML for rig extrinsics."""
    video_by_calibration = {channel.topic.removesuffix("/video") + "/calibration": camera
                            for camera, channel in channels.items()}
    rows = {row["id"]: row for row in calibration["cameras"]}
    seen = set()
    for schema, channel, _, message in reader.iter_decoded_messages(topics=video_by_calibration):
        camera = video_by_calibration[channel.topic]
        if camera not in rows:
            raise ValueError(f"Camera {camera} is missing from calib_result_cam.yaml")
        if camera in seen:
            raise ValueError(f"Expected a single calibration for {channel.topic}")
        if schema.name != "foxglove.CameraCalibration" or message.distortion_model != "kannala_brandt":
            raise ValueError(f"Expected KB fish-eye calibration on {channel.topic}")
        K, D = list(message.K), list(message.D)
        if (len(K) != 9 or len(D) != 4 or not all(map(math.isfinite, K + D))
                or K[0] <= 0 or K[4] <= 0 or [K[1], K[3], *K[6:]] != [0, 0, 0, 0, 1]):
            raise ValueError(f"Invalid KB intrinsics on {channel.topic}")
        video = channels[camera].metadata
        if (message.width <= 0 or message.height <= 0
                or video.get("width", str(message.width)) != str(message.width)
                or video.get("height", str(message.height)) != str(message.height)):
            raise ValueError(f"Video and calibration resolutions differ on {channel.topic}")
        rows[camera].update(distortion_model="KB", image_width=message.width, image_height=message.height,
                            intrinsics=dict(zip(("fx", "fy", "cx", "cy"), (K[0], K[4], K[2], K[5]))),
                            distortion={f"k{i}": value for i, value in enumerate(D, 1)})
        seen.add(camera)
    missing = channels.keys() - seen
    if missing:
        raise ValueError(f"Missing per-video KB calibration for {', '.join(sorted(missing))}")


def read_mcap_cameras(parts, metadata, streams, topics):
    times = {camera: [] for camera in streams}
    prepared = McapMetadata(metadata)
    try:
        with ExitStack() as stack:
            packets = {camera: stack.enter_context((prepared.media_dir / f"{camera}.h264").open("wb"))
                       for camera in streams}
            for part in parts:
                with part.open("rb") as source:
                    reader = mcap_reader(source)
                    for schema, channel, _, frame in reader.iter_decoded_messages(
                            topics=topics, log_time_order=False):
                        if (schema.name != "foxglove.CompressedVideo" or frame.format.lower() != "h264"
                                or not frame.HasField("timestamp") or not frame.data):
                            raise ValueError(f"Expected timestamped H.264 video on {channel.topic} in {part}")
                        camera = topics[channel.topic]
                        timestamp = frame.timestamp.ToMicroseconds()
                        if times[camera] and timestamp <= times[camera][-1]:
                            raise ValueError(f"Non-increasing frame timestamp on {channel.topic} in {part}")
                        times[camera].append(timestamp)
                        packets[camera].write(frame.data)

        for topic, camera in topics.items():
            stream = streams[camera]
            count = len(times[camera])
            expected = metadata.get("statistics", {}).get(f"video_{stream}_frame_count")
            if not count or (expected is not None and count != expected):
                raise ValueError(f"{topic}: read {count} frames, metadata reports {expected}")
            raw = prepared.media_dir / f"{camera}.h264"
            video = raw.with_suffix(".mp4")
            fps = metadata["streams"][f"color_{stream}"]["fps"]
            # The MP4 index enables frame-accurate OpenCV seeks during gap recovery.
            # Frame association always uses the original device timestamps above.
            # EGOViewer appends a timestamp SEI after each picture. FFmpeg can
            # otherwise index the final SEI by itself as one extra video frame.
            mux = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-r", str(fps), "-f", "h264",
                                  "-i", str(raw), "-c:v", "copy", "-bsf:v", "filter_units=remove_types=6",
                                  str(video)], stderr=subprocess.PIPE, text=True)
            if mux.returncode:
                raise ValueError(f"Cannot remux {topic}: {mux.stderr.strip()}")
            raw.unlink()
            capture = cv2.VideoCapture(str(video))
            try:
                if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
                    raise ValueError(f"Remuxed video does not match {count} timestamps for {topic}")
            finally:
                capture.release()
            prepared["files"][f"video_{stream}"] = str(video)
    except BaseException:
        prepared.cleanup()
        raise
    return prepared, {camera: np.asarray(values, dtype=np.int64) for camera, values in times.items()}
