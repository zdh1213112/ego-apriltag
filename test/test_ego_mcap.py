"""Regression tests for EGOViewer and standalone Taccap MCAP recordings."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_ego_apriltag import parse_args
from track_ego_apriltag import STREAMS, load_recording, matched_frame_indices, read_matched_frames


@unittest.skipUnless(find_spec("mcap_protobuf"), "MCAP input requires mcap-protobuf-support")
class McapTests(unittest.TestCase):
    @staticmethod
    def video_message_type():
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, timestamp_pb2

        # Use the same fields as the recorder without requiring generated Foxglove bindings.
        descriptor = descriptor_pb2.FileDescriptorProto(
            name="video.proto", package="foxglove", syntax="proto3",
            dependency=["google/protobuf/timestamp.proto"])
        fields = descriptor.message_type.add(name="CompressedVideo").field
        field = descriptor_pb2.FieldDescriptorProto
        fields.add(name="timestamp", number=1, type=field.TYPE_MESSAGE, type_name=".google.protobuf.Timestamp")
        fields.add(name="data", number=3, type=field.TYPE_BYTES)
        fields.add(name="format", number=4, type=field.TYPE_STRING)
        pool = descriptor_pool.DescriptorPool()
        pool.AddSerializedFile(timestamp_pb2.DESCRIPTOR.serialized_pb)
        return message_factory.GetMessageClass(pool.Add(descriptor).message_types_by_name["CompressedVideo"])

    @staticmethod
    def camera_message_type():
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

        descriptor = descriptor_pb2.FileDescriptorProto(
            name="camera.proto", package="foxglove", syntax="proto3")
        fields = descriptor.message_type.add(name="CameraCalibration").field
        field = descriptor_pb2.FieldDescriptorProto
        fields.add(name="width", number=3, type=field.TYPE_UINT32)
        fields.add(name="height", number=4, type=field.TYPE_UINT32)
        fields.add(name="distortion_model", number=5, type=field.TYPE_STRING)
        fields.add(name="D", number=6, type=field.TYPE_DOUBLE, label=field.LABEL_REPEATED)
        fields.add(name="K", number=7, type=field.TYPE_DOUBLE, label=field.LABEL_REPEATED)
        pool = descriptor_pool.DescriptorPool()
        return message_factory.GetMessageClass(pool.Add(descriptor).message_types_by_name["CameraCalibration"])

    @staticmethod
    def calibration(width, height):
        return {"cameras": [
            {"id": camera, "distortion_model": "KB", "image_width": width, "image_height": height,
             "intrinsics": {"fx": 16, "fy": 16, "cx": width / 2, "cy": height / 2},
             "distortion": {"k1": .07, "k2": 0, "k3": 0, "k4": 0},
             "extrinsics": {"rotation": np.eye(3).tolist(), "translation": [0, 0, 0]}}
            for camera in STREAMS]}

    def test_segmented_video_keeps_camera_mapping_acquisition_times_and_seek_order(self):
        from mcap_protobuf.writer import Writer

        video = self.video_message_type()

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            streams = {f"color_{stream}": {"fps": 30} for stream in STREAMS.values()}
            files = {"recording": "session.mcap", "calibration_camera": "calibration.yaml"}
            (root / "meta_session.json").write_text(json.dumps({"files": files, "streams": streams}))
            (root / files["calibration_camera"]).write_text(json.dumps(self.calibration(32, 32)))
            for index, color in enumerate(("black", "white"), 1):
                # Each part starts at a keyframe and ends in a non-picture SEI.
                packet = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=32x32:r=30",
                    "-frames:v", "1", "-c:v", "libx264", "-bf", "0", "-threads", "1", "-f", "h264", "-"])
                part = root / f"part{index:04d}"
                part.mkdir()
                with Writer(str(part / f"session_{part.name}.mcap")) as writer:
                    for offset, stream in enumerate(STREAMS.values()):
                        timestamp = 1_000_000 + index * 34_567 + offset
                        sei = b"EGO-4B0000000_RS,timestamp_us=" + str(timestamp).encode()
                        sei_nal = b"\x00\x00\x00\x01\x06\x05" + bytes([len(sei)]) + sei + b"\x80"
                        message = video(format="h264", data=packet + sei_nal)
                        message.timestamp.FromMicroseconds(timestamp)
                        writer.write_message(f"/camera/{stream}", message, log_time=1, publish_time=2)

            prepared, _, times = load_recording(root)
            self.addCleanup(prepared.cleanup)
            for offset, (camera, stream) in enumerate(STREAMS.items()):
                np.testing.assert_array_equal(times[camera], [1_034_567 + offset, 1_069_134 + offset])
                capture = cv2.VideoCapture(prepared["files"][f"video_{stream}"])
                try:
                    self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 2)
                    for index, expected in ((1, 255), (0, 0)):
                        self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, index))
                        ok, image = capture.read()
                        self.assertTrue(ok)
                        self.assertAlmostEqual(float(image.mean()), expected, delta=3)
                finally:
                    capture.release()

    def test_standalone_taccap_uses_attached_calibration_and_matches_frames_after_a_drop(self):
        from mcap.writer import Writer
        from mcap_protobuf.schema import register_schema

        video = self.video_message_type()
        packet = subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=48x32:r=60",
            "-frames:v", "1", "-c:v", "libx264", "-bf", "0", "-threads", "1", "-f", "h264", "-"])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "episode.mcap"
            with path.open("wb") as stream:
                writer = Writer(stream)
                writer.start()
                schema = register_schema(writer, video)
                channels = {camera: writer.register_channel(
                    f"/camera/ego/{camera.replace('_', '')}/h264", "protobuf", schema,
                    {"calibration_id": camera, "fps": "60"}) for camera in reversed(STREAMS)}
                writer.add_attachment(0, 0, "calib_result_cam.yaml", "application/yaml",
                                      json.dumps(self.calibration(48, 32)).encode())
                for index in range(3):
                    for offset, camera in enumerate(STREAMS):
                        if camera == "cam_1" and index == 1:
                            continue
                        timestamp = 1_000_000 + index * 16_667 + offset
                        frame = video(format="h264", data=packet)
                        frame.timestamp.FromMicroseconds(timestamp)
                        writer.add_message(channels[camera], timestamp * 1000, frame.SerializeToString(),
                                           timestamp * 1000)
                writer.finish()

            args = parse_args([str(path), "--family", "tag36h11", "--tagsize", ".02",
                               "--tag-ids", "0", "1", "--recovery", "off"])
            self.assertEqual(args.output.name, "episode_20mm_ref0")
            metadata, cameras, times = load_recording(path)
            self.addCleanup(metadata.cleanup)
            self.assertEqual(set(cameras), set(STREAMS))
            self.assertEqual((cameras["cam_1"].width, cameras["cam_1"].height), (48, 32))
            self.assertEqual(cameras["cam_1"].K[0, 2], 24)
            self.assertEqual(cameras["cam_1"].D[0], .07)
            np.testing.assert_array_equal(times["cam_1"], [1_000_001, 1_033_335])
            indices = matched_frame_indices(times["cam_0"], times["cam_1"], 1000)
            np.testing.assert_array_equal(indices, [0, -1, 1])
            capture = cv2.VideoCapture(metadata["files"]["video_right"])
            try:
                first, missing, last = read_matched_frames(capture, indices, "cam_1")
            finally:
                capture.release()
            self.assertIsNone(missing)
            self.assertEqual(first.shape[:2], (32, 48))
            self.assertEqual(last.shape[:2], (32, 48))

    def test_named_head_topics_use_video_intrinsics_and_attached_rig_extrinsics(self):
        from mcap.writer import Writer
        from mcap_protobuf.schema import register_schema

        video = self.video_message_type()
        camera_message = self.camera_message_type()
        packet = subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=48x32:r=60",
            "-frames:v", "1", "-c:v", "libx264", "-bf", "0", "-threads", "1", "-f", "h264", "-"])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "named-head.mcap"
            calibration = self.calibration(64, 32)
            with path.open("wb") as stream:
                writer = Writer(stream)
                writer.start()
                video_schema = register_schema(writer, video)
                camera_schema = register_schema(writer, camera_message)
                for index, position in enumerate(("front_left", "front_right", "side_right", "side_left")):
                    camera = f"cam_{index}"
                    topic = f"/camera/head/{position}"
                    video_id = writer.register_channel(topic + "/video", "protobuf", video_schema,
                        {"nominal_fps": "60", "width": "48", "height": "32", "device_id": "head-unit"})
                    camera_id = writer.register_channel(topic + "/calibration", "protobuf", camera_schema)
                    calibration["cameras"][index]["extrinsics"]["translation"] = [-40 * index, 0, 0]
                    data = camera_message(width=48, height=32, distortion_model="kannala_brandt",
                                          K=[16, 0, 24 + index, 0, 16, 16, 0, 0, 1],
                                          D=[.08, -.01, 0, 0])
                    writer.add_message(camera_id, 0, data.SerializeToString(), 0)
                    frame = video(format="h264", data=packet)
                    frame.timestamp.FromMicroseconds(1_000_000 + index)
                    writer.add_message(video_id, 1, frame.SerializeToString(), 1)
                writer.add_attachment(0, 0, "calib_result_cam.yaml", "application/yaml",
                                      json.dumps(calibration).encode())
                writer.add_metadata("xhe.devices", {"devices": json.dumps([
                    {"device_id": "auxiliary", "serial_number": "other"},
                    {"device_id": "head-unit", "serial_number": "head-serial"}])})
                writer.finish()

            metadata, cameras, times = load_recording(path)
            self.assertEqual(metadata["device"]["serial_number"], "head-serial")
            self.addCleanup(metadata.cleanup)
            for index, (camera, stream) in enumerate(STREAMS.items()):
                view = cameras[camera]
                self.assertEqual((view.width, view.height), (48, 32))
                self.assertEqual(view.K[0, 2], 24 + index)
                np.testing.assert_allclose(view.D, [.08, -.01, 0, 0])
                np.testing.assert_allclose(view.t, [-.04 * index, 0, 0])
                np.testing.assert_array_equal(times[camera], [1_000_000 + index])
                self.assertTrue(Path(metadata["files"][f"video_{stream}"]).is_file())
