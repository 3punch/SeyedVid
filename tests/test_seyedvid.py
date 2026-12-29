import argparse
import importlib.util
import subprocess
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("seyedvid", ROOT / "scripts" / "seyedvid.py")
seyedvid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seyedvid)


class DurationTests(unittest.TestCase):
    def test_long_duration_uses_wan_frame_alignment(self):
        self.assertEqual(seyedvid.seconds_to_frames(5), 81)
        self.assertEqual(seyedvid.seconds_to_frames(10), 161)
        with mock.patch.dict(
            "os.environ", {"SEYED_MIN_SECONDS": "1", "SEYED_MAX_SECONDS": "10"}
        ):
            value, note = seyedvid.clamp_seconds(12)
            self.assertEqual(value, 10)
            self.assertIsNotNone(note)

    def test_short_requests_are_raised_to_ten_minutes(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MIN_SECONDS": "600",
                "SEYED_MAX_SECONDS": "600",
                "SEYED_SECONDS": "",
                "SEYED_FRAMES": "",
            },
        ):
            value, note = seyedvid.clamp_seconds(3)
            self.assertEqual(value, 600)
            self.assertIsNotNone(note)
            cfg = seyedvid.settings_from_env()
            self.assertEqual(cfg["frames"], 9601)
            self.assertEqual(cfg["seconds"], 600)

    def test_short_frame_settings_are_raised_to_ten_minutes(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MIN_SECONDS": "600",
                "SEYED_MAX_SECONDS": "600",
                "SEYED_SECONDS": "",
                "SEYED_FRAMES": "49",
            },
        ):
            cfg = seyedvid.settings_from_env()
        self.assertEqual(cfg["frames"], 9601)
        self.assertEqual(cfg["seconds"], 600)
        self.assertIsNotNone(cfg["seconds_note"])

    def test_cli_frame_override_cannot_bypass_the_minimum(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MIN_SECONDS": "600",
                "SEYED_MAX_SECONDS": "600",
                "SEYED_SECONDS": "",
                "SEYED_FRAMES": "",
            },
        ):
            args = argparse.Namespace(
                prompt=None, seed=None, frames=49, steps=None, width=None,
                height=None, fps=None, decoder=None, seconds=None,
            )
            cfg = seyedvid._merge_generation_args(seyedvid.settings_from_env(), args)
        self.assertEqual(cfg["frames"], 9601)
        self.assertEqual(cfg["seconds"], 600)
        self.assertIsNotNone(cfg["seconds_note"])

    def test_frame_settings_respect_the_maximum(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MIN_SECONDS": "1",
                "SEYED_MAX_SECONDS": "10",
                "SEYED_SECONDS": "",
                "SEYED_FRAMES": "2881",
            },
        ):
            cfg = seyedvid.settings_from_env()
        self.assertEqual(cfg["frames"], 161)
        self.assertEqual(cfg["seconds"], 10)
        self.assertIsNotNone(cfg["seconds_note"])

    def test_benchmark_can_opt_out_of_long_minimum(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MIN_SECONDS": "1",
                "SEYED_MAX_SECONDS": "600",
                "SEYED_FRAMES": "49",
                "SEYED_SECONDS": "",
            },
        ):
            cfg = seyedvid.settings_from_env()
            self.assertEqual(cfg["frames"], 49)

    def test_chunks_are_valid_and_preserve_requested_frame_count(self):
        for frames in range(5, 1002, 4):
            chunks, trim = seyedvid.split_video_frames(frames)
            self.assertTrue(chunks)
            self.assertTrue(all(5 <= chunk <= 81 for chunk in chunks))
            self.assertTrue(all((chunk - 1) % 4 == 0 for chunk in chunks))
            self.assertEqual(sum(chunks) - trim, frames)
        self.assertEqual(seyedvid.split_video_frames(161), ([81, 81], 1))
        self.assertEqual(seyedvid.split_video_frames(129), ([65, 65], 1))

    def test_minutes_and_ten_minute_requests(self):
        self.assertEqual(seyedvid._parse_seconds("3 minutes"), 180)
        self.assertEqual(seyedvid._parse_seconds("۳ دقیقه"), 180)
        self.assertEqual(seyedvid._parse_seconds("2 min"), 120)
        self.assertEqual(seyedvid._parse_seconds("10 minutes"), 600)
        with mock.patch.dict(
            "os.environ", {"SEYED_MIN_SECONDS": "600", "SEYED_MAX_SECONDS": "600"}
        ):
            value, note = seyedvid.clamp_seconds(180)
            self.assertEqual(value, 600)
            self.assertIsNotNone(note)
            self.assertEqual(seyedvid.clamp_seconds(600), (600.0, None))
            frames = seyedvid.seconds_to_frames(600)
            self.assertEqual(frames, 9601)
            chunks, trim = seyedvid.split_video_frames(frames)
            self.assertEqual(len(chunks), 120)
            self.assertTrue(all(chunk <= 81 for chunk in chunks))
            self.assertEqual(sum(chunks) - trim, frames)

    def test_longer_than_ten_minutes_can_be_enabled(self):
        with mock.patch.dict(
            "os.environ", {"SEYED_MIN_SECONDS": "600", "SEYED_MAX_SECONDS": "900"}
        ):
            value, note = seyedvid.clamp_seconds(720)
            self.assertEqual(value, 720)
            self.assertIsNone(note)
            frames = seyedvid.seconds_to_frames(value)
            chunks, trim = seyedvid.split_video_frames(frames)
            self.assertEqual(frames, 11521)
            self.assertEqual(len(chunks), 144)
            self.assertEqual(sum(chunks) - trim, frames)

    def test_short_issue_duration_is_raised_to_ten_minutes(self):
        issue = {
            "number": 8,
            "title": "[video] a scene",
            "body": "### Prompt\n\na scene\n\n### Seconds (optional)\n\n3 minutes\n",
        }
        with mock.patch.dict(
            "os.environ", {"SEYED_MIN_SECONDS": "600", "SEYED_MAX_SECONDS": "600"}
        ):
            cfg, prompt, seed = seyedvid.config_for_issue(issue)
        self.assertEqual(prompt, "a scene")
        self.assertEqual(seed, 8)
        self.assertEqual(cfg["seconds"], 600)
        self.assertEqual(cfg["frames"], 9601)

    def test_ten_minute_issue_uses_resumable_chunks(self):
        issue = {
            "number": 9,
            "title": "[video] a long scene",
            "body": "### Prompt\n\na long scene\n\n### Seconds (optional)\n\n10 minutes\n",
        }
        with mock.patch.dict(
            "os.environ",
            {
                "SEYED_MAX_SECONDS": "600",
                "SEYED_CHUNK_LONG": "1",
                "SEYED_RESUMABLE_LONG": "1",
            },
        ):
            cfg, _, _ = seyedvid.config_for_issue(issue)
            self.assertEqual(cfg["frames"], 9601)
            self.assertTrue(seyedvid.should_resume_long(cfg))
            chunks, trim = seyedvid.split_video_frames(cfg["frames"])
            self.assertEqual(len(chunks), 120)
            self.assertEqual(sum(chunks) - trim, 9601)


class LongGenerationTests(unittest.TestCase):
    def cfg(self, frames=161):
        return {
            "prompt": "a test scene",
            "seed": 42,
            "frames": frames,
            "seconds": (frames - 1) / 16,
            "steps": 4,
            "width": 832,
            "height": 480,
            "fps": 16,
            "decoder": "tae",
            "audio": False,
        }

    def test_long_generation_stitches_safe_chunks(self):
        calls = []
        encode_calls = []

        def fake_single(*, output_mp4, timeout=None, **cfg):
            calls.append((Path(output_mp4).name, cfg["frames"], cfg["seed"], cfg["audio"]))
            Path(output_mp4).write_bytes(b"part")
            return {
                "ok": True,
                "returncode": 0,
                "wall_seconds": 1.0,
                "timings": {"sampling": 2.0},
                "command": ["sd-cli"],
                "log_path": str(output_mp4) + ".log",
            }

        def fake_encode(parts, output, wav, cfg, result, output_frames):
            encode_calls.append(output_frames)
            Path(output).write_bytes(b"mp4")
            return subprocess.CompletedProcess([], 0, "", "")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "long.mp4"
            with mock.patch.object(seyedvid, "_run_single_generation", side_effect=fake_single), mock.patch.object(
                seyedvid, "_encode_chunked_video", side_effect=fake_encode
            ):
                result = seyedvid.run_generation(output_mp4=output, timeout=100, **self.cfg())

        self.assertTrue(result["ok"])
        self.assertEqual([call[1] for call in calls], [81, 81])
        self.assertEqual([call[2] for call in calls], [42, 43])
        self.assertTrue(all(call[3] is False for call in calls))
        self.assertEqual(encode_calls, [161])
        self.assertEqual(result["trim_frames"], 1)

    def test_short_generation_keeps_single_window_path(self):
        expected = {"ok": True, "frames": 49}
        with mock.patch.object(seyedvid, "_run_single_generation", return_value=expected) as single:
            with mock.patch.object(seyedvid, "run_chunked_generation") as chunked:
                result = seyedvid.run_generation(output_mp4=Path("short.mp4"), **self.cfg(49))
        self.assertIs(result, expected)
        single.assert_called_once()
        chunked.assert_not_called()

    def test_encode_command_trims_to_requested_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = [root / "one.mp4", root / "two.mp4"]
            wav = root / "sound.wav"
            for path in parts + [wav]:
                path.write_bytes(b"test")
            with mock.patch.object(
                seyedvid.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ) as run:
                seyedvid._encode_chunked_video(
                    parts,
                    root / "out.mp4",
                    wav,
                    {"frames": 161, "fps": 16},
                    {"audio": {"path": str(wav)}},
                    161,
                )
            command = run.call_args.args[0]
            graph = command[command.index("-filter_complex") + 1]
            self.assertIn("trim=end_frame=161", graph)
            self.assertIn("[2:a]", graph)
            self.assertEqual(command[command.index("-frames:v") + 1], "161")


class ResumableLongTests(unittest.TestCase):
    def cfg(self, frames=161, audio=False):
        return {
            "prompt": "a test scene",
            "seed": 7,
            "frames": frames,
            "seconds": (frames - 1) / 16,
            "steps": 4,
            "width": 832,
            "height": 480,
            "fps": 16,
            "decoder": "tae",
            "audio": audio,
        }

    def test_chunks_are_video_only_and_saved_before_finalizing(self):
        cfg = self.cfg()
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            seyedvid, "OUT_DIR", Path(directory)
        ), mock.patch.object(seyedvid, "add_labels"), mock.patch.object(
            seyedvid, "remove_label"
        ), mock.patch.object(seyedvid, "edit_comment"), mock.patch.object(
            seyedvid, "ensure_release", return_value={"id": 1}
        ), mock.patch.object(seyedvid, "list_release_assets", return_value=[]), mock.patch.object(
            seyedvid, "post_comment", return_value=10
        ), mock.patch.object(
            seyedvid, "upload_release_asset",
            side_effect=lambda release, name, path, **kwargs: "https://example.invalid/" + name,
        ) as upload, mock.patch.object(
            seyedvid, "_finalize_resumable", return_value=False
        ) as finalize:

            def fake_single(*, output_mp4, timeout=None, **chunk_cfg):
                Path(output_mp4).write_bytes(b"chunk")
                return {"ok": True, "returncode": 0}

            with mock.patch.object(
                seyedvid, "_run_single_generation", side_effect=fake_single
            ) as single:
                result = seyedvid.process_resumable_issue(
                    {"number": 4}, cfg, cfg["prompt"], 7, None, time.time() + 10000
                )

        self.assertFalse(result)
        self.assertEqual([call.kwargs["frames"] for call in single.call_args_list], [81, 81])
        self.assertEqual([call.kwargs["seed"] for call in single.call_args_list], [7, 8])
        self.assertTrue(all(call.kwargs["audio"] is False for call in single.call_args_list))
        self.assertEqual(upload.call_count, 2)
        finalize.assert_called_once()

    def test_existing_chunk_is_not_regenerated(self):
        cfg = self.cfg()
        fingerprint = seyedvid.long_fingerprint(cfg)
        first_name = seyedvid.long_chunk_name(4, fingerprint, 0)
        assets = [{"name": first_name, "url": "https://api.invalid/first"}]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            seyedvid, "OUT_DIR", Path(directory)
        ), mock.patch.object(seyedvid, "add_labels"), mock.patch.object(
            seyedvid, "remove_label"
        ), mock.patch.object(seyedvid, "edit_comment"), mock.patch.object(
            seyedvid, "ensure_release", return_value={"id": 1}
        ), mock.patch.object(seyedvid, "list_release_assets", return_value=assets), mock.patch.object(
            seyedvid, "post_comment", return_value=10
        ), mock.patch.object(
            seyedvid, "upload_release_asset", return_value="https://example.invalid/chunk"
        ), mock.patch.object(seyedvid, "_finalize_resumable", return_value=False):

            def fake_single(*, output_mp4, timeout=None, **chunk_cfg):
                Path(output_mp4).write_bytes(b"chunk")
                return {"ok": True, "returncode": 0}

            with mock.patch.object(
                seyedvid, "_run_single_generation", side_effect=fake_single
            ) as single:
                seyedvid.process_resumable_issue(
                    {"number": 4}, cfg, cfg["prompt"], 7, None, time.time() + 10000
                )

        self.assertEqual(single.call_count, 1)
        self.assertEqual(single.call_args.kwargs["seed"], 8)

    def test_image_fingerprint_does_not_depend_on_audio(self):
        cfg = self.cfg()
        with_audio = dict(cfg, audio=True)
        self.assertEqual(
            seyedvid.long_fingerprint(cfg), seyedvid.long_fingerprint(with_audio)
        )
        self.assertNotEqual(
            seyedvid.long_fingerprint(cfg),
            seyedvid.long_fingerprint(dict(cfg, prompt="edited")),
        )

    def test_silent_wav_has_requested_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            seyedvid._write_silent_wav(path, 0.01, sample_rate=1000)
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getnframes(), 10)
                self.assertEqual(handle.getframerate(), 1000)

    def test_audio_timeout_persists_silent_fallback(self):
        cfg = self.cfg(audio=True)
        fingerprint = seyedvid.long_fingerprint(cfg)
        names = [seyedvid.long_chunk_name(4, fingerprint, i) for i in range(2)]
        assets = {name: {"name": name, "url": "https://api.invalid/" + name} for name in names}

        def fake_encode(parts, output, cfg, output_frames, audio_path=None, timeout=None):
            self.assertIsNotNone(audio_path)
            Path(output).write_bytes(b"mp4")
            return subprocess.CompletedProcess([], 0, "", "")

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            seyedvid, "OUT_DIR", Path(directory)
        ), mock.patch.object(
            seyedvid, "download_release_asset",
            side_effect=lambda asset, destination: Path(destination).write_bytes(b"chunk")
            or Path(destination),
        ), mock.patch.object(
            seyedvid, "synthesize_audio",
            side_effect=subprocess.TimeoutExpired(cmd="musicgen", timeout=1),
        ), mock.patch.object(
            seyedvid, "upload_release_asset", return_value="https://example.invalid/final"
        ) as upload, mock.patch.object(
            seyedvid, "_encode_resumable_video", side_effect=fake_encode
        ) as encode, mock.patch.object(seyedvid, "edit_comment"), mock.patch.object(
            seyedvid, "add_labels"
        ), mock.patch.object(seyedvid, "remove_label"), mock.patch.object(
            seyedvid, "close_issue"
        ), mock.patch.object(seyedvid, "success_comment", return_value="done"):
            result = seyedvid._finalize_resumable(
                {"number": 4}, cfg, cfg["prompt"], 7, None, 10, {"id": 1}, assets,
                [81, 81], fingerprint, time.time() + 10000,
            )
        self.assertFalse(result)
        encode.assert_called_once()
        # One persisted silent WAV and one final MP4; no network is needed.
        self.assertEqual(upload.call_count, 2)
        self.assertTrue(upload.call_args_list[0].args[1].endswith(".wav"))


if __name__ == "__main__":
    unittest.main()
