import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import engines as E
import app as A


class FaceMotionGuidanceTests(unittest.TestCase):
    def render_and_capture_prompt(self, face_ref):
        with tempfile.TemporaryDirectory() as temp:
            stem = str(Path(temp) / "clip")

            def render(cfg, image, prompt, out_stem, audio, lipsync, talk_prompt=""):
                Path(out_stem + ".mp4").touch()
                return out_stem + ".mp4", ""

            check = {"hits": 3, "n": 3, "match": 1.0, "dist": 0.1, "ok": True}
            with patch.object(E, "_render", side_effect=render) as render_mock, \
                    patch.object(E.F, "check_clip", return_value=check):
                E.generate_clip(E.Settings(generator="ffmpeg"), "photo.png", "A person smiles", stem,
                               face_ref=face_ref)
            return render_mock.call_args.args[2]

    def test_face_reference_adds_identity_preserving_motion_guidance(self):
        prompt = self.render_and_capture_prompt([0.1, 0.2])

        self.assertIn("preserve their exact facial identity", prompt)
        self.assertIn("natural blinking", prompt)

    def test_guidance_is_not_added_without_face_reference(self):
        prompt = self.render_and_capture_prompt(None)

        self.assertEqual(prompt, "A person smiles")


class ProgressTests(unittest.TestCase):
    def test_progress_advances_during_work_and_stays_inside_phase(self):
        halfway = A._phase_progress(0.2, 0.3, 50, 100)
        near_end = A._phase_progress(0.2, 0.3, 500, 100)

        self.assertGreater(halfway, 0.2)
        self.assertGreater(near_end, halfway)
        self.assertLessEqual(near_end, 0.2 + 0.3 * 0.95)


class GenerationReadinessTests(unittest.TestCase):
    def test_generate_requires_both_a_photo_and_prompt(self):
        self.assertFalse(A.generation_ready([], "A person walking")["interactive"])
        self.assertFalse(A.generation_ready([{"path": "photo.png"}], "")["interactive"])
        self.assertTrue(A.generation_ready([{"path": "photo.png"}], "A person walking")["interactive"])


if __name__ == "__main__":
    unittest.main()
