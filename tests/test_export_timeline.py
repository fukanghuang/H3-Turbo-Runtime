"""CPU-only checks for how native frames are mapped onto the exported MP4."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
sys.path.insert(0, str(ROOT / "runtime" / "src"))
from conditioning import anchor_end
from geometry import frame_indexes, from_seconds, source_frames


class ExportTimelineTests(unittest.TestCase):
    def test_surplus_tail_is_cut_and_no_frame_is_skipped(self):
        for seconds in (1, 4, 5, 6, 8, 15):
            with self.subTest(duration=seconds):
                g = from_seconds(seconds)
                source = source_frames(g)
                self.assertEqual(source, g.export_frames)
                self.assertEqual(frame_indexes(source, g.export_frames), list(range(g.export_frames)))

    def test_opening_anchor_still_cuts_the_tail(self):
        self.assertEqual(source_frames(from_seconds(6), anchor_end([(0, 1)])), 144)

    def test_last_frame_anchor_keeps_the_whole_native_timeline(self):
        g = from_seconds(6)
        source = source_frames(g, anchor_end([(0, 1), (g.native_frames - 1, 1)]))
        self.assertEqual(source, g.native_frames)
        indexes = frame_indexes(source, g.export_frames)
        self.assertEqual((len(indexes), indexes[0], indexes[-1]), (144, 0, 157))

    def test_guide_clip_reaching_into_the_tail_counts(self):
        # 7 latent steps are a 22-frame clip: frames 130..151.
        self.assertEqual(anchor_end([(130, 7)]), 151)
        self.assertEqual(source_frames(from_seconds(6), 151), 158)

    def test_other_output_fps_resamples_the_cut_timeline(self):
        g = from_seconds(6, output_fps=30)
        indexes = frame_indexes(source_frames(g), g.export_frames)
        self.assertEqual((len(indexes), indexes[-1]), (180, 143))

    def test_no_guides(self):
        self.assertIsNone(anchor_end([]))


if __name__ == "__main__":
    unittest.main()
