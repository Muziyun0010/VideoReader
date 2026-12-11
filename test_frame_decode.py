import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import cache_policy as cache
import frame_decode as decoder
import video_reader as reader


@unittest.skipUnless(decoder.has_pyav(), "PyAV and Pillow required")
class FrameDecodeTests(unittest.TestCase):
    def test_vfr_origin_and_cache_reuse(self):
        import av
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            media = base / "vfr.mp4"
            root = base / "cache"
            # Deliberately irregular frame spacing with a nonzero origin.
            with av.open(str(media), "w") as output:
                stream = output.add_stream("mpeg4", rate=10)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                stream.codec_context.time_base = Fraction(1, 10)
                for i, pts in enumerate([50, 51, 54, 59]):
                    frame = av.VideoFrame.from_image(Image.new("RGB", (64,48), (i*50,100,120)))
                    frame.pts, frame.time_base = pts, Fraction(1,10)
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            times = [.401, .05, .15, .399, .05, 0]
            with cache.operation(root):
                rows = reader.extract_frames(str(media), times, root, backend="pyav")
            self.assertEqual([r["requested_time"] for r in rows], times)
            self.assertEqual([r["actual_time"] for r in rows], [.9,.1,.4,.4,.1,0])
            self.assertTrue(all(r["timeline_origin"] == 5 for r in rows))
            self.assertTrue(all(r["timestamp_status"] == "decoded-pts" for r in rows))
            self.assertEqual(rows[1]["path"],rows[4]["path"])
            # No media access on a complete cache hit.
            with cache.operation(root), patch.object(reader, "acquire_media", side_effect=AssertionError("cache miss")):
                hit = reader.extract_frames(str(media), times, root, backend="pyav")
            self.assertEqual(hit, rows)
            # Old JPEG paths remain usable and are upgraded in place.
            old = Path(rows[1]["path"])
            decoder.sidecar(old).unlink()
            with cache.operation(root):
                upgraded = reader.extract_frames(str(media), [.05], root, backend="pyav")[0]
            self.assertEqual(upgraded["path"], str(old))
            self.assertEqual(upgraded["actual_time"], .1)

    def test_timestamp_sidecar_and_jpeg_share_eviction_unit(self):
        for name in ("000000000050-720.jpg", "000000000050-720.tmp.jpg",
                     "000000000050-720.json", "000000000050-720.json.tmp"):
            self.assertEqual(cache.classify(("frames",name)),
                             ("material",("frames","000000000050-720")))


if __name__ == "__main__":
    unittest.main()
