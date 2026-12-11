import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import cache_policy as cache
import video_reader as reader


class CachePolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "cache"
        self.root.mkdir()
        self.now = time.time()

    def entry(self, n):
        source = f"https://example.org/video/{n}"
        return cache.create_entry(self.root, source, False, source)

    def artifact(self, entry, relative, size=10, age=0):
        p = entry / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
        os.utime(p, (self.now-age, self.now-age))
        return p

    def test_expiry_is_per_artifact_even_for_active_source(self):
        d = self.entry("a")
        old_frame = self.artifact(d, "frames/000000001000-720.jpg", age=800)
        new_frame = self.artifact(d, "frames/000000002000-720.jpg", age=1)
        transcript = self.artifact(d, "transcript-"+"a"*16+"/segments.json", age=800)
        old_window = self.artifact(d, "sense/"+"b"*16+"/source-audio.wav", age=800)
        words = self.artifact(d, "sense/"+"b"*16+"/words-"+"c"*16+".json", age=800)
        p = cache.Policy(max_bytes=0, material_seconds=700, result_seconds=1000, grace_seconds=0)
        report = cache.prune(self.root, p, apply=True, now=self.now)
        self.assertEqual(report["removed_units"], 2)
        self.assertFalse(old_frame.exists())
        self.assertFalse(old_window.exists())
        self.assertTrue(new_frame.exists())
        self.assertTrue(transcript.exists())
        self.assertTrue(words.exists())

    def test_budget_prefers_old_material_over_results_and_preview_is_safe(self):
        d = self.entry("a")
        first = self.artifact(d, "audio.m4a", size=50, age=100)
        second = self.artifact(d, "video.mp4", size=50, age=20)
        result = self.artifact(d, "transcript-"+"a"*16+"/segments.json", size=25, age=200)
        p = cache.Policy(max_bytes=80, material_seconds=0, result_seconds=0, grace_seconds=0)
        preview = cache.prune(self.root, p, now=self.now)
        self.assertEqual(preview["reclaimed_bytes"], 50)
        self.assertTrue(first.exists())
        actual = cache.prune(self.root, p, apply=True, now=self.now)
        self.assertEqual(actual["after_bytes"], 75)
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())
        self.assertTrue(result.exists())

    def test_pin_and_grace_and_current_operation(self):
        pinned, current = self.entry("pin"), self.entry("current")
        pinned_file = self.artifact(pinned, "audio.mp3", size=100, age=1000)
        cache.set_pin(pinned, True)
        used = self.artifact(current, "video.mp4", size=100, age=1000)
        recent = self.artifact(current, "audio.m4a", size=100)
        old = self.artifact(current, "frames/000000001000-720.jpg", age=1000)
        p = cache.Policy(max_bytes=1, material_seconds=1, result_seconds=1, grace_seconds=60)
        with cache.operation(self.root, [used], policy=p):
            self.assertTrue(old.exists())
        self.assertTrue(pinned_file.exists())
        self.assertTrue(used.exists())
        self.assertTrue(recent.exists())
        self.assertFalse(old.exists())
        self.assertGreater(cache.status(self.root,p)["over_budget_bytes"],0)
        cache.set_pin(pinned, False)
        cache.prune(self.root,p,apply=True,now=self.now+2000)
        self.assertFalse(pinned_file.exists())

    def test_unmanaged_files_and_originals_are_never_deleted(self):
        original = Path(self.tmp.name)/"original.mp4"
        original.write_bytes(b"original")
        _,_,entry = reader.source_cache(str(original), self.root)
        foreign = self.artifact(entry, "notes.txt", age=1000)
        other = self.root/("f"*24)
        other.mkdir()
        foreign_media = self.artifact(other, "video.mp4", age=1000)
        managed = self.artifact(entry, "frames/000000001000-720.jpg", age=1000)
        hardlink = entry/"audio.m4a"
        try:
            os.link(original,hardlink)
        except OSError:
            hardlink = None
        p=cache.Policy(max_bytes=1,material_seconds=1,result_seconds=1,grace_seconds=0)
        cache.prune(self.root,p,apply=True,now=self.now)
        self.assertFalse(managed.exists())
        self.assertEqual(original.read_bytes(),b"original")
        self.assertTrue(foreign.exists())
        self.assertTrue(foreign_media.exists())
        if hardlink is not None:
            self.assertTrue(hardlink.exists())

    def test_legacy_cache_adopted_before_metadata_eviction(self):
        source = "https://example.org/legacy"
        entry = self.root/hashlib.sha256(source.encode()).hexdigest()[:24]
        entry.mkdir()
        meta = entry/"metadata.json"
        meta.write_text(json.dumps({"source":source,"local":False}),encoding="utf-8")
        os.utime(meta,(self.now-1000,self.now-1000))
        audio = self.artifact(entry,"audio.m4a",age=1)
        p = cache.Policy(max_bytes=0,material_seconds=0,result_seconds=10,grace_seconds=0)
        cache.prune(self.root,p,apply=True,now=self.now)
        self.assertFalse(meta.exists())
        self.assertTrue(audio.exists())
        self.assertIsNotNone(cache.owner(entry))
        self.assertEqual(reader.source_cache(source,self.root)[2],entry)

    def test_nested_operations_do_not_prune_early(self):
        d = self.entry("a")
        old = self.artifact(d,"audio.m4a",age=1000)
        p=cache.Policy(max_bytes=1,material_seconds=1,result_seconds=1,grace_seconds=0)
        with cache.operation(self.root,policy=p):
            with cache.operation(self.root):
                pass
            self.assertTrue(old.exists())
        self.assertFalse(old.exists())


if __name__ == "__main__":
    unittest.main()
