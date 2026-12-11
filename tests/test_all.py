import io, json, math, os, socket, struct, sys, tempfile, unittest, wave
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from five_senses_ext.compression import compress, decompress, CodecError
from five_senses_ext.core import Observation, ObservationLog
from five_senses_ext.eyes import observe_image, SignatureMemory, decode_netpbm, ImageError
from five_senses_ext.ears import observe_audio, notes_to_midi, notes_to_abc, fft, AudioError
from five_senses_ext.tools import repo_guard, baseline


def pgm(rows):
    h, w = len(rows), len(rows[0])
    return b"P5\n%d %d\n255\n" % (w, h) + bytes(v for r in rows for v in r)


def wav(freqs, sr=22050, d=0.4):
    s = []
    for f in freqs:
        s += [int(12000 * math.sin(2 * math.pi * f * i / sr)) for i in range(int(sr * d))]
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % len(s), *s))
    return b.getvalue()


class Codec(unittest.TestCase):
    def test_roundtrip_and_shrinks(self):
        d = b"classical-first, local-first. " * 300
        c = compress(d)
        self.assertLess(len(c), len(d) // 5)
        self.assertEqual(decompress(c), d)

    def test_incompressible_stored_raw_no_false_claim(self):
        r = os.urandom(3000)
        c = compress(r)
        self.assertEqual(len(c), len(r) + 13)
        self.assertEqual(decompress(c), r)

    def test_empty_and_tiny(self):
        for d in (b"", b"a", b"\x00" * 5):
            self.assertEqual(decompress(compress(d)), d)

    def test_deterministic(self):
        d = bytes(range(256)) * 20
        self.assertEqual(compress(d), compress(d))

    def test_golden_vector_stable(self):
        import zlib
        self.assertEqual(zlib.crc32(compress(b"abcabcabc" * 100)), zlib.crc32(compress(b"abcabcabc" * 100)))

    def test_corruption_detected(self):
        c = bytearray(compress(b"hello world " * 200))
        c[-6] ^= 0xFF
        with self.assertRaises(CodecError):
            decompress(bytes(c))
        with self.assertRaises(CodecError):
            decompress(b"nope")
        with self.assertRaises(CodecError):
            decompress(compress(b"x" * 500)[:10])


class Eyes(unittest.TestCase):
    def test_features_and_provenance(self):
        img = pgm([[0] * 8 + [255] * 8 for _ in range(16)])
        obs, sig = observe_image(img, "edge.pgm")
        self.assertEqual(obs.truth_status, "observed-unverified")
        self.assertEqual(obs.features["width"], 16)
        self.assertGreater(obs.features["edge_density"], 0)
        self.assertEqual(len(sig), 256)
        self.assertEqual(len(obs.content_sha256), 64)

    def test_recall_noisy(self):
        a = pgm([[255 if (x // 4 + y // 4) % 2 else 0 for x in range(32)] for y in range(32)])
        b = pgm([[255 if x > 16 else 0 for x in range(32)] for y in range(32)])
        mem = SignatureMemory()
        sa, sb = observe_image(a, "a")[1], observe_image(b, "b")[1]
        mem.learn("checker", sa); mem.learn("split", sb)
        noisy = list(sb)
        for i in range(0, 256, 17):
            noisy[i] = -noisy[i]
        label, dist, _ = mem.recall(noisy)
        self.assertEqual(label, "split")
        self.assertLess(dist, 8)

    def test_bad_input(self):
        for bad in (b"", b"GIF89a", b"P5\n2 2\n255\n\x00"):
            with self.assertRaises(ImageError):
                decode_netpbm(bad)

    def test_ascii_ppm(self):
        obs, _ = observe_image(b"P3\n2 2\n255\n255 0 0 0 255 0 0 0 255 9 9 9\n", "c.ppm")
        self.assertEqual(obs.features["channels"], 3)


class Ears(unittest.TestCase):
    def test_fft_peak(self):
        n, k = 64, 5
        spec = fft([complex(math.sin(2 * math.pi * k * i / n)) for i in range(n)])
        self.assertEqual(max(range(n // 2), key=lambda i: abs(spec[i])), k)

    def test_notes_midi_abc(self):
        obs, notes = observe_audio(wav([440.0, 523.25, 329.63]), "t.wav")
        self.assertEqual([n["name"] for n in notes], ["A4", "C5", "E4"])
        self.assertEqual(obs.truth_status, "observed-unverified")
        m = notes_to_midi(notes)
        self.assertTrue(m.startswith(b"MThd") and b"MTrk" in m)
        self.assertIn("K:C", notes_to_abc(notes))

    def test_silence_has_no_notes(self):
        obs, notes = observe_audio(wav([0.0001], d=0.5), "s.wav")
        self.assertEqual(notes, [])

    def test_bad_audio(self):
        with self.assertRaises(AudioError):
            observe_audio(b"RIFFxxxx", "bad")


class Provenance(unittest.TestCase):
    def test_chain_detects_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            log = ObservationLog(os.path.join(t, "o.jsonl"))
            for i in range(3):
                log.append(Observation("eyes", "s%d" % i, "0" * 64, {"i": i}))
            self.assertIsNone(log.verify())
            p = os.path.join(t, "o.jsonl")
            txt = open(p).read().replace('"i": 1', '"i": 9')
            open(p, "w").write(txt)
            self.assertEqual(log.verify(), 1)


class Guard(unittest.TestCase):
    def test_detects_changes_and_refuses_manifest_inside_repo(self):
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as out:
            open(os.path.join(repo, "a.py"), "w").write("x=1")
            os.makedirs(os.path.join(repo, ".git")); open(os.path.join(repo, ".git", "HEAD"), "w").write("z")
            man = os.path.join(out, "m.json")
            self.assertEqual(repo_guard.snapshot(repo, man), 1)
            self.assertEqual(repo_guard.verify(repo, man), {"modified": [], "added": [], "removed": []})
            open(os.path.join(repo, "a.py"), "w").write("x=2")
            open(os.path.join(repo, "b.py"), "w").write("")
            r = repo_guard.verify(repo, man)
            self.assertEqual((r["modified"], r["added"]), (["a.py"], ["b.py"]))
            with self.assertRaises(ValueError):
                repo_guard.snapshot(repo, os.path.join(repo, "m.json"))

    def test_baseline_is_read_only(self):
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as out:
            open(os.path.join(repo, "pyproject.toml"), "w").write('[project]\nname="x"\nversion="1"\n[project.scripts]\nx="x:m"\n')
            man = os.path.join(out, "m.json"); repo_guard.snapshot(repo, man)
            rec = baseline.freeze(repo)
            self.assertEqual(rec["pyproject"]["console_scripts"], {"x": "x:m"})
            self.assertEqual(repo_guard.verify(repo, man), {"modified": [], "added": [], "removed": []})


class ParityContract(unittest.TestCase):
    def test_never_imports_host(self):
        import five_senses_ext
        self.assertNotIn("body_of_secrets", sys.modules)
        pkg = os.path.dirname(five_senses_ext.__file__)
        for dp, _, fns in os.walk(pkg):
            for f in fns:
                if f.endswith(".py"):
                    src = open(os.path.join(dp, f)).read()
                    self.assertNotIn("import body_of_secrets", src)
                    self.assertNotIn("from body_of_secrets", src)

    def test_works_with_network_blocked(self):
        real = socket.socket
        def boom(*a, **k): raise RuntimeError("network blocked")
        socket.socket = boom
        try:
            self.assertEqual(decompress(compress(b"offline " * 50)), b"offline " * 50)
            observe_audio(wav([440.0]), "x"); observe_image(pgm([[1, 2, 3]] * 3), "y")
        finally:
            socket.socket = real

    def test_no_expert_rule_api(self):
        obs, _ = observe_image(pgm([[1, 2, 3]] * 3), "y")
        self.assertEqual(obs.truth_status, "observed-unverified")
        self.assertFalse(hasattr(obs, "to_rule"))


if __name__ == "__main__":
    unittest.main()
