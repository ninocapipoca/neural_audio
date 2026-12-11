import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import h5py
import numpy as np
import soundfile as soundf
from parameterized import parameterized

from neural_audio.batch import BatchResult, _read_wav, _wav_header, load_batch, wav2aud_batch
from neural_audio.examples.sounds.load import load_sound_file_paths
from neural_audio.wav2aud import wav2aud

# a few short example sounds (3 s each), natural and synthetic
FILES = load_sound_file_paths()[:3] + load_sound_file_paths(synthetic=True)[:1]


def reference(path, **kwargs):
    x, _ = soundf.read(path, dtype="float64")
    return wav2aud(x, **kwargs)


class TestWav2audBatch(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def assert_matches_reference(self, result, files, **kwargs):
        self.assertEqual(len(result), len(files))
        for k, f in enumerate(files):
            t, freqs, aud = reference(f, **kwargs)
            np.testing.assert_allclose(result[k], aud, rtol=1e-12, atol=0)
            np.testing.assert_allclose(result.time_points(k), t, rtol=1e-12, atol=0)
            np.testing.assert_allclose(result.frequencies, freqs, rtol=1e-12, atol=0)

    # in memory, serial (n_jobs=1, no worker processes) and with worker processes
    @parameterized.expand([(1,), (2,)])
    def test_memory_matches_wav2aud(self, n_jobs):
        result = wav2aud_batch(FILES, output="memory", n_jobs=n_jobs)
        self.assertIsInstance(result, BatchResult)
        self.assertTrue(result.in_memory)
        self.assertIsNone(result.path)
        self.assert_matches_reference(result, FILES)

    def test_wav2aud_parameters_are_passed_on(self):
        kwargs = dict(sigmoid_factor=1, time_constant=8, frame_length=8)
        result = wav2aud_batch(FILES[:2], output="memory", n_jobs=2, **kwargs)
        self.assert_matches_reference(result, FILES[:2], **kwargs)

    def test_disk_matches_wav2aud_and_load_batch(self):
        result = wav2aud_batch(FILES, output="disk", output_dir=self.tmp, n_jobs=2)
        self.assertFalse(result.in_memory)
        self.assertTrue(result.path.exists())
        self.assertEqual(result.path.parent, self.tmp)
        self.assert_matches_reference(result, FILES)
        result.close()

        with h5py.File(result.path, "r") as f:
            self.assertTrue(f.attrs["complete"])
            self.assertEqual([s.decode() for s in f["sources"][()]], [str(p) for p in FILES])
            self.assertEqual(len(f["audiograms"]), len(FILES))
            self.assertEqual(f["audiograms/000002"].attrs["source"], str(FILES[2]))

        with load_batch(result.path) as loaded:
            self.assert_matches_reference(loaded, FILES)
            self.assertEqual(loaded.sources, [str(p) for p in FILES])
            self.assertEqual(loaded.params["frame_length"], 4)
            self.assertEqual(loaded.missing, [])

    def test_arrays_and_paths_mixed_keep_input_order(self):
        x0, _ = soundf.read(FILES[0], dtype="float64")
        x2, _ = soundf.read(FILES[2], dtype="float64")
        inputs = [x0, FILES[1], x2.astype(np.float32), FILES[3]]
        result = wav2aud_batch(inputs, output="memory", n_jobs=2)
        self.assertEqual(result.sources[0], "<array 0>")
        self.assertEqual(result.sources[1], str(FILES[1]))
        np.testing.assert_allclose(result[0], reference(FILES[0])[2], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result[1], reference(FILES[1])[2], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result[2], wav2aud(x2.astype(np.float32).astype(np.float64))[2], rtol=1e-12, atol=0)
        np.testing.assert_allclose(result[3], reference(FILES[3])[2], rtol=1e-12, atol=0)

    def test_auto_stays_in_memory_when_it_fits(self):
        result = wav2aud_batch(FILES[:2], n_jobs=1, output_dir=self.tmp)
        self.assertTrue(result.in_memory)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_auto_writes_to_disk_when_over_budget(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = wav2aud_batch(FILES, output_dir=self.tmp, n_jobs=2, max_memory=1)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any("Writing them to" in m for m in messages), messages)
        self.assertTrue(any("Reducing the number of worker processes" in m for m in messages), messages)
        self.assertFalse(result.in_memory)
        self.assert_matches_reference(result, FILES)
        result.close()

    def test_memory_mode_raises_when_over_budget(self):
        with self.assertRaises(MemoryError):
            wav2aud_batch(FILES, output="memory", n_jobs=1, max_memory=1)

    def test_invalid_inputs_are_skipped_with_a_warning(self):
        x, fs = soundf.read(FILES[0], dtype="float64")
        stereo = self.tmp / "stereo.wav"
        soundf.write(stereo, np.stack([x, x], axis=1), fs)
        wrong_rate = self.tmp / "8khz.wav"
        soundf.write(wrong_rate, x[::2], fs // 2)
        not_wav = self.tmp / "notes.wav"
        not_wav.write_text("not audio")
        inputs = [FILES[0], stereo, wrong_rate, self.tmp / "missing.wav", not_wav, np.zeros((10, 2)),
                  np.array([]), FILES[1]]

        for output in ["memory", "disk"]:
            with self.subTest(output=output):
                with self.assertWarns(UserWarning) as cm:
                    result = wav2aud_batch(inputs, output=output, output_dir=self.tmp / "out", n_jobs=2)
                self.assertIn("Skipping 6 of 8 inputs", str(cm.warning))
                self.assertEqual(sorted(result.skipped), [1, 2, 3, 4, 5, 6])
                self.assertIn("channels", result.skipped[1])
                self.assertIn("sampling rate", result.skipped[2])
                self.assertIn("not found", result.skipped[3])
                self.assertIn("header", result.skipped[4])
                for k in range(1, 7):
                    self.assertIsNone(result[k])
                    self.assertEqual(result.n_frames[k], -1)
                np.testing.assert_allclose(result[0], reference(FILES[0])[2], rtol=1e-12, atol=0)
                np.testing.assert_allclose(result[7], reference(FILES[1])[2], rtol=1e-12, atol=0)
                self.assertEqual(result.missing, [])
                result.close()
                if output == "disk":
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")    # a complete file loads without warnings
                        loaded = load_batch(result.path)
                    self.assertEqual(loaded.skipped, result.skipped)
                    loaded.close()

    def test_all_inputs_invalid_raises(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(ValueError):
                wav2aud_batch([self.tmp / "missing.wav", np.zeros((3, 3))], n_jobs=1)

    def test_octave_shift_sets_expected_sampling_rate(self):
        x, fs = soundf.read(FILES[0], dtype="float64")
        f8k = self.tmp / "8khz.wav"
        soundf.write(f8k, x[::2], 8000, subtype="DOUBLE")
        result = wav2aud_batch([f8k], output="memory", n_jobs=1, octave_shift=-1)
        np.testing.assert_allclose(result[0], wav2aud(x[::2], octave_shift=-1)[2], rtol=1e-12, atol=0)

    def test_interrupted_file_reports_missing(self):
        result = wav2aud_batch(FILES, output="disk", output_dir=self.tmp, n_jobs=1)
        result.close()
        with h5py.File(result.path, "r+") as f:   # simulate a batch that stopped before the last sound
            f.attrs["complete"] = False
            del f["audiograms/000003"]
        with self.assertWarns(UserWarning):
            loaded = load_batch(result.path)
        self.assertEqual(loaded.missing, [3])
        self.assertIsNone(loaded[3])
        np.testing.assert_allclose(loaded[0], reference(FILES[0])[2], rtol=1e-12, atol=0)
        loaded.close()

    def test_indexing(self):
        result = wav2aud_batch(FILES[:2], output="memory", n_jobs=1)
        np.testing.assert_array_equal(result[-1], result[1])
        self.assertEqual(len(result[0:2]), 2)
        self.assertEqual(len(list(result)), 2)
        with self.assertRaises(IndexError):
            result[2]

    # WAV header parsing and loading agree with soundfile for the common PCM and float formats
    @parameterized.expand([("PCM_16",), ("PCM_24",), ("PCM_32",), ("PCM_U8",), ("FLOAT",), ("DOUBLE",)])
    def test_wav_formats(self, subtype):
        x = 0.5 * np.sin(np.linspace(0, 200, 4001))
        path = self.tmp / f"{subtype}.wav"
        soundf.write(path, x, 16000, subtype=subtype)
        info = _wav_header(path)
        ref, fs = soundf.read(path, dtype="float64")
        self.assertEqual(info["channels"], 1)
        self.assertEqual(info["sampling_rate"], fs)
        self.assertEqual(info["frames"], len(ref))
        np.testing.assert_allclose(_read_wav(path), ref, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
