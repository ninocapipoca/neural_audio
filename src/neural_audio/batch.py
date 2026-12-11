"""Batch processing of many sounds with :func:`~neural_audio.wav2aud.wav2aud`.

Each sound is computed in its own task, and tasks run in parallel in separate worker processes (file-wise
parallelisation). Results are either returned in memory or written, as they arrive, to a single HDF5
file. Either way they come back as a :class:`BatchResult`, which is read the same way in both cases.
"""
import datetime
import logging
import math
import multiprocessing
import os
import struct
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import psutil
from scipy.io import wavfile

from neural_audio.wav2aud import wav2aud

logger = logging.getLogger(__name__)

# --- Memory model used to decide between returning results in memory and writing them to disk ---
# Peak memory of one worker process before it computes anything (Python, numpy, scipy). About 135-150 MB
# was measured on Linux with Python 3.13; rounded up.
_WORKER_OVERHEAD_BYTES = 200 * 1024 ** 2
# Peak memory of one task per input sample: wav2aud itself peaks at 64-97 bytes per sample (measured with
# tracemalloc, output included), plus the decoded waveform and the copy of the result sent back to the
# parent process. Rounded up.
_TASK_BYTES_PER_SAMPLE = 128
_MEMORY_FRACTION_DEFAULT = 0.9

_OUTPUT_MODES = ("auto", "memory", "disk")


def wav2aud_batch(inputs: Sequence,
                  *,
                  output: str = "auto",
                  output_dir: str | os.PathLike = "wav2aud_output",
                  n_jobs: int | None = None,
                  max_memory: int | None = None,
                  octave_shift: int = 0,
                  frame_length: int = 4,
                  sigmoid_factor: float = -2,
                  time_constant: int = 0,
                  filters: dict | None = None) -> "BatchResult":
    r"""Computes the audiograms of many sounds with :func:`~neural_audio.wav2aud.wav2aud`, one sound per
    task, using several worker processes in parallel.

    Before any computation, the number of samples of every sound is read (for WAV files, only the file
    header is read). This gives the exact size of every output, so the memory the results need is known in
    advance and the output mode is decided before processing starts. Results are then either kept in memory
    or written to a single HDF5 file in ``output_dir`` as soon as each one is ready, so the batch never has
    to fit in memory as a whole.

    Sounds that cannot be processed (missing or unreadable files, more than one channel, a sampling rate
    other than ``16000 * 2**octave_shift``, empty or non 1-D arrays) are skipped with a warning. Their
    position in the output is kept, so indices always match the input order.

    :param inputs: The sounds to process: a list of paths to mono ``.wav`` files, of 1-D numpy arrays
        holding waveforms, or a mix of both. Waveforms must be sampled at ``16000 * 2**octave_shift`` Hz,
        as for :func:`~neural_audio.wav2aud.wav2aud`. Integer PCM WAV data is scaled to the range [-1, 1),
        the same as :func:`soundfile.read` does.
    :type inputs: list of str, os.PathLike or numpy.ndarray
    :param output: Where the results go.

        - ``"auto"``: in memory if the estimated memory need fits within ``max_memory``, otherwise
          written to disk, with a warning.
        - ``"memory"``: in memory. Raises a :class:`MemoryError` before starting if the estimate does not
          fit within ``max_memory``.
        - ``"disk"``: always written to an HDF5 file in ``output_dir`` (requires h5py).

    :type output: str, optional, keyword-only, default="auto"
    :param output_dir: Directory for the HDF5 file, created if needed. The file is named
        ``wav2aud_<date>_<time>.h5``; its path is available as :attr:`BatchResult.path`.
    :type output_dir: str or os.PathLike, optional, keyword-only, default="wav2aud_output"
    :param n_jobs: Number of worker processes. ``None`` uses the number of CPUs available to this process
        minus one, so that the main process, which collects and writes the results, has a core of its own.
        With ``n_jobs=1`` everything runs in the calling process, without starting workers.
    :type n_jobs: int, optional, keyword-only, default=None
    :param max_memory: Memory budget in bytes for the results kept in memory plus the worker processes.
        ``None`` uses 90% of the memory that is currently available according to the operating system
        (:func:`psutil.virtual_memory`). Note that on computing clusters this is the memory of the whole
        node, not the memory allocated to your job, so set ``max_memory`` explicitly there.
    :type max_memory: int, optional, keyword-only, default=None
    :param octave_shift: Passed to :func:`~neural_audio.wav2aud.wav2aud`; also sets the expected sampling
        rate of WAV files, ``16000 * 2**octave_shift`` Hz.
    :param frame_length: Passed to :func:`~neural_audio.wav2aud.wav2aud`.
    :param sigmoid_factor: Passed to :func:`~neural_audio.wav2aud.wav2aud`.
    :param time_constant: Passed to :func:`~neural_audio.wav2aud.wav2aud`.
    :param filters: Passed to :func:`~neural_audio.wav2aud.wav2aud`. ``None`` uses the default filters.

    :returns: The audiograms in input order, in memory or backed by the HDF5 file. ``result[i]`` is the
        audiogram of ``inputs[i]`` (``None`` if it was skipped), of shape ``[N_i, M]`` as returned by
        :func:`~neural_audio.wav2aud.wav2aud`.
    :rtype: BatchResult

    Example::

        from pathlib import Path
        from neural_audio import wav2aud_batch

        if __name__ == "__main__":   # needed on Windows and macOS, where workers re-import this script
            files = sorted(Path("my_sounds").glob("*.wav"))
            result = wav2aud_batch(files)
            print(result)                      # in memory or on disk, and how many sounds were skipped
            first = result[0]                  # audiogram of files[0], shape (time frames, 128)
            t = result.time_points(0)          # time of each frame in seconds

    .. note:: Worker processes are started with the ``"spawn"`` method, which re-imports the calling
        script in every worker. In scripts, call this function under ``if __name__ == "__main__":``.

    .. rubric:: HDF5 file layout

    =============================  ==============================================================
    ``/audiograms/<index>``        One dataset per processed sound, ``<index>`` zero-padded to 6
                                   digits (e.g. ``/audiograms/000042``), with a ``source``
                                   attribute.
    ``/sources``                   Input file paths (``"<array i>"`` for waveforms passed as
                                   arrays), in input order.
    ``/n_frames``                  Number of time frames per sound (``-1`` if skipped).
    ``/skipped``, ``/skip_reason`` Which inputs were skipped, and why.
    ``/frequencies``               Characteristic frequencies of the channels in Hz.
    ``/filters``                   Only if custom filters were used: ``zeros``, ``poles``, ``gain``.
    root attributes                The wav2aud parameters, ``neural_audio_version``, ``created`` and
                                   ``complete`` (``False`` if the batch did not finish).
    =============================  ==============================================================

    The file is flushed after every sound, so if the batch is interrupted (e.g. killed by the operating
    system), every audiogram written so far can still be read. Read the file back with :func:`load_batch`.
    """
    # --- Input validation ---
    assert isinstance(inputs, (list, tuple)) and len(inputs) > 0, \
        "The inputs parameter should be a non-empty list of file paths and/or 1-D numpy arrays."
    for k, item in enumerate(inputs):
        assert isinstance(item, (str, os.PathLike, np.ndarray)), \
            f"inputs[{k}] should be a file path (str or os.PathLike) or a numpy array, not {type(item).__name__}."
    assert output in _OUTPUT_MODES, f"The output parameter should be one of {_OUTPUT_MODES}."
    assert n_jobs is None or (isinstance(n_jobs, int) and not isinstance(n_jobs, bool) and n_jobs >= 1), \
        "The n_jobs parameter should be None or a positive integer."
    assert max_memory is None or (isinstance(max_memory, int) and not isinstance(max_memory, bool) and max_memory > 0), \
        "The max_memory parameter should be None or a positive integer (bytes)."

    params = dict(octave_shift=octave_shift, frame_length=frame_length, sigmoid_factor=sigmoid_factor,
                  time_constant=time_constant, filters=filters if filters is not None else {})

    # Validates the wav2aud parameters (wav2aud's own checks) and gives the frequencies and channel count
    _, frequencies, probe = wav2aud(np.zeros(1), **params)
    n_channels = probe.shape[1]
    sampling_rate = 16000 * 2 ** octave_shift
    L_frm = int(np.round(frame_length * 2 ** (4 + octave_shift)))  # frame length in samples, as in wav2aud

    # --- Pre-pass: number of samples of every sound, without loading WAV data ---
    sources = [str(item) if not isinstance(item, np.ndarray) else f"<array {k}>" for k, item in enumerate(inputs)]
    n_samples, skipped = [], {}
    for k, item in enumerate(inputs):
        n, reason = _inspect_input(item, sampling_rate)
        n_samples.append(n)
        if reason:
            skipped[k] = reason
    valid = [k for k in range(len(inputs)) if k not in skipped]
    if skipped:
        listing = "\n".join(f"  [{k}] {sources[k]}: {r}" for k, r in list(skipped.items())[:20])
        more = f"\n  ... and {len(skipped) - 20} more" if len(skipped) > 20 else ""
        warnings.warn(f"Skipping {len(skipped)} of {len(inputs)} inputs:\n{listing}{more}", stacklevel=2)
    if not valid:
        raise ValueError("None of the inputs can be processed; see the warning above for the reasons.")
    n_frames = [math.ceil(n_samples[k] / L_frm) if k not in skipped else -1 for k in range(len(inputs))]

    # --- Memory estimate and choice of output mode ---
    budget = max_memory if max_memory is not None else int(_MEMORY_FRACTION_DEFAULT * psutil.virtual_memory().available)
    if n_jobs is None:
        n_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        n_jobs = max(1, n_cpus - 1)
    n_workers = min(n_jobs, len(valid))

    # The longest sounds are submitted first, so the worst case is the n_workers longest sounds at once
    longest = sorted((n_samples[k] for k in valid), reverse=True)

    def worker_need(w):
        overhead = _WORKER_OVERHEAD_BYTES * w if w > 1 else 0   # n_jobs=1 runs in this process
        return overhead + _TASK_BYTES_PER_SAMPLE * sum(longest[:w])

    while n_workers > 1 and worker_need(n_workers) > budget:
        n_workers -= 1
    if n_workers < min(n_jobs, len(valid)):
        warnings.warn(f"Reducing the number of worker processes from {min(n_jobs, len(valid))} to {n_workers} "
                      f"to stay within max_memory ({_fmt_bytes(budget)}).", stacklevel=2)
    results_bytes = sum(n for n in n_frames if n > 0) * n_channels * np.dtype(np.float64).itemsize
    need = results_bytes + worker_need(n_workers)

    if output == "memory" and need > budget:
        raise MemoryError(f"The results are estimated to need {_fmt_bytes(need)} of memory (audiograms "
                          f"{_fmt_bytes(results_bytes)} plus worker processes), more than max_memory "
                          f"({_fmt_bytes(budget)}). Use output='disk' or output='auto' to write them to an HDF5 file.")
    to_disk = output == "disk" or (output == "auto" and need > budget)

    path = None
    if to_disk:
        h5py = _import_h5py()
        path = _new_output_path(output_dir)
        if output == "auto":
            warnings.warn(f"The results are estimated to need {_fmt_bytes(need)} of memory, more than max_memory "
                          f"({_fmt_bytes(budget)}). Writing them to {path} instead.", stacklevel=2)
    logger.info(f"wav2aud_batch: {len(valid)} sounds ({len(skipped)} skipped), {n_workers} worker(s), "
                f"estimated memory need {_fmt_bytes(need)} of {_fmt_bytes(budget)}, "
                + (f"writing to {path}" if to_disk else "keeping results in memory"))

    # --- Compute ---
    audiograms = None if to_disk else [None] * len(inputs)
    h5file = None
    try:
        if to_disk:
            h5file = _create_h5(h5py, path, sources, n_frames, skipped, frequencies, params)
            group = h5file["audiograms"]

        def store(k, aud):
            if to_disk:
                ds = group.create_dataset(f"{k:06d}", data=aud)
                ds.attrs["source"] = sources[k]
                h5file.flush()   # keeps everything written so far readable if the batch is interrupted
            else:
                audiograms[k] = aud

        order = sorted(valid, key=lambda k: n_samples[k], reverse=True)
        if n_workers == 1:
            _init_worker(params)
            for k in order:
                store(*_process_one(k, inputs[k]))
        else:
            executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_init_worker, initargs=(params,))
            try:
                futures = [executor.submit(_process_one, k, inputs[k]) for k in order]
                # Drop our references to the futures: a finished future keeps its result alive, so holding
                # them would keep every audiogram in memory even after it has been written to disk.
                completed = as_completed(futures)
                del futures
                for future in completed:
                    k, aud = future.result()
                    del future
                    store(k, aud)
                    del aud
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
        if to_disk:
            h5file.attrs["complete"] = True
    finally:
        if h5file is not None:
            h5file.close()

    return BatchResult(sources=sources, n_frames=n_frames, skipped=skipped, frequencies=frequencies,
                       params=_public_params(params), audiograms=audiograms, path=path)


def load_batch(path: str | os.PathLike) -> "BatchResult":
    """Opens an HDF5 file written by :func:`wav2aud_batch`.

    :param path: Path of the ``.h5`` file.
    :type path: str or os.PathLike
    :returns: The batch, with audiograms read from the file on access.
    :rtype: BatchResult
    """
    h5py = _import_h5py()
    path = Path(path)
    with h5py.File(path, "r") as f:
        sources = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sources"][()]]
        n_frames = [int(n) for n in f["n_frames"][()]]
        reasons = [s.decode() if isinstance(s, bytes) else str(s) for s in f["skip_reason"][()]]
        skipped = {k: r for k, (s, r) in enumerate(zip(f["skipped"][()], reasons)) if s}
        frequencies = f["frequencies"][()]
        params = {key: f.attrs[key].item() if hasattr(f.attrs[key], "item") else f.attrs[key]
                  for key in ("octave_shift", "frame_length", "sigmoid_factor", "time_constant")}
        params["custom_filters"] = bool(f.attrs["custom_filters"])
        complete = bool(f.attrs["complete"])
    if not complete:
        warnings.warn(f"{path} is from a batch that did not finish; audiograms that were not written read as "
                      f"missing (BatchResult.missing).", stacklevel=2)
    return BatchResult(sources=sources, n_frames=n_frames, skipped=skipped, frequencies=frequencies,
                       params=params, path=path)


class BatchResult(Sequence):
    """The output of :func:`wav2aud_batch` or :func:`load_batch`: the audiograms of a batch of sounds, in
    input order, either held in memory or read from an HDF5 file on access. Both cases are used the same way.

    ``result[i]`` returns the audiogram of input ``i`` as a numpy array of shape ``[N_i, M]``, or ``None``
    if that input was skipped (see :attr:`skipped`). ``len(result)`` is the number of inputs, and iterating
    over ``result`` yields the audiograms in input order. For a file-backed result, each access reads one
    audiogram from the file; call :meth:`close` (or use ``with``) to release the file when done.

    :ivar sources: The input file paths (``"<array i>"`` for waveforms passed as arrays).
    :ivar n_frames: Number of time frames of each audiogram (``-1`` for skipped inputs).
    :ivar skipped: Skipped inputs, as a dictionary ``{index: reason}``.
    :ivar frequencies: The characteristic frequencies of the channels in Hz.
    :ivar params: The wav2aud parameters used.
    :ivar path: Path of the HDF5 file, or ``None`` if the results are in memory.
    """

    def __init__(self, sources, n_frames, skipped, frequencies, params, audiograms=None, path=None):
        self.sources = list(sources)
        self.n_frames = list(n_frames)
        self.skipped = dict(skipped)
        self.frequencies = frequencies
        self.params = dict(params)
        self.path = Path(path) if path is not None else None
        self._audiograms = audiograms
        self._file = None

    @property
    def in_memory(self) -> bool:
        """``True`` if the audiograms are held in memory, ``False`` if they are read from :attr:`path`."""
        return self._audiograms is not None

    @property
    def missing(self) -> list[int]:
        """Indices of inputs that were not skipped but have no audiogram, which only happens in the file of
        a batch that was interrupted."""
        if self.in_memory:
            return [k for k, a in enumerate(self._audiograms) if a is None and k not in self.skipped]
        group = self._h5()["audiograms"]
        return [k for k in range(len(self)) if k not in self.skipped and f"{k:06d}" not in group]

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(len(self)))]
        if not isinstance(index, (int, np.integer)):
            raise TypeError(f"BatchResult indices should be integers or slices, not {type(index).__name__}.")
        k = int(index) + len(self) if index < 0 else int(index)
        if not 0 <= k < len(self):
            raise IndexError(f"Index {index} is out of range for a batch of {len(self)} inputs.")
        if self.in_memory:
            return self._audiograms[k]
        if k in self.skipped:
            return None
        group = self._h5()["audiograms"]
        name = f"{k:06d}"
        return group[name][()] if name in group else None

    def time_points(self, index: int) -> np.ndarray:
        """Time points of the frames of audiogram ``index`` in seconds (the centre of each frame), as
        returned by :func:`~neural_audio.wav2aud.wav2aud`."""
        n = self.n_frames[index]
        return (np.arange(max(n, 0)) + 0.5) * self.params["frame_length"] / 1000

    def close(self) -> None:
        """Closes the HDF5 file, if open. It is reopened automatically on the next access."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        where = "in memory" if self.in_memory else f"in {self.path}"
        return f"<BatchResult: {len(self)} inputs, {len(self.skipped)} skipped, {where}>"

    def _h5(self):
        if self._file is None:
            self._file = _import_h5py().File(self.path, "r")
        return self._file


# ------------------------------------------------------------------ worker side
_WORKER_PARAMS = {}


def _init_worker(params: dict) -> None:
    """Backend function, not meant to be called directly. Stores the wav2aud parameters once per worker."""
    _WORKER_PARAMS.clear()
    _WORKER_PARAMS.update(params)


def _process_one(k: int, item) -> tuple[int, np.ndarray]:
    """Backend function, not meant to be called directly. Loads one sound (if it is a path) and computes its
    audiogram; runs in the worker processes."""
    x = item if isinstance(item, np.ndarray) else _read_wav(item)
    _, _, audiogram = wav2aud(np.asarray(x, dtype=np.float64), **_WORKER_PARAMS)
    return k, audiogram


# ------------------------------------------------------------------ WAV handling
def _inspect_input(item, sampling_rate: int) -> tuple[int, str]:
    """Backend function, not meant to be called directly. Returns ``(number of samples, reason to skip)``;
    the reason is an empty string if the input can be processed."""
    if isinstance(item, np.ndarray):
        if item.ndim != 1:
            return 0, f"expected a 1-D array, got shape {item.shape}"
        if not np.issubdtype(item.dtype, np.number) or np.issubdtype(item.dtype, np.complexfloating):
            return 0, f"expected a real-valued numeric array, got dtype {item.dtype}"
        if item.size == 0:
            return 0, "empty array"
        return item.size, ""
    try:
        info = _wav_header(item)
    except FileNotFoundError:
        return 0, "file not found"
    except (OSError, ValueError) as e:
        return 0, f"cannot read the WAV header ({e})"
    if info["channels"] != 1:
        return 0, f"{info['channels']} channels, expected a mono file"
    if info["sampling_rate"] != sampling_rate:
        return 0, f"sampling rate {info['sampling_rate']} Hz, expected {sampling_rate} Hz (16000 * 2**octave_shift)"
    if info["frames"] == 0:
        return 0, "no audio samples"
    return info["frames"], ""


def _wav_header(path) -> dict:
    """Backend function, not meant to be called directly. Reads the format and data size from the header of
    a RIFF/WAVE file without loading the audio data."""
    with open(path, "rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file")
        fmt = None
        while True:
            head = f.read(8)
            if len(head) < 8:
                raise ValueError("no data chunk found")
            chunk_id, size = head[:4], struct.unpack("<I", head[4:])[0]
            if chunk_id == b"fmt ":
                body = f.read(size)
                if len(body) < 16:
                    raise ValueError("fmt chunk too short")
                _, channels, sampling_rate, _, block_align, bits = struct.unpack("<HHIIHH", body[:16])
                fmt = dict(channels=channels, sampling_rate=sampling_rate, block_align=block_align, bits=bits)
            elif chunk_id == b"data":
                if fmt is None:
                    raise ValueError("data chunk before fmt chunk")
                if fmt["block_align"] == 0:
                    raise ValueError("invalid block alignment 0")
                fmt["frames"] = size // fmt["block_align"]
                return fmt
            else:
                f.seek(size, os.SEEK_CUR)
            if size % 2:   # chunks are padded to an even size
                f.seek(1, os.SEEK_CUR)


def _read_wav(path) -> np.ndarray:
    """Backend function, not meant to be called directly. Loads a mono WAV file as float64. Integer PCM is
    scaled to [-1, 1) as :func:`soundfile.read` does; floating-point data is returned unchanged."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)   # e.g. unknown non-audio chunks
        _, x = wavfile.read(path)
    if x.dtype == np.uint8:
        return (x.astype(np.float64) - 128) / 128
    if np.issubdtype(x.dtype, np.integer):
        # scipy returns 24-bit data left-aligned in int32, so dividing by the int32 range scales it correctly
        return x.astype(np.float64) / 2 ** (8 * x.dtype.itemsize - 1)
    return x.astype(np.float64)


# ------------------------------------------------------------------ HDF5 output
def _import_h5py():
    try:
        import h5py
    except ImportError as e:
        raise ImportError("Writing results to disk requires h5py. Install it with: pip install \"neural-audio[hdf5]\"") from e
    return h5py


def _new_output_path(output_dir) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path, n = out / f"wav2aud_{stamp}.h5", 1
    while path.exists():
        path, n = out / f"wav2aud_{stamp}_{n}.h5", n + 1
    return path


def _create_h5(h5py, path, sources, n_frames, skipped, frequencies, params):
    from neural_audio import __version__
    f = h5py.File(path, "w")
    try:
        f.create_dataset("sources", data=np.array(sources, dtype=h5py.string_dtype()))
        f.create_dataset("n_frames", data=np.array(n_frames, dtype=np.int64))
        f.create_dataset("skipped", data=np.array([k in skipped for k in range(len(sources))]))
        f.create_dataset("skip_reason", data=np.array([skipped.get(k, "") for k in range(len(sources))],
                                                      dtype=h5py.string_dtype()))
        f.create_dataset("frequencies", data=frequencies)
        f.create_group("audiograms")
        for key, value in _public_params(params).items():
            f.attrs[key] = value
        if params["filters"]:
            g = f.create_group("filters")
            for key in ("zeros", "poles", "gain"):
                g.create_dataset(key, data=np.asarray(params["filters"][key]))
        f.attrs["neural_audio_version"] = __version__
        f.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f.attrs["complete"] = False
        f.flush()
    except Exception:
        f.close()
        raise
    return f


def _public_params(params: dict) -> dict:
    return dict(octave_shift=params["octave_shift"], frame_length=params["frame_length"],
                sigmoid_factor=params["sigmoid_factor"], time_constant=params["time_constant"],
                custom_filters=bool(params["filters"]))


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
