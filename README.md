# NeuralAudio

This toolbox is an implementation of an auditory model of the cochlea as developed by Shamma et al, first developed in MATLAB by Powen Ru and colleagues (Neural Systems Laboratory, University of Maryland). Their original documentation, containing the theoretical basis of the implementation, can be found [here](http://nsl.isr.umd.edu/Files/auditory.pdf). 

This work was funded by the Dutch Research Council (NWO Grant 406.20.GO.030) and the European Research Council through ERC-2024-SyG NASCE (grant agreement 101167313).

## Installation
This package is available on [PyPI](https://pypi.org/project/neural-audio/) and can be installed using `pip install neural-audio`

The plotting helpers additionally require matplotlib, and the MATLAB reference splitting/reconstruction utilities necessary to run the unit tests for aud2cor require h5py. To install those too, use `pip install "neural-audio[plotting,hdf5]"`

## Key functions
- `wav2aud` permits the user to produce a spectrogram ('audiogram') in which each row is a time frame and each column represents the average spike count carried by one auditory nerve fiber
- `wav2aud_batch` runs `wav2aud` on many sounds (WAV files or waveforms) in parallel worker processes. Results are returned in memory if they fit, or otherwise written as they are computed to a single HDF5 file (requires h5py: `pip install "neural-audio[hdf5]"`). Either way they are read the same way, and `load_batch` reopens a saved file
- `aud2cor` represents auditory information along four dimensions: scale, rate, time and frequency. This outputs a 4D complex-valued array.

### Important to note
 - When filter coefficients were exported from MATLAB as a CSV and loaded in directly, they resulted in filters with significant numerical instability, even when using `sosfilt`. They were then exported in `zpk` format and this seemed to fix the problem, but the reason for this is unclear.
 - The behavior of other filters beyond those produced by the work of Shamma et al has not been tested. While it is possible to load in different filters, the function may not behave as expected. Information on how to use custom filters is available in the documentation and corresponding tutorial (see below).
 - The correctness of the functions was tested against the MATLAB implementation, and numerically corresponds to the MATLAB output within an absolute tolerance of `1e-6 * max(|matlab output|)`. The most recent implementation matches the MATLAB NSL toolbox with a mean relative L2 error of `1.4e-8` across 32 reference cases (ie `‖py − matlab‖ / ‖matlab‖`, averaged over all test cases).

## Tutorials and documentation
Tutorials provide narrative explanations of how functions and their parameters work, alongside sample code and corresponding output. The objective is to help the user get a quick practical grasp of how to use the toolbox. They can be found in the **tutorials** folder. For more details, documentation is also available via [ReadTheDocs](https://neural-audio.readthedocs.io/en/latest/).

### Note on AI usage
Claude Code was used to assist this project. As a result, it is a mixture of manually-written and LLM-written content. Most text descriptions, including the tutorials and docstrings, were manually written due to their technical nature. Claude Code was used to write 'first draft' code which was then manually cleaned up and optimized where possible. Any LLM output, across any domain of the project, is carefully verified for accuracy, to the best of our ability. 

## Known issues
- Custom filters not yet properly supported




