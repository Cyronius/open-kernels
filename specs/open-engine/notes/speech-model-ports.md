# Speech model verification

Verify the model directory and attention mode in the server startup log. An
older log named `whisper-serve-q8.log` shows a pull of the stock tag's
`model.q4nx`. A filename and an echoed HTTP `model` field cannot establish
which weights ran. Use a GGUF-only directory and request the open engine
explicitly when comparing quants. [Whisper audit](../whisper-v3-turbo.md)

Place an independently recognizable sentence after the encoder-window
boundary and score the *whole* transcript. Both Whisper GGUFs recognized
the last sentence while omitting seven repetitions before it. The FP32 stock
checkpoint made the same omissions within the first window. Compare isolated
utterances, the first full window, and the entire recording before assigning
an error to chunking or quantization. Count the decoder's 448 positions per
window independently of the total number of steps over a long recording.
[Whisper quality fixture](../../../benchmarks/reference/whisper/transcribe.py)

Check the release's graph as well as its tensor types when choosing an
independent reference. Fluid Speech Pro's GGUF follows the Parakeet TDT
layout and omits its additional post-subsampling block. Match the GGUF
against the publisher's C++ runtime and use NeMo separately to quantify
the full model's accuracy on noisy speech. [FluidVoice release notes](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-gguf)
