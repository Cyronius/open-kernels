# Whisper large v3 turbo in Phlegm

**Status: draft.** The native worker loads one Whisper-architecture GGUF, the generation configuration and the exported GEMM and FlashAttention images. Phlegm loads the tokenizer, decodes uploaded media with FFmpeg, and keeps the worker resident across requests.

## Run, serve and benchmark

Build the standalone worker from `src/open_whisper` with CMake and build the Phlegm CLI with Cargo. Install the worker next to the CLI or supply `--asr-worker PATH`. XRT must be available to the worker and FFmpeg to the CLI. The model directory contains `model.gguf`, `config.json`, `generation_config.json` and `tokenizer.json`. Put the exported kernel set under `open_kernels` in that directory or supply `--kernels DIR`.

```sh
phlegm run --asr-model MODEL_DIR --audio clip.wav
phlegm serve --asr-model MODEL_DIR --asr-model-name whisper-v3-turbo --port 52749
curl http://127.0.0.1:52749/v1/audio/transcriptions -F model=whisper-v3-turbo -F file=@clip.wav
phlegm bench transcribe --asr-model MODEL_DIR --audio clip.wav --runs 3
```

The transcription endpoint accepts multipart `file`, `model`, an optional language code, greedy temperature 0, and `response_format=json|text`. The default JSON response contains `text`. The speech synthesis convention is JSON `model`, `input`, `voice` and optional `response_format` sent to `POST /v1/audio/speech`, with audio bytes in the response. That route needs a synthesis backend. [Transcription API](https://developers.openai.com/api/docs/guides/speech-to-text) ? [Speech API](https://developers.openai.com/api/docs/guides/text-to-speech)

## Production gates

| Requirement | Implementation status |
|---|---|
| Quant and geometry | Q4_K_M and Q8_0 GGUF on disk. Encoder GEMM weights are tiled BF16. The four-layer decoder uses host INT8 projections and BF16 tied-head refinement. |
| Block processing and context | Each 30-second window covers 3,000 mel frames, 1,500 encoder positions and up to 448 decoder positions. Timestamp predictions select the next window. |
| Device coverage | Convolutions, encoder matrix products, cross-K/V projection and optional FlashAttention run on the NPU. FFmpeg, log-mel preprocessing, encoder elementwise stages, autoregressive decoding and token selection run on the host. |
| Speculation | The decoder currently verifies one token at a time. A batched verifier needs an end-to-end comparison. |
| Feature and quality coverage | Language detection, explicit language selection and long audio are implemented. SRT and WebVTT use predicted segment boundaries. Prompt conditioning, word alignment and temperature fallback are outstanding. No noisy multilingual quality claim. |

## Phlegm measurements

On Windows with a Ryzen AI 9 HX PRO 370, Phlegm served both GGUFs with 131 staged weight buffers and NPU FlashAttention. Q8_0 made 49 errors on 1,150 reference words across 73 clean English clips (4.26% WER). Both GGUFs made one error on the four-clip smoke test and lost seven repetitions in the 33.67-second stress fixture. The Mandarin sample returned Chinese text through the plain-text endpoint. Killing the Q8 worker produced a 503 health response, and the next transcription restarted the worker and returned the original transcript.

Q4_K_M `phlegm bench transcribe` used one warm-up and three timed runs per recording. Warm inference took a median 2.014 s on the short utterance, 1.987 s on 30 s of audio, and 8.953 s on 110.209 s. Timing begins after media decode and model load. Both quantizations consumed all 448 decoder positions and refused the next position. Q8 matched all four sampled FP32 argmaxes. Q4 differed at position 447.

## Prior engine comparison

These measurements were collected with the OFLM runtime before the Phlegm port. The machine was a Ryzen AI 9 HX PRO 370 running Windows. Use Phlegm's own benchmark for product performance. The four original clips come from `hf-internal-testing/librispeech_asr_dummy`,
clean validation, rows 26, 34, 64 and 23. Both quants made one substitution on
the first clip. For the composite, that utterance plays eight times, followed
at sample 480,000 by the fourth utterance. Both reproduced the last sentence
and transcribed only one copy of the first. That gives 30 errors in 41 words,
against eight errors when scoring their isolated utterances with the same
multiplicity. The stock OpenAI checkpoint in Transformers 5.24.1, FP32 on CPU
with timestamped greedy generation, produced the identical whole transcript.
It also collapsed the repetitions when given just the first 30 s. Retain this
fixture as a known model-quality failure. A check of only the last words would
pass while losing most of the recording.

Single-request host observations follow. Runs shared the development machine
and used the performance power setting. These numbers identify expensive
stages. They do not establish a speed ranking between quants.

| GGUF | Audio | HTTP wall | Encode wall | Host decode | Decoder steps |
|---|---|---:|---:|---:|---:|
| Q4_K_M | 30 s English | 6.38 s | 5.16 s | 1.07 s | 138 |
| Q8_0 | 30 s English | 5.36 s | 4.17 s | 1.06 s | 138 |
| Q4_K_M | 110.209 s English | 14.10 s | 9.89 s | 2.69 s | 399 |
| Q8_0 | 110.209 s English | 14.75 s | 10.23 s | 3.00 s | 382 |

The long-file step counts span multiple windows. On the 30 s Q4 request, the
other reported host stages were audio decode 5.8 ms, preprocessing 13.7 ms,
logits copy 22.7 ms, logits processing 25.8 ms, argmax 2.3 ms and token text
decoding 0.9 ms. The encode timer includes host and device work.

For a second Q4_K_M run, Arbiter granted a whole-machine measurement hold.
The already-loaded endpoint received one warm-up request, then three sweeps
in short, medium, long order. The Mandarin clip took 2.60, 3.48 and 2.64 s.
The 30 s English clip took 6.40, 7.66 and 6.52 s (median 4.60× real time).
The 110.209 s English clip took 17.84, 19.07 and 18.92 s (median 5.82×).
All times are client wall clock including HTTP. The wide range across runs
matters when comparing future changes. The logs are in
`.plans/whisper-production/timing/`.

**Decoder boundary.** A standalone probe linked the OFLM release decoder
objects, loaded the Q4 GGUF, and supplied cross-attention K/V from the stock
FP32 checkpoint on clip `1272-135031-0011`. It consumed the start token
50258 followed by `100 + ((position * 131) % 20000)` at positions 1 through
447. Every real logit was finite and every padded logit was negative
infinity. Step 449 raised the position guard. After reset the first step
was bit-identical. Against a stock Transformers forward pass on the same
prefix and encoder output, cosine at positions 0, 127, 255 and 447 was
0.99941, 0.94239, 0.94515 and 0.97642. Both paths selected the same first
three argmax IDs. At 447 the Q4 decoder selected EOS (50257) and FP32
selected token 30. This tests cache bounds and exposes precision drift on
a forced nonspeech token path. Corpus WER measures a different property.
In that four-thread probe, host projections accumulated 1.847 s and attention
0.455 s across 448 steps. Layer normalization took 0.027 s, GELU 0.016 s
and embedding lookup 0.001 s. This makes the projection path the first
decoder target for a device comparison.

Local evidence is under `.plans/whisper-production/` in the test checkout.
The OFLM executable SHA-256 is
`61253ea041754c025f4d06c8e67f9a6d13802d6e6645223bdc75abdddf9d2784`.
The rebuilt `export/final.xclbin` and `export/fa/air.xclbin` hashes are
`155b1543374ec12d3e3c8a81e47316017aa1096182efb98d777ff71cc6c47cc9`
and `0f2d4d944552dd1c97acd9944549d1e2ee03cc89b6a3d4fdc7a49fc6ba7c2619`.
The GGUF SHA-256 hashes are
`c6e172d0074f0fa9440b88247854b50643cd4bb58b8515c797bbed16d858c7df` (Q4_K_M)
and `257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220` (Q8_0).

## OFLM side

Registry and publication changes belong to the separate OFLM effort.

## Other NPU candidates

| Model | Task | Why test it |
|---|---|---|
| Moonshine Streaming Tiny | English ASR | The publisher lists 34M parameters in its architecture table. Its sliding-window encoder targets short utterances. OFLM commit `5050f1d2` provides CPU reference tensors and GGUF maps. The saved CPU run made two errors on the same 24 words. Measure latency to first text on-device. [Model card](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny) |
| Whisper Tiny | Multilingual ASR | A small Whisper-family comparison at 39M parameters. Its smaller geometry and frontend need their own export. [Model card](https://huggingface.co/openai/whisper-tiny) |
| Fluid Speech Pro | Multilingual ASR | A 630M-parameter FastConformer/TDT checkpoint for 25 European languages, CC BY 4.0. Its 941 MB Q8_0 GGUF uses the Parakeet layout. Reuse the Parakeet CPU reference procedure in `5050f1d2` and capture Fluid's own golden outputs. The published GGUF omits the extra block after subsampling and clean mode. The publisher reports 3.47 WER for Q8_0 on its version comparison. No XDNA measurement yet. [GGUF release](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-gguf) |
| Kokoro | TTS | 82M parameters. OFLM already has a served CPU implementation on its feature branch, giving an independent output and timing baseline for an NPU port. [Model card](https://huggingface.co/hexgrad/Kokoro-82M) |
