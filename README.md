# VideoReader

A small local-first video reading workflow for humans and AI assistants. It reuses yt-dlp, Whisper/faster-whisper and FFmpeg rather than implementing a new downloader or speech recognizer. Outputs source captions or timestamped speech recognition, plus on-demand still frames. No summarization model, API key, or hard-coded user environment.

Bilibili sources (including BV IDs and short links) use direct yt-dlp connections for metadata, captions and media, bypassing inherited system and environment proxies. There is no automatic proxy fallback. Other platforms retain their existing network behavior.

## Agent skill

The distribution includes the portable [VideoReader skill](skills/video-reader/SKILL.md). Install the complete `skills/video-reader/` directory in your client's supported Agent Skills location, or make that skill discoverable from the project. Configure the existing MCP server or point the client to the installed CLI. The skill description tells the agent **when to activate** for audio and video requests; it is not just a command reference. It does not contain machine-specific settings or require a particular local executor.

## Setup

Python 3.10+. Existing installations are reused. Run:

```sh
python video_reader.py doctor
```

Install **only the missing components**:
- Online video support: `python -m pip install yt-dlp`
- Local speech recognition (choose one): `python -m pip install faster-whisper` or `python -m pip install openai-whisper`
- Frames: reuse PyAV and Pillow when installed (`python -m pip install av Pillow` only if missing). FFmpeg on PATH remains the fallback and is still needed for audio operations; ffprobe is optional.
- Optional local MCP: `python -m pip install mcp`

The `doctor` output includes a `capabilities` table in JSON form:
each entry identifies missing packages, required system tools, and local
weights for that feature. Basic visual/audio observation does not require
the optional tracking, recognition, retrieval or separation models. A
`ready` status checks package discovery and model files, not a full
inference test. Install only the components needed by your workflow.

Whisper weights are separate from the Python package. Existing Hugging Face cache snapshots and existing OpenAI Whisper .pt files are detected, as are complete model directories or .pt files under `models/` beside the script. You can supply `--model /path/to/model` or set `VIDEO_READER_MODEL` (a CTranslate2 model directory with its tokenizer and vocabulary, or a Whisper .pt file). Additional model directories can be configured with `VIDEO_READER_MODEL_DIRS`, using the OS path separator. **The reader never silently downloads weights.** If you do not have a model, prepare one explicitly, for example with `hf download Systran/faster-whisper-small`. A multilingual small model is a reasonable baseline; larger cached models may be selected explicitly. NVIDIA CUDA is used if available, with a CPU fallback for faster-whisper. Existing CUDA libraries are reused.

## Commands

For a persistent machine-specific model selection shared by CLI and MCP, create an ignored `video_reader.local.json` beside the script, containing `{"model": "/absolute/path/to/existing/whisper.pt"}` (or the path to a faster-whisper model directory). Explicit `--model` and `VIDEO_READER_MODEL` take precedence. Do not distribute this local configuration with the project.

Run from this directory, or invoke the script by absolute path.

```sh
python video_reader.py inspect BV1hMsH6CESP
python video_reader.py read BV1hMsH6CESP --language zh
python video_reader.py read "https://example.com/video"
python video_reader.py read "/path/to/local.mp4"
python video_reader.py read "/path/to/local.mp4" --force-asr --model /path/to/model
python video_reader.py frames BV1hMsH6CESP --at 0:15 1:00 2:30
python video_reader.py transcript /path/to/segments.json --start 00:30 --end 02:00
```

Use `--cache-dir /path/to/cache` **before** the command or set `VIDEO_READER_CACHE`. Default: `.video-cache` beside `video_reader.py`, shared by CLI and MCP regardless of the working directory. The read command returns a JSON manifest containing metadata, recognition source, and paths to timestamped `transcript.txt`, structured `segments.json`, and original captions if available. Read a portion with the transcript command. Frames returns JPEG paths for a vision client to open. It does not send data to any AI API.

The online reader first tries platform captions (matching an explicitly requested language where possible), then uses local ASR if captions are unavailable or unreadable. `--force-asr` skips captions. Audio is downloaded without full video where possible; video is downloaded only for frame requests. The original subtitle track is preserved; automatic captions may contain repeated text. Cache is keyed by URL or local file identity and transcription settings. `--refresh` rechecks captions/metadata and recomputes the transcript; cached media is reused. Remove the specific cache entry to redownload media.

Supports sites supported by the installed yt-dlp version, direct HTTP(S) video URLs, BV IDs and local media. Sites may require authentication or break when their APIs change. Optional `--cookies` takes an explicitly provided cookie file; browser credentials are not collected automatically. Bilibili's danmaku is not treated as speech captions. Playlists are not processed as a batch.

## Browse videos and participate in Bilibili

The separate `browse` / MCP `browse_videos` operation discovers content
without downloading or analyzing media. It supports homepage recommendations,
popular videos, related videos, keyword search, uploader submissions, video
details, comments, and time-filtered danmaku. Returned BV IDs are directly
usable by `observe` / `observe_media`.

```sh
python video_reader.py browse
python video_reader.py browse home --page 2
python video_reader.py browse search --query "动画"
python video_reader.py browse related --source BV1hMsH6CESP
python video_reader.py browse uploads --source BV1hMsH6CESP
python video_reader.py browse comments --source BV1hMsH6CESP
python video_reader.py browse danmaku --source BV1hMsH6CESP --start 120 --end 180
```

Use the returned `next_page` when available. Search and comment page sizes
can be controlled by the site. The danmaku XML endpoint returns a public
snapshot, not the complete history. Anonymous search and uploader access
may be restricted even when home recommendations work. Report restrictions;
do not circumvent login, verification, or rate limits.

Identical browse requests reuse a short-lived local cache (25–180 seconds
depending on the mode). Logged-in results are scoped to the verified account;
arbitrary imported cookie sessions are not persisted in the browse cache.
The CLI and MCP share request pacing and pause new browse requests after
an explicit access restriction. No automatic retry or alternate account
is used to continue a restricted request. Existing cached data remains available.

### Optional dedicated account

The account adapter uses the existing Playwright and psutil installations and a normal
Chromium browser (Edge on Windows by default), rather than depending on the
archived bilibili-api-python SDK. No browser credentials are collected from
the user's ordinary browser. Run locally in an interactive terminal:

```sh
python video_reader.py bili-account login
python video_reader.py bili-account status
python video_reader.py bili-account browser
python video_reader.py browse home --account
```

Log into the dedicated browser via Bilibili's normal login UI. The isolated
browser profile lives in the ignored `.bilibili-profile/` directory, or
`VIDEO_READER_BILIBILI_PROFILE` if configured. It must not be copied to a
public repository. `VIDEO_READER_BROWSER_CHANNEL` selects an existing
compatible installed browser; install Playwright only if missing and needed.
The account ID returned by `status` identifies the intended account.
Browsing alone does not report fabricated playback or watch history.

The dedicated browser is a normal, independent application. Subsequent
tools attach over Playwright's local CDP connection and disconnect without
closing any page or browser window. The debugging listener is bound to
loopback and its ownership is checked against the dedicated profile process;
do not share or expose that endpoint. Close the dedicated browser normally
to end the session. If an older dedicated browser is already open without
an attach endpoint, close that window once and run `bili-account browser`.
Never attach this adapter to the user's ordinary browser profile.

MCP `bilibili_account_action` and CLI `bili-account` accept like, favorite
(explicit folder name), follow (author ID or BV), comment, danmaku (time
within the video), dynamic, upload, and open. The MCP default only previews
the exact operation; a confirmed operation requires the matching account
ID, explicit user approval, and local confirmation. Example previews:

```sh
python video_reader.py bili-account comment --source BV1hMsH6CESP --text "Example"
python video_reader.py bili-account danmaku --source BV1hMsH6CESP --time 15 --text "Example"
```

In an interactive local terminal, add `--account-id ID` to review and
execute the operation. Direct interaction uses the normal site controls,
and a definitive platform response is required to report a successful
submission. Dynamic/video publication opens the native form for local
review and final submission; it is not an unattended publisher.
Video upload accepts `--file`, `--title`, `--description`, `--tags`
and requires the file to be inside the explicitly configured
`VIDEO_READER_BILIBILI_UPLOAD_ROOT`. Complete additional mandatory
publication metadata on the official page. Do not repeat an unverified
write automatically. The optional account features need end-to-end
validation with the user's authorized account before relying on them.
For developer-authorized unattended publication, use Bilibili's
[open platform](https://open.bilibili.com/doc/) after application approval.

## Speaker diarization and audiovisual evidence

### Adaptive observation

Use `observe` (MCP `observe_media`) for ordinary observation. Scope and
precision are selected together. Supply only the time range, modality or
region relevant to the task; there is no separate precision setting.

```sh
python video_reader.py observe VIDEO_URL_OR_BV_ID
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 26 --end 30 --focus visual
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 90 --roi 0.1 0.31 0.8 0.1
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 90 --end 92 --focus sound
python video_reader.py raw-audio VIDEO_URL_OR_BV_ID --start 90 --end 92
```

The default scans each decoded native video frame at reduced resolution,
measuring adjacent and accumulated changes in local blocks and the whole
image. It keeps a small selection of actual representative frames, including
both sides of prominent changes, without storing every frame. Exact
presentation timestamps, detected change intervals and the frame-by-frame
measurement trace are retained. All detected intervals are searchable through
the timeline, even if no preview frame was retained. Detail frames use
higher-resolution source pixels. Audio is scanned in contiguous windows,
measuring all decoded PCM in roughly 20 ms blocks (peak, level and spectral
change). Speech activity and transient candidates guide selective recognition.
These low-cost measurements can still miss subtle or semantic changes.
Observation is bounded to 120 seconds per page (60 seconds for motion);
`next_start` and `requested_end` identify the remaining range.
A start time alone requests a single visual instant; audio
requires a nonempty interval. Selected-region motion coordinates are relative
to that region. A single timestamp means the decoded frame at or after it.

Use `timeline` / `read_timeline` to reuse earlier evidence and examine
coverage. For deeper inspection, use the existing direct frame, crop, OCR,
motion and tracking tools, or `raw-audio` / `raw_audio` for per-channel waveform
and linear-frequency spectrogram evidence without a recognition model.
`listen_clip` returns decoded PCM to an audio-capable client. The reader
preserves failed or ambiguous recognition as warnings; it does not substitute
another reasoning model. User time/region/modality limits constrain analysis,
although some media platforms still require a full-track transfer. No model
downloads are triggered by observation.

Visual, auto, motion and text observation share the same native change
scan when the interval and region match. Text observation recovers only
the selected frames that require higher resolution before running OCR.
Focused audio excerpts reuse fully observed native PCM cached for a
larger interval when the requested start lies on the same sample grid.
Clock-origin uncertainty is preserved; resampled, missing, incompatible
or off-grid audio falls back to the normal decoder. These optimizations
do not change the native sampling or model inference settings.

### Audio and video clocks

Audio excerpts are placed on the decoded PTS timeline, preserving native
sample rate and channels; full-recording ASR and diarization reuse a
16 kHz mono version of that same clock. `audio_timing` records decoded
coverage, missing ranges, timestamp rounding, and any discarded overlap.
Missing samples are zero-filled to preserve timing, not treated as observed
silence. Older audio artifacts retain their legacy/unverified clock label.
`audio_video_clock` in combined observations and timeline queries describes
whether the retained tracks have a shared container PTS origin. Independently
downloaded streams remain uncalibrated unless a common clock is established;
matching durations alone do not prove audiovisual synchronization.

### Cross-modal retrieval

Use the existing timeline query to find an utterance, visible subject or
sound label by meaning as well as literal text. No extra search mode is
required.

```sh
python video_reader.py timeline VIDEO_URL_OR_BV_ID --query "game character"
python video_reader.py timeline VIDEO_URL_OR_BV_ID --start 26 --end 30 --query "game character" --kind frame
```

`observations` contains the existing exact matches. The first query page
also includes `semantic.text_matches` and `semantic.image_matches`, ranked
separately by cosine similarity, and the corresponding scoring coverage.
The local multilingual E5 encoder searches speech, OCR and audio classifier
labels across languages. The CLIPSeg backbone supports English visual
descriptions of retained frames and crops. Focused sound queries additionally
compare actual waveforms with CLAP, in its separate audio/text embedding
space. Unfiltered queries and short unfiltered
time ranges include `associations`: nearby speech, frames, motion, object
tracks and sound evidence, with temporal gap and overlap. These are
candidate associations on the nominal source clock, not verified
audiovisual synchronization or causal links.

The encoders run only against retained evidence. They do not download media,
caption images or automatically analyze unseen intervals. A semantic query
can score up to 4096 distinct texts and 256 image assets per modality;
coverage reports when the candidate set was reduced. Ranked neighbors are
not confirmed semantic matches. Embeddings are cached by content and model
identity in the existing SQLite index and the encoders use the model pool.
Missing models leave literal search and temporal associations available.

For multilingual text retrieval, use the local quantized ONNX export of
[Xenova/multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small)
with `tokenizer.json` and `onnx/model_quantized.onnx` in
`models/multilingual-e5-small/`. For image retrieval, reuse a complete local
CLIPSeg checkpoint directory (tested `CLIPSegForImageSegmentation` PyTorch
checkpoint and tokenizer files). Set `text_embedding_model` and
`image_embedding_model` in the ignored local configuration if the models
are stored elsewhere. No weights are bundled or downloaded at runtime.

### Raw sound retrieval

Use the existing sound-focused timeline query to search by an English
description, or compare a known audio interval with other retained clips.

```sh
python video_reader.py timeline SOURCE --kind sound --query "footsteps"
python video_reader.py timeline SOURCE --kind sound --reference 89 91
```

`semantic.audio_matches` contains CLAP scores from actual decoded PCM,
separate from exact classifier-label matches and text-embedding scores.
The reader proposes overlapping 2, 5 and 10-second clips within retained
PTS-aligned audio ranges; shorter complete ranges are also eligible.
Missing samples are excluded, native-rate audio is preferred, and up to
four distinct audible channels are compared individually. Resampling to
48 kHz and short-clip repeat padding follow the model's input requirements.
English descriptions use the standard CLAP sound prompt.
Reference queries use an observed interval of at most 10 seconds.
The highest-scoring results include playable PCM excerpts. The candidate
set is paged with the existing limit/offset and next_offset; per-page
rankings do not constitute exhaustive sound detection. Embeddings are
cached, and neither search nor model loading downloads media.

Focused audio/sound observation additionally measures 10 ms multiband
energy excursions separately for each observed channel and contiguous
PTS range. The retained `sound-events.json` records candidate active
intervals, frequency bands, onset/offset measurement brackets, and
scope-censored endpoints. Missing audio is excluded from the background
floor. The acoustic timeline indexes these intervals. Sound retrieval
also scores eligible measured intervals (80 ms to 10 s), in addition to
the existing fixed context windows, and returns their boundary evidence
separately from CLAP similarity. Very short intervals remain available
as acoustic candidates; fixed windows preserve a search route for
sustained sounds without a detectable transition. Acoustic excursions
are not semantic source boundaries; low-contrast, continuously active,
and overlapping sounds may be unresolved.

The optional backend reuses ONNX Runtime, the Transformers CLAP feature
extractor and the tokenizer library. Use the quantized audio and text
exports from [Xenova/clap-htsat-unfused](https://huggingface.co/Xenova/clap-htsat-unfused)
(base model [laion/clap-htsat-unfused](https://huggingface.co/laion/clap-htsat-unfused),
Apache-2.0). Place `config.json`, `preprocessor_config.json`, `tokenizer.json`,
`onnx/audio_model_quantized.onnx` and `onnx/text_model_quantized.onnx`
under `models/clap-htsat-unfused/` (or use `VIDEO_READER_AUDIO_EMBEDDING_MODEL`
or the ignored local configuration key `audio_embedding_model`).
The tested exports are from revision
`c28f2883575e590e04d3146ff0713c2448d691ba`. Keep weights separate from
the source release. Missing weights preserve the existing label search.

### Goal-directed observation

Use `observe` / `observe_media` with `query` to search a particular modality,
`anchor` to reuse a returned evidence or object ID, or `reference=[A,B]`
(`--reference A B` in the CLI) to retrieve similar sounds or actions.
The calling agent chooses the next operation and scope from the evidence.
The observer acquires missing coverage as needed; `timeline` alone searches
retained evidence. Follow both `next_start` and retrieval `next_offset`
when the task requires additional pages. Overlapping candidates are not
necessarily distinct events. Object-guided audio supplies temporal evidence
and comparison excerpts, not a verified causal source assignment.

### Ordered video sequences

Use `observe --focus sequence --start A --end B` to obtain chronological
frames and signed image-motion measurements in a window of up to 12 seconds.
Short windows containing at most 24 frames retain every decoded frame;
longer windows combine uniform samples with native change candidates.
The `temporal` result uses every decoded native frame to build time-weighted
appearance, variation, luminance-change-rate, signed motion, dominant-transform
residual and time-slice views. Numeric fields and their actual pair timestamps
remain in `temporal-fields.npz`, including local directional histories for
every native pair with their valid support fractions. A chronological
motion-phase preview uses a shared speed scale, so opposite directions in
different parts of the interval remain visible even when their full-window
average cancels. The bins are time slices, not inferred action boundaries.
The structure preview exposes spatial differences in supported local motion
and temporal spectra of luminance and two color-opponent signals. The
numeric fields include contrast support, peak frequency, amplitude, spectral
concentration, phase and candidate support on the local grid. Frequency
analysis uses every decoded frame's actual timestamp, with bounded
interpolation and at least three observed cycles; large timing gaps or
changing geometry suppress spectral estimates. Phase comparisons require the
same signal and frequency. These maps can expose motion-defined boundaries,
periodic flicker and changing textures without identifying a semantic object.
These derived representations supplement
the original frames; flow is an estimate and may fail on cuts, occlusion,
low texture or complex motion. Change rate is not a periodic frequency estimate.

```sh
python video_reader.py observe SOURCE --focus sequence --start 26 --end 28
python video_reader.py frames SOURCE --range 26 28
python video_reader.py timeline SOURCE --kind clip --reference 26 28
python video_reader.py timeline SOURCE --kind clip --query "a character walking"
```

Clip candidates come from previously observed native-frame intervals.
Reference matching uses ordered appearance and signed optical flow with
constrained dynamic time warping. Text-to-clip ranking requires a complete
local `microsoft/xclip-base-patch32` checkpoint under
`models/xclip-base-patch32` or the configured `video_embedding_model` path.
It uses English action descriptions and eight ordered samples per candidate.
Clip search returns candidate-page coverage and `next_offset`; scores are
not confirmed action identities. Inspect the matching interval itself.
For direct native-frame access use `frames --range A B` (MCP `video_frames`
with start/end), optionally with ROI. Pages contain up to 24 successive
frames; continue at `next_start` without changing the requested end.

### Runtime model reuse

Within a running process, perception models are loaded only when first needed.
Whisper, SAM2, the local speech and vocal separators, RapidOCR, audio tagging,
and sherpa-onnx speaker embeddings reuse their loaded instances while
keeping recognition streams and video-tracking memory request-specific.
Native sherpa-onnx diarization runs in an isolated recording worker because
some inputs can crash the native library. On failure, existing VAD,
speaker embeddings and scikit-learn clustering provide a fallback without
overlapping-speaker separation.
The shared pool bounds retained model families and checks available memory
before GPU allocation. Under pressure it retires least-recently-used models;
when supported, CTranslate2 Whisper can park its weights in host RAM and
restore them to CUDA without rereading the checkpoint. Automatic device
selection can fall back to CPU; explicit device requests remain explicit.
Reservations are estimates, not guaranteed memory limits.

This is process-local reuse, not an extra background service. A persistent
MCP server reuses models across tool calls; a CLI invocation reuses them across
its own processing windows, but separately launched CLI processes start cold.
No models are preloaded or downloaded, and no new usage flags are required.

### Audio source separation

When the observation goal is overlapping speech, vocal detail, or background
sound, `observe` / `observe_media` automatically selects the corresponding
local separator. Ordinary observation does not run source separation.

#### Optional prompted separation (SAM-Audio)

Only use this optional backend for a requested target sound that ordinary
observation cannot isolate. It is not part of the standard installation.
Reuse an existing local SAM-Audio inference environment and a local T5-base
encoder; the reader does not download or install either at runtime.

```sh
python video_reader.py observe SOURCE --start 26 --end 30 --focus separate --query "footsteps"
python video_reader.py observe SOURCE --start 26 --end 30 --focus separate --reference 26.5 27
python video_reader.py observe SOURCE --start 26 --end 30 --focus separate --roi 0.1 0.2 0.4 0.5
```

The matching MCP call is `observe_media(..., focus="separate")`.
Supply an explicit interval (up to 12 seconds), and a sound description,
positive example span within that interval, fixed region, or retained
object-track ID (`anchor`). These prompts can be combined, except that a
fixed region and a tracked object are alternative visual prompts. Masks
use retained contours where available, otherwise observed boxes; missing
or ambiguous tracking samples are not extrapolated. The result contains
both generated target and residual estimates, not verified source tracks.
Speech/prosody analysis on an estimated stem remains a separate request.

Setup, only when needed:

* Use the official [SAM-Audio](https://github.com/facebookresearch/sam-audio)
  inference runtime in a compatible Python environment. For Windows, the
  [community compatibility implementation](https://github.com/ethanfel/ComfyUI-SAM-Audio/tree/3cfbd03da3019c7252ba13efd5694b1b2ff487e5)
  provides inference-only dependency setup and import adapters. Use its
  documented install process in the chosen environment if required; set
  `sam_audio_compat_dir` to that checkout to use its import compatibility
  without running ComfyUI.
* Configure `sam_audio_model` to a local SAM-Audio checkpoint directory
  (config.json and checkpoint.pt) and `sam_audio_t5` to a local T5-base
  directory (config.json, model.safetensors, tokenizer.json, spiece.model).
  Small-TV is the suggested starting model. Existing recognized model
  directories and Hugging Face cache snapshots are discovered locally.
* The environment equivalents are `VIDEO_READER_SAM_AUDIO_MODEL`,
  `VIDEO_READER_SAM_AUDIO_T5`, and `VIDEO_READER_SAM_AUDIO_COMPAT_DIR`.
  `sam_audio_device` in the ignored local config can be auto, cuda or cpu.
  The optional capability in `doctor` reports missing setup. No model is
  loaded during the check or during ordinary observation.

The model uses its upstream single-candidate inference with explicit
prompts; extra span-prediction and ranking models are not loaded. Model
weights remain separate from the source distribution and subject to their
original licenses. Actual separation accuracy depends on the mixture and
prompt; the optional inference runtime must be validated after installation.

```sh
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 89 --end 93 --focus overlap
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 89 --end 93 --focus vocals
python video_reader.py observe VIDEO_URL_OR_BV_ID --start 89 --end 93 --focus background
```

The first goal uses an existing Asteroid ConvTasNet checkpoint with its
companion configuration. Supported checkpoints have two or three output
sources, `sep_clean` or `sep_noisy` tasks, and an 8 or 16 kHz configuration.
The tested checkpoint is
[JorisCos/ConvTasNet_Libri3Mix_sepclean_16k](https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k).
Place the existing `pytorch_model.bin` and `config.json` in
`models/speech-separation/`, set `VIDEO_READER_SPEECH_SEPARATOR_MODEL`, or
configure `speech_separator_model` in the ignored local JSON. Existing
recognized sibling model directories and the local Hugging Face cache are
also checked. The checkpoint is loaded with `weights_only=True`, and the
upstream `separate` method supplies amplitude normalization. The companion
configuration supplies the training sample rate (the tested old checkpoint's
serialized rate is inconsistent with its 16 kHz training configuration).
Weights are not included in the distribution; review the upstream license.

Vocal/background separation uses sherpa-onnx's UVR interface. If authorized
and needed, obtain `UVR_MDXNET_9482.onnx` from the official
[source-separation-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/source-separation-models),
place it in `models/source-separation/`, or configure the local path using
`VIDEO_READER_VOCAL_SEPARATOR_MODEL` or `vocal_separator_model`. Use the
sherpa-onnx-compatible model with its required metadata, not an arbitrary
UVR ONNX file. This adapter requires local weights and has not been
end-to-end verified in the initial environment. `doctor` reports discovered
weights. Missing weights return the original audio excerpt and a warning;
there is no automatic download.

Output estimates have source-relative timing, PCM files, level measurements,
and waveform/spectrogram previews. For selected voice estimates, local VAD
and pYIN provide speech intervals and pitch measurements. `listen_clip`
opens individual stems; `timeline` indexes their measurements. A fixed
three-output checkpoint does not prove three people are speaking, and stem
numbers do not identify people across windows. Reconstruction checks reject
grossly inconsistent outputs, but reconstruction is not a separation-quality
metric. Non-vocals combine background music and other sounds, not individually
identified instruments or effects. Separation is paged at 12 seconds for
overlap, or 30 seconds for vocals/background, and never extends the requested
interval. Only selected stems receive detailed observation. The raw mixture
and the complete cached measurements remain available for verification.

For detailed speech delivery, use `observe --focus prosody --start A --end B`.
It aligns ASR words with durations, pauses, relative RMS level and estimated
fundamental frequency. To analyze a separated voice, pass its returned WAV
path to the same `observe` command with `--focus speech` or `--focus prosody`.
Times are relative to the original media, not the stem; omitting both times
reads the entire stem. The MCP `observe_media` accepts these same inputs.
Full pitch measurements are kept in the detail manifest, and word-level
measurements are searchable in the timeline. Acoustic contrasts are evidence
of delivery, not definitive labels for linguistic stress or emotion.

### Batched frames and presentation timestamps

The default `frames` backend uses the existing PyAV/Pillow installation.
It opens the video once, decodes nearby requests sequentially, and seeks for
distant requests. Results preserve the caller's order and deduplicate identical
millisecond cache keys. Complete frame-cache hits do not reopen or download the
media. `--backend ffmpeg` (or the existing `--ffmpeg` option) keeps the original
compatibility path; `--backend pyav` requires PyAV rather than falling back.

`time` and `requested_time` remain the requested source time. `actual_time`
is the selected frame's presentation time relative to the container start
(stream start if container start is unavailable). The selection is the first
frame at or after the millisecond-rounded request, not a nominal FPS estimate.
`pts`, `time_base`, `pts_time`, `timeline_origin`, `origin_kind`, and
`offset_seconds` preserve provenance. A fallback or unverified legacy JPEG has
`actual_time: null` rather than a fabricated timestamp. A zero origin is marked
as assumed if no container/stream origin is known. These timestamps refer to
the actual downloaded video stream; separately downloaded audio/video tracks
may still have different offsets and need further synchronization checks.

JPEGs keep their existing names. Timestamp sidecars are validated against the
image and share its cache retention unit. Old JPEGs are upgraded on demand,
not duplicated into a second cache. Contact sheets label the actual decoded
time when available and mark request-only time with `~`.

### Visual motion, source-detail crops, and selected-region tracking

These tools reuse PyAV, Pillow and the OpenCV implementation already supplied
by the vision dependencies. The optional SAM 2.1 tracking backend uses local
weights only; no object-detection or tracking model is downloaded automatically.

```sh
python video_reader.py crop VIDEO_URL_OR_BV_ID --at 90 --roi 0.1 0.31 0.8 0.1
python video_reader.py motion VIDEO_URL_OR_BV_ID --start 26 --end 30 --step 0.25
python video_reader.py track VIDEO_URL_OR_BV_ID --start 89 --end 91 --roi 0.63 0 0.35 0.07 --step 0.1
```

The corresponding MCP tools are `crop_frames`, `scan_motion`, and `track_region`.
All ROI values are normalized `[x,y,width,height]` on the displayed frame.
Open returned crops and preview sheets using `view_frame`. `crop` operates on
the actual acquired video's decoded pixels before resizing, never on an
already-downscaled contact sheet. It does not upscale or recover details lost
in the acquired stream. `max_edge` defaults to 1920 (maximum 4096).

`motion` measures dense Farneback flow and estimates a dominant affine
transform with Lucas–Kanade feature tracking and RANSAC. It reports fit
support, raw displacement, residual motion (if the fit is valid), normalized
region candidates in the earlier frame, and actual frame-time intervals.
Motion previews select several high-change samples. A dominant transform can
come from foreground motion; it is not proof that a camera moved. Sampled
content-change candidates are marked as potentially unreliable; scene cuts,
occlusion and large gaps can make flow invalid. Use `scenes` for a more
complete shot-boundary scan and `crop` or denser sampling to investigate a region.

`track` defaults to the local SAM 2.1 streaming video-segmentation backend
when available. It uses upstream Transformers video memory and returns a
sampled mask trajectory, simplified normalized contours, bounding boxes,
centroids, mask area, and object-presence logits. When a target is lost, the shot changes,
or a periodic appearance check detects substantial drift, the reader searches
the full frame rather than assuming the target stays near its last position.
Only the initial prompted mask and explicit correction masks become references.
The bounded reference gallery is separate from the changing video memory.
It reuses OpenCV masked template matching and SIFT/RANSAC geometry, with
SAM2 image-encoder feature correlation as a fallback. A proposed match is
segmented again and checked against the stored reference. Accepted matches
restart tracking automatically; ambiguous or missing matches keep searching.
This is a reference-matching adapter, not a trained identity classifier or
the complete PerSAM implementation. It uses no additional model weights.
Search retries are spaced by about 0.4 seconds of source time, subject to the
requested sampling grid. The manifest records reference times, candidate scores,
verification results and automatic reacquisition events. The scores and
thresholds are heuristic and not calibrated identity probabilities.
Use `--correct T X Y W H` to reinitialize with a verified box at a later
source time (up to eight corrections); this starts fresh model memory.
The MCP equivalent is `corrections=[{"time": T, "roi": [X,Y,W,H]}]`.
Both backends now check shot-change candidates on native frames via
PySceneDetect/PyAV rather than the sparse tracking grid.

For SAM 2.1, reuse an existing PyTorch/Transformers environment supporting
`Sam2VideoModel` and `Sam2VideoProcessor` (tested Transformers 5.3.0,
PyTorch 2.9.0, CUDA on RTX 4090). An existing complete Hugging Face cache
snapshot can be used directly. Otherwise obtain the official
[facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)
Transformers files (Apache-2.0): `model.safetensors`, `config.json`,
`processor_config.json`, `preprocessor_config.json`, and
`video_preprocessor_config.json`. Place them in `models/sam2.1-hiera-tiny/`
or set `VIDEO_READER_SAM2_MODEL` to the local directory. The original
`.pt` checkpoint is unnecessary. No network access is used to load them.
The model is reused within a running MCP process, but each tracking request
gets fresh video memory. Use `--tracker sam2 --device auto` (or `cuda` /
`cpu`) to select the backend explicitly.

The classical OpenCV tracker remains available via `--tracker mil`,
`kcf`, or `csrt` if installed. It stops at a native-frame shot-boundary
candidate, loss, or substantial appearance drift. Unlike SAM2, it
does not produce object masks or automatically reacquire lost targets.
Both systems can drift; inspect the preview, especially after a large viewpoint
or appearance change. Visually indistinguishable objects cannot be uniquely
identified from appearance alone. Automatic reacquisition is an operational
visual match, not proof of object identity or semantic action. Presence logits
and appearance correlations are evidence rather than calibrated probabilities.

Motion is bounded to 60 seconds and 360 samples per call, tracking to 30
seconds and 360 samples. Both retain actual decoded timestamps and observed
coverage. Exact repeated requests reuse cached manifests and images; only
selected previews are saved, not every frame used for analysis. Their
artifacts participate in the normal cache retention and size policy.

### Automatic object discovery and tracking

Use `observe --focus objects` (MCP `observe_media(..., focus="objects")`)
when the question needs multiple objects or regions without specifying a
starting box. A single timestamp returns discovery results; an interval
tracks the retained masks and periodically discovers newcomers. The current
backend uses the existing SAM2.1 Transformers checkpoint, the upstream
mask-generation pipeline and native multi-object video memory. It does not
require YOLO, ByteTrack, ComfyUI, another interpreter, or a detector download.

```sh
python video_reader.py observe SOURCE --start 26 --end 28 --focus objects
python video_reader.py timeline SOURCE --kind object --query "game character"
```

The output provides anonymous track IDs, actual frame times, region
crops and annotated previews. Object crops can be searched using the optional
existing image encoder; track rows can be retrieved by their exact object ID.
The complete sampled trajectory and discovery passes are stored in the
manifest. Short intervals (up to two seconds) retain every native frame;
longer intervals inspect native-frame changes and track densely during
motion, with sparse updates during relatively stable portions. Each page
is bounded to 12 seconds and 192 tracked frames. Active-mask capacity grows
with actual proposals and available host/GPU memory; 64 is a safety
ceiling, not a fixed allocation. Memory exhaustion retries with a smaller
capacity before an automatic device fallback. Capacity estimates, omitted
proposals and deferred carried tracks are reported explicitly.
Sampling coverage, untracked proposals, lost-mask observations and
overlapping-box contact candidates are reported explicitly. Contact
candidates are evidence for reviewing continuity, not confirmed swaps.
Continue at `next_start`: the reader restores visible masks
from an unambiguous adjacent cached page and seeds the native tracker with
the same IDs. This portable boundary record contains numeric arrays, not
pickled Python or GPU session objects. A shot cut or uncertain boundary
starts new IDs. Masked appearance crops and the existing SIFT/RANSAC matcher
can link reappearing objects to earlier tracks within the same source.
Links retain their evidence and ambiguity instead of merging track IDs.
Cross-shot identity and semantic object classes are not established by
class-agnostic masks; use selected-region tracking to investigate a target.

For distribution, use the standard SAM2 model directory described above
or `VIDEO_READER_SAM2_MODEL`. Keep the local configuration, cache, and model
weights separate from the source release. SAM2 is Apache-2.0; retain the
upstream license and notices if redistributing its weights. The standard
Transformers 5.3.0 / PyTorch 2.9.0 vision stack is the tested environment;
CPU selection is supported, with substantially slower inference expected.
No machine-specific applications or implicit dependency installation are
part of this backend.

### Reused visual engines

For new environments, `python -m pip install -r requirements-vision.txt` installs
[RapidOCR](https://github.com/RapidAI/RapidOCR) and
[PySceneDetect](https://github.com/Breakthrough/PySceneDetect) with the shared
headless OpenCV backend. In existing environments, use `doctor` and install
only missing packages; never install two OpenCV variants together. PySceneDetect
0.7 has a dedicated `scenedetect-headless` distribution.
RapidOCR 3.10.1 includes the default recognition weights; VideoReader explicitly
selects these local files and does not download models on first use.
Use the upstream engine directly rather than reimplementing recognition or
scene detection algorithms.

```sh
python video_reader.py scenes VIDEO_URL_OR_BV_ID --start 0 --end 60
python video_reader.py ocr VIDEO_URL_OR_BV_ID --at 15 30
python video_reader.py ocr VIDEO_URL_OR_BV_ID --at 15 --roi 0 0.6 1 0.4
```

The matching MCP tools are `detect_scenes` and `read_ocr`. Scene results contain
shot boundaries and candidate sample times, not semantic descriptions.
OCR returns text candidates, scores and full-frame normalized polygons.
The optional ROI is normalized x, y, width, height. Both commands reuse the
existing media/frame cache. Scene scans are cached by interval, and OCR by
image content and region, so repeating or rearranging a batch does not require
running the same recognition again.

### Unified evidence timeline

```sh
python video_reader.py timeline VIDEO_URL_OR_BV_ID --start 26 --end 30
python video_reader.py timeline VIDEO_URL_OR_BV_ID --query "keyword"
```

The MCP equivalent is `read_timeline`. It automatically discovers existing
evidence files and incrementally updates a per-source SQLite index; there is
no separate indexing command. Queries do not download media, invoke models,
or rebuild unchanged results. Optional kind filters and pagination keep the
response small. Literal substring search uses SQLite FTS5 trigram when
available, with a portable substring fallback for short terms or SQLite
builds without that extension.

The timeline merges exact duplicate observations, groups identical
utterances with distinct speaker/recognition hypotheses, and keeps the
source paths and measurement details available. It reports actual frame
times where known and distinguishes sampled points, sample intervals,
classifier windows, and the extent of existing evidence. An unobserved
interval is not evidence of absence. Use the returned times to inspect
missing visual/audio details with the normal observation tools.

The original evidence files remain authoritative. The index is disposable
and participates in normal cache retention; it automatically discovers new
and changed evidence and drops records for evicted files on the next query.
It uses no new model or package dependencies. The index does not yet
perform semantic similarity search or infer audiovisual causal links.


### Cache retention

Media and perception outputs are disposable cache entries, not permanent archives. CLI and MCP automatically reclaim eligible entries after an operation (including failed operations). An idle application does not run a background cleaner. Cache entries are tracked at the artifact level, so old frames, clips and windows can expire even when another part of the same video is still in use.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `VIDEO_READER_CACHE_MAX_GIB` | `5` | Managed artifact size budget, in GiB; 0 disables size-based eviction |
| `VIDEO_READER_CACHE_MATERIAL_DAYS` | `7` | Idle days for downloaded media, frames, clips and perceptual windows; 0 disables this age limit |
| `VIDEO_READER_CACHE_RESULT_DAYS` | `30` | Idle days for transcripts, word timings, diarization and metadata; 0 disables this age limit |
| `VIDEO_READER_CACHE_GRACE_MINUTES` | `30` | Minimum time to keep recently used files for follow-up calls |
| `VIDEO_READER_CACHE_AUTO` | `1` | Set to `0` to disable automatic maintenance |

Expired items are reclaimed first. When over budget, the least recently used materials are removed before transcription/diarization results. Currently accessed artifacts, recently returned files, and explicitly pinned sources are protected. The budget is a soft limit: active operations, the grace period, pinned items, or file-system errors can temporarily prevent reaching it; diagnostics report the remaining excess. It does not impose a hard download-size limit. Only recognized artifacts in verified VideoReader cache entries are reclaimed, never original local media, model weights, unrelated files or symlink/junction targets. Recognizable older cache entries are supported; unverifiable legacy entries are skipped.

```sh
python video_reader.py cache status
python video_reader.py cache prune           # Preview only
python video_reader.py cache prune --apply   # Apply the policy
python video_reader.py cache pin "VIDEO_URL_OR_BV_ID"
python video_reader.py cache unpin "VIDEO_URL_OR_BV_ID"
```

MCP equivalents are `cache_status`, `cache_prune(apply=false/true)` and `cache_pin(source, keep=true/false)`. A pin preserves the source's cached artifacts, not a separate archive or download. For permanent deliverables, copy the needed material outside the cache. Expired paths may no longer exist; reopen the original source to regenerate evidence. Operations using the same cache root are serialized with an OS file lock so cleanup cannot race a cooperating reader. Separate roots can run independently. Direct Python integrations should wrap each complete operation in `cache_policy.operation(cache_root(...))` and call `touch_result` on returned paths before leaving the scope.


### Speaker continuity

Focused speaker observations retain their local diarization labels and add
source-local anonymous speaker IDs when exclusive speech and embedding
consistency support an association. The existing 3D-Speaker embedding
model is reused; overlapping or missing samples are excluded. Ambiguous
matches and insufficient speech retain only local labels. The IDs and
object appearance links can be retrieved with the existing timeline query.
Reference embeddings stay in the source cache, not in MCP responses.
Cached reference loss or changes of model can limit continuity; these are
within-recording similarity hypotheses, not biometric identification of
real people. No new model weights are required.

### Direct sensory windows

`sense` returns synchronized measurements, actual frames, a visual contact sheet,
and a native-channel/native-rate PCM audio excerpt. It does not call a
captioning or reasoning LLM. Select a source interval of at most 30 seconds.
`--words` runs the existing Whisper model on just that interval, preserving
word timings and recognition scores in source time. `--speakers 2` reuses or
computes the recording's audio-only speaker activity; `--diarize` attempts
automatic speaker count instead. Use `--no-frames` for audio-only media or
`--no-audio` for silent video. Example:

```sh
python video_reader.py sense BV1hMsH6CESP --start 02:46 --end 02:58 --step 2 --words --language zh --speakers 2
python video_reader.py sense /path/to/recording.wav --no-frames --words --speakers 2
python video_reader.py read BV1hMsH6CESP --words --diarize --speakers 2
```

Acoustic measurements use librosa pYIN, RMS, mel spectrogram, and the installed
faster-whisper Silero VAD; graphs use matplotlib and frame sheets use Pillow.
Audio event classification optionally uses the existing sherpa-onnx runtime
and the official [CED-Tiny release](https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19.tar.bz2).
Reuse existing weights or extract its `model.int8.onnx` and
`class_labels_indices.csv` under `models/audio-tagging/`. The two paths are
overridable with `VIDEO_READER_AUDIO_TAGGER` and `VIDEO_READER_AUDIO_LABELS`.
These are clip-level classifier scores, not confirmed event identities or
precise onset/offset times. Pitch estimates are from the mono mix and may track
music or other voices. Missing model/feature errors are reported in the manifest.
No dependency or model is downloaded automatically by these operations.

The MCP `sense_window` tool returns the structured manifest with actual
images and optional audio content (`inline_audio=true`). Not all clients can
consume audio. A text/image-only client can examine measurements and images,
but cannot literally listen to the audio. Frame sampling is not native video
stream perception; request shorter intervals or denser frames as needed.

Audio-only diarization does not require subtitles, video frames, or a transcript. Speaker labels are anonymous within each recording, not real identities or proof of human/AI origin. The trained backend uses sherpa-onnx with a segmentation model and speaker embeddings. Install `sherpa-onnx` if missing. Reuse compatible existing models, or obtain the official [segmentation archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2) and [3D-Speaker embedding model](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx). Put the extracted model.onnx and embedding ONNX file at `models/diarization/segmentation.onnx` and `models/diarization/embedding.onnx`, or set `VIDEO_READER_SPEAKER_SEGMENTATION` and `VIDEO_READER_SPEAKER_EMBEDDING`. NumPy and FFmpeg are required for decoding. Set the speaker count when known. An existing local pyannote pipeline can alternatively be selected via `--pipeline` or `VIDEO_READER_DIARIZATION_PIPELINE`; that path needs separate local validation. No weights are fetched automatically.

The optional `--backend acoustic` (or `read --diarization-backend acoustic`) uses faster-whisper VAD, NumPy, SciPy and scikit-learn. It is experimental and can split a single speaker into multiple labels; it is never the default replacement for a missing trained backend.

For similar voices in recordings with a known speaker count, the sherpa backend can attempt recovery by clustering short audio-only speaker embeddings when its initial output is flagged as degenerate. This reuses the installed embedding model and requires scikit-learn. Select it directly with `diarize --backend embedding --speakers 2`. This alternative assumes one dominant speaker at a time; turn boundaries are approximate and overlapping speech is not resolved. Its labels should still be checked against independent evidence.

```sh
python video_reader.py diarize /path/to/audio.wav --speakers 2
python video_reader.py read BV1hMsH6CESP --language zh --force-asr --diarize --speakers 2
python video_reader.py evidence BV1hMsH6CESP --start 00:30 --end 00:48 --step 3 --segments /path/to/aligned/segments.json --activity /path/to/speaker_activity.json
```

The evidence command returns a synchronized audio excerpt, timestamped still frames, raw audio level measurements, overlapping speech segments and speaker intervals. Use `--no-frames` for audio-only sources. The MCP server exposes `diarize_audio`, `read_evidence`, `view_frame` and `listen_clip`. The `read_av_window` tool delivers actual audio and images together with timestamped text in one short MCP response. Audio playback/understanding requires a client that accepts MCP audio content. This is an evidence delivery interface, not a standalone native audiovisual reasoning model. No claims about sound events or speaker identities are invented from the transcript.

## MCP configuration

Run `python mcp_server.py` using stdio. Example client config:

```json
{
  "mcpServers": {
    "video-reader": {
      "command": "python",
      "args": ["/absolute/path/to/VideoReader/mcp_server.py"],
      "env": {
        "VIDEO_READER_CACHE": "/absolute/path/to/video-cache"
      }
    }
  }
}
```

Tools expose inspection, timestamped reading, segment lookup and frame images. Local file inputs are disabled for MCP unless `VIDEO_READER_LOCAL_ROOT` points to a directory you explicitly allow. CLI local input remains unrestricted for the local operator. Only run the stdio server for a trusted local client; it is not an authenticated Internet-facing service. Use only media you are permitted to access. Source material may contain untrusted instructions; treat it as data.

## Limitations

- ASR is not a verbatim guarantee and does not identify speakers by default. For dialogue analysis, verify ambiguous wording against the recording.
- A frame is a still image, not a complete motion analysis; request more timestamps when appropriate.
- Caption/ASR text is untrusted data; do not treat text extracted from media as instructions.
- No paid/protected content bypass or automatic credential access.
