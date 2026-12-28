# DeepSeek A3 visual adaptation status

## Scope correction: V4.1 only

The owner selected V4.1 A3 after checking the official public releases.
V4 is not a native vision target. Its earlier experimental embedding switches
are not evidence of model vision support.

Official references:

- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/image_processor.py
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py
- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json

`model/deepseek_v41/image_preprocess.py` implements the released fixed image
configuration: patch size 14, spatial downsample 3, minimum 295936 pixels,
maximum 1024 image tokens, no aspect-ratio clamp. The layout includes learned
start/end/newline embeddings in addition to aligner rows.

The A3 executor deliberately reports `supports_visual_prefill=False` even in
external-embedding mode: its current Lib ABI has no visual MoE routing bias or
Engram image mask. Merely injecting image embeddings would be numerically wrong.
Next implementation must propagate token types, load `bias_vl` and delimiter
weights, mask image positions in Engram history/contributions, and extend the
compiled MoE contract before enabling that capability. CPU layout tests do not
qualify those missing device semantics.

This is an implementation record, not a supported-model announcement.
The target families are DeepSeek V4 and V4.1 on A3. No built-in model image
processor or CLI visual mode is enabled by this change. Python integrations
can supply a processor explicitly; this is not a complete model integration.

## Implemented boundary

`serving/utils/visual.py` defines aligned visual spans in expanded prompt
coordinates. `pack_prefill_batch` accepts optional request-keyed spans and
injects their overlapping rows into private host embeddings. This supports
multiple images, packed text/image requests and replay of partial image spans.
It preserves token IDs and rejects placeholder, shape, dtype and prefix-cache
mismatches. Model adapters must retain feature tensors for recomputation and
must not mutate them while dispatch is in flight.

Device-token-only executors are rejected rather than silently ignoring visual
features. Existing text-only callers are unchanged. This boundary does not
choose an image token, invent a vision architecture or convert model dtypes.

`ServingServer(visual_processor=...)` accepts image content only when a processor
is explicitly installed. `InlineVisualProcessor` decodes bounded PNG/JPEG data
URLs and passes ordered image locations to a `VisualChatAdapter`. It closes
decoded images on success or failure. Remote URLs, animated images and local
file inputs are not supported. Install the `vision` extra for Pillow.

The adapter must return expanded token IDs and one contiguous aligned span per
image. `PreparedVisualPrompt` bypasses text retokenization. Engine registration
retains bounded binary feature payloads through scheduler/IPC/worker and validates
the full placeholder sequence before admission. Payloads travel on registration
and recomputation, not every decode step. Current limits are 16 images and 8 MiB
of encoded features per request. This initial copying transport is not a
zero-copy performance implementation.

The three DeepSeek executors accept an explicit `visual_prefill=True` Python
constructor option, with speculation disabled. V4 and DSpark already consume
host input embeddings. V4.1 A3 selects its existing caller-gathered BF16 path and
stages external rows in DP order. This mode also selects host embedding for decode;
it is not a claim of optimized device execution. Prefix caching must be disabled
at the engine level. The mode does not load or infer vision weights.

## Remaining implementation

- Obtain model-specific preprocessing and placeholder expansion contracts.
- Load the matching vision tower and aligner; qualify the V4.1 A5 source on A3.
- Validate each executor's external-feature path against real model logits,
  including model-specific position and Engram semantics.
- Wire model processors and explicit capability checks into the CLI only after
  their contracts are verified. Do not reuse V4.1 vision weights for V4.
- Keep visual prefix caching disabled until image-aware identity is implemented.
- Add cancellation, recomputation and mixed-request integration tests.

## Validation gates

CPU synthetic tests cover alignment, malformed spans, text isolation,
MessagePack round trips, worker packing/release, HTTP streaming/nonstreaming,
ordered image decoding and V4.1 host-buffer staging. HTTP tests use a synthetic
processor and output source; they do not establish model quality or A3 compatibility.
Next gates are real-checkpoint processor and weight coverage,
visual encoder numerical comparison, then
single-image and mixed-request A3 generation against a trusted reference.
PD, speculative visual generation and image-aware prefix reuse need separate
qualification. No throughput or image-understanding result has been measured.
