# V4.1 visual reference plan

Keep the current A3 compiled executor guarded. Its single per-layer bias and
unmasked Engram ABI cannot represent mixed image/text rows. Keep text dispatch
unchanged. No kernel overrides, dependency edits, or checkpoint code imports.

1. Build first-chunk inputs from already formatted token IDs and ordered PIL
   images using the existing patch planner. Preserve all four image types.
2. Provide an offline reference entry point for an explicitly loaded official
   Transformer using its public forward contract. Use its actual ViT, aligner,
   delimiters, layer gates, Engram and logits. Reject missing visual weights.
3. Independently check the numerical contract with Serving-side Torch operations
   for mixed routing and blocked n-gram history. Compare against the official
   Flash-1214 reference with deterministic reduced weights and real pixels.
4. Run CPU mixed/text regressions and boundary checks. Only report device
   accuracy and performance after matching real weights, hardware and a
   compatible visual runtime are available. Do not enable HTTP visual serving.

## Implemented offline entry points

The [Flash-1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference)
defines the contracts used here. Feed one image placeholder (129264) per PIL
image in an already formatted sequence. All images must fit in the initial
prefill. Never share a live Transformer cache between concurrent callers.

- `reference_prefill` in `pypto_serving/model/deepseek_v41/visual_reference.py`
  calls a trusted loaded Transformer. It returns sampled IDs, logits and optional
  hidden states. Text takes the plain forward call. The caller must load weights
  strictly. Shape checks cannot detect uninitialized parameters.
- `IndexedWeights` reads original indexed safetensors. `VisualReference` also
  accepts an A3 Checkpoint with the required floating-point tensors. Integer
  projections must be dequantized by the caller. There is no fallback from a
  missing visual bias to a text bias. The CPU diagnostic implements ViT,
  aligner, learned boundaries and Flash-1214 routing (temperature 1, scale
  1.5, normalized top six). Supply actual normalized FFN activations to
  `route`. It does not compute attention or the language model.
- `Prompt.windows` uses compressed token IDs and the compressed pad ID.
  A visual row blocks all earlier lookbacks. `apply_engram` takes a gated
  residual delta and suppresses it on every image position. The full
  Transformer handles its own Engram cache via the expanded token types.

Run from the repository root in an environment with Torch, Pillow, NumPy,
safetensors, pytest, msgspec and the server test dependencies.

```bash
python -m pytest -q tests/unit/model/deepseek_v41/test_visual_reference.py \
  tests/unit/model/deepseek_v41/test_visual_layout.py \
  tests/unit/serving/test_visual_prefill.py tests/unit/serving/test_visual_transport.py \
  tests/unit/model/deepseek_v41_a3
```

For first-logit comparison and greedy continuation, use a trusted official
Flash-1214 checkout, its CUDA runtime, tokenizer and converted MP shards.
Set REF to the checkout root and MP to the shard count. The example reads
local images. Omit --image for a text baseline or repeat it for multiple
images. The reported time includes image preprocessing and is a single
reference measurement. It cannot establish A3 throughput.

```bash
PYTHONPATH="$REF/inference:$REF/encoding:$PWD" torchrun --standalone --nproc-per-node="$MP" \
  -m examples.v41_visual_reference --checkpoint "$CONVERTED" \
  --config "$REF/inference/config.json" --image "$IMAGE" --question "Describe this image."
```

Before any A3 comparison, check the actual W8A8 index for all vision and
aligner tensors, image_start, image_newline, image_end and the 40 trunk
bias_vl vectors. Inspect the corresponding tensor dtypes and shapes as well.
The compiled A3 path still lacks per-row bias selection and Engram masking.
See the [A3 deployment guide](../models/deepseek-v4/v41-deployment.md)
for the text baseline. Do not run image workloads through that text path.

## Local verification

On Windows with CPU Torch 2.15, a separate numerical check used the released
image processor, vision modules and isolated Torch forward functions from
model.py and engram.py. Seed 22, two ViT blocks, width 8, two heads, language
width 16, 384 experts, top six. A 613 x 541 gradient and a 23 x 37 blue image
produced 420 positions with four text tokens. Patch and type tensors, merged
BF16 rows, expert IDs, weights, n-gram hashes and masked residuals matched
exactly. The three-token text control matched for routing and Engram.
These are reduced-weight checks. Full model logits and device performance
remain unverified.

## Experimental native plan

Use the existing L3 graph as a full causal continuation graph. Split fresh
prompts at modality changes, keep positions and scheduler page tables fixed,
and rebind only the correction bias for image launches. Supply zero host
Engram lookups and commit pad history for image segments. Check rotation
against known embedding rows before submitting. Exercise real host packing,
submission and reclaim with a recording CPU worker. Leave production admission
closed until A3 chunk-boundary logits, cache continuation and latency qualify.

## Reproducing the operator comparison

With the trusted Flash-1214 release on disk, run from the serving root.

```bash
python -m examples.v41_visual_oracle "$REF/inference"
```

This runs local Python code from the supplied directory. Use only a trusted
checkout. The script imports vision.py and image_processor.py and evaluates
the unchanged merge, gate, hash and Engram forward methods in an isolated
namespace. This avoids the CUDA-only imports of the full model. Gate inputs
are FP32 so its linear operation uses Torch linear. No checkpoint is needed.
The script also checks that pad substitution gives identical subsequent
text windows for a complete image. It checks reduced operators only.

## Native A3 experiment

The entry points are `A3ModelRunner.visual_prefill_session(source)` and
`DeepSeekV41A3PyptoExecutor.visual_prefill_session(model, source)`. Use
`IndexedWeights` pointing to the matching original directory. The A3
checkpoint supplies rotated text rows and the compiled weights. The source
supplies the CPU vision tower, aligner, image delimiters and all 40 visual
bias vectors. Checkpoint checks compare text gate biases exactly and sample
seven text embeddings in both rotation orientations. The 0.5 percent
relative norm tolerance is a conservative experimental guard, not a proof
of model identity. Supply matching revisions even if these probes pass.

On a dedicated mixed-role runner use host embeddings and host Engram, full
causal replay (`bounded_decoder_replay=False`), no prefix cache, PD, drafts
or offload. Prepare each `VisualRequest` with `prepare_prompt`, an ID, a DP
partition and its scheduler-owned fresh local window, C1A and C2A tables.
Call `session.run(requests)` for logits in input order. Use those same IDs,
partitions and tables for regular decode and release requests when finished.
Calls require exclusive use of the runner and an initially empty request set.
The example owns all pages of a fresh process and runs a fixed token count.
It expects a JSON list of already formatted token IDs with a single 129264
per image, before expansion. Never pass a serialized feature payload as IDs.

```bash
task-submit --device auto --device-num 16 --max-time 0 --run \
  'PTO2_RING_HEAP=536870912 PTO2_RING_TASK_WINDOW=131072 PTO2_RING_DEP_POOL=131072 \
   python -m examples.v41_a3_visual_prefill --devices "$TASK_DEVICE" \
   --model "$W8A8" --source "$ORIGINAL" --ids "$IDS_JSON" --image "$IMAGE" --new-tokens 5'
```

Set the quoted environment variables in the job. Omit --image and use
text-only IDs for a host-mode control. Compare generated IDs against a
trusted reference using the identical formatted prompt. Timings exclude
model initialization, input patch preparation and initial weight checks.
They include CPU image encoding and synchronous graph submissions.
They do not measure HTTP throughput or the production text fast path.

### Why this can use native caches

At pypto-lib 644cba13, models/deepseek_v4_1_flash_w8a8/prefill_fwd.py
1035 and 849 take one bias vector per layer and rank. gate.py 335-340,
410 and 465 broadcast that vector across rows. There is no token mask
input to that selection. An arbitrary mixed-row launch would require
a different graph. The Serving experiment instead feeds contiguous
homogeneous runs to the public L3 continuation contract documented in
prefill_fwd.py 1096-1137. Image launches bind a separate replicated bias
argument without changing resident text or decode bindings. The original
gate selects on biased scores and gathers raw scores at 475-490.
No private graph operators are copied or replaced.

For image runs the host restore header is 1, which makes restore_wave
(engram.py 51-76) write zeros for all lookups. The bias-free value projection
then contributes zero. Image runs contain at least four positions, longer
than the maximum three-token lookback. Committing pad IDs to the host
history blocks any preceding text from reaching the next text n-gram.
Partial images and image runs with device Engram are outside this contract.

The mixed runner binds the same seven native KV, index, scale and compressor
buffers through its prefill and decode views (npu_runner.py 1381-1388).
The experiment retains absolute positions, state slots and page tables across
submissions. An independent Torch Transformer cannot simply supply its cache
to these arguments. Dedicated prefill's five history banks would also need
logical page transfer into decode's four banks. Neither conversion is used.
A custom Serving graph would need to reproduce the whole layer loop and
its distributed scratch and cache contracts. This experiment trades extra
serial submissions for reuse of the complete existing graph.

### Qualification boundary

Host tests use a recording worker for real runner prepare, submit, reclaim
and the next decode, with synthetic embeddings, state and logits. They check
bias isolation, history, absolute slots, cleanup and rotation orientation.
They do not check arithmetic or page contents on a device. Validate odd and
even C2A boundaries, terminal images, mixed prompt lengths, real first logits
and subsequent decode against the reference before enabling any capability.
No automatic HTTP routing, concurrent mixed batching or production text
dispatch changes are enabled. The current generic feature payload lacks
the original patch/grid and embedding basis contract for this session.
