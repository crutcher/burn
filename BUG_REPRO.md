# Status of bunsen's `burn_bug_repro` on burn `main`

Branch `crutcher/bug_repro`, on `main` @ `242e28c42` (0.23.0-pre.3; cubecl `831ada8`, cubek
`c43230f`). Not for submission.

The repro (`~/git/bunsen/crates/dev/burn_bug_repro`) was written against burn 0.22.1 (bunsen's
pin). It is ported to `bug_repro/` here (bunsen helpers replaced by `bug_repro/src/support.rs`),
and each bug has tests in the place burn would keep them, marked `BUG_REPRO`.

Machine: 2x RTX 3090; every GPU run on GPU 0 (`CUDA_VISIBLE_DEVICES=0`,
`CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)'`). No Metal.

## Summary

The half_conv findings are written up for outside readers in `HALF_CONV.md` (self-contained
repro, observed results, fix list with links). Related open PRs: cubek#1021 (direct kernel),
burn#6600 (Flex conv), burn#6608 (Flex matmul).

| bug | status on `main` | flex | cuda | wgpu | vulkan | cpu |
|---|---|---|---|---|---|---|
| `contiguous_gap` | **present** | present | present | present | present | present |
| `contiguous_keep_remap` | **present** | present | present | present | present | present |
| `empty_reshape` | **fixed** (#6257) | ok | ok | ok | ok | ok |
| `unfold` | **fixed** (cubecl#1922, via #6206) | ok | ok | ok | ok | ok |
| `half_conv`, no autotune | **present** (burn#6584, cubek#1252) | see below | 6-36x | 6-31x | 5-29x | 6-23x |
| `half_conv`, autotune + fusion | **present** | - | patch convs ok; dense/depthwise 3x3 wrong | patch: 1x1 only | patch: all but 7x7; depthwise wrong | hung (see below) |
| `exit_race` | not reproduced (0/10 vulkan, 0/10 wgpu) | | | | | |
| NEW: wgpu conv device lost | f32, autotune only | - | ok | **device lost** | ok | ok |
| `half_conv`: transpose / input gradient | **present** (fixes 3, 6, 7) | wrong | wrong (grad: GEMM shapes ok) | wrong | wrong (grad: GEMM shapes ok) | wrong |
| NEW: col2im loses split-batch output | f32, wrong results; cause found, patch in `bug_repro/patches/` | - | partly | wrong | wrong | wrong |

`store` bugs are path logic: backend-independent, run on every backend anyway.

## Scratch crate: `bug_repro/`

```sh
# one accelerator feature per run; flex is always the reference
CUDA_VISIBLE_DEVICES=0 CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)' \
  cargo test -p burn-bug-repro --release --features cuda -- --include-ignored --nocapture --test-threads=1
# ... --features cuda,autotune,fusion   for burn's default-features configuration
```

Note: depending on `burn-dispatch` directly with default features turns on `autotune` and
`fusion` (its `default` includes `burn-cubecl?/default`); the crate sets
`default-features = false` so the plain configuration matches bunsen's.

## Per bug

### `contiguous_gap` — present

`map_indices_contiguous` renumbers from the file's names alone. A file with `layers.{0,1,3}`
loaded into a four-entry list puts `layers.3` into `layers.2` and reports `layers.3` missing.
Loaded `[1, 2, 4, 0]`, want `[1, 2, 0, 4]`.

- Test: `crates/burn-store/src/safetensors/tests/direct_access.rs`,
  `test_memory_map_indices_contiguous_keeps_a_missing_entry_missing` (`#[ignore]`d; fails).
- Run: `cargo test -p burn-store --lib map_indices_contiguous -- --include-ignored`
- Issues: none found. #4716 (closed, fixed by #5750) is the per-prefix scoping, a different
  case. Arguably a design limitation (the mapping never sees the module), not a regression.

### `contiguous_keep_remap` — present

`SafetensorsStore` remaps keys, then applies contiguous mapping, so the keep pattern is
matched against the remapped prefix. `^flows$` with `flows. -> blocks.` keeps nothing:
keys `blocks.{0,1,2}`, want `blocks.{0,2,4}`. (`store.rs`: "This must be done after remapping".)

- Test: same file, `test_memory_keys_map_indices_contiguous_except_names_the_files_list`
  (`#[ignore]`d; fails).
- The `map_indices_contiguous_except` doc says the prefix carries "the original (unmapped)
  indices"; it says nothing about original vs remapped *names*. Either fix the order or document
  that the pattern names the remapped list.
- `PytorchStore` not separately tested here (bunsen's repro uses safetensors).

### `empty_reshape` — fixed

`[0] -> [1, 0]` via `reshape`, `unsqueeze`, `unsqueeze_dims` works on every backend. Fixed by
#6257 (reshape zeros are literal; `ZeroDimPlaceholders` for the old meaning). Breaking change
in 0.23.

- Existing float coverage: `should_unsqueeze_dim_zero_length`, `should_reshape_empty_slice_to_higher_rank`.
- Added: `tensor/int/ops/reshape.rs` `should_add_unit_axis_to_empty_tensor`.
- bunsen impact: pin `test_pin_empty_reshape_panics` flips on the 0.23 bump.

### `unfold` — fixed

The full bunsen sweep (315 geometries x every stored dtype x float/int/bool x packed/allocated)
reads correctly on cuda, wgpu, vulkan and cpu, with and without autotune. Fixed by
tracel-ai/cubecl#1922 ("check every outer stride before vectorizing tensor reads", merged
2026-10-26), pulled into burn by #6206 (which added `test_unfold_unaligned_rows`).

- Existing float test `test_unfold_unaligned_rows` creates its input at rank 2, which CUDA
  pitches: it would not have caught the bug on CUDA.
- Added (packed rows, from a reshaped `arange`):
  - `tensor/int/ops/unfold.rs` `test_unfold_int_packed_unaligned_rows`
  - `tensor/bool/ops/unfold.rs` `test_unfold_bool_packed_unaligned_rows`
  - `tensor/float/ops/unfold.rs` `test_unfold_packed_unaligned_rows_wide_vector` (v = 4)
- bunsen impact: pin `test_performance_backend_is_currently_wrong` flips on the 0.23 bump; the
  covered-span trims (`MelConverter::frame`, `SlidingStft::analyze`) become optional.

### `half_conv` — present

Pinned cubek `c43230f`: `direct_conv2d_kernel` still starts `let mut sum = bias.unwrap_or_else(||
Vector::zero())` in `E`; `burn-cubecl`'s `ConvStrategy::default()` is still `Direct` without
`autotune`. Fix PR tracel-ai/cubek#1021 (direct kernel accumulates in f32) open since
2026-10-29, no reviews. Reported as burn#6584 and cubek#1252 (both open).

Conv / matmul relative error ratio (bunsen's `test_report_reduction_sweep`, patch convs):

| reduction | cuda f16 | cuda bf16 | wgpu f16 | vulkan f16 | cpu f16 | cpu bf16 |
|---|---|---|---|---|---|---|
| no autotune: 64 .. 2352 | 5.8 .. 35.6 | 8.3 .. 34.5 | 5.9 .. 30.6 | 5.2 .. 28.8 | 5.9 .. 23.3 | 9.0 .. 23.2 |
| autotune: cuda | 1.0 everywhere | 1.0 everywhere | | | | |
| autotune: wgpu | | | 1.0 for 1x1; 8.8 (7x7), 17.7 (14x14), 30.4 (3x3x256) | | | |
| autotune: vulkan | | | | 1.0, except 8.8 at 7x7 (147) | | |

(wgpu/vulkan have no bf16 arithmetic.)

**Flex is not correct in general.** bunsen's "Flex is correct" holds for its patch shape only.
Exact-accumulation tests (burn#6584's method: inputs multiples of 2^-6, so the f32 sum is
exact and the right answer is that sum rounded once), in
`tensor/float/module/conv2d.rs` (`*_rounds_once`), run under `tensor_f16`:

| f16 case | flex |
|---|---|
| dense 8->16 3x3 | ok |
| depthwise 8->8 | **257 of 576 off** |
| depthwise 8->16 (multiplier 2) | ok |
| 512->8 3x3 (reduction 4608) | **15 of 32 off** |

Backend-tests results (`cargo test-<backend> --test tensor_f16 -- rounds_once`; the `cube`
feature always enables autotune, and the aliases fusion):

| f16 case | flex | cuda (+at) | vulkan (+at) |
|---|---|---|---|
| dense 8->16 3x3 | ok | **932 / 1152 off** | ok |
| depthwise 8->8 | **257 / 576** | **221 / 576** | **226 / 576** |
| depthwise 8->16 | ok | **438 / 1152** | **438 / 1152** |
| 512->8 3x3 (4608) | **15 / 32** | ok | ok |

This matches burn#6584's table closely. So "CUDA with autotune is accurate" (bunsen's sweep) holds for
the patch-conv shapes only: autotune picks the direct or depthwise kernel for small 3x3 and
depthwise convs.

These are trivially exact under the f32 `tensor` suite, which passes on flex, cuda, vulkan
and cpu (and wgpu, but for the device loss below). `tensor_f16` is not built for `wgpu` or
`cpu`, so those backends are covered only by the scratch crate.

#### Fix map

One cause everywhere: the wrong paths keep the running sum in the tensor's dtype. The right
ones already widen: cubek implicit GEMM (`MatmulElems::from_globals` sets f32 `acc_*` for
half outputs), burn-cubecl `col2im` (`im2col.rs:810`), cubek's depthwise weight backward
(`Tensor<f32>` partials), Flex bf16 (`bf16_via_f32!`, `conv_common.rs:29`).

cubecl backends (cuda, wgpu, vulkan, cpu; same kernels). Forward candidates, `conv/forward/tune.rs`:

| path | accumulates in | when it runs | fix |
|---|---|---|---|
| `conv_direct` -> cubek `direct_conv2d_kernel` | **E** (`sum`, `partials`: cubek `kernels/forward/direct.rs:78,121,152`) | always without `autotune` (`conv/base.rs`, `ConvStrategy::default`); wins autotune on small shapes; the only candidate left for half grouped convs, and for half dense convs where implicit GEMM declines (no cooperative matrix on WGSL) | **1. [cubek]** cubek#1021: adds `A = f32` accumulator, casts on write. Touches only `direct.rs`; burn needs nothing beyond the cubek bump |
| `conv_depthwise` -> cubek `depthwise_kernel` | **E**: `out.accumulating(SOFTWARE_MATMUL, SumProd)` (`depthwise.rs:199`) contracts into the output window at its own element (cubecl-tile `ops/matmul/base.rs:61`, `Served = this.element()`); the out window is bound at `dtype` (`depthwise.rs:485`) | `groups == c_in == c_out`, under autotune | **2. [cubecl or cubek]** Not covered by #1021; reported in cubek#1252, which asks which of the two approaches to take. Needs an f32 accumulator: either [cubecl] cubecl-tile lets a memory window accumulate at a wider element than it stores, or [cubek] the kernel contracts into f32 registers/scratch and casts |
| implicit GEMM `simple_{sync,async,tma}_{cmma,mma}` | f32 | dense, `groups == 1`, cmma/mma available | none |
| `conv_im2col_1x1` -> burn matmul | f32 | 1x1 | none |
| `conv_im2col_gather`, `conv_unit_*` | - | F32 only (`im2col.rs:138`, `unit.rs:34`) | optional, **[burn]**: opening them to half (unit would need `from_globals`, not `from_single_dtype`, `unit.rs:89`) gives WGSL an accurate half candidate |

Weight gradients (by reading; no test here): `backward_weight/fallback.rs:81,113,164` call
`conv_forward_nhwc` with the default strategy, so they go through the direct conv with a
batch x spatial reduction. Fixed by **1**, and by **2** for depthwise.

`conv_transpose2d` and conv2d's input gradient (tested; see "Transpose and input gradient"
below). The input gradient's autotune (`backward_data/tune.rs`) races these; without
`autotune` it is the fallback, which is `conv_transpose2d`'s default (direct).

| path | accumulates in | fix |
|---|---|---|
| transpose direct (`conv_transpose2d/transpose_direct.rs:164`) | **E** | **3. [burn]** (`burn-cubecl`) f32 accumulator, as #1021 does for the forward kernel. `conv_transpose3d/transpose_direct.rs:89` likewise (untested) |
| transpose col2im (`conv_transpose2d/col2im.rs:166`) | f32 inside the matmul, but the matmul's output (one column per tap) is written in **E**; `col2im_kernel` then sums the taps in f32 (`col2im.rs:188`). Rounds twice | **6. [burn]** (`burn-cubecl`) have the matmul write f32 columns and let `col2im_kernel` read them as `A`. `conv_transpose3d/col2im.rs:170` likewise (untested) |
| input-gradient fallback (`backward_data/fallback.rs`) | whatever `conv_transpose2d` picks | via 3 and 6 |
| input-gradient im2col (`im2col.rs:368`) | same double rounding as col2im | via **6** (same `col2im`, same matmul-into-`E`) |
| input-gradient stride phases, implicit GEMM | f32 | none (exact in every case they accept) |
| input-gradient unit | - | F32 only |

Depthwise input gradients have no exact candidate: everything but the fallback declines.

Flex (`crates/burn-flex/src/ops/conv.rs`; bf16 is already right):

| path | accumulates in | when it runs | fix |
|---|---|---|---|
| general im2col + gemm (`conv2d_im2col_nchw`, `conv3d_impl` via `gemm_f16`, `:2029`) and 1x1 (`:1003`) | f32 inside each `kc`-deep chunk, **f16 between chunks**: gemm-f16 0.19 writes `dst` back as f16 after every K chunk (`gemm-f16/src/gemm.rs:703`) | dense; wrong once `K > kc` (the 4608 case) | **4. [burn]** (`burn-flex`) Route f16 through f32 like bf16 (`conv{1,2,3}d_f16` at `:108,159,220` -> `bf16_via_f32!`-style), or run the gemm into an f32 buffer. (Alternative upstream: [gemm] keep `dst` in f32 across K chunks in gemm-f16, sarah-ek/gemm.) |
| depthwise (`conv3d_depthwise_impl`, `:1393`) and small-channel (`conv3d_small_channel_impl`, `:1618`) | **f16**: `conv_plane_accumulate::<f16>` adds every tap into the f16 output plane | `groups == c_in == c_out`; or very few input channels | **5. [burn]** (`burn-flex`) Accumulate the plane in f32; **4**'s via-f32 route covers this too |

| `conv_transpose` (`conv_transpose.rs`): gemm into per-tap f16 columns (`:376`), then a scatter-add in **f16** (`:455`) | f16, at least once per tap | every f16 transpose; and Flex's input gradient, which is burn-backend's default (`conv2d_x_backward` -> `conv_transpose2d`) | **7. [burn]** (`burn-flex`) the via-f32 route of **4** for `conv_transpose{1,2,3}d_f16` (bf16 already takes it) |

Inferred, not tested: Flex f16 *matmul* uses the same gemm (`matmul.rs:102`,
`matmul_gemm::<f16>`), so it should round per `kc` chunk too (bf16 matmul goes via f32).

What each fix turns green (`tensor_f16 -- rounds_once`, plus the scratch crate):

| fix | repo | turns green |
|---|---|---|
| 1 (cubek#1021) | cubek | every no-autotune ratio; cuda dense 3x3; cuda/vulkan depthwise multiplier 8->16 (grouped, so direct only); wgpu patch 7x7/14x14/3x3x256; probably vulkan 7x7 (c_in = 3, so implicit GEMM likely declines) |
| 2 | cubecl (cubecl-tile) or cubek | cuda/vulkan depthwise 8->8 |
| 3 | burn (`burn-cubecl`) | with 6: every cubecl transpose and input-gradient case; without `autotune`, 3 alone |
| 4 | burn (`burn-flex`) | flex 512->8 (4608) |
| 5 (or 4) | burn (`burn-flex`) | flex depthwise 8->8 |
| 6 | burn (`burn-cubecl`) | with 3: as above (autotune races both) |
| 7 | burn (`burn-flex`) | every flex f16 transpose and input-gradient case |

By repo:

- **cubek**: 1 (direct kernel; PR exists, cubek#1021); 2 if done in the depthwise kernel.
- **cubecl**: 2 if done in cubecl-tile (a wider accumulator for memory-window contractions).
- **burn**: 3 and 6 (`burn-cubecl` transpose kernels, which also serve the input gradient),
  4, 5 and 7 (`burn-flex`), the optional half candidates (`burn-cubecl`), and the
  cubek/cubecl version bumps that pull in 1 and 2.
- **gemm** (third-party): optionally, the upstream form of 4.

Autotune itself needs no change. Until every candidate is accurate it picks the fastest
inaccurate one, which is why results depend on the shape and the device.

#### Is cubek#1021 sufficient? No: it does fix 1, and only fix 1

Checked by applying the PR's kernel change (head `d8380253`; its `src/` part applies cleanly to
the pinned `c43230f`, its test file does not) to a scratch cubek, pointing the workspace
`cubek` dependency at it, and re-running. Manifest and lock restored afterwards.

| check | before | with #1021 |
|---|---|---|
| scratch `half_conv`, no autotune: cuda, wgpu, vulkan, cpu | ratio 5-36 | **1.0 everywhere** (pin test reports "fixed") |
| scratch `half_conv`, autotune + fusion: cuda, wgpu, vulkan | wgpu 8.8-30, vulkan 8.8 at 7x7 | **1.0 everywhere** |
| `tensor_f16` dense 8->16 3x3, cuda | 932 / 1152 off | ok |
| `tensor_f16` depthwise 8->16 (multiplier), cuda / vulkan | 438 / 1152 | ok |
| `tensor_f16` 512->8 (4608), cuda / vulkan | ok | ok |
| `tensor_f16` depthwise 8->8, cuda / vulkan | 221 / 576, 226 / 576 | **unchanged: 221, 226** (fix 2) |

Still needed after it: fix 2 (depthwise; cubek or cubecl), fixes 4, 5 and 7 (Flex; burn),
and fixes 3 and 6 (transpose and input gradient; burn). bunsen's patch-conv case is fully
fixed by #1021 on every cubecl backend; its "Flex is correct" holds for that shape only.

#### Transpose and input gradient

Same exact-rounding method. Where the tests are:

- `tensor/float/module/conv_transpose2d.rs` `*_rounds_once` (runs under `tensor_f16`).
- `autodiff/conv2d.rs` `test_conv2d_input_gradient_*_rounds_once` (runs under
  `autodiff_f16`, which is built for cuda/vulkan, not flex).
- `crates/burn-cubecl/src/kernel/conv/backward_data/half_rounding_tests.rs`: each candidate
  kernel alone (`#[ignore]`d reports; `cargo test -p burn-cubecl --features <rt> --lib
  half_rounding -- --include-ignored --nocapture`).
- scratch `half_conv_backward` (wgpu, cpu, bf16, no-autotune builds).

Cases: dense 8->8 (transpose) / 8->16 (gradient) 3x3; the same at stride 2; depthwise 8; a
4608-long reduction (512 channels x 9 taps).

f16 values off, backend tests (autotune + fusion):

| case | flex | cuda transpose | cuda input grad | vulkan transpose | vulkan input grad |
|---|---|---|---|---|---|
| dense | 451 / 1024 | 700 | 824 | 698 | ok |
| stride 2 | 234 / 1296 | 645 | 827 | 641 | 771 |
| depthwise | 237 / 1024 | 201 | 206 | 201 | 206 |
| long (4608) | 72 / 200 | 61 | ok | 188 | ok |

Scratch crate, f16 (bf16 is similar where it exists; Flex bf16 is exact):

| build | transpose | input gradient |
|---|---|---|
| no autotune, cuda / wgpu / vulkan / cpu | every case wrong (direct, fix 3) | every case wrong |
| autotune, cuda | every case wrong | ok only for long (4608) |
| autotune, vulkan | every case wrong | ok only for dense |
| autotune, wgpu | every case wrong (col2im wins: 344, 220, 201, 61) | every case wrong |

Per kernel (f16; cuda shown, vulkan/wgpu/cpu agree where the kernel runs):

| case | transpose direct | transpose col2im | grad stride phases | grad im2col | grad implicit GEMM (sync cmma/mma) |
|---|---|---|---|---|---|
| dense | 700 / 1024 | 344 | declines (stride 1) | 369 | **0** |
| stride 2 | 645 / 1296 | (see below) | **0** | 227 | declines |
| depthwise | 201 / 1024 | 95 | declines | declines | declines |
| long (4608) | 191 / 200 | 61 | declines | 107 / 288 | **0** |

The f32 `tensor` and `autodiff` suites pass these tests on flex.

#### NEW: col2im transpose loses its output when it splits the batch

Found while checking the above. `conv_transpose2d_col2im` splits the batch into runs when one
launch would exceed 65535 cubes (`batches_per_run`, `im2col.rs:36`). Each run then writes its
result into `index(image, run)` (`conv_transpose2d/col2im.rs:98`), a slice of the output.

**Cause.** `slice` (`kernel/index/slice.rs:39-58`) returns a view only when the slice's start
offset is a multiple of the device's memory alignment and its end offset a multiple of 32
bytes; otherwise it returns a **copy**. When `index(image, run)` is a copy, `execute` writes the
run's result into that copy, which is dropped, and `image` keeps whatever its allocation held:
uninitialised memory, not zeros. Reading through a slice is fine either way; writing into one is
not. The same pattern is in `conv_transpose3d/col2im.rs:124` (by reading).

Evidence (`conv_transpose2d/col2im_split_tests.rs`, a unit test that replays the per-run loop
with `image` pre-filled with -7, then reads both the slice and the image): in every run where the
image came back wrong, the slice it was written through held the right answer. Memory alignment:
64 bytes on cpu and vulkan, 512 on cuda.

| case (f32, 2 batches, 1 per run) | batch output | cpu / vulkan | cuda |
|---|---|---|---|
| 1 channel, 3x3, stride 2 | 324 bytes | both runs lost | run 1 lost |
| 1 channel, 3x3, stride 1 | 144 bytes | both runs lost | run 1 lost |
| 1 channel, 2x2, stride 2 | 256 bytes | ok (aligned) | run 1 lost |
| 8 channels, 3x3, stride 1 | 3200 bytes | ok (aligned) | ok |

(On CUDA, which slices came back as views did not always follow my reading of the alignment
rule; the lost runs are what was measured.)

**When it happens.**

- A normal build splits only when one launch would exceed 65535 cubes: roughly
  `batch x input pixels / plane size > 65535`. Integration test
  `crates/burn-cubecl/tests/bug_repro_col2im.rs`, f32, normal build, before the fix:

| case | vulkan | cpu | cuda |
|---|---|---|---|
| batch 2, 1100^2 input, stride 2 or 1 (1 batch per run) | **~all of 9.7M / 2.4M off** | **~all off** | ok |
| batch 1, 1100^2 (no split) | ok | ok | ok |
| batch 64, 256^2 (16 batches per run, aligned) | ok | ok | ok |

- `cfg(test)` builds force `batches_per_run = 1` (`im2col.rs:62`), so every burn-cubecl unit
  test of col2im with batch > 1 takes the split path. That is why the f16 per-kernel report
  above shows col2im at stride 2 as 761 (cuda) and 1295 (others) of 1296 off: most of that
  is this bug. With the fix it is 220, rounding only (matching wgpu's normal build).
- Reached under autotune (col2im is a `conv_transpose2d` candidate, and so of the
  input-gradient fallback) or with `ConvTranspose2dStrategy::Gemm`.

**Fix (verified, not applied on this branch):** `bug_repro/patches/col2im_run_output.patch`.
Each run writes a tensor of its own, which `slice_assign` then places into `image`. With it
the unit test, the integration test (including 2 x 1100^2) and the f16 report agree with the
direct kernel on cpu, vulkan and cuda; `cargo test -p burn-cubecl --features vulkan --lib
conv_transpose` still passes. The 3D col2im needs the same change. [burn]

**New: burn-cpu + autotune hangs (or crawls) on the half patch conv.** With
`--features cpu,autotune,fusion`, `half_conv::test_half_conv_is_as_accurate_as_its_matmul`
(bf16/f16 `[2,3,112,112] x [256,3,14,14]`, stride 14) ran 2h20m at ~800% CPU with no progress
before being killed. Without autotune the whole cpu run takes 8 s. Not diagnosed.

### NEW: wgpu (WGSL) loses the device autotuning an f32 conv

`cargo test-wgpu --test tensor -- long_reduction_rounds_once` fails, 5 of 5 runs (with and
without fusion), GPU 0 otherwise idle: `StorageAccess(Read("The device is poisoned ... Device is
lost"))` after about 25 s. `cargo test-vulkan` (SPIR-V) passes the same test.

Isolated in `bug_repro/src/wgpu_device_lost.rs`: f32 `conv2d([1,512,4,4], [8,512,3,3])`, no
padding.

- `--features wgpu`: 121 ms, fine.
- `--features wgpu,autotune`: about 26 s, then wgpu panics on its poll thread with "Parent device
  is lost". The scratch test still gets a result back; burn-backend-tests' read fails.
- `[256->8]`, `[512->16]`, `[64->8]` right after: fine.

So one conv autotune candidate hangs on WGSL at this shape (a watchdog/TDR-length kernel).
Which kernel is not yet known: cubecl's autotune logger (`[autotune] logger`, `level = "full"`)
wrote nothing, even for the shapes that tuned. No issue found.

### `exit_race` — not reproduced

Ported to `bug_repro/exit_race` (workspace member, path dependency on this checkout).
`--runs 10` with defaults: 0 of 10 crashed on `vulkan`, 0 of 10 on `wgpu` (about 4 s a run).
bunsen's version never reproduced it either (0 of 40); this says nothing about whether the
driver race is gone.

```sh
cargo build -p burn-exit-race-repro --release --features vulkan,wgpu
CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)' target/release/burn-exit-race-repro --device vulkan --runs 10
``` Note `Device::release()` (#6750) now exists on main, as an
alternative to `sync` for bunsen's `DeviceSession`.
