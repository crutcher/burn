# Half-precision convolution in Burn does not round once

**Summary.** In f16 and bf16, Burn's `conv2d`, `conv_transpose2d` and conv2d's input gradient
round their running sums to the half type, on every backend and in every build configuration
tested. They should do what Burn's own half-precision `matmul` already does (and cuDNN, oneDNN,
and through them PyTorch): multiply and sum in f32, then round the result to the half type once.
The forward convolution has partial fixes in review. The transposed convolution and the input
gradient have no report and no fix yet. The full set is a short list of targeted changes
across burn, cubek and cubecl ([fix list](#7-fix-list)); two of them are open PRs that only need
review. While checking the transposed convolution, I also found an
unrelated f32 bug: col2im can return uninitialised memory when it splits the batch.

Pinned versions (all links below point at these commits):

| repo | commit |
|---|---|
| [tracel-ai/burn](https://github.com/tracel-ai/burn) `main` | [`242e28c`](https://github.com/tracel-ai/burn/tree/242e28c4213e470afc44a7a3568d4649d48c04da) (0.23.0-pre.3) |
| [tracel-ai/cubek](https://github.com/tracel-ai/cubek) (as pinned by burn) | [`c43230f`](https://github.com/tracel-ai/cubek/tree/c43230fd4c5c403abba0780217c51d25dfe1d21c) |
| [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl) (as pinned by burn) | [`831ada8`](https://github.com/tracel-ai/cubecl/tree/831ada82cdb14650934fccc1e68db8edf2fe51e3) |
| [gemm-f16](https://crates.io/crates/gemm-f16) (used by Flex) | 0.19.0 |

Existing reports and fixes this builds on:

| | covers | state |
|---|---|---|
| [burn#6584](https://github.com/tracel-ai/burn/issues/6584) | f16 `conv1d`/`conv2d` forward on Flex and on the cubecl direct/depthwise kernels | open |
| [cubek#1252](https://github.com/tracel-ai/cubek/issues/1252) | the cubek direct and depthwise forward kernels sum in the half type | open; asks which depthwise fix approach is wanted |
| [cubek#1021](https://github.com/tracel-ai/cubek/pull/1021) | fix: f32 accumulator in the direct forward kernel | open since 2026-10-29, no review |
| [burn#6600](https://github.com/tracel-ai/burn/pull/6600) | fix: Flex f16 convolution computed in f32 | open, no review |
| [burn#6582](https://github.com/tracel-ai/burn/issues/6582) / [burn#6608](https://github.com/tracel-ai/burn/pull/6608) | Flex f16 `matmul` rounds between K blocks (same root cause as Flex conv) | open |
| — | `conv_transpose2d` and conv2d's input gradient, all backends | **not reported (this document)** |
| — | col2im loses its output when it splits the batch (f32) | **not reported (this document)** |

Contents:

1. [Expected behavior](#1-expected-behavior)
2. [How to check it exactly](#2-how-to-check-it-exactly)
3. [Repro program](#3-repro-program)
4. [Observed behavior](#4-observed-behavior)
5. [Why: each code path](#5-why-each-code-path)
6. [Related f32 bug: col2im loses split-batch output](#6-related-f32-bug-col2im-loses-split-batch-output)
7. [Fix list](#7-fix-list)
8. [Tests to land with the fixes](#8-tests-to-land-with-the-fixes)
9. [Why it matters](#9-why-it-matters)
10. [Environment and other observations](#10-environment-and-other-observations)

---

## 1. Expected behavior

A half-precision convolution (or transposed convolution, or input gradient) of half-precision
tensors should produce, for every output element,

```
round_to_half( Σ  x_i · w_i )      with the products and the sum computed in f32
```

That is: the inputs are what they are (already half values), each product and the running sum
are kept in f32, and the result is rounded to f16/bf16 **once**, when it is stored.

This is the contract of:

- **Burn's own half-precision `matmul`** on the cubecl backends.
  `MatmulElems::from_globals` ([cubek-matmul `elems.rs` L43-L63](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-matmul/src/definition/elems.rs#L43-L63))
  picks an f32 accumulator for f16/bf16 outputs:

  ```rust
  pub fn from_globals(global_elems: &MatmulGlobalElems) -> Self {
      let acc_type = if global_elems.out == half::f16::elem_type_native()
          || global_elems.out == half::bf16::elem_type_native()
      {
          f32::elem_type_native()
      } else {
          global_elems.out
      };
  ```

- **Burn's implicit-GEMM convolutions** (`simple_sync_cmma` etc.), which use that same
  `from_globals`.
- **Burn's Flex bf16 convolution**, which converts to f32, convolves, and rounds once
  ([`bf16_via_f32!`, conv_common.rs L29-L44](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv_common.rs#L29-L44)).
- cuDNN and oneDNN, which accumulate half-precision convolutions in f32, and PyTorch, which
  calls them.

Because Burn picks kernels by autotune, the same convolution may run on an accurate kernel or an
inaccurate one depending on the shape, the device and the build features. As things stand, the
precision of a half-precision model depends on which kernel won the race.

## 2. How to check it exactly

Tolerance-based tests cannot tell "summed in f32, rounded once" from "summed in f16": both are
within a few ULPs. This check uses a test that has a single right answer:

- Every input and weight is a multiple of 2^-6 in [-1, 1] (129 distinct values, all exact in
  f16 and bf16).
- Every product is then a multiple of 2^-12 with magnitude at most 1, so every partial sum is
  **exact in f32**, whatever the summation order, as long as its magnitude stays below 2^12
  (f32 has 24 significant bits). Sums of these zero-mean values stay far below that: the
  largest exact result in the repro is 60.7 in magnitude.
- So the correct half-precision result is known exactly: compute the sum exactly (f64 on the
  host), round it to the half type once. Any output that differs from that value was rounded
  somewhere along the way.

The method is the one used in [burn#6584](https://github.com/tracel-ai/burn/issues/6584) and
[cubek#1252](https://github.com/tracel-ai/cubek/issues/1252).

## 3. Repro program

A standalone program: it needs nothing but Burn at the pinned commit. It runs `conv2d`,
`conv_transpose2d` and conv2d's input gradient (via autodiff) on six problems, and prints how
many outputs differ from the exact sum rounded once.

`Cargo.toml`:

```toml
[package]
name = "half-conv-repro"
version = "0.1.0"
edition = "2024"

[features]
cuda = ["burn/cuda"]
wgpu = ["burn/wgpu"]
vulkan = ["burn/vulkan"]
cpu = ["burn/cpu"]
autotune = ["burn/autotune"]
fusion = ["burn/fusion"]

[dependencies]
burn = { git = "https://github.com/tracel-ai/burn", rev = "242e28c4213e470afc44a7a3568d4649d48c04da", default-features = false, features = ["std", "flex", "autodiff"] }
```

`default-features = false` keeps `autotune` and `fusion` off unless asked for, so that both
configurations can be compared: Burn's default features turn both on.

One build note: a fresh lockfile resolves `llvm-sys` to a version that `pliron-llvm` 0.20 (pulled
in by the CUDA and burn-cpu runtimes) does not compile against. Pin the one Burn's own lockfile
uses:

```sh
cargo generate-lockfile && cargo update -p llvm-sys --precise 231.0.1
```

`src/main.rs`:

```rust
//! Does a half-precision convolution in burn round once?
//!
//! Every input is a multiple of 2^-6 in [-1, 1], so every product is a multiple of 2^-12 and
//! every partial sum of these sizes is exact in f32. The correct half-precision result is
//! therefore known exactly: the exact sum, rounded once to the half dtype. This program counts
//! how many outputs of each operation differ from it.
//!
//! Usage: `half_conv_report <device> [f16|bf16]`, `<device>` one of
//! `flex | cuda | wgpu | vulkan | cpu` (the backend must be enabled as a burn feature).

use burn::tensor::{
    DType, Device, Tensor, TensorData,
    module::{conv_transpose2d, conv2d},
    ops::{ConvOptions, ConvTransposeOptions},
};

/// Deterministic multiples of 2^-6 in [-1, 1].
fn values(state: &mut u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*state >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

/// The exact sums, each rounded once to `dtype` (and widened back to f32 for comparison).
fn rounded_once(exact: &[f64], dtype: DType) -> Vec<f32> {
    // Every exact value here is representable in f32, so `as f32` does not round.
    TensorData::new(exact.iter().map(|v| *v as f32).collect(), [exact.len()])
        .convert_dtype(dtype)
        .convert_dtype(DType::F32)
        .try_to_vec::<f32>()
        .unwrap()
}

fn count_off(got: Tensor<4>, expected: &[f32]) -> usize {
    let got: Vec<f32> = got.cast(DType::F32).into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(got.len(), expected.len());
    got.iter().zip(expected).filter(|(g, e)| g != e).count()
}

/// A 2D convolution problem: `[batch, c_in, c_out, groups]`, a square kernel, a stride, and the
/// square input side. No padding, no dilation.
#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    shape: [usize; 4],
    kernel: usize,
    stride: usize,
    side: usize,
}

/// `conv2d(x, w)`; x `[b, c_in, side, side]`, w `[c_out, c_in / groups, k, k]`.
fn conv2d_off(device: &Device, dtype: DType, case: Case) -> (usize, usize) {
    let Case {
        shape: [batch, c_in, c_out, groups],
        kernel: k,
        stride: s,
        side,
        ..
    } = case;
    let (cig, cog) = (c_in / groups, c_out / groups);
    let out = (side - k) / s + 1;
    let mut state = 0x2545_f491;
    let x = values(&mut state, batch * c_in * side * side);
    let w = values(&mut state, c_out * cig * k * k);

    let mut exact = vec![0.0f64; batch * c_out * out * out];
    for b in 0..batch {
        for oc in 0..c_out {
            let g = oc / cog;
            for oy in 0..out {
                for ox in 0..out {
                    let mut sum = 0.0;
                    for icg in 0..cig {
                        let ic = g * cig + icg;
                        for ky in 0..k {
                            for kx in 0..k {
                                let xv =
                                    x[((b * c_in + ic) * side + oy * s + ky) * side + ox * s + kx];
                                let wv = w[((oc * cig + icg) * k + ky) * k + kx];
                                sum += xv as f64 * wv as f64;
                            }
                        }
                    }
                    exact[((b * c_out + oc) * out + oy) * out + ox] = sum;
                }
            }
        }
    }
    let expected = rounded_once(&exact, dtype);

    let x = Tensor::<4>::from_data(
        TensorData::new(x, [batch, c_in, side, side]),
        (device, dtype),
    );
    let w = Tensor::<4>::from_data(TensorData::new(w, [c_out, cig, k, k]), (device, dtype));
    let y = conv2d(x, w, None, ConvOptions::new([s; 2], [0; 2], [1; 2], groups));
    (count_off(y, &expected), expected.len())
}

/// `conv_transpose2d(x, w)`; x `[b, c_in, side, side]`, w `[c_in, c_out / groups, k, k]`.
fn conv_transpose2d_off(device: &Device, dtype: DType, case: Case) -> (usize, usize) {
    let Case {
        shape: [batch, c_in, c_out, groups],
        kernel: k,
        stride: s,
        side,
        ..
    } = case;
    let (cig, cog) = (c_in / groups, c_out / groups);
    let out = (side - 1) * s + k;
    let mut state = 0x2545_f491;
    let x = values(&mut state, batch * c_in * side * side);
    let w = values(&mut state, c_in * cog * k * k);

    let mut exact = vec![0.0f64; batch * c_out * out * out];
    for b in 0..batch {
        for ic in 0..c_in {
            let g = ic / cig;
            for ocg in 0..cog {
                let oc = g * cog + ocg;
                for iy in 0..side {
                    for ix in 0..side {
                        let xv = x[((b * c_in + ic) * side + iy) * side + ix] as f64;
                        for ky in 0..k {
                            for kx in 0..k {
                                let wv = w[((ic * cog + ocg) * k + ky) * k + kx] as f64;
                                exact
                                    [((b * c_out + oc) * out + iy * s + ky) * out + ix * s + kx] +=
                                    xv * wv;
                            }
                        }
                    }
                }
            }
        }
    }
    let expected = rounded_once(&exact, dtype);

    let x = Tensor::<4>::from_data(
        TensorData::new(x, [batch, c_in, side, side]),
        (device, dtype),
    );
    let w = Tensor::<4>::from_data(TensorData::new(w, [c_in, cog, k, k]), (device, dtype));
    let options = ConvTransposeOptions::new([s; 2], [0; 2], [0; 2], [1; 2], groups);
    let y = conv_transpose2d(x, w, None, options);
    (count_off(y, &expected), expected.len())
}

/// The gradient of `sum(conv2d(x, w) * upstream)` with respect to `x`, which is exactly
/// conv2d's input gradient for the output gradient `upstream`.
fn input_gradient_off(device: &Device, dtype: DType, case: Case) -> (usize, usize) {
    let Case {
        shape: [batch, c_in, c_out, groups],
        kernel: k,
        stride: s,
        side,
        ..
    } = case;
    let (cig, cog) = (c_in / groups, c_out / groups);
    let out = (side - k) / s + 1;
    let mut state = 0x2545_f491;
    let x = values(&mut state, batch * c_in * side * side);
    let w = values(&mut state, c_out * cig * k * k);
    let upstream = values(&mut state, batch * c_out * out * out);

    let mut exact = vec![0.0f64; batch * c_in * side * side];
    for b in 0..batch {
        for oc in 0..c_out {
            let g = oc / cog;
            for oy in 0..out {
                for ox in 0..out {
                    let gv = upstream[((b * c_out + oc) * out + oy) * out + ox] as f64;
                    for icg in 0..cig {
                        let ic = g * cig + icg;
                        for ky in 0..k {
                            for kx in 0..k {
                                let wv = w[((oc * cig + icg) * k + ky) * k + kx] as f64;
                                exact[((b * c_in + ic) * side + oy * s + ky) * side
                                    + ox * s
                                    + kx] += gv * wv;
                            }
                        }
                    }
                }
            }
        }
    }
    let expected = rounded_once(&exact, dtype);

    let ad = device.clone().autodiff();
    let x = Tensor::<4>::from_data(TensorData::new(x, [batch, c_in, side, side]), (&ad, dtype))
        .require_grad();
    let w = Tensor::<4>::from_data(TensorData::new(w, [c_out, cig, k, k]), (&ad, dtype));
    let upstream = Tensor::<4>::from_data(
        TensorData::new(upstream, [batch, c_out, out, out]),
        (&ad, dtype),
    );
    let y = conv2d(
        x.clone(),
        w,
        None,
        ConvOptions::new([s; 2], [0; 2], [1; 2], groups),
    );
    let grads = (y * upstream).sum().backward();
    (
        count_off(x.grad(&grads).unwrap(), &expected),
        expected.len(),
    )
}

const CASES: [Case; 6] = [
    Case {
        name: "dense 8->16, 3x3",
        shape: [2, 8, 16, 1],
        kernel: 3,
        stride: 1,
        side: 8,
    },
    Case {
        name: "dense 8->16, 3x3, stride 2",
        shape: [2, 8, 16, 1],
        kernel: 3,
        stride: 2,
        side: 9,
    },
    Case {
        name: "depthwise 8, 3x3",
        shape: [2, 8, 8, 8],
        kernel: 3,
        stride: 1,
        side: 8,
    },
    Case {
        name: "grouped 8->16, 8 groups",
        shape: [2, 8, 16, 8],
        kernel: 3,
        stride: 1,
        side: 8,
    },
    // Forward: each output sums 512 channels x 9 taps. Transpose and input gradient: 72 terms.
    Case {
        name: "512->8, 3x3",
        shape: [1, 512, 8, 1],
        kernel: 3,
        stride: 1,
        side: 4,
    },
    // Transpose and input gradient: a centre value sums 512 channels x 9 taps. Forward: 72.
    Case {
        name: "8->512, 3x3",
        shape: [1, 8, 512, 1],
        kernel: 3,
        stride: 1,
        side: 6,
    },
];

fn device(name: &str) -> Device {
    #[allow(unused_imports)]
    use burn::tensor::DeviceKind::DefaultDevice;
    match name {
        "flex" => Device::flex(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "wgpu")]
        "wgpu" => Device::wgpu(DefaultDevice),
        #[cfg(feature = "vulkan")]
        "vulkan" => Device::vulkan(DefaultDevice),
        #[cfg(feature = "cpu")]
        "cpu" => Device::cpu(),
        other => panic!("unknown or disabled device {other}"),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap_or_else(|| "flex".into());
    let dtype = match args.next().as_deref() {
        None | Some("f16") => DType::F16,
        Some("bf16") => DType::BF16,
        Some(other) => panic!("unknown dtype {other}"),
    };
    let device = device(&name);
    if !device.supports_dtype(dtype) {
        println!("{name} {dtype:?}: not supported by this device");
        return;
    }
    let show = |(off, n): (usize, usize)| match off {
        0 => format!("ok ({n})"),
        off => format!("{off} / {n} wrong"),
    };

    println!("{name} {dtype:?}: values that differ from the exact sum rounded once");
    println!(
        "{:28} | {:16} | {:16} | {:16}",
        "case", "conv2d", "conv_transpose2d", "input gradient"
    );
    for case in CASES {
        // The transpose gets the conv's channels swapped: it maps c_out back to c_in.
        let [b, ci, co, g] = case.shape;
        let transpose = Case {
            shape: [b, co, ci, g],
            side: (case.side - case.kernel) / case.stride + 1,
            ..case
        };
        println!(
            "{:28} | {:16} | {:16} | {:16}",
            case.name,
            show(conv2d_off(&device, dtype, case)),
            show(conv_transpose2d_off(&device, dtype, transpose)),
            show(input_gradient_off(&device, dtype, case)),
        );
    }
}
```

Each row's `conv_transpose2d` column is the *adjoint* of that row's `conv2d`: it maps the
conv's output shape back to its input shape, with the conv's weight layout, i.e. the same
arithmetic as the input gradient, but reached through the public `conv_transpose2d` rather than
through autodiff. The two columns exercise different kernel selections (section 5.3).

Run, keeping every GPU run on one device:

```sh
# Without autotune: Burn's ConvStrategy::default() is Direct.
cargo run --release --features cuda   -- cuda f16
cargo run --release --features cuda   -- cuda bf16
cargo run --release --features wgpu   -- wgpu f16        # WGSL
cargo run --release --features vulkan -- vulkan f16      # SPIR-V
cargo run --release --features cpu    -- cpu f16         # burn-cpu (cubecl CPU runtime)
cargo run --release                   -- flex f16
# Burn's default configuration: autotune + fusion.
cargo run --release --features cuda,autotune,fusion -- cuda f16
```

(`CUDA_VISIBLE_DEVICES=0` and `CUBECL_WGPU_DEFAULT_DEVICE='DiscreteGpu(0)'` pinned these runs to
one GPU.)

Correct output, for every backend, dtype and configuration, is `ok` in every cell, which is what
Flex prints for bf16 today:

```
flex BF16: values that differ from the exact sum rounded once
case                         | conv2d           | conv_transpose2d | input gradient
dense 8->16, 3x3             | ok (1152)        | ok (1024)        | ok (1024)
dense 8->16, 3x3, stride 2   | ok (512)         | ok (1296)        | ok (1296)
depthwise 8, 3x3             | ok (576)         | ok (1024)        | ok (1024)
grouped 8->16, 8 groups      | ok (1152)        | ok (1024)        | ok (1024)
512->8, 3x3                  | ok (32)          | ok (8192)        | ok (8192)
8->512, 3x3                  | ok (8192)        | ok (288)         | ok (288)
```

## 4. Observed behavior

Measured with the program above on burn `242e28c`, one RTX 3090, Linux (section 10). Cells are
"values wrong", out of the total in the first column; **ok** means every value matched.
"AT" is `--features autotune,fusion` (Burn's default configuration).

### 4.1 f16 `conv2d` (forward)

| case (values) | Flex | CUDA | wgpu | Vulkan | burn-cpu | CUDA AT | wgpu AT | Vulkan AT |
|---|---|---|---|---|---|---|---|---|
| dense 8->16 (1152) | ok | 932 | 897 | 854 | 767 | 932 | 897 | ok |
| dense, stride 2 (512) | ok | 401 | 384 | 374 | 335 | 401 | 384 | ok |
| depthwise 8 (576) | **257** | 221 | 221 | 221 | 221 | 221 | 221 | 226 |
| grouped 8->16 (1152) | ok | 438 | 438 | 438 | 438 | 438 | 438 | 438 |
| 512->8, 4608 terms (32) | **15** | 31 | 30 | 31 | 29 | ok | 30 | ok |
| 8->512 (8192) | ok | 6592 | 6343 | 6191 | 5465 | ok | 6343 | ok |

burn-cpu with autotune did not finish the f16 run in 15 minutes (section 10).

### 4.2 f16 `conv_transpose2d`

| case (values) | Flex | CUDA | wgpu | Vulkan | burn-cpu | CUDA AT | wgpu AT | Vulkan AT |
|---|---|---|---|---|---|---|---|---|
| dense (1024) | 467 | 814 | 814 | 790 | 814 | 814 | 355 | 790 |
| stride 2 (1296) | 238 | 785 | 785 | 819 | 785 | 785 | 225 | 819 |
| depthwise (1024) | 237 | 201 | 201 | 201 | 201 | 201 | 201 | 201 |
| grouped (1024) | 375 | 384 | 384 | 384 | 384 | 384 | 384 | 384 |
| adjoint of 512->8 (8192) | 1993 | 4484 | 4484 | 4396 | 4484 | 4484 | 1846 | 4396 |
| adjoint of 8->512, 4608 terms (288) | 118 | 275 | 275 | 275 | 275 | 105 | 105 | 275 |

**Not one configuration is correct for any case.**

### 4.3 f16 conv2d input gradient

| case (values) | Flex | CUDA | wgpu | Vulkan | burn-cpu | CUDA AT | wgpu AT | Vulkan AT |
|---|---|---|---|---|---|---|---|---|
| dense (1024) | 464 | 824 | 824 | 771 | 824 | 824 | 369 | **ok** |
| stride 2 (1296) | 240 | 827 | 827 | 771 | 827 | 827 | 227 | 771 |
| depthwise (1024) | 222 | 206 | 206 | 206 | 206 | 206 | 206 | 206 |
| grouped (1024) | 353 | 373 | 373 | 373 | 373 | 373 | 373 | 373 |
| 512->8 (8192) | 2057 | 4413 | 4413 | 4396 | 4413 | 4413 | 1883 | **ok** |
| 8->512, 4608 terms (288) | 126 | 279 | 279 | 279 | 279 | **ok** | 107 | 279 |

Correct only where autotune happens to pick an implicit-GEMM kernel (section 5.3).

### 4.4 bf16

Flex bf16 is correct everywhere (section 3). wgpu (WGSL) and Vulkan report bf16 unsupported.

| case | CUDA conv / transpose / grad | CUDA AT conv / transpose / grad | burn-cpu conv / transpose / grad | burn-cpu AT conv / transpose / grad |
|---|---|---|---|---|
| dense | 961 / 812 / 818 | 961 / 812 / 818 | 801 / 834 / 806 | 801 / 373 / 382 |
| stride 2 | 413 / 880 / 895 | 413 / 880 / 895 | 365 / 899 / 899 | 365 / 270 / 237 |
| depthwise | 305 / 372 / 369 | 305 / 372 / 369 | 332 / 461 / 423 | 332 / 461 / 423 |
| grouped | 622 / 521 / 480 | 622 / 521 / 480 | 674 / 600 / 559 | 674 / 600 / 559 |
| 512->8 | 32 / 5102 / 5114 | ok / 5102 / 5114 | 26 / 5402 / 5465 | 26 / 2315 / 2283 |
| 8->512 | 6656 / 273 / 281 | ok / 114 / ok | 5761 / 278 / 276 | 5761 / 114 / 101 |

### 4.5 The error grows with the length of the sum

An exact count says whether a kernel rounds once; it does not say how far off the result is. For
that, compare a patch convolution (kernel = stride, so it *is* a matmul of the input's patches)
with the same patches' `matmul`, both from the same half-rounded inputs, against an f32
reference on the CPU. The ratio of their mean relative errors is 1.0 when the conv sums in f32,
and grows with the reduction length `c_in · k²` when it sums in the half type:

| reduction length | 64 (1x1, 64 ch) | 147 (7x7, 3 ch) | 588 (14x14, 3 ch) | 2304 (3x3, 256 ch) |
|---|---|---|---|---|
| CUDA f16, no autotune | 5.8x | 9.0x | 17.7x | 35.6x |
| CUDA bf16, no autotune | 5.9x | 8.8x | 17.6x | 34.0x |
| wgpu f16, no autotune | 5.9x | 8.8x | 17.8x | 30.6x |
| Vulkan f16, no autotune | 5.2x | 9.0x | 17.7x | 26.6x |
| burn-cpu f16, no autotune | 5.9x | 8.9x | 17.6x | 8.5x |
| wgpu f16, autotune | 1.0 | 8.8x | 17.7x | 30.4x |
| Vulkan f16, autotune | 1.0 | 8.8x | 1.0 | 1.0 |
| CUDA f16/bf16, autotune | 1.0 | 1.0 | 1.0 | 1.0 |

The f16 matmul's own relative error stays at about 1.76e-4 across these; on CUDA without
autotune the conv's reaches 6.24e-3. (burn-cpu's lower ratio at 2304 is consistent with the
direct kernel's per-channel-block partial sums on a single-unit plane: shorter f16 chains, the
same defect.) This measures patch convolutions only. CUDA's 1.0 under autotune holds because an
implicit-GEMM kernel wins those shapes, while the small 3x3 convolutions in 4.1 stay wrong.

### 4.6 With the fixes in review

The same program with [cubek#1021](https://github.com/tracel-ai/cubek/pull/1021) applied to the
pinned cubek (its kernel change applies cleanly to `c43230f`), f16:

| | conv2d | conv_transpose2d | input gradient |
|---|---|---|---|
| CUDA, wgpu, Vulkan, burn-cpu, no autotune | **ok in every case** | unchanged (all wrong) | unchanged (all wrong) |
| CUDA AT | ok except depthwise (221) | unchanged | unchanged |
| Vulkan AT | ok except depthwise (226) | unchanged | unchanged |

With autotune, depthwise stays wrong because the separate depthwise kernel (fix 2) wins the race.
Without autotune the direct kernel handles depthwise too, and it is then correct.

With [burn#6600](https://github.com/tracel-ai/burn/pull/6600) applied, Flex f16 `conv2d` is
**ok in every case**; Flex `conv_transpose2d` and the input gradient are unchanged (467, 238,
237, 375, 1993, 118 and 464, 240, 222, 353, 2057, 126 wrong), as its description says.

So the two open fixes, merged, would fix the forward convolution except for depthwise under
autotune. They would leave every transposed convolution and every input gradient as they are.

## 5. Why: each code path

### 5.1 How a convolution reaches a kernel

On the cubecl backends (CUDA, wgpu, Vulkan, burn-cpu, ROCm, Metal), `conv2d` goes through
`burn-cubecl`. Without the `autotune` feature the strategy is `Direct`
([conv/base.rs L33-L43](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/base.rs#L33-L43)):

```rust
impl Default for ConvStrategy {
    fn default() -> Self {
        // if autotune is enabled, default to autotune
        #[cfg(feature = "autotune")]
        return ConvStrategy::Autotune;

        // if autotune is disabled, default to the more memory-conservative algorithm
        #[cfg(not(feature = "autotune"))]
        ConvStrategy::Direct
    }
}
```

With `autotune`, the forward candidates
([forward/tune.rs](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/forward/tune.rs#L53-L241))
are raced and the fastest wins:

| candidate | sums in | accepts |
|---|---|---|
| `conv_direct` (cubek direct kernel) | **the tensor dtype** | everything |
| `conv_depthwise*` (cubek depthwise kernel, five tilings) | **the tensor dtype** | `groups == c_in == c_out` |
| `simple_{sync,async,tma}_{cmma,mma}` (implicit GEMM) | f32 | `groups == 1`, with tensor cores / cooperative matrices |
| `conv_im2col_1x1` (Burn `matmul`) | f32 | 1x1 kernels |
| `conv_im2col_gather`, `conv_unit_*` | f32 | **F32 only** ([im2col.rs L138](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L138), [unit.rs L34](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/unit.rs#L34)) |

So in half precision:

- **grouped** convolutions have only the direct kernel,
- **depthwise** ones the direct and depthwise kernels, both inaccurate,
- **dense** ones on WGSL (no cooperative matrices) only the direct kernel and, for 1x1, the
  im2col matmul. That is why wgpu AT is right for 1x1 and wrong for everything larger.
- Where implicit GEMM is available (CUDA, Vulkan on NVIDIA), it competes with the direct kernel
  and often loses on small shapes, which are then wrong.

### 5.2 cubek: the direct and depthwise forward kernels

The direct kernel
([cubek direct.rs L46-L171](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-convolution/src/kernels/forward/direct.rs#L46-L171))
is generic over one element type `E`, the tensor's, and keeps both of its accumulators in it:

```rust
fn direct_conv2d_kernel<E: Numeric, NIn: Size, NOut: Size>(
    input: &Tensor<Vector<E, NIn>>,
    weight: &Tensor<Vector<E, NIn>>,
    ...
    let mut sum = bias.unwrap_or_else(|| Vector::zero());            // Vector<E, NOut>
    ...
            let mut partials = Array::<Vector<E, NIn>>::new(channel_block);
```

and adds every product into them in `E`
([L313](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-convolution/src/kernels/forward/direct.rs#L313),
[L345](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-convolution/src/kernels/forward/direct.rs#L345)):

```rust
            partials[j] += val * weight[weight_offs / vector_size_in];
...
                sum.insert(v, sum.extract(v) + val.extract(i));
```

The depthwise kernel
([cubek depthwise.rs L180-L204](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-convolution/src/kernels/forward/depthwise.rs#L180-L204))
contracts straight into the output's memory window:

```rust
            for unit in plane.leaves() {
                let mut out = out
                    .at(&unit)
                    .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
                out.mm(&weight.at(&unit), &input.at(&unit));
            }
```

and that window is bound at the tensor's dtype
([L485](https://github.com/tracel-ai/cubek/blob/c43230fd4c5c403abba0780217c51d25dfe1d21c/crates/cubek-convolution/src/kernels/forward/depthwise.rs#L485)).
In cubecl's tile DSL, a memory-window contraction accumulates at the window's own element
([cubecl-tile ops/matmul/base.rs L46-L68](https://github.com/tracel-ai/cubecl/blob/831ada82cdb14650934fccc1e68db8edf2fe51e3/crates/cubecl-tile/src/ops/matmul/base.rs#L46-L68),
`let define!(Served) = this.element();`), and it has no way to ask for a wider accumulator.
[cubek#1252](https://github.com/tracel-ai/cubek/issues/1252) reports that opening an f32
register accumulator instead fails at expansion for this contraction.

### 5.3 burn-cubecl: the transposed convolution and the input gradient

`conv2d`'s input gradient is `conv_data_backward`
([ops/module.rs L79-L93](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/ops/module.rs#L79-L93)).
Without autotune it is the fallback, `conv_transpose2d` with its default strategy
([backward_data/fallback.rs L88](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/backward_data/fallback.rs#L88)).
With autotune the candidates are
([backward_data/tune.rs](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/backward_data/tune.rs#L26-L232)):

| input-gradient candidate | sums in | f16 result, each run alone (CUDA) |
|---|---|---|
| `dgrad_fallback` -> `conv_transpose2d` | whatever the transpose picks | wrong |
| `dgrad_im2col` (matmul, then `col2im`) | f32, but **rounded to f16 per tap** | wrong (369/1024, 227/1296, 107/288) |
| `dgrad_stride_phases` (implicit GEMM per phase) | f32 | **ok** where it runs (of these cases it accepted only stride 2) |
| `simple_sync_{cmma,mma}` (implicit GEMM) | f32 | **ok** where it runs (accepted the stride-1 dense cases; needs tensor cores) |
| `dgrad_unit_*` | - | F32 only |

and `conv_transpose2d` itself has two candidates
([conv_transpose2d/tune.rs L28, L37](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/tune.rs#L28-L44)),
**both wrong**:

| transpose candidate | sums in | f16 result, each run alone (CUDA; dense / stride 2 / depthwise / 4608 terms) |
|---|---|---|
| `conv_transpose2d_direct` | **the tensor dtype** | 700/1024, 645/1296, 201/1024, 191/200 |
| `conv_transpose2d_col2im` | f32, but **rounded to f16 per tap** | 344/1024, 220/1296\*, 95/1024, 61/200 |

\* With fix 5 applied: a unit-test build splits every batch, so without it this cell also shows
the section 6 bug (761/1296 on CUDA, 1295/1296 on Vulkan, wgpu and burn-cpu).

No candidate is correct for a depthwise input gradient.

**The direct transpose kernel** is Burn's own, and keeps its sum in `E`
([conv_transpose2d/transpose_direct.rs L164](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/transpose_direct.rs#L164)):

```rust
    let bias: ComptimeOption<Vector<E, N>> = bias.as_ref().map(|bias| bias[oc_out / line]);
    let mut sum = bias.unwrap_or(Vector::broadcast(E::from_int(0)));
    ...
                        let value = input[idx_input + in_c * input.stride(3)];
                        sum += Vector::broadcast(value)
                            * weight[(idx_weight + in_c * weight.stride(0)) / line];
```

The 3D kernel does the same
([conv_transpose3d/transpose_direct.rs L89](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/transpose_direct.rs#L89)).

**The col2im route rounds twice.** It computes one column per (output channel, tap) with a
matmul whose *output* is in the tensor dtype
([conv_transpose2d/col2im.rs L165-L166](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs#L165-L166)):

```rust
    let dtype = input.dtype;
    let columns = matmul(weight, input, None, MatmulStrategy::default(), dtype)?;
```

The matmul sums the channels in f32, then rounds each tap's partial sum to f16 when it stores the
column. `col2im` then sums the taps in f32 again
([L187-L191](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs#L187-L191)),
which is right, but it is summing values that were already rounded:

```rust
    let dtype = columns.dtype;
    let accumulation_dtype = match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        _ => dtype,
    };
```

The kernel reads `columns: &Tensor<E>`, so the columns have to be in the output dtype. The same
matmul-into-`E` then f32-`col2im` pattern is in the input-gradient im2col
([im2col.rs L368](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L368),
[L810](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L810))
and in the 3D col2im
([conv_transpose3d/col2im.rs L170](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/col2im.rs#L170)).

**Weight gradients** (not measured here). The fallback computes them as a forward convolution
with the default strategy
([backward_weight/fallback.rs L81, L113, L164](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/backward_weight/fallback.rs#L81)),
a reduction over `batch x spatial`, often the longest in the network. Fixes 1 and 2 would cover
that route; the weight-gradient autotune's other candidates were not examined.

### 5.4 Flex

Flex converts bf16 to f32, so bf16 is correct. f16 has three problems.

**Dense convolutions** go through the `gemm` crate's f16 kernel (`gemm_f16`,
[conv.rs L2029](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L2029)).
`gemm-f16` 0.19 computes each `kc`-deep block of the reduction in f32, but writes the running sum
back into the f16 destination between blocks
([gemm-f16 `gemm.rs` L703](https://docs.rs/crate/gemm-f16/0.19.0/source/src/gemm.rs#703)):

```rust
                                            *dst = simd
                                                .into_dst(alpha * simd.from_dst(*dst) + tmp[j][i]);
```

So a reduction that fits in one block rounds once, and a longer one (the 4608-term case) rounds
once per block. Flex's f16 `matmul` has the same cause
([matmul.rs L102](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/matmul.rs#L102);
[burn#6582](https://github.com/tracel-ai/burn/issues/6582)).

**Depthwise and small-channel convolutions** add every tap into the f16 output plane
([conv.rs L1393](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L1393),
[L1618](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L1618),
the accumulation at
[L1347-L1350](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L1347-L1350)):

```rust
                            *out_slice.get_unchecked_mut(i) =
                                *in_slice.get_unchecked(i) * w_val + *out_slice.get_unchecked(i);
```

with `T = f16` ([L1380](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L1380), [L1610](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv.rs#L1610)).

**The transposed convolution** computes per-tap f16 columns with the same `gemm`
([conv_transpose.rs L376](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv_transpose.rs#L376))
and then scatter-adds them into the f16 output
([L455](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv_transpose.rs#L455)):

```rust
                                            channel_output[out_idx] =
                                                T::add(channel_output[out_idx], val);
```

Flex does not override `conv2d_x_backward`, so its input gradient is Burn's default, which *is*
`conv_transpose2d`
([burn-backend conv.rs L441-L499](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-backend/src/backend/ops/modules/conv.rs#L441-L499)),
and inherits the same error. [burn#6600](https://github.com/tracel-ai/burn/pull/6600) fixes the
first two, and says explicitly that it leaves `conv_transpose` on its f16 path.

## 6. Related f32 bug: col2im loses split-batch output

Found while separating the transpose kernels above. This one is **not a precision issue**: it
returns garbage in f32.

### Behavior

`conv_transpose2d_col2im` splits the batch into runs when one launch would exceed 65535 cubes
(`batches_per_run`,
[im2col.rs L36-L58](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L36-L58)).
When it does, some or all runs' results never reach the returned tensor, which then holds
uninitialised memory. f32, release build, compared against the direct transpose kernel:

| f32 transpose, 3x3, 1 -> 1 channel | Vulkan | burn-cpu | CUDA |
|---|---|---|---|
| batch 2, 1100x1100 input, stride 2 (each batch runs alone) | **9,687,570 of 9,688,802 wrong** | **9,687,570 wrong** | ok |
| batch 2, 1100x1100, stride 1 | **2,428,615 of 2,428,808 wrong** | **2,428,615 wrong** | ok |
| batch 1, 1100x1100 (no split) | ok | ok | ok |
| batch 64, 256x256 (16 batches per run) | ok | ok | ok |

The wrong values are not zeros and not another batch's result.

### Cause

Each run writes its result into a slice of the output
([conv_transpose2d/col2im.rs L94-L109](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs#L94-L109)):

```rust
        for run in 0..runs {
            let input = index(input.clone(), run);
            let input = reshape(input, input_shape_run.clone());
            let im_shape = Shape::new([batches_per_run, im_channels, im_h, im_w]);
            let image_slice = index(image.clone(), run);
            let image_slice = reshape(image_slice, im_shape);
            execute(input, weight.clone(), bias.clone(), image_slice, ...)?;
        }
```

But `slice` returns a **view only when the slice's offsets are aligned**, and a **copy**
otherwise
([kernel/index/slice.rs L39-L61](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/index/slice.rs#L39-L61)):

```rust
    if offset_start.is_multiple_of(memory_offset_alignment)
        && offset_end.is_multiple_of(end_alignment)
    {
        CubeTensor::new(/* the same handle, offset */)
    } else {
        let output = empty_device_dtype(/* a new buffer */);
        slice_on_output(tensor, output, indices)
    }
```

When `index(image, run)` is a copy, `execute` writes the run's result into the copy, which is
then dropped, and `image` keeps whatever its fresh allocation held. Reading through a slice is
fine either way; writing into one is not. (Memory alignment is 64 bytes on Vulkan and
burn-cpu, 512 on CUDA. Which of CUDA's slices came back as views did not always follow this
rule as I read it, but every lost run, on every backend, was one written through a slice that
held the right answer while the image did not.)

The 3D col2im has the same loop
([conv_transpose3d/col2im.rs L124](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/col2im.rs#L124)),
not tested.

### Why the tests have not caught it

In `cfg(test)` builds, `batches_per_run` always returns 1
([im2col.rs L60-L68](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L60-L68)),
so burn-cubecl's own unit tests run every col2im with batch > 1 through this path. Whether
they see the bug depends on alignment and on what the allocator hands back. In a unit test, an
f32 transpose, 3x3, stride 2, batch 2, 8 -> 8 channels, 4x4 input, came back 647 of 1296 wrong
(worst error 4.5 on values near 1) on Vulkan, wgpu and burn-cpu, and ok on CUDA.

### Repro

Against burn-cubecl directly (it needs the `Gemm` strategy or autotune picking col2im), as an
integration test or binary, so that the library is built without `cfg(test)`:

```toml
[dependencies]
burn-backend = { git = "https://github.com/tracel-ai/burn", rev = "242e28c4213e470afc44a7a3568d4649d48c04da" }
burn-cubecl = { git = "https://github.com/tracel-ai/burn", rev = "242e28c4213e470afc44a7a3568d4649d48c04da", features = ["vulkan"] }
```

```rust
use burn_backend::{TensorData, ops::{ConvTransposeOptions, FloatTensorOps}};
use burn_cubecl::{
    CubeBackend, CubeDevice,
    kernel::conv::{ConvTranspose2dStrategy, conv_transpose2d},
    ops::into_data_sync,
};

fn main() {
    let device = CubeDevice::default();
    let (batch, side) = (2, 1100); // 37,813 cubes a batch at plane 32: each batch runs alone
    let x: Vec<f32> = (0..batch * side * side).map(|i| ((i * 7919) % 129) as f32 / 64.0 - 1.0).collect();
    let w: Vec<f32> = (0..9).map(|i| (i as f32 - 4.0) / 8.0).collect();
    let options = ConvTransposeOptions::new([2; 2], [0; 2], [0; 2], [1; 2], 1);
    let run = |strategy| {
        let t = |v: &[f32], s: [usize; 4]| CubeBackend::float_from_data(TensorData::new(v.to_vec(), s), &device);
        let y = conv_transpose2d(t(&x, [batch, 1, side, side]), t(&w, [1, 1, 3, 3]), None, options.clone(), strategy).unwrap();
        into_data_sync(y).try_to_vec::<f32>().unwrap()
    };
    let col2im = run(ConvTranspose2dStrategy::Gemm); // first, so it cannot reuse the direct result's buffer
    let direct = run(ConvTranspose2dStrategy::Direct);
    let wrong = col2im.iter().zip(&direct).filter(|(a, b)| (*a - *b).abs() > 1e-4).count();
    println!("col2im differs from direct in {wrong} of {} values", direct.len());
}
```

Expected: `0 of 9688802`. Observed on Vulkan and burn-cpu: almost all of them.

### Fix (verified)

Have each run write a tensor of its own and copy it into the output with `slice_assign`.
Verified on CUDA, Vulkan and burn-cpu (every case above then agrees with the direct kernel, and
burn-cubecl's existing `conv_transpose` tests pass):

```diff
--- a/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs
+++ b/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs
@@ -80,7 +80,7 @@
         let im_shape = Shape::new([runs, batches_per_run, im_channels, im_h, im_w]);
-        let image = empty_device_dtype(
+        let mut image = empty_device_dtype(
             input.client.clone(),
@@ -94,18 +94,39 @@
         for run in 0..runs {
             let input = index(input.clone(), run);
             let input = reshape(input, input_shape_run.clone());
-            let im_shape = Shape::new([batches_per_run, im_channels, im_h, im_w]);
-            let image_slice = index(image.clone(), run);
-            let image_slice = reshape(image_slice, im_shape);
+            // A run writes its own tensor: a slice of `image` is a copy whenever its offset is
+            // not aligned, and a kernel writing into that copy never reaches `image`.
+            let run_image = empty_device_dtype(
+                input.client.clone(),
+                input.device.clone(),
+                Shape::new([batches_per_run, im_channels, im_h, im_w]),
+                input.dtype,
+            );
             execute(
                 input,
                 weight.clone(),
                 bias.clone(),
-                image_slice,
+                run_image.clone(),
                 options.clone(),
                 kernel_h,
                 kernel_w,
             )?;
+            let run_image = reshape(
+                run_image,
+                Shape::new([1, batches_per_run, im_channels, im_h, im_w]),
+            );
+            let full = |end: usize| burn_backend::Slice::new(0, Some(end as isize), 1);
+            image = crate::kernel::slice_assign(
+                image,
+                &[
+                    burn_backend::Slice::new(run as isize, Some(run as isize + 1), 1),
+                    full(batches_per_run),
+                    full(im_channels),
+                    full(im_h),
+                    full(im_w),
+                ],
+                run_image,
+            );
         }
```

(Writing straight into the output with an offset, not through `slice`, would avoid the extra
copy; this is the smallest change that is clearly correct.) Since `slice` can silently return a
copy, any other caller that writes through a slice has the same hazard. In the conv kernels,
only the two col2im loops do.

## 7. Fix list

Ordered by what they unblock. "Verified" means the change was applied and the repro program
(or the tests named) confirmed it; "proposed" means it was not run.

| # | repo | change | fixes | status |
|---|---|---|---|---|
| 1 | cubek | Direct forward kernel: f32 accumulator | all cubecl forward convs without autotune; grouped convs; small dense convs under autotune; weight-gradient fallback | **PR [cubek#1021](https://github.com/tracel-ai/cubek/pull/1021), verified here**, awaiting review |
| 2 | cubek or cubecl | Depthwise forward kernel: f32 accumulator | depthwise convs under autotune | reported in [cubek#1252](https://github.com/tracel-ai/cubek/issues/1252), approach undecided |
| 2a | burn | Until 2 lands: decline the `conv_depthwise*` candidates for f16/bf16 | depthwise under autotune, once 1 is in | proposed |
| 3 | burn | Direct transpose kernels (2D, 3D): f32 accumulator | every transpose and input gradient without autotune; the direct candidate under autotune | proposed |
| 4 | burn | col2im routes: f32 columns, read as f32 by `col2im` | the col2im transpose and the input-gradient im2col | proposed |
| 5 | burn | col2im: write each run to its own tensor | the f32 split-batch garbage (section 6) | **verified**, patch above |
| 6 | burn | Flex f16 forward conv in f32 | all Flex forward cases | **PR [burn#6600](https://github.com/tracel-ai/burn/pull/6600), verified here**, awaiting review |
| 7 | burn | Flex f16 `conv_transpose` in f32 | Flex transpose and Flex input gradient | proposed |
| 8 | burn | Flex f16 matmul in f32 | Flex long-K f16 matmul (same cause as 6) | PR [burn#6608](https://github.com/tracel-ai/burn/pull/6608), not measured here |
| 9 | burn | Tests (section 8), and building `tensor_f16`/`autodiff_f16` for more backends | keeps 1-8 fixed | proposed; tests written and run |
| 10 | burn (optional) | Let the F32-only `conv_unit_*`/`conv_im2col_gather` candidates take half inputs | an accurate, fast half candidate on WGSL | proposed |

With 1, 2 (or 2a), 3, 4, 6 and 7, every cell of section 4 should be `ok`. Fixes 3 and 4 have to
land together: autotune races both transpose kernels, so either one left inaccurate keeps the
results wrong wherever it wins.

### Fix 1: cubek direct kernel ([cubek#1021](https://github.com/tracel-ai/cubek/pull/1021))

Adds an accumulator type `A` (f32 for half, `E` otherwise), keeps `sum` and `partials` in `A`,
and casts once on write. Its `src/` change applies cleanly to the pinned `c43230f`, but its test
file does not. Measured effect in section 4.6. It is the single largest fix, and it has been
waiting for review since 2026-10-29.

```diff
-fn direct_conv2d_kernel<E: Numeric, NIn: Size, NOut: Size>(
+fn direct_conv2d_kernel<E: Numeric, A: Numeric, NIn: Size, NOut: Size>(
 ...
-    #[define(E)] _dtype: ElemType,
+    #[define(E, A)] _dtypes: [ElemType; 2],
 ...
-            let mut partials = Array::<Vector<E, NIn>>::new(channel_block);
+            let mut partials = Array::<Vector<A, NIn>>::new(channel_block);
 ...
-    output.write(ABSOLUTE_POS, sum);
+    output.write(ABSOLUTE_POS, Vector::cast_from(sum));
```

### Fix 2: cubek/cubecl depthwise kernel

The depthwise kernel contracts into the output's memory window, which in cubecl-tile
accumulates at the window's element (section 5.2). The two options from
[cubek#1252](https://github.com/tracel-ai/cubek/issues/1252) are:

- **cubecl** (`cubecl-tile`): let a memory-window contraction accumulate at a wider element
  than it stores. That is general: any tile-DSL kernel that contracts into memory would get it.
- **cubek**: for half dtypes, contract into an f32 scratch output and cast it into the real one.
  Local, at the cost of a second pass over a bandwidth-bound kernel.

The issue asks the maintainers which to take. **Fix 2a** (burn) is a stopgap that works with
fix 1 alone: the depthwise candidates are already declined for non-depthwise shapes, so they
could also decline f16/bf16. Measured with fix 1: without autotune, where the direct kernel runs
depthwise, f16 depthwise is exact on every backend (section 4.6). Candidate list:
[forward/tune.rs L82-L135](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/forward/tune.rs#L82-L135),
wrapper:
[forward/depthwise.rs](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/forward/depthwise.rs).
It costs depthwise speed in half precision until 2 lands.

### Fix 3: burn-cubecl direct transpose kernels

The same change as fix 1, in Burn's own kernel: give `conv_transpose2d_direct`'s kernel an
accumulator type, keep `sum` in it, add products in it, and cast once on write.

- 2D: [conv_transpose2d/transpose_direct.rs L164](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/transpose_direct.rs#L164)
- 3D: [conv_transpose3d/transpose_direct.rs L89](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/transpose_direct.rs#L89)

Sketch, for the 2D kernel:

```rust
fn conv_transpose2d_direct_kernel<E: Numeric, A: Numeric, N: Size>(/* ... */,
    #[define(E, A)] _dtypes: [ElemType; 2],
) {
    let mut sum: Vector<A, N> = bias.map(|b| Vector::cast_from(b[oc_out / line]))
        .unwrap_or(Vector::broadcast(A::from_int(0)));
    // ...
    sum += Vector::broadcast(A::cast_from(value))
        * Vector::cast_from(weight[(idx_weight + in_c * weight.stride(0)) / line]);
    // ...
    output.write(ABSOLUTE_POS, Vector::cast_from(sum));
}
// launch: A = f32 for F16/BF16, else E (as `col2im` already chooses its accumulation dtype).
```

Without autotune this alone fixes every transpose and input-gradient cell for the cubecl
backends, because the default strategy is direct.

### Fix 4: burn-cubecl col2im routes, columns in f32

Ask the matmul for f32 columns, and let `col2im_kernel` read them at the accumulation type.
`matmul` already takes the output dtype as a parameter
([matmul/base.rs L29-L35](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/matmul/base.rs#L29-L35)):

```rust
// conv_transpose2d/col2im.rs, execute():
-    let columns = matmul(weight, input, None, MatmulStrategy::default(), dtype)?;
+    let columns_dtype = match dtype { DType::F16 | DType::BF16 => DType::F32, _ => dtype };
+    let columns = matmul(weight, input, None, MatmulStrategy::default(), columns_dtype)?;

// col2im_kernel: the columns are read at the accumulation type.
-fn col2im_kernel<E: Numeric, A: Numeric>(columns: &Tensor<E>, ...)
+fn col2im_kernel<E: Numeric, A: Numeric>(columns: &Tensor<A>, ...)
-                val += A::cast_from(columns[col_pos]);
+                val += columns[col_pos];
```

Sites: [conv_transpose2d/col2im.rs L166](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs#L166),
[conv_transpose3d/col2im.rs L170](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/col2im.rs#L170),
and the input-gradient im2col's matmul and `col2im`,
[im2col.rs L368](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L368)
and [L800-L866](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/im2col.rs#L800-L866).
The columns double in size for half inputs. Whether the matmul launch accepts f16 inputs with an
f32 output on every runtime was not checked.

### Fix 5: col2im split-batch output

The verified patch in section 6 (2D), plus the same change to
[conv_transpose3d/col2im.rs L124](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/conv_transpose3d/col2im.rs#L124).
Independent of the precision fixes, and the most urgent: it returns garbage in f32.

### Fix 6: Flex forward ([burn#6600](https://github.com/tracel-ai/burn/pull/6600))

Converts f16 to f32, convolves, rounds once (`f16_via_f32!` beside `bf16_via_f32!`), and
removes the f16-only kernels. Verified here: every Flex f16 forward cell becomes `ok`. Its
description measures the cost: dense f16 convs about 1.8-2x slower, depthwise about 2x faster.
It also suggests a cheaper middle path: keep the f16 `gemm` when the reduction fits one `kc`
block.

### Fix 7: Flex `conv_transpose`

The same route as fix 6 for `conv_transpose{1,2,3}d_f16`
([conv_transpose.rs L134](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-flex/src/ops/conv_transpose.rs#L134)
and the 1D/3D entries beside it), with fix 6's `f16_via_f32!` macro. bf16 already goes this way:

```rust
-conv_nd_via_3d!(conv_transpose2d_f16, conv_transpose3d_f16, expand_transpose_2d_to_3d, squeeze_3d_to_2d, 2, ConvTransposeOptions);
+f16_via_f32!(conv_transpose2d_f16, conv_transpose2d_f32, 2, ConvTransposeOptions);
```

This also fixes Flex's f16 input gradient, which is `conv_transpose2d` (section 5.4).

### Fix 8: Flex f16 matmul ([burn#6608](https://github.com/tracel-ai/burn/pull/6608))

Not a convolution, but the same `gemm-f16` cause. An upstream alternative for both 6 and 8 would
be for `gemm-f16` to keep the destination in f32 across `kc` blocks
([sarah-ek/gemm](https://github.com/sarah-ek/gemm)).

### Fix 10 (optional): half-precision WGSL candidates

On WGSL (no cooperative matrices), the only half candidates are the direct kernel and the 1x1
matmul. `conv_unit_*` and `conv_im2col_gather` are F32-only. The unit candidates build their
dtypes with `MatmulElems::from_single_dtype` (f16 accumulator,
[unit.rs L89](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-cubecl/src/kernel/conv/unit.rs#L89)),
so opening them to half would also need `from_globals`. Not needed for correctness once 1 lands;
it would give WGSL a fast *and* accurate half path.

## 8. Tests to land with the fixes

Each fix should come with exact tests in the shared suites, so that it cannot regress per
backend or per autotune outcome. The helper below is the `conv2d` one; the transpose and
input-gradient ones follow the same shape (the host loops are those of the repro program). They
are written for `crates/burn-backend-tests` and were run there (f32 suites pass; f16 suites fail
as in section 4).

`tests/tensor/float/module/conv2d.rs` (runs under `tensor` and `tensor_f16`):

```rust
// A half-precision convolution should sum in f32 and round once. Inputs are multiples of 2^-6 in
// [-1, 1], so every product and partial sum is exact in f32: the right output is the exact sum,
// rounded once to the float dtype. Trivially exact for the f32 suite; it discriminates under
// `tensor_f16`.
fn assert_conv2d_rounds_once([batch, c_in, c_out, groups]: [usize; 4], kernel: usize, side: usize) {
    let device = Default::default();
    let mut state = 0x2545_f491_u32;
    let mut values = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % 129) as f32 / 64.0 - 1.0
            })
            .collect()
    };
    let (c_in_g, c_out_g) = (c_in / groups, c_out / groups);
    let x = values(batch * c_in * side * side);
    let w = values(c_out * c_in_g * kernel * kernel);
    let out = side - kernel + 1;

    let mut expected = Vec::with_capacity(batch * c_out * out * out);
    for b in 0..batch {
        for oc in 0..c_out {
            let g = oc / c_out_g;
            for oy in 0..out {
                for ox in 0..out {
                    let mut sum = 0.0f64;
                    for icg in 0..c_in_g {
                        let ic = g * c_in_g + icg;
                        for ky in 0..kernel {
                            for kx in 0..kernel {
                                let xi = ((b * c_in + ic) * side + oy + ky) * side + ox + kx;
                                let wi = ((oc * c_in_g + icg) * kernel + ky) * kernel + kx;
                                sum += x[xi] as f64 * w[wi] as f64;
                            }
                        }
                    }
                    expected.push(sum as f32);
                }
            }
        }
    }
    let expected: Vec<f32> = TensorData::new(expected, [batch * c_out * out * out])
        .convert::<FloatElem>()
        .convert::<f32>()
        .to_vec()
        .unwrap();

    let x = TestTensor::<4>::from_data(TensorData::new(x, [batch, c_in, side, side]), &device);
    let w = TestTensor::<4>::from_data(TensorData::new(w, [c_out, c_in_g, kernel, kernel]), &device);
    let got: Vec<f32> = conv2d(x, w, None, ConvOptions::new([1, 1], [0, 0], [1, 1], groups))
        .into_data()
        .convert::<f32>()
        .to_vec()
        .unwrap();

    let off: Vec<_> = got.iter().zip(&expected).enumerate().filter(|(_, (g, e))| g != e).collect();
    assert!(
        off.is_empty(),
        "{} of {} outputs differ from the exact sum rounded once; first: {:?}",
        off.len(),
        expected.len(),
        off.iter().take(4).collect::<Vec<_>>()
    );
}

#[test]
fn test_conv2d_dense_rounds_once() { assert_conv2d_rounds_once([2, 8, 16, 1], 3, 8); }
#[test]
fn test_conv2d_depthwise_rounds_once() { assert_conv2d_rounds_once([2, 8, 8, 8], 3, 8); }
#[test]
fn test_conv2d_depthwise_multiplier_rounds_once() { assert_conv2d_rounds_once([2, 8, 16, 8], 3, 8); }
#[test]
fn test_conv2d_long_reduction_rounds_once() { assert_conv2d_rounds_once([1, 512, 8, 1], 3, 4); }
```

Companions, same pattern:

- `tests/tensor/float/module/conv_transpose2d.rs`: `assert_conv_transpose2d_rounds_once`,
  cases dense 8->8 3x3, stride 2, depthwise 8, and 512 -> 8 (4608 terms at the centre).
- `tests/autodiff/conv2d.rs`: `assert_conv2d_input_gradient_rounds_once` (build
  `sum(conv2d(x, w) * upstream)`, take `x.grad`), cases dense 8->16, stride 2, depthwise 8, and
  8 -> 512 (4608 terms).

Results of these tests today, f16 (autotune + fusion, as the backend-test aliases build):

| test | Flex | CUDA | Vulkan |
|---|---|---|---|
| conv2d dense / depthwise / multiplier / long | ok / 257 / ok / 15 | 932 / 221 / 438 / ok | ok / 226 / 438 / ok |
| conv_transpose2d dense / stride 2 / depthwise / long | 451 / 234 / 237 / 72 | 700 / 645 / 201 / 61 | 698 / 641 / 201 / 188 |
| input gradient dense / stride 2 / depthwise / long | (not built) | 824 / 827 / 206 / ok | ok / 771 / 206 / ok |

Coverage gaps in the suites themselves:

- `tensor_f16` is built only for vulkan, cuda, rocm, wgpu-msl, metal and flex
  ([tensor_f16.rs L3-L10](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-backend-tests/tests/tensor_f16.rs#L3-L10)),
  so not for WGSL or burn-cpu, the two backends where the direct kernel is the only half
  candidate.
- `autodiff_f16` is built only for vulkan, cuda, rocm, wgpu-msl and metal
  ([autodiff_f16.rs L3-L9](https://github.com/tracel-ai/burn/blob/242e28c4213e470afc44a7a3568d4649d48c04da/crates/burn-backend-tests/tests/autodiff_f16.rs#L3-L9)),
  so not for Flex.
- The backend-test aliases always enable autotune, so no shared test runs the no-autotune
  default (`ConvStrategy::Direct`) that a `default-features = false` user gets.
- A per-kernel test (each autotune candidate run on its own, as the tables in 5.3 were
  measured) belongs in burn-cubecl. It would catch an inaccurate candidate before autotune
  hides it on the CI machine's hardware.
- For fix 5, a test that sets `batches_per_run` from the cube count (as production does) rather
  than forcing 1, or an integration test (built without `cfg(test)`).

## 9. Why it matters

- **Silent and configuration-dependent.** The same model gives different half-precision results
  depending on the backend, on whether `autotune` is a feature, and on which kernel won the
  tuning race on that GPU. Nothing reports which.
- **Training.** Every half-precision input gradient on every backend is affected (section 4.3),
  and the weight gradient's fallback is a forward conv over `batch x spatial`, the longest
  reduction in a network.
- **Generative and segmentation models** use `conv_transpose2d` for upsampling, and no
  configuration of it is correct in f16 or bf16 (section 4.2).
- **Error grows with depth and width.** The error ratio grows with the reduction length (4.5) and
  compounds across layers. Measured downstream on burn 0.22.1 (CUDA, no `autotune`), before any
  of these fixes:
  - Llama 3.2 Vision's patch embedding (a 14x14 conv over 4 tiles of 560x560): carried
    through 40 vision layers, it moved the bf16 logits by 1.2, five times `transformers`'
    own bf16 error.
  - YOLOv8 classifiers (`yolov8n-cls`, `yolov8x-cls`), f16 on CUDA: logits 0.12 (n) and 0.41 (x)
    from a float64 reference, where PyTorch's own f16 is 0.026 and 0.021. With each conv summed
    in f32: 0.032 and 0.028.
- **Users' workaround is to avoid conv.** Running a patch convolution as a matmul is accurate,
  because Burn's matmul sums in f32. Users should not have to know that.

## 10. Environment and other observations

- 2x NVIDIA GeForce RTX 3090 (all runs on GPU 0), driver 595.112.07, CUDA 13.0, Vulkan 1.4.329.
- AMD Ryzen Threadripper 3990X; Linux 7.0; rustc 1.100.1.
- wgpu means wgpu's WGSL path (`--features wgpu`, here on Vulkan underneath); Vulkan means
  Burn's SPIR-V path (`--features vulkan`).

Seen along the way, out of scope here:

- **burn-cpu with `autotune`** did not finish the f16 repro in 15 minutes (bf16 did, in
  seconds). In an earlier, larger case (bf16/f16 `[2,3,112,112] x [256,3,14,14]`, stride 14) it
  ran 2h20m at ~800% CPU without finishing. Without autotune the same runs take seconds. Not
  diagnosed.
- **wgpu (WGSL) loses the device** autotuning an f32 `conv2d([1,512,4,4], [8,512,3,3])`. One
  candidate runs about 26 s and the device is reported lost. Reproducible 5 of 5; Vulkan (SPIR-V)
  is fine; without autotune the conv takes 121 ms. Not diagnosed.
- **Unsupported bf16 is not rejected.** `Device::supports_dtype` reports bf16 unsupported on wgpu
  and Vulkan. A bf16 convolution run anyway panics in the WGSL compiler (`to_wgsl.rs:107`) on
  wgpu. On Vulkan it returns wrong values for every output without an error, even where autotune
  picked the implicit-GEMM kernel that is right in f16.

---

*Investigated with Claude Code (an AI agent); the runs were on the author's machine.*
