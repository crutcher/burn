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
