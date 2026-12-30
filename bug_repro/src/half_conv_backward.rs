//! Does a half-precision `conv_transpose2d`, and conv2d's input gradient, round once?
//!
//! Same method as the `*_rounds_once` backend tests: inputs are multiples of 2^-6 in [-1, 1], so
//! the f32 sum is exact and the right answer is that sum rounded once to the half dtype. This
//! module reaches what the backend tests cannot: wgpu and burn-cpu (no `tensor_f16` /
//! `autodiff_f16` targets), bf16, and builds without `autotune`.

use crate::support::cpu_device;
use burn::{
    prelude::*,
    tensor::{
        DType, TensorData,
        module::{conv_transpose2d, conv2d},
        ops::{ConvOptions, ConvTransposeOptions},
    },
};

fn values(state: &mut u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*state >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

fn rounded(exact: &[f64], dtype: DType) -> Vec<f32> {
    let data = TensorData::new(exact.iter().map(|v| *v as f32).collect(), [exact.len()]);
    Tensor::<1>::from_data(data, &cpu_device())
        .cast(dtype)
        .cast(DType::F32)
        .into_data()
        .to_vec()
        .unwrap()
}

fn count_off(got: Tensor<4>, expected: &[f32]) -> usize {
    let got: Vec<f32> = got.cast(DType::F32).into_data().to_vec().unwrap();
    got.iter().zip(expected).filter(|(g, e)| g != e).count()
}

/// Outputs of `conv_transpose2d` that differ from the exact sum rounded once, and the total.
pub fn transpose_off(
    device: &Device,
    dtype: DType,
    [batch, c_in, c_out, groups]: [usize; 4],
    kernel: usize,
    stride: usize,
    side: usize,
) -> (usize, usize) {
    let mut state = 0x2545_f491_u32;
    let (c_in_g, c_out_g) = (c_in / groups, c_out / groups);
    let x = values(&mut state, batch * c_in * side * side);
    let w = values(&mut state, c_in * c_out_g * kernel * kernel);
    let out = (side - 1) * stride + kernel;

    let mut exact = vec![0.0f64; batch * c_out * out * out];
    for b in 0..batch {
        for ic in 0..c_in {
            let g = ic / c_in_g;
            for ocg in 0..c_out_g {
                let oc = g * c_out_g + ocg;
                for iy in 0..side {
                    for ix in 0..side {
                        let xv = x[((b * c_in + ic) * side + iy) * side + ix] as f64;
                        for ky in 0..kernel {
                            for kx in 0..kernel {
                                let wv = w[((ic * c_out_g + ocg) * kernel + ky) * kernel + kx];
                                let (oy, ox) = (iy * stride + ky, ix * stride + kx);
                                exact[((b * c_out + oc) * out + oy) * out + ox] += xv * wv as f64;
                            }
                        }
                    }
                }
            }
        }
    }
    let expected = rounded(&exact, dtype);

    let x =
        Tensor::<4>::from_data(TensorData::new(x, [batch, c_in, side, side]), device).cast(dtype);
    let w = Tensor::<4>::from_data(TensorData::new(w, [c_in, c_out_g, kernel, kernel]), device)
        .cast(dtype);
    let options = ConvTransposeOptions::new([stride; 2], [0; 2], [0; 2], [1; 2], groups);
    (
        count_off(conv_transpose2d(x, w, None, options), &expected),
        expected.len(),
    )
}

/// Values of conv2d's input gradient that differ from the exact sum rounded once, and the total.
pub fn input_gradient_off(
    device: &Device,
    dtype: DType,
    [batch, c_in, c_out, groups]: [usize; 4],
    kernel: usize,
    stride: usize,
    side: usize,
) -> (usize, usize) {
    let mut state = 0x2545_f491_u32;
    let (c_in_g, c_out_g) = (c_in / groups, c_out / groups);
    let out = (side - kernel) / stride + 1;
    let x = values(&mut state, batch * c_in * side * side);
    let w = values(&mut state, c_out * c_in_g * kernel * kernel);
    let upstream = values(&mut state, batch * c_out * out * out);

    let mut exact = vec![0.0f64; batch * c_in * side * side];
    for b in 0..batch {
        for oc in 0..c_out {
            let g = oc / c_out_g;
            for oy in 0..out {
                for ox in 0..out {
                    let gv = upstream[((b * c_out + oc) * out + oy) * out + ox] as f64;
                    for icg in 0..c_in_g {
                        let ic = g * c_in_g + icg;
                        for ky in 0..kernel {
                            for kx in 0..kernel {
                                let wv = w[((oc * c_in_g + icg) * kernel + ky) * kernel + kx];
                                let (y, x) = (oy * stride + ky, ox * stride + kx);
                                exact[((b * c_in + ic) * side + y) * side + x] += gv * wv as f64;
                            }
                        }
                    }
                }
            }
        }
    }
    let expected = rounded(&exact, dtype);

    let ad = device.clone().autodiff();
    let x = Tensor::<4>::from_data(TensorData::new(x, [batch, c_in, side, side]), (&ad, dtype))
        .require_grad();
    let w = Tensor::<4>::from_data(
        TensorData::new(w, [c_out, c_in_g, kernel, kernel]),
        (&ad, dtype),
    );
    let upstream = Tensor::<4>::from_data(
        TensorData::new(upstream, [batch, c_out, out, out]),
        (&ad, dtype),
    );
    let output = conv2d(
        x.clone(),
        w,
        None,
        ConvOptions::new([stride; 2], [0; 2], [1; 2], groups),
    );
    let grads = (output * upstream).sum().backward();
    let grad = x.grad(&grads).unwrap();
    (count_off(grad, &expected), expected.len())
}

/// (name, [batch, c_in, c_out, groups], kernel, stride, transpose side, conv side)
pub const CASES: [(&str, [usize; 4], usize, usize, usize, usize); 4] = [
    ("dense", [2, 8, 8, 1], 3, 1, 6, 8),
    ("stride 2", [2, 8, 8, 1], 3, 2, 4, 9),
    ("depthwise", [2, 8, 8, 8], 3, 1, 6, 8),
    ("long (4608)", [1, 512, 8, 1], 3, 1, 3, 6),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::half_conv::half_dtypes_on;
    use crate::support::{ACCELERATED, performance_device};

    #[test]
    fn test_report_half_transpose_and_input_gradient() {
        let mut devices = vec![cpu_device()];
        if ACCELERATED {
            devices.push(performance_device());
        }
        for device in &devices {
            for dtype in half_dtypes_on(device) {
                for (name, shape, kernel, stride, t_side, c_side) in CASES {
                    let (t_off, t_n) = transpose_off(device, dtype, shape, kernel, stride, t_side);
                    // The input gradient of a conv whose c_in/c_out are the transpose's swapped.
                    let [b, ci, co, g] = shape;
                    let (g_off, g_n) =
                        input_gradient_off(device, dtype, [b, co, ci, g], kernel, stride, c_side);
                    println!(
                        "{device:?} {dtype:?} {name:12}: conv_transpose2d {t_off:4} / {t_n:4} off; \
                         input gradient {g_off:4} / {g_n:4} off"
                    );
                }
            }
        }
    }
}
