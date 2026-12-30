//! BUG_REPRO (half_conv): which transposed-convolution and input-gradient kernels round a half
//! sum once?
//!
//! Each candidate the autotuners race, run on its own in f16. Inputs are multiples of 2^-6 in
//! [-1, 1], so the f32 sum is exact and the right answer is that sum rounded once to f16.
//! A report, not an assertion: run with `--include-ignored --nocapture`.

use burn_backend::ops::{ConvOptions, ConvTransposeOptions};
use burn_std::{Shape, TensorData, f16};
use cubecl::Device;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
};

use super::{
    dgrad_direct,
    implicit_gemm::*,
    stride_phases::{PhasedTileCandidate, dgrad_stride_phases, dgrad_tile_phases},
};
use crate::{
    CubeDevice,
    kernel::{
        conv::{
            TileCandidate, conv_transpose2d_col2im, conv_transpose2d_direct, dgrad_im2col,
            dgrad_im2col_1x1, dgrad_tile, unit::dgrad_unit, windows,
        },
        into_contiguous,
    },
    ops::{
        from_data, into_data_sync, numeric::empty_device_contiguous_dtype, permute_nchw_to_nhwc,
        permute_nchw_to_nhwc_shape, permute_nhwc_to_nchw,
    },
    tensor::CubeTensor,
    tune::{Predictor, TuneCandidate},
};

fn values(state: &mut u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*state >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

fn half(values: &[f32], shape: [usize; 4], device: &CubeDevice) -> CubeTensor {
    from_data(
        TensorData::new(values.to_vec(), shape).convert::<f16>(),
        device,
    )
}

fn rounded(exact: &[f64]) -> Vec<f32> {
    exact
        .iter()
        .map(|v| f16::from_f32(*v as f32).to_f32())
        .collect()
}

fn report(name: &str, result: Result<CubeTensor, ConvSetupError>, expected: &[f32]) -> String {
    match result {
        Ok(tensor) => {
            let got: Vec<f32> = into_data_sync(tensor)
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            let off = got.iter().zip(expected).filter(|(g, e)| g != e).count();
            let worst = got
                .iter()
                .zip(expected)
                .map(|(g, e)| (g - e).abs() / e.abs().max(1.0))
                .fold(0.0f32, f32::max);
            format!("{name} {off}/{} (worst {worst:.1e})", expected.len())
        }
        Err(_) => format!("{name} declines"),
    }
}

/// (name, [batch, c_in, c_out, groups], kernel, stride, side): for the transpose, its own channels
/// and input `side`; for the gradient, the forward conv's channels and input `side`.
const TRANSPOSE_CASES: [(&str, [usize; 4], usize, usize, usize); 4] = [
    ("dense", [2, 8, 8, 1], 3, 1, 6),
    ("stride 2", [2, 8, 8, 1], 3, 2, 4),
    ("depthwise", [2, 8, 8, 8], 3, 1, 6),
    ("long (4608)", [1, 512, 8, 1], 3, 1, 3),
];
const GRADIENT_CASES: [(&str, [usize; 4], usize, usize, usize); 4] = [
    ("dense", [2, 8, 16, 1], 3, 1, 8),
    ("stride 2", [2, 8, 16, 1], 3, 2, 9),
    ("depthwise", [2, 8, 8, 8], 3, 1, 8),
    // A centre pixel sums 512 output channels * 9 taps = 4608 products.
    ("long (4608)", [1, 8, 512, 1], 3, 1, 6),
];

#[test]
#[ignore = "BUG_REPRO report"]
fn report_half_transpose_kernels() {
    let device = CubeDevice::default();
    for (case, [batch, c_in, c_out, groups], kernel, stride, side) in TRANSPOSE_CASES {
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
                                    exact[((b * c_out + oc) * out + oy) * out + ox] +=
                                        xv * wv as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
        let expected = rounded(&exact);
        let xs = [batch, c_in, side, side];
        let ws = [c_in, c_out_g, kernel, kernel];
        let options = ConvTransposeOptions::new([stride; 2], [0; 2], [0; 2], [1; 2], groups);
        let run = |f: fn(
            CubeTensor,
            CubeTensor,
            Option<CubeTensor>,
            ConvTransposeOptions<2>,
        ) -> Result<CubeTensor, ConvSetupError>| {
            f(
                half(&x, xs, &device),
                half(&w, ws, &device),
                None,
                options.clone(),
            )
        };
        println!(
            "conv_transpose2d {case:12}: {}; {}",
            report("direct", run(conv_transpose2d_direct), &expected),
            report("col2im", run(conv_transpose2d_col2im), &expected),
        );
    }
}

#[test]
#[ignore = "BUG_REPRO report"]
fn report_half_input_gradient_kernels() {
    let device = CubeDevice::default();
    let predictor = Predictor::on_device(&device.client());
    let tiles = TileCandidate::list(&predictor, ConvolutionOperation::BackwardData);
    let phased_tiles = PhasedTileCandidate::list(&predictor);
    for (case, [batch, c_in, c_out, groups], kernel, stride, side) in GRADIENT_CASES {
        let mut state = 0x2545_f491_u32;
        let (c_in_g, c_out_g) = (c_in / groups, c_out / groups);
        let out = (side - kernel) / stride + 1;
        let _x = values(&mut state, batch * c_in * side * side);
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
                                    exact[((b * c_in + ic) * side + y) * side + x] +=
                                        gv * wv as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
        let expected = rounded(&exact);
        let options = ConvOptions::new([stride; 2], [0; 2], [1; 2], groups);
        let in_shape = permute_nchw_to_nhwc_shape(Shape::new([batch, c_in, side, side]));
        // As `conv_data_backward` hands each race candidate its call: NHWC operands, made
        // contiguous, and a dense NHWC `in_grad` the candidate overwrites.
        let run = |f: &dyn Fn(
            CubeTensor,
            CubeTensor,
            CubeTensor,
            ConvOptions<2>,
        ) -> Result<(), ConvSetupError>| {
            let out_grad = into_contiguous(permute_nchw_to_nhwc(half(
                &upstream,
                [batch, c_out, out, out],
                &device,
            )));
            let weights = into_contiguous(permute_nchw_to_nhwc(half(
                &w,
                [c_out, c_in_g, kernel, kernel],
                &device,
            )));
            let in_grad = empty_device_contiguous_dtype(
                out_grad.client.clone(),
                out_grad.device.clone(),
                in_shape.clone(),
                out_grad.dtype,
            );
            f(out_grad, weights, in_grad.clone(), options.clone())
                .map(|()| permute_nhwc_to_nchw(in_grad))
        };
        let mut reports = vec![
            report("direct", run(&dgrad_direct::<2>), &expected),
            report("stride_phases", run(&dgrad_stride_phases::<2>), &expected),
            report("im2col_1x1", run(&dgrad_im2col_1x1::<2>), &expected),
            report("im2col", run(&dgrad_im2col::<2>), &expected),
        ];
        for (name, tiling) in [
            ("unit_narrow", UnitTiling::NARROW),
            ("unit_balanced", UnitTiling::BALANCED),
            ("unit_wide", UnitTiling::WIDE),
            ("unit_deep", UnitTiling::DEEP),
            ("unit_tall", UnitTiling::TALL),
        ] {
            let strategy = UnitStrategy::Fixed(tiling);
            let result = run(&|a, b, c, d| dgrad_unit::<2>(a, b, c, d, strategy));
            reports.push(report(name, result, &expected));
        }
        for (name, kind) in [
            ("sync_cmma", AcceleratedTileKind::Cmma),
            ("sync_mma", AcceleratedTileKind::Mma),
        ] {
            let result = run(&|a, b, c, d| dgrad_gemm_simple_sync::<2>(a, b, c, d, kind));
            reports.push(report(name, result, &expected));
        }
        for (name, kind) in [
            ("async_cmma", AcceleratedTileKind::Cmma),
            ("async_mma", AcceleratedTileKind::Mma),
        ] {
            let result = run(&|a, b, c, d| dgrad_gemm_simple_async::<2>(a, b, c, d, kind));
            reports.push(report(name, result, &expected));
        }
        for tile in &tiles {
            let result = run(&|a, b, c, d: ConvOptions<2>| {
                dgrad_tile(
                    tile.routine(),
                    &a,
                    &b,
                    &c,
                    &windows(&d.stride, &d.padding, &d.dilation),
                    d.groups,
                )
            });
            reports.push(report(&format!("tile {}", tile.strategy()), result, &expected));
        }
        for phased in &phased_tiles {
            let result = run(&|a, b, c, d| {
                dgrad_tile_phases::<2>(phased.tile().routine(), &a, &b, &c, &d)
            });
            reports.push(report(phased.strategy(), result, &expected));
        }
        println!("input gradient {case:12}:");
        for line in reports {
            println!("    {line}");
        }
    }
}

/// Is the col2im transpose wrong for a stride in f32 too, i.e. not a rounding problem?
#[test]
#[ignore = "BUG_REPRO report"]
fn report_f32_col2im_strides() {
    let device = CubeDevice::default();
    for (case, [batch, c_in, c_out, groups], kernel, stride, side, padding) in [
        ("stride 2, k3", [2, 8, 8, 1], 3, 2, 4, 0),
        ("stride 2, k3, 1 channel", [1, 1, 1, 1], 3, 2, 4, 0),
        ("stride 2, k3, batch 2", [2, 1, 1, 1], 3, 2, 4, 0),
        ("stride 2, k3, c_in 8", [1, 8, 1, 1], 3, 2, 4, 0),
        ("stride 2, k3, c_out 8", [1, 1, 8, 1], 3, 2, 4, 0),
        ("stride 2, k3, 8 -> 8", [1, 8, 8, 1], 3, 2, 4, 0),
        ("stride 1, k3, 2x 8 -> 8", [2, 8, 8, 1], 3, 1, 4, 0),
        ("stride 2, k2, 2x 8 -> 8", [2, 8, 8, 1], 2, 2, 4, 0),
        ("stride 2, k3, pad 1", [1, 1, 1, 1], 3, 2, 4, 1),
        ("stride 3, k3", [1, 1, 1, 1], 3, 3, 4, 0),
    ] {
        let mut state = 0x2545_f491_u32;
        let (c_in_g, c_out_g) = (c_in / groups, c_out / groups);
        let x = values(&mut state, batch * c_in * side * side);
        let w = values(&mut state, c_in * c_out_g * kernel * kernel);
        let full = (side - 1) * stride + kernel;
        let out = full - 2 * padding;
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
                                    let (oy, ox) = (iy * stride + ky, ix * stride + kx);
                                    if oy < padding || ox < padding {
                                        continue;
                                    }
                                    let (oy, ox) = (oy - padding, ox - padding);
                                    if oy >= out || ox >= out {
                                        continue;
                                    }
                                    let wv = w[((ic * c_out_g + ocg) * kernel + ky) * kernel + kx];
                                    exact[((b * c_out + oc) * out + oy) * out + ox] +=
                                        xv * wv as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
        let expected: Vec<f32> = exact.iter().map(|v| *v as f32).collect();
        let f32_tensor =
            |v: &[f32], shape: [usize; 4]| from_data(TensorData::new(v.to_vec(), shape), &device);
        let options = ConvTransposeOptions::new([stride; 2], [padding; 2], [0; 2], [1; 2], groups);
        let xs = [batch, c_in, side, side];
        let ws = [c_in, c_out_g, kernel, kernel];
        println!(
            "f32 conv_transpose2d {case:24}: {}; {}",
            report(
                "direct",
                conv_transpose2d_direct(
                    f32_tensor(&x, xs),
                    f32_tensor(&w, ws),
                    None,
                    options.clone()
                ),
                &expected
            ),
            report(
                "col2im",
                conv_transpose2d_col2im(f32_tensor(&x, xs), f32_tensor(&w, ws), None, options),
                &expected
            ),
        );
    }
}
