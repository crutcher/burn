//! BUG_REPRO: `conv_transpose2d_col2im` with a stride below the kernel and several batches.
//!
//! An integration test, so the library is built without `cfg(test)`: there `batches_per_run`
//! returns 1 and every batch runs on its own, a path a normal build only takes for huge inputs.
#![cfg(any(feature = "wgpu", feature = "cpu", feature = "cuda"))]

use burn_backend::{
    TensorData,
    ops::{ConvTransposeOptions, FloatTensorOps},
};
use burn_cubecl::{
    CubeBackend, CubeDevice,
    kernel::conv::{ConvTranspose2dStrategy, conv_transpose2d},
    ops::into_data_sync,
};

fn values(state: &mut u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*state >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

#[test]
fn report_f32_col2im_strides() {
    let device = CubeDevice::default();
    for (case, [batch, c_in, c_out], kernel, stride, side) in [
        ("stride 2, k3, 2x 8 -> 8", [2, 8, 8], 3, 2, 4),
        ("stride 2, k3, batch 2", [2, 1, 1], 3, 2, 4),
        ("stride 2, k3, batch 1", [1, 1, 1], 3, 2, 4),
        ("stride 1, k3, batch 2", [2, 8, 8], 3, 1, 4),
        // 256 x 256 inputs: 2048 cubes a batch at a plane of 32, so 64 batches run in pieces.
        ("split: stride 2, 64x 256^2", [64, 1, 1], 3, 2, 256),
        ("split: stride 1, 64x 256^2", [64, 1, 1], 3, 1, 256),
        // 1100 x 1100 inputs: 37813 cubes a batch, so each batch runs alone.
        ("split 1: stride 2, 2x 1100^2", [2, 1, 1], 3, 2, 1100),
        ("split 1: stride 1, 2x 1100^2", [2, 1, 1], 3, 1, 1100),
        ("no split: stride 1, 1x 1100^2", [1, 1, 1], 3, 1, 1100),
        ("no split: stride 1, 1x 1000^2", [1, 1, 1], 3, 1, 1000),
        ("no split: stride 1, 1x 700^2", [1, 1, 1], 3, 1, 700),
    ] {
        let mut state = 0x2545_f491_u32;
        let x = values(&mut state, batch * c_in * side * side);
        let w = values(&mut state, c_in * c_out * kernel * kernel);
        let out = (side - 1) * stride + kernel;
        let mut expected = vec![0.0f64; batch * c_out * out * out];
        for b in 0..batch {
            for ic in 0..c_in {
                for oc in 0..c_out {
                    for iy in 0..side {
                        for ix in 0..side {
                            for ky in 0..kernel {
                                for kx in 0..kernel {
                                    let (oy, ox) = (iy * stride + ky, ix * stride + kx);
                                    expected[((b * c_out + oc) * out + oy) * out + ox] += x
                                        [((b * c_in + ic) * side + iy) * side + ix]
                                        as f64
                                        * w[((ic * c_out + oc) * kernel + ky) * kernel + kx] as f64;
                                }
                            }
                        }
                    }
                }
            }
        }
        let options = ConvTransposeOptions::new([stride; 2], [0; 2], [0; 2], [1; 2], 1);
        let mut line = format!("{case:24}:");
        for (name, strategy) in [
            // col2im first: its output must not land in a buffer the direct kernel just freed.
            ("col2im", ConvTranspose2dStrategy::Gemm),
            ("direct", ConvTranspose2dStrategy::Direct),
        ] {
            let t = |v: &[f32], s: [usize; 4]| {
                CubeBackend::float_from_data(TensorData::new(v.to_vec(), s), &device)
            };
            let got = conv_transpose2d(
                t(&x, [batch, c_in, side, side]),
                t(&w, [c_in, c_out, kernel, kernel]),
                None,
                options.clone(),
                strategy,
            )
            .unwrap();
            let got: Vec<f32> = into_data_sync(got).try_to_vec::<f32>().unwrap();
            let off = got
                .iter()
                .zip(&expected)
                .filter(|(g, e)| (**g as f64 - **e).abs() > 1e-5)
                .count();
            line += &format!(" {name} {off}/{}", expected.len());
            if off > 0 {
                let per = expected.len() / batch;
                for b in 0..batch {
                    let range = b * per..(b + 1) * per;
                    let bad = got[range.clone()]
                        .iter()
                        .zip(&expected[range.clone()])
                        .filter(|(g, e)| (**g as f64 - **e).abs() > 1e-5)
                        .count();
                    let zeros = got[range.clone()].iter().filter(|g| **g == 0.0).count();
                    // Does this batch hold another batch's answer?
                    let other = (0..batch).filter(|o| *o != b).find(|o| {
                        got[range.clone()]
                            .iter()
                            .zip(&expected[o * per..(o + 1) * per])
                            .all(|(g, e)| (*g as f64 - *e).abs() <= 1e-5)
                    });
                    line +=
                        &format!(" [batch {b}: {bad} off, {zeros} zeros, holds batch {other:?}]");
                }
            }
        }
        println!("{line}");
    }
}
