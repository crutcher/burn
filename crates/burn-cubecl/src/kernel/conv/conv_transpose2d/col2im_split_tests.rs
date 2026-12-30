//! BUG_REPRO: where does col2im's one-batch-per-run path go wrong?
//!
//! `cfg(test)` makes `batches_per_run` return 1, so these runs take that path.

use super::*;
use crate::{
    CubeDevice,
    ops::{from_data, into_data_sync},
};
use burn_std::TensorData;

fn values(state: &mut u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*state >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

fn read(t: CubeTensor) -> Vec<f32> {
    into_data_sync(t).try_to_vec::<f32>().unwrap()
}

fn off(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| (*x - *y).abs() > 1e-4)
        .count()
}

#[test]
#[ignore = "BUG_REPRO report"]
fn report_split_stages() {
    let device = CubeDevice::default();
    let client = from_data(TensorData::new(vec![0f32], [1]), &device).client;
    println!(
        "memory alignment: {} bytes",
        client.properties().memory.alignment
    );
    for (batch, c, kernel, stride, side) in [
        (2, 1, 3, 2, 4),
        (2, 1, 3, 1, 4),
        (2, 1, 2, 2, 4),
        (2, 8, 3, 1, 8),
    ] {
        let mut state = 0x2545_f491_u32;
        let x = values(&mut state, batch * c * side * side);
        let w = values(&mut state, c * c * kernel * kernel);
        let out = (side - 1) * stride + kernel;
        let per_out = c * out * out;
        let mut expected = vec![0.0f32; batch * per_out];
        for b in 0..batch {
            for ic in 0..c {
                for oc in 0..c {
                    for iy in 0..side {
                        for ix in 0..side {
                            for ky in 0..kernel {
                                for kx in 0..kernel {
                                    let (oy, ox) = (iy * stride + ky, ix * stride + kx);
                                    expected[((b * c + oc) * out + oy) * out + ox] += x
                                        [((b * c + ic) * side + iy) * side + ix]
                                        * w[((ic * c + oc) * kernel + ky) * kernel + kx];
                                }
                            }
                        }
                    }
                }
            }
        }
        let options = ConvTransposeOptions::new([stride; 2], [0; 2], [0; 2], [1; 2], 1);
        let got = read(
            conv_transpose2d_col2im(
                from_data(TensorData::new(x.clone(), [batch, c, side, side]), &device),
                from_data(TensorData::new(w.clone(), [c, c, kernel, kernel]), &device),
                None,
                options.clone(),
            )
            .unwrap(),
        );
        println!(
            "case b{batch} c{c} k{kernel} s{stride} side {side} (out {out}x{out}, {} bytes a batch): \
             col2im {} / {} off",
            per_out * 4,
            off(&got, &expected),
            expected.len()
        );

        // The per-run loop by hand: `execute` into each image slice, then read the slice and the
        // image it was cut from.
        let align = client.properties().memory.alignment as usize;
        let image = from_data(
            TensorData::new(vec![-7.0f32; batch * per_out], [batch, 1, c, out, out]),
            &device,
        );
        let wt = reshape(
            from_data(TensorData::new(w.clone(), [c, c, kernel, kernel]), &device),
            Shape::new([1, c, c * kernel * kernel]),
        );
        let wt = into_contiguous_aligned(swap_dims(wt, 1, 2));
        let input = reshape(
            from_data(TensorData::new(x.clone(), [batch, c, side, side]), &device),
            Shape::new([batch, 1, c, side, side]),
        );
        for run in 0..batch {
            let start = run * per_out * 4;
            let end = (batch - 1 - run) * per_out * 4;
            let view = start % align == 0 && end % align.min(32) == 0;
            let slice = reshape(index(image.clone(), run), Shape::new([1, c, out, out]));
            println!(
                "  run {run}: slice handle offset_start {:?}, offset_end {:?}",
                slice.handle.offset_start, slice.handle.offset_end
            );
            let run_input = reshape(index(input.clone(), run), Shape::new([1, c, side, side]));
            execute(
                run_input,
                wt.clone(),
                None,
                slice.clone(),
                options.clone(),
                kernel,
                kernel,
            )
            .unwrap();
            let want = &expected[run * per_out..(run + 1) * per_out];
            let in_slice = off(&read(slice), want);
            let in_image = off(
                &read(image.clone())[run * per_out..(run + 1) * per_out],
                want,
            );
            println!(
                "  run {run}: offsets {start} / {end} bytes -> slice is a {}; \
                 slice {in_slice} off, image {in_image} off",
                if view { "view" } else { "COPY" },
            );
        }
    }
}
