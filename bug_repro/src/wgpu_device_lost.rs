//! # NEW (found here): an f32 conv2d with a 4608-long reduction loses the wgpu device.
//!
//! `[1, 512, 4, 4] x [8, 512, 3, 3]`, no padding, f32. Seen first in
//! `burn-backend-tests` `test_conv2d_long_reduction_rounds_once` on `cargo test-wgpu`
//! (WGSL); `cargo test-vulkan` (SPIR-V) passes.

#[cfg(test)]
mod tests {
    use crate::support::performance_device;
    use burn::tensor::{Distribution, Tensor, module::conv2d, ops::ConvOptions};

    #[test]
    fn test_long_reduction_conv_completes() {
        let device = performance_device();
        for (c_in, c_out) in [(512, 8), (256, 8), (512, 16), (64, 8)] {
            let x = Tensor::<4>::random([1, c_in, 4, 4], Distribution::Default, &device);
            let w = Tensor::<4>::random([c_out, c_in, 3, 3], Distribution::Default, &device);
            let t0 = std::time::Instant::now();
            let y = conv2d(x, w, None, ConvOptions::new([1, 1], [0, 0], [1, 1], 1));
            let r = y.into_data();
            eprintln!(
                "c_in {c_in} c_out {c_out}: {:?} in {:?}",
                r.shape(),
                t0.elapsed()
            );
        }
    }
}
