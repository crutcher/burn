use super::*;
use burn_tensor::Distribution;
use burn_tensor::TensorData;
use burn_tensor::s;

#[test]
fn test_unfold_int() {
    // Distribution::Default samples from [0, 255)
    if (IntElem::MAX as u32) < 255 - 1 {
        return;
    }
    let device = Default::default();

    let input = TestTensorInt::<3>::random([2, 6, 6], Distribution::Default, &device);

    let dim = 1;
    let size = 3;
    let step = 2;
    let actual: TestTensorInt<4> = input.clone().unfold(dim, size, step);

    let expected = TestTensorInt::<4>::empty([2, 2, 6, 3], &device)
        .slice_assign(
            s![.., 0, .., ..],
            input
                .clone()
                .slice(s![.., 0..3, ..])
                .swap_dims(1, 2)
                .unsqueeze_dim::<4>(1),
        )
        .slice_assign(
            s![.., 1, .., ..],
            input
                .clone()
                .slice(s![.., 2..5, ..])
                .swap_dims(1, 2)
                .unsqueeze_dim::<4>(1),
        );

    actual.to_data().assert_eq(&expected.to_data(), true);
}

// BUG_REPRO (unfold): rows packed end to end (a reshape of a flat tensor), whose length the
// window's vector width does not divide. A backend that rounds the row stride down to a whole
// vector reads row 1 early. CUDA pitches tensors created at rank 2, which hides it there.
#[test]
fn test_unfold_int_packed_unaligned_rows() {
    let device = Default::default();
    let input = TestTensorInt::<1>::arange(0..10, &device).reshape([2, 5]);

    let actual = input.unfold::<3, _>(1, 2, 2);
    let expected = TensorData::from([[[0, 1], [2, 3]], [[5, 6], [7, 8]]]);

    actual.into_data().assert_eq(&expected, false);
}
