use super::*;
use burn_tensor::Distribution;
use burn_tensor::TensorData;
use burn_tensor::s;

#[test]
fn test_unfold_bool() {
    let device = Default::default();

    let input =
        TestTensor::<3>::random([2, 6, 6], Distribution::Default, &device).greater_elem(0.5);

    let dim = 1;
    let size = 3;
    let step = 2;
    let actual: TestTensorBool<4> = input.clone().unfold(dim, size, step);

    let expected = TestTensorBool::<4>::empty([2, 2, 6, 3], &device)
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

// BUG_REPRO (unfold): the bool kind has its own unfold op; see the int test of the same name.
#[test]
fn test_unfold_bool_packed_unaligned_rows() {
    let device = Default::default();
    // Only flat element 5, row 1's first, is true.
    let input = TestTensorInt::<1>::arange(0..10, &device)
        .equal_elem(5)
        .reshape([2, 5]);

    let actual = input.unfold::<3, _>(1, 2, 2);
    let expected = TensorData::from([
        [[false, false], [false, false]],
        [[true, false], [false, false]],
    ]);

    actual.into_data().assert_eq(&expected, false);
}
