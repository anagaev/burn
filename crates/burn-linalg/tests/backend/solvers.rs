use std::vec;

use super::*;
use burn_core::prelude::Device;
use burn_core::tensor::{DType, Distribution, Tolerance, s};
use burn_linalg::solve_triangular;
use burn_linalg::solve_triangular_by_blocks;
use burn_std::Shape;
use burn_std::Slice;
use rstest::rstest;
const REL: f32 = 5e-3;
// Householder updates are expressed as matmuls, for which accelerated CUDA
// kernels can use reduced-precision inputs and accumulate errors around 1e-3.
const ABS: f32 = 2e-3;

// ---------------------------------------------------------------------
// Small Matrices
// ---------------------------------------------------------------------
#[test]
fn test_1x1() {
    let device = Default::default();
    let a = TestTensor::<2>::from_data([[10.0]], &device);
    let b = TestTensor::<2>::from_data([[1.0]], &device);
    let expected_x = TestTensor::<2>::from_data([[0.1]], &device);
    let x = solve_triangular(a, b, false, false);
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    x.into_data()
        .assert_approx_eq::<FloatElem>(&expected_x.into_data(), tolerance);
}

#[test]
fn test_solve_triangular_lower_2x2_right_2x1() {
    let device = Default::default();
    let a = TestTensor::<2>::from_data([[1.0, 0.0], [1.0, 2.0]], &device);
    let b = TestTensor::<2>::from_data([[1.0], [5.0]], &device);
    let expected_x = TestTensor::<2>::from_data([[1.0], [2.0]], &device);
    let x = solve_triangular(a, b, false, false);
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    x.into_data()
        .assert_approx_eq::<FloatElem>(&expected_x.into_data(), tolerance);
}

#[test]
fn test_solve_triangular_lower_2x2_left_1x2() {
    let device = Default::default();
    let a = TestTensor::<2>::from_data([[1.0, 0.0], [1.0, 2.0]], &device);
    let b = TestTensor::<2>::from_data([[3.0, 4.0]], &device);
    let expected_x = TestTensor::<2>::from_data([[1.0, 2.0]], &device);
    let x = solve_triangular(a, b, false, true);
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    x.into_data()
        .assert_approx_eq::<FloatElem>(&expected_x.into_data(), tolerance);
}

#[test]
fn test_solve_triangular_upper_2x2_right_2x1() {
    let device = Default::default();
    let a = TestTensor::<2>::from_data([[1.0, 1.0], [0.0, 2.0]], &device);
    let b = TestTensor::<2>::from_data([[3.0], [4.0]], &device);
    let expected_x = TestTensor::<2>::from_data([[1.0], [2.0]], &device);
    let x = solve_triangular(a, b, true, false);
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    x.into_data()
        .assert_approx_eq::<FloatElem>(&expected_x.into_data(), tolerance);
}

#[test]
fn test_solve_triangular_upper_2x2_left_1x2() {
    let device = Default::default();
    let a = TestTensor::<2>::from_data([[1.0, 1.0], [0.0, 2.0]], &device);
    let b = TestTensor::<2>::from_data([[1.0, 5.0]], &device);
    let expected_x = TestTensor::<2>::from_data([[1.0, 2.0]], &device);
    let x = solve_triangular(a, b, true, true);
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    x.into_data()
        .assert_approx_eq::<FloatElem>(&expected_x.into_data(), tolerance);
}

fn generate_inputs<const D: usize, S: Into<Shape>>(
    off_diag_scale: f32,
    a_size: usize,
    b_size: usize,
    batch_shape: Vec<usize>,
    upper: bool,
    left: bool,
    device: &Device,
) -> (TestTensor<D>, TestTensor<D>) {
    let shape_a: Shape = batch_shape
        .clone()
        .iter()
        .chain(vec![a_size, a_size].iter())
        .into();
    let shape_b: Shape = match left {
        true => batch_shape
            .clone()
            .iter()
            .chain(vec![b_size, a_size].iter())
            .into(),
        false => batch_shape
            .clone()
            .iter()
            .chain(vec![a_size, b_size].iter())
            .into(),
    };
    let mut a = TestTensor::<D>::random(shape_a, Distribution::Default, device);
    a = match upper {
        true => a.triu(1),
        false => a.tril(-1),
    };
    let diag = TestTensor::<2>::eye(a.dims()[D - 1], device).expand(a.dims());
    a = a.mul_scalar(off_diag_scale) + diag;
    let b = TestTensor::<D>::random(shape_b, Distribution::Default, device);
    (a, b)
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_different_dtype() {
    let device = Default::default();
    let upper = true;
    let left = true;
    let (a, b) = generate_inputs::<2, Vec<usize>>(0.1, 8, 2, vec![], upper, left, &device);
    let b = b.cast(DType::F16);
    let _ = solve_triangular(a.clone(), b.clone(), upper, left);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_wrong_dtype() {
    let device = Default::default();
    let upper = true;
    let left = true;
    let (a, b) = generate_inputs::<2, Vec<usize>>(0.1, 8, 2, vec![], upper, left, &device);
    let a = a.cast(DType::I32);
    let b = b.cast(DType::I32);
    let _ = solve_triangular(a.clone(), b.clone(), upper, left);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_not_square_a() {
    let device = Default::default();
    let upper = true;
    let left = true;
    let (a, b) = generate_inputs::<2, Vec<usize>>(0.1, 8, 2, vec![], upper, left, &device);
    let slices = vec![Slice::full(), s![..6]];
    let a = a.slice(&slices);
    let _ = solve_triangular(a.clone(), b.clone(), upper, left);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_not_square_a_batched() {
    let device = Default::default();
    let upper = true;
    let left = true;
    let (a, b) = generate_inputs::<3, Vec<usize>>(0.1, 8, 2, vec![4], upper, left, &device);
    let slices = vec![Slice::full(), Slice::full(), s![..4]];
    let a = a.slice(&slices);
    let _ = solve_triangular(a.clone(), b.clone(), upper, left);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_dims_1() {
    let device = Default::default();
    let a = TestTensor::<1>::random([8], Distribution::Default, &device);
    let b = TestTensor::<1>::random([8], Distribution::Default, &device);
    let _ = solve_triangular(a.clone(), b.clone(), true, true);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_dims_mismatch_left() {
    let device = Default::default();
    let a = TestTensor::<2>::random([8, 8], Distribution::Default, &device);
    let b = TestTensor::<2>::random([8, 2], Distribution::Default, &device);
    let _ = solve_triangular(a.clone(), b.clone(), true, true);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_dims_mismatch_left_batched() {
    let device = Default::default();
    let a = TestTensor::<3>::random([4, 8, 8], Distribution::Default, &device);
    let b = TestTensor::<3>::random([4, 8, 2], Distribution::Default, &device);
    let _ = solve_triangular(a.clone(), b.clone(), true, true);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_dims_mismatch_right() {
    let device = Default::default();
    let a = TestTensor::<2>::random([8, 8], Distribution::Default, &device);
    let b = TestTensor::<2>::random([2, 8], Distribution::Default, &device);
    let _ = solve_triangular(a.clone(), b.clone(), true, false);
}

#[test]
#[should_panic]
fn test_solve_triangular_panic_dims_mismatch_right_batched() {
    let device = Default::default();
    let a = TestTensor::<3>::random([4, 8, 8], Distribution::Default, &device);
    let b = TestTensor::<3>::random([4, 2, 8], Distribution::Default, &device);
    let _ = solve_triangular(a.clone(), b.clone(), true, false);
}

fn test_solve_triangular<const D: usize>(
    batch_shape: Vec<usize>,
    a_size: usize,
    b_size: usize,
    upper: bool,
    left: bool,
    off_diag_scale: f32,
) {
    let device = Default::default();
    let (a, b) = generate_inputs::<D, Vec<usize>>(
        off_diag_scale,
        a_size,
        b_size,
        batch_shape,
        upper,
        left,
        &device,
    );
    let x = solve_triangular(a.clone(), b.clone(), upper, left);
    let result = match left {
        true => x.matmul(a),
        false => a.matmul(x),
    };
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&b.into_data(), tolerance);
}

#[rstest]
#[case(vec![], 1, 1, false, false)]
#[case(vec![], 1, 1, false, true)]
#[case(vec![], 1, 1, true, false)]
#[case(vec![], 1, 1, true, true)]
#[case(vec![], 8, 2, false, false)]
#[case(vec![], 8, 2, false, true)]
#[case(vec![], 8, 2, true, false)]
#[case(vec![], 8, 2, true, true)]
#[case(vec![], 8, 8, false, false)]
#[case(vec![], 8, 8, false, true)]
#[case(vec![], 8, 8, true, false)]
#[case(vec![], 8, 8, true, true)]
#[case(vec![], 8, 10, false, false)]
#[case(vec![], 8, 10, false, true)]
#[case(vec![], 8, 10, true, false)]
#[case(vec![], 8, 10, true, true)]
fn test_solve_triangular_mat(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular::<2>(batch_shape, a_size, b_size, upper, left, 0.1)
}

#[rstest]
#[case(vec![2], 1, 1, false, false)]
#[case(vec![2], 1, 1, false, true)]
#[case(vec![2], 1, 1, true, false)]
#[case(vec![2], 1, 1, true, true)]
#[case(vec![2], 8, 2, false, false)]
#[case(vec![2], 8, 2, false, true)]
#[case(vec![2], 8, 2, true, false)]
#[case(vec![2], 8, 2, true, true)]
#[case(vec![2], 8, 8, false, false)]
#[case(vec![2], 8, 8, false, true)]
#[case(vec![2], 8, 8, true, false)]
#[case(vec![2], 8, 8, true, true)]
#[case(vec![2], 8, 10, false, false)]
#[case(vec![2], 8, 10, false, true)]
#[case(vec![2], 8, 10, true, false)]
#[case(vec![2], 8, 10, true, true)]
fn test_solve_triangular_batched_dim_1(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular::<3>(batch_shape, a_size, b_size, upper, left, 0.1)
}

#[rstest]
#[case(vec![2, 4], 1, 1, false, false)]
#[case(vec![2, 4], 1, 1, false, true)]
#[case(vec![2, 4], 1, 1, true, false)]
#[case(vec![2, 4], 1, 1, true, true)]
#[case(vec![2, 4], 8, 2, false, false)]
#[case(vec![2, 4], 8, 2, false, true)]
#[case(vec![2, 4], 8, 2, true, false)]
#[case(vec![2, 4], 8, 2, true, true)]
#[case(vec![2, 4], 8, 8, false, false)]
#[case(vec![2, 4], 8, 8, false, true)]
#[case(vec![2, 4], 8, 8, true, false)]
#[case(vec![2, 4], 8, 8, true, true)]
#[case(vec![2, 4], 8, 10, false, false)]
#[case(vec![2, 4], 8, 10, false, true)]
#[case(vec![2, 4], 8, 10, true, false)]
#[case(vec![2, 4], 8, 10, true, true)]
fn test_solve_triangular_batched_dim_2(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular::<4>(batch_shape, a_size, b_size, upper, left, 0.1)
}

#[rstest]
#[case(vec![], 256, 1, false, false)]
#[case(vec![], 256, 1, false, true)]
#[case(vec![], 256, 1, true, false)]
#[case(vec![], 256, 1, true, true)]
#[case(vec![], 512, 1, false, false)]
#[case(vec![], 512, 1, false, true)]
#[case(vec![], 512, 1, true, false)]
#[case(vec![], 512, 1, true, true)]
#[case(vec![], 1024, 1, false, false)]
#[case(vec![], 1024, 1, false, true)]
#[case(vec![], 1024, 1, true, false)]
#[case(vec![], 1024, 1, true, true)]
#[case(vec![], 2048, 1, false, false)]
#[case(vec![], 2048, 1, false, true)]
#[case(vec![], 2048, 1, true, false)]
#[case(vec![], 2048, 1, true, true)]
fn test_solve_triangular_big_size(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular::<2>(batch_shape, a_size, b_size, upper, left, 0.1)
}

fn test_solve_triangular_by_blocks<const D: usize>(
    batch_shape: Vec<usize>,
    a_size: usize,
    b_size: usize,
    upper: bool,
    left: bool,
    off_diag_scale: f32,
    block_size: usize,
) {
    let device = Default::default();
    let (a, b) = generate_inputs::<D, Vec<usize>>(
        off_diag_scale,
        a_size,
        b_size,
        batch_shape,
        upper,
        left,
        &device,
    );
    let x = solve_triangular_by_blocks(a.clone(), b.clone(), upper, left, block_size);
    let result = match left {
        true => x.matmul(a),
        false => a.matmul(x),
    };
    let tolerance = Tolerance::rel_abs(REL, ABS).set_half_precision_absolute(5e-2);
    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&b.into_data(), tolerance);
}

// solve_triangular_by_blocks

#[test]
#[should_panic]
fn test_solve_triangular_by_blocks_panic_zero_blocks_size() {
    let device = Default::default();
    let upper = true;
    let left = true;
    let (a, b) = generate_inputs::<2, Vec<usize>>(0.1, 8, 2, vec![], upper, left, &device);
    let _ = solve_triangular_by_blocks(a.clone(), b.clone(), upper, left, 0);
}

#[rstest]
#[case(vec![], 1, 1, false, false)]
#[case(vec![], 1, 1, false, true)]
#[case(vec![], 1, 1, true, false)]
#[case(vec![], 1, 1, true, true)]
#[case(vec![], 8, 2, false, false)]
#[case(vec![], 8, 2, false, true)]
#[case(vec![], 8, 2, true, false)]
#[case(vec![], 8, 2, true, true)]
#[case(vec![], 8, 8, false, false)]
#[case(vec![], 8, 8, false, true)]
#[case(vec![], 8, 8, true, false)]
#[case(vec![], 8, 8, true, true)]
#[case(vec![], 8, 10, false, false)]
#[case(vec![], 8, 10, false, true)]
#[case(vec![], 8, 10, true, false)]
#[case(vec![], 8, 10, true, true)]
fn test_solve_triangular_by_blocks_mat_block_size_1(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular_by_blocks::<2>(batch_shape, a_size, b_size, upper, left, 0.1, 1)
}

#[rstest]
#[case(vec![], 1, 1, false, false)]
#[case(vec![], 1, 1, false, true)]
#[case(vec![], 1, 1, true, false)]
#[case(vec![], 1, 1, true, true)]
#[case(vec![], 8, 2, false, false)]
#[case(vec![], 8, 2, false, true)]
#[case(vec![], 8, 2, true, false)]
#[case(vec![], 8, 2, true, true)]
#[case(vec![], 8, 8, false, false)]
#[case(vec![], 8, 8, false, true)]
#[case(vec![], 8, 8, true, false)]
#[case(vec![], 8, 8, true, true)]
#[case(vec![], 8, 10, false, false)]
#[case(vec![], 8, 10, false, true)]
#[case(vec![], 8, 10, true, false)]
#[case(vec![], 8, 10, true, true)]
fn test_solve_triangular_by_blocks_mat_block_size_4(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular_by_blocks::<2>(batch_shape, a_size, b_size, upper, left, 0.1, 4)
}

#[rstest]
#[case(vec![], 1, 1, false, false)]
#[case(vec![], 1, 1, false, true)]
#[case(vec![], 1, 1, true, false)]
#[case(vec![], 1, 1, true, true)]
#[case(vec![], 8, 2, false, false)]
#[case(vec![], 8, 2, false, true)]
#[case(vec![], 8, 2, true, false)]
#[case(vec![], 8, 2, true, true)]
#[case(vec![], 8, 8, false, false)]
#[case(vec![], 8, 8, false, true)]
#[case(vec![], 8, 8, true, false)]
#[case(vec![], 8, 8, true, true)]
#[case(vec![], 8, 10, false, false)]
#[case(vec![], 8, 10, false, true)]
#[case(vec![], 8, 10, true, false)]
#[case(vec![], 8, 10, true, true)]
fn test_solve_triangular_by_blocks_mat_block_size_10(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular_by_blocks::<2>(batch_shape, a_size, b_size, upper, left, 0.1, 10)
}

#[rstest]
#[case(vec![2, 4], 1, 1, false, false)]
#[case(vec![2, 4], 1, 1, false, true)]
#[case(vec![2, 4], 1, 1, true, false)]
#[case(vec![2, 4], 1, 1, true, true)]
#[case(vec![2, 4], 8, 2, false, false)]
#[case(vec![2, 4], 8, 2, false, true)]
#[case(vec![2, 4], 8, 2, true, false)]
#[case(vec![2, 4], 8, 2, true, true)]
#[case(vec![2, 4], 8, 8, false, false)]
#[case(vec![2, 4], 8, 8, false, true)]
#[case(vec![2, 4], 8, 8, true, false)]
#[case(vec![2, 4], 8, 8, true, true)]
#[case(vec![2, 4], 8, 10, false, false)]
#[case(vec![2, 4], 8, 10, false, true)]
#[case(vec![2, 4], 8, 10, true, false)]
#[case(vec![2, 4], 8, 10, true, true)]
fn test_solve_triangular_by_blocks_mat_batched_dims_2_block_size_4(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular_by_blocks::<4>(batch_shape, a_size, b_size, upper, left, 0.1, 4)
}

#[rstest]
#[case(vec![2, 4], 1, 1, false, false)]
#[case(vec![2, 4], 1, 1, false, true)]
#[case(vec![2, 4], 1, 1, true, false)]
#[case(vec![2, 4], 1, 1, true, true)]
#[case(vec![2, 4], 8, 2, false, false)]
#[case(vec![2, 4], 8, 2, false, true)]
#[case(vec![2, 4], 8, 2, true, false)]
#[case(vec![2, 4], 8, 2, true, true)]
#[case(vec![2, 4], 8, 8, false, false)]
#[case(vec![2, 4], 8, 8, false, true)]
#[case(vec![2, 4], 8, 8, true, false)]
#[case(vec![2, 4], 8, 8, true, true)]
#[case(vec![2, 4], 8, 10, false, false)]
#[case(vec![2, 4], 8, 10, false, true)]
#[case(vec![2, 4], 8, 10, true, false)]
#[case(vec![2, 4], 8, 10, true, true)]
fn test_solve_triangular_by_blocks_mat_batched_dims_2_block_size_10(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
) {
    test_solve_triangular_by_blocks::<4>(batch_shape, a_size, b_size, upper, left, 0.1, 10)
}

#[rstest]
#[case(vec![], 512, 1, false, false, 64)]
#[case(vec![], 512, 1, false, true, 64)]
#[case(vec![], 512, 1, true, false, 64)]
#[case(vec![], 512, 1, true, true, 64)]
#[case(vec![], 1024, 1, false, false, 128)]
#[case(vec![], 1024, 1, false, true, 128)]
#[case(vec![], 1024, 1, true, false, 128)]
#[case(vec![], 1024, 1, true, true, 128)]
#[case(vec![], 2048, 1, false, false, 256)]
#[case(vec![], 2048, 1, false, true, 256)]
#[case(vec![], 2048, 1, true, false, 256)]
#[case(vec![], 2048, 1, true, true, 256)]
fn test_solve_triangular_by_blocks_big_size(
    #[case] batch_shape: Vec<usize>,
    #[case] a_size: usize,
    #[case] b_size: usize,
    #[case] upper: bool,
    #[case] left: bool,
    #[case] block_size: usize,
) {
    test_solve_triangular_by_blocks::<2>(batch_shape, a_size, b_size, upper, left, 0.1, block_size)
}
