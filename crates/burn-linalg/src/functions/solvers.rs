use burn_std::Slice;

use crate::{Tensor, check::TensorCheck, s};

/// The simple solver for a triangular system of linear equations.
///
/// This function finds a solution `x` to a triangular system of linear equations,
/// such that `xa = b` if `left=true` and `ax = b` otherwise,
/// where `a` is an upper triangular tensor if `upper=true` and a lower triangular tensor otherwise.
///
/// # Arguments
/// - `a` - The input tensor of shape `[..., n, n]`. `a` is an upper triangular tensor if `upper=true` and a lower triangular tensor otherwise.
/// - `b` - The input tensor of shape `[..., k, n]` if `left=true` and `[..., n, k]` otherwise.
/// - `upper` - Whether `a` is upper triangular.
/// - `left` - Whether the equation is solved with `a` on the left.
///
/// # Returns
/// - `x` - The solution tensor of shape `[..., k, n]` if `left=true` and `[..., n, k]` otherwise.
///
/// # Generic Parameters
/// - `D`: The number of dimensions of the input tensors.
///
/// # Panics
/// This function panics if any of the following tensor checks fail:
/// - The input tensors have fewer than 2 dimensions (`D < 2`).
/// - Either input tensor is quantized with dtype `DType::QFloat`.
/// - The input tensors have different dtypes.
/// - The input tensor `a` is not square: `a.dims[D-1] != a.dims[D-2]`.
/// - The dimensions of the input tensors do not match: `a.dims[D-2] != b.dims[D-1]` if `left=true`, or `a.dims[D-1] != b.dims[D-2]` if `left=false`.
///
/// # Example
/// ```rust,ignore
/// use burn::tensor::Tensor;
/// use burn::backend::Flex;
/// use burn::linalg;
///
/// fn example() {
///    let device = Default::default();
///    let a = Tensor::<2>::from_data([[1.0, 0.0], [1.0, 2.0]], &device);
///    let b = Tensor::<2>::from_data([[3.0, 4.0]], &device);
///    let x = solve_triangular(a, b, false, true);
///
///     // Expected Output:
///     // x: [[1.0], [2.0]]
/// }
/// ```
pub fn solve_triangular<const D: usize>(
    a: Tensor<D>,
    b: Tensor<D>,
    upper: bool,
    left: bool,
) -> Tensor<D> {
    let a_dims = a.dims();
    check!(TensorCheck::solve_triangular_generic_param::<D>(
        "linalg::solve_triangular"
    ));
    check!(TensorCheck::solve_triangular_input_tensors::<D>(
        "linalg::solve_triangular",
        a.dtype(),
        b.dtype(),
        &a_dims,
        &b.dims(),
        left
    ));
    let mut a = a;
    let mut b = b;
    let mut upper = upper;
    if left {
        a = a.transpose();
        b = b.transpose();
        upper = !upper;
    }
    let x = match upper {
        true => {
            let range = (0..a_dims[D - 2]).rev();
            solve_triangular_impl(a, b, range, upper)
        }
        false => {
            let range = 0..a_dims[D - 2];
            solve_triangular_impl(a, b, range, upper)
        }
    };
    if left { x.transpose() } else { x }
}

/// The blocks solver for a triangular system of linear equations.
///
/// This function finds a solution `x` to a triangular system of linear equations,
/// such that `xa = b` if `left=true` and `ax = b` otherwise,
/// where `a` is an upper triangular tensor if `upper=true` and a lower triangular tensor otherwise.
///
/// # Arguments
/// - `a` - The input tensor of shape `[..., n, n]`. `a` is an upper triangular tensor if `upper=true` and a lower triangular tensor otherwise.
/// - `b` - The input tensor of shape `[..., k, n]` if `left=true` and `[..., n, k]` otherwise.
/// - `upper` - Whether `a` is upper triangular.
/// - `left` - Whether the equation is solved with `a` on the left.
/// - `block_size` - The block size which will be solved by a simpler solver.
///
/// # Returns
/// - `x` - The solution tensor of shape `[..., k, n]` if `left=true` and `[..., n, k]` otherwise.
///
/// # Generic Parameters
/// - `D`: The number of dimensions of the input tensors.
///
/// # Panics
/// This function panics if any of the following tensor checks fail:
/// - The input tensors have fewer than 2 dimensions (`D < 2`).
/// - Either input tensor is quantized with dtype `DType::QFloat`.
/// - The input tensors have different dtypes.
/// - The input tensor `a` is not square: `a.dims[D-1] != a.dims[D-2]`.
/// - The dimensions of the input tensors do not match: `a.dims[D-2] != b.dims[D-1]` if `left=true`, or `a.dims[D-1] != b.dims[D-2]` if `left=false`.
///
/// # Example
/// ```rust,ignore
/// use burn::tensor::Tensor;
/// use burn::backend::Flex;
/// use burn::linalg;
///
/// fn example() {
///    let device = Default::default();
///    let a = Tensor::<2>::from_data([[1.0, 0.0], [1.0, 2.0]], &device);
///    let b = Tensor::<2>::from_data([[3.0, 4.0]], &device);
///    let x = solve_triangular(a, b, false, true);
///
///     // Expected Output:
///     // x: [[1.0], [2.0]]
/// }
/// ```
pub fn solve_triangular_by_blocks<const D: usize>(
    a: Tensor<D>,
    b: Tensor<D>,
    upper: bool,
    left: bool,
    block_size: usize,
) -> Tensor<D> {
    let a_dims = a.dims();
    check!(TensorCheck::solve_triangular_generic_param::<D>(
        "linalg::solve_triangular_by_blocks"
    ));
    check!(TensorCheck::solve_triangular_by_blocks_inputs::<D>(
        "solve_triangular_by_blocks",
        a.dtype(),
        b.dtype(),
        &a_dims,
        &b.dims(),
        left,
        block_size,
    ));
    let mut a = a;
    let mut b = b;
    let mut upper = upper;
    if left {
        a = a.transpose();
        b = b.transpose();
        upper = !upper;
    }
    let n = a_dims[D - 2];
    let n_blocks = n.div_ceil(block_size);
    let x = match upper {
        true => {
            let iter = (0..n_blocks)
                .rev()
                .map(|i| (i * block_size, n.min((i + 1) * block_size)));
            solve_triangular_by_blocks_impl(a, b, upper, iter)
        }
        false => {
            let iter = (0..n_blocks).map(|i| (i * block_size, n.min((i + 1) * block_size)));
            solve_triangular_by_blocks_impl(a, b, upper, iter)
        }
    };
    if left { x.transpose() } else { x }
}

fn solve_triangular_impl<const D: usize, I: Iterator<Item = usize>>(
    a: Tensor<D>,
    b: Tensor<D>,
    iter: I,
    upper: bool,
) -> Tensor<D> {
    let a_dims = a.dims();
    let b_dims = b.dims();
    let mut b = b;
    let device = a.device();
    let mut x_shape = a_dims;
    x_shape[D - 2] = b_dims[D - 2];
    x_shape[D - 1] = b_dims[D - 1];
    let mut x: Tensor<D> = Tensor::zeros(x_shape, &device);
    let mut slices = vec![Slice::full(); D];
    for i in iter {
        slices[D - 2] = s![i];
        slices[D - 1] = s![i];

        let a_ii = a.clone().slice(&slices);

        let x_row_i = b.clone().slice_dim(D - 2, s![i]).div(a_ii);

        slices[D - 1] = Slice::full();
        slices[D - 2] = s![i];
        x = x.clone().slice_assign(&slices, x_row_i.clone());

        slices[D - 2] = match upper {
            true => {
                s![..i]
            }
            false => {
                s![i..]
            }
        };
        slices[D - 1] = s![i];
        let below_x_ii = a.clone().slice(&slices);

        slices[D - 1] = Slice::full();
        let b_part = b.clone().slice(&slices);

        let sub_part = below_x_ii.matmul(x_row_i.clone());
        let tmp = b_part.clone() - sub_part.clone();
        b = b.clone().slice_assign(&slices, tmp);

        slices[D - 2] = Slice::full();
        slices[D - 1] = Slice::full();
    }
    x
}

fn solve_triangular_by_blocks_impl<const D: usize, I: Iterator<Item = (usize, usize)>>(
    a: Tensor<D>,
    b: Tensor<D>,
    upper: bool,
    box_iter: I,
) -> Tensor<D> {
    let mut b = b;
    let a_dims = a.dims();
    let b_dims = b.dims();
    let device = a.device();
    let mut x_shape = a_dims;
    x_shape[D - 2] = b_dims[D - 2];
    x_shape[D - 1] = b_dims[D - 1];
    let mut x: Tensor<D> = Tensor::zeros(x_shape, &device);
    let mut slices = vec![Slice::full(); D];
    for (i1, i2) in box_iter {
        slices[D - 2] = s![i1..i2];
        slices[D - 1] = s![i1..i2];
        let a_block = a.clone().slice(&slices);

        slices[D - 1] = Slice::full();
        let b_block = b.clone().slice(&slices);
        let x_block = match upper {
            true => {
                let range = (0..a_block.dims()[D - 2]).rev();
                solve_triangular_impl(a_block, b_block, range, upper)
            }
            false => {
                let range = 0..a_block.dims()[D - 2];
                solve_triangular_impl(a_block, b_block, range, upper)
            }
        };
        //slices[D-1] = s![i1..i2];
        x = x.clone().slice_assign(&slices, x_block.clone());

        slices[D - 1] = s![i1..i2];
        slices[D - 2] = match upper {
            true => {
                s![..i1]
            }
            false => {
                s![i2..]
            }
        };
        let sub_part = a.clone().slice(&slices).matmul(x_block.clone());
        slices[D - 1] = Slice::full();
        let b_part = b.clone().slice(&slices);
        let diff = b_part.clone() - sub_part.clone();
        b = b.clone().slice_assign(&slices, diff.clone());
    }
    x
}
