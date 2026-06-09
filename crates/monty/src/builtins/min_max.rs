//! Implementation of the min() and max() builtin functions.

use std::cmp::Ordering;

use crate::{
    args::ArgValues,
    bytecode::VM,
    defer_drop, defer_drop_mut,
    exception_private::{ExcType, RunError, RunResult, SimpleException},
    heap::{Heap, HeapGuard},
    resource::ResourceTracker,
    types::{MontyIter, PyTrait},
    value::Value,
};

/// Implementation of the min() builtin function.
///
/// Returns the smallest item in an iterable or the smallest of two or more arguments.
/// Supports keyword arguments `key` (function to extract comparison key) and `default`
/// (value to return if iterable is empty).
/// Matches Python 3.10+ signature: `min(iterable, /, *, key=None, default=...)`.
pub fn builtin_min(vm: &mut VM<'_, '_, impl ResourceTracker>, args: ArgValues) -> RunResult<Value> {
    builtin_min_max(vm, args, true)
}

/// Implementation of the max() builtin function.
///
/// Returns the largest item in an iterable or the largest of two or more arguments.
/// Supports keyword arguments `key` (function to extract comparison key) and `default`
/// (value to return if iterable is empty).
/// Matches Python 3.10+ signature: `max(iterable, /, *, key=None, default=...)`.
pub fn builtin_max(vm: &mut VM<'_, '_, impl ResourceTracker>, args: ArgValues) -> RunResult<Value> {
    builtin_min_max(vm, args, false)
}

/// Shared implementation for min() and max().
///
/// When `is_min` is true, returns the minimum; otherwise returns the maximum.
/// Handles `key` and `default` keyword arguments.
///
/// # Behavior
/// - With single iterable: finds min/max element in the iterable
/// - With multiple args: finds min/max among the arguments
/// - Empty iterable without default: raises ValueError
/// - Empty iterable with default: returns default value
/// - Key function None: ignored (treated as no key function)
///
/// # Reference counting
/// Both `key_fn` and `default_val` are properly cleaned up on all code paths:
/// - Normal completion: dropped after main comparison loop
/// - Early return on empty iterable: dropped before returning
/// - Error path: dropped before returning error to maintain heap consistency
fn builtin_min_max(vm: &mut VM<'_, '_, impl ResourceTracker>, args: ArgValues, is_min: bool) -> RunResult<Value> {
    let func_name = if is_min { "min" } else { "max" };
    let (positional, kwargs_iter) = args.into_parts();
    defer_drop_mut!(positional, vm);

    // Parse keyword arguments
    // Validates keyword names and tracks `key` and `default` separately.
    // Duplicate keywords are allowed in Python (last one wins).
    let kwargs_iter = kwargs_iter.into_iter();
    defer_drop_mut!(kwargs_iter, vm);

    let mut key_fn: Option<Value> = None;
    let mut default_val: Option<Value> = None;

    for (kw_key, value) in kwargs_iter {
        defer_drop!(kw_key, vm);
        let mut value_guard = HeapGuard::new(value, vm);

        let Some(keyword_name) = kw_key.as_either_str(value_guard.heap().heap) else {
            return Err(ExcType::type_error("keywords must be strings"));
        };

        let key_str = keyword_name.as_str(value_guard.heap().interns);
        if key_str == "key" {
            if let Some(old_key) = key_fn.take() {
                old_key.drop_with_heap(value_guard.heap());
            }
            key_fn = Some(value_guard.into_inner());
        } else if key_str == "default" {
            if let Some(old_default) = default_val.take() {
                old_default.drop_with_heap(value_guard.heap());
            }
            default_val = Some(value_guard.into_inner());
        } else {
            return Err(ExcType::type_error(format!(
                "'{key_str}' is an invalid keyword argument for {func_name}()"
            )));
        }
    }

    // Handle None key function (same as no key function)
    if let Some(k) = &key_fn
        && matches!(k, Value::None)
    {
        key_fn.take().unwrap().drop_with_heap(vm);
        key_fn = None;
    }

    let Some(first_arg) = positional.next() else {
        // No positional arguments
        if let Some(default) = default_val {
            if let Some(kf) = key_fn {
                kf.drop_with_heap(vm);
            }
            return Ok(default);
        }
        if let Some(kf) = key_fn {
            kf.drop_with_heap(vm);
        }
        return Err(SimpleException::new_msg(
            ExcType::TypeError,
            format!("{func_name}() expected at least 1 argument, got 0"),
        )
        .into());
    };

    // decide what to do based on remaining arguments
    if positional.len() == 0 {
        // Single argument: iterate over it
        let iter = MontyIter::new(first_arg, vm)?;
        defer_drop_mut!(iter, vm);

        let Some(result) = iter.for_next(vm)? else {
            // Empty iterable
            if let Some(default) = default_val {
                if let Some(kf) = key_fn {
                    kf.drop_with_heap(vm);
                }
                return Ok(default);
            }
            if let Some(kf) = key_fn {
                kf.drop_with_heap(vm);
            }
            if let Some(dv) = default_val {
                dv.drop_with_heap(vm);
            }
            return Err(SimpleException::new_msg(
                ExcType::ValueError,
                format!("{func_name}() iterable argument is empty"),
            )
            .into());
        };

        let mut result_guard = HeapGuard::new(result, vm);
        {
            let (result, vm) = result_guard.as_parts_mut();

            while let Some(item) = iter.for_next(vm)? {
                defer_drop_mut!(item, vm);

                if let Some(f) = &key_fn {
                    // Compare using key function
                    let result_clone = result.clone_with_heap(vm);
                    let result_key = vm.evaluate_function("key", f, ArgValues::One(result_clone))?;
                    defer_drop_mut!(result_key, vm);

                    let item_clone = item.clone_with_heap(vm);
                    let item_key = vm.evaluate_function("key", f, ArgValues::One(item_clone))?;
                    defer_drop_mut!(item_key, vm);

                    let Some(ordering) = result_key.py_cmp(item_key, vm)? else {
                        if let Some(kf) = key_fn.take() {
                            kf.drop_with_heap(vm);
                        }
                        if let Some(dv) = default_val.take() {
                            dv.drop_with_heap(vm);
                        }
                        return Err(ord_not_supported(result_key, item_key, vm.heap));
                    };

                    if (is_min && ordering == Ordering::Greater) || (!is_min && ordering == Ordering::Less) {
                        std::mem::swap(result, item);
                    }
                } else {
                    // Compare items directly
                    let Some(ordering) = result.py_cmp(item, vm)? else {
                        if let Some(kf) = key_fn.take() {
                            kf.drop_with_heap(vm);
                        }
                        if let Some(dv) = default_val.take() {
                            dv.drop_with_heap(vm);
                        }
                        return Err(ord_not_supported(result, item, vm.heap));
                    };

                    if (is_min && ordering == Ordering::Greater) || (!is_min && ordering == Ordering::Less) {
                        std::mem::swap(result, item);
                    }
                }
            }
        }

        // Clean up optional values after releasing guard
        let vm = result_guard.heap();
        if let Some(kf) = key_fn {
            kf.drop_with_heap(vm);
        }
        if let Some(dv) = default_val {
            dv.drop_with_heap(vm);
        }
        Ok(result_guard.into_inner())
    } else {
        // Multiple arguments: compare them directly
        let mut result_guard = HeapGuard::new(first_arg, vm);
        {
            let (result, vm) = result_guard.as_parts_mut();

            for item in positional {
                defer_drop_mut!(item, vm);

                if let Some(f) = &key_fn {
                    // Compare using key function
                    let result_clone = result.clone_with_heap(vm);
                    let result_key = vm.evaluate_function("key", f, ArgValues::One(result_clone))?;
                    defer_drop_mut!(result_key, vm);

                    let item_clone = item.clone_with_heap(vm);
                    let item_key = vm.evaluate_function("key", f, ArgValues::One(item_clone))?;
                    defer_drop_mut!(item_key, vm);

                    let Some(ordering) = result_key.py_cmp(item_key, vm)? else {
                        if let Some(kf) = key_fn.take() {
                            kf.drop_with_heap(vm);
                        }
                        if let Some(dv) = default_val.take() {
                            dv.drop_with_heap(vm);
                        }
                        return Err(ord_not_supported(result_key, item_key, vm.heap));
                    };

                    if (is_min && ordering == Ordering::Greater) || (!is_min && ordering == Ordering::Less) {
                        std::mem::swap(result, item);
                    }
                } else {
                    // Compare items directly
                    let Some(ordering) = result.py_cmp(item, vm)? else {
                        if let Some(kf) = key_fn.take() {
                            kf.drop_with_heap(vm);
                        }
                        if let Some(dv) = default_val.take() {
                            dv.drop_with_heap(vm);
                        }
                        return Err(ord_not_supported(result, item, vm.heap));
                    };

                    if (is_min && ordering == Ordering::Greater) || (!is_min && ordering == Ordering::Less) {
                        std::mem::swap(result, item);
                    }
                }
            }
        }

        // Clean up optional values after releasing guard
        let vm = result_guard.heap();
        if let Some(kf) = key_fn {
            kf.drop_with_heap(vm);
        }
        if let Some(dv) = default_val {
            dv.drop_with_heap(vm);
        }
        Ok(result_guard.into_inner())
    }
}

#[cold]
fn ord_not_supported(left: &Value, right: &Value, heap: &Heap<impl ResourceTracker>) -> RunError {
    let left_type = left.py_type(heap);
    let right_type = right.py_type(heap);
    ExcType::type_error(format!(
        "'<' not supported between instances of '{left_type}' and '{right_type}'"
    ))
}
