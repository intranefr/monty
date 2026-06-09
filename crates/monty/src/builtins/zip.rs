//! Implementation of the zip() builtin function.

use crate::{
    args::ArgValues,
    bytecode::VM,
    defer_drop, defer_drop_mut,
    exception_private::{ExcType, RunResult},
    heap::HeapData,
    resource::ResourceTracker,
    types::{List, MontyIter, allocate_tuple, tuple::TupleVec},
    value::Value,
};

/// Implementation of the zip() builtin function.
///
/// Returns a list of tuples, where the i-th tuple contains the i-th element
/// from each of the argument iterables. Stops when the shortest iterable is exhausted.
/// When `strict=True`, raises `ValueError` if iterables have different lengths.
/// Note: In Python this returns an iterator, but we return a list for simplicity.
pub fn builtin_zip(vm: &mut VM<'_, '_, impl ResourceTracker>, args: ArgValues) -> RunResult<Value> {
    let (positional, kwargs) = args.into_parts();
    defer_drop_mut!(positional, vm);

    // Parse strict parameter (default False)
    let strict = parse_strict_kwarg(kwargs, vm)?;

    if positional.len() == 0 {
        // zip() with no arguments returns empty list
        let heap_id = vm.heap.allocate(HeapData::List(List::new(Vec::new())))?;
        return Ok(Value::Ref(heap_id));
    }

    // Create iterators for each iterable
    let mut iterators: Vec<MontyIter> = Vec::with_capacity(positional.len());
    for iterable in positional {
        match MontyIter::new(iterable, vm) {
            Ok(iter) => iterators.push(iter),
            Err(e) => {
                // Clean up already-created iterators
                for iter in iterators {
                    iter.drop_with_heap(vm);
                }
                return Err(e);
            }
        }
    }

    let mut result: Vec<Value> = Vec::new();

    // Zip until shortest iterator is exhausted
    'outer: loop {
        let mut tuple_items = TupleVec::with_capacity(iterators.len());
        let mut num_exhausted = 0;

        for iter in &mut iterators {
            if let Some(item) = iter.for_next(vm)? {
                tuple_items.push(item);
            } else {
                num_exhausted += 1;
            }
        }

        if num_exhausted > 0 {
            // At least one iterator is exhausted
            for item in tuple_items {
                item.drop_with_heap(vm);
            }

            if strict && num_exhausted != iterators.len() {
                // In strict mode, all must be exhausted at the same time
                for iter in iterators {
                    iter.drop_with_heap(vm);
                }
                for item in result {
                    item.drop_with_heap(vm);
                }
                return Err(ExcType::value_error(
                    "zip() argument of differing lengths with strict=True",
                ));
            }

            break 'outer;
        }

        // Create tuple from collected items
        let tuple_val = allocate_tuple(tuple_items, vm.heap)?;
        result.push(tuple_val);
    }

    // Clean up iterators
    for iter in iterators {
        iter.drop_with_heap(vm);
    }

    let heap_id = vm.heap.allocate(HeapData::List(List::new(result)))?;
    Ok(Value::Ref(heap_id))
}

/// Parse the `strict` keyword argument from zip().
/// Returns true if `strict=True`, false if absent or `strict=False`.
fn parse_strict_kwarg(
    mut kwargs: crate::args::KwargsValues,
    vm: &mut VM<'_, '_, impl ResourceTracker>,
) -> RunResult<bool> {
    if kwargs.is_empty() {
        return Ok(false);
    }

    // zip only accepts 'strict' as a keyword argument
    let (key, value) = match kwargs.next() {
        Some(kv) => kv,
        None => return Ok(false),
    };

    defer_drop!(key, vm);
    defer_drop!(value, vm);

    let Some(keyword_name) = key.as_either_str(vm.heap) else {
        return Err(ExcType::type_error("keywords must be strings"));
    };

    let key_str = keyword_name.as_str(vm.interns);
    if key_str != "strict" {
        return Err(ExcType::type_error(format!(
            "zip() got an unexpected keyword argument '{key_str}'"
        )));
    }

    if kwargs.len() > 0 {
        return Err(ExcType::type_error(format!(
            "zip() got {} unexpected keyword arguments",
            kwargs.len()
        )));
    }

    // Convert value to boolean
    Ok(value.py_bool(vm))
}
