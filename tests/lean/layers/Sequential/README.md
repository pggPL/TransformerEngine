<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Sequential

`order_preserved` and `maximal_groups` show that grouping an arbitrary
list of modules preserves their order and combines every maximal run of
fusible operations into a single nonempty group. `sequential_correct`
compares execution with a left fold over the original modules. It proves
equality of the primary tensor, unused extra inputs and accumulated extra
outputs. Public calls start with an empty output list and return either
the primary tensor or that tensor followed by the extra outputs.

`extract.py` executes the two Python loop bodies on symbolic lists to
obtain six grouping transitions and three execution transitions. It
represents groups in reverse order while building them and checks the
surrounding loops, default kwargs and return packing against the AST.

The contract assumes ordinary modules implement their functions and
`OperationFuser` implements its own group given exactly the extra inputs
that group needs. Extra input counts add across operations. This covers
external side inputs and public side outputs with sufficient inputs,
`op_kwargs=None` and a fresh or coherent group cache. Named internal
channels, custom kwargs, cache invalidation, error paths, tensor mutation
and backward are outside this model.
