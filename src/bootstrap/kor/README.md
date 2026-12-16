# KOR compiler modules

This directory contains the KOR-owned IR and execution/optimization backends. It is a source-layout boundary, not a separate package or public API.

| Module | Responsibility | Depends on |
|---|---|---|
| `ir.zig` | Shared SSA IR types and storage | common utilities |
| `opt.zig` | IR optimization passes | `ir.zig` |
| `ast_opt.zig` | AST-level simplification | frontend AST, lexer, semantic analysis |
| `native.zig` | Direct x86-64 ELF code emission | `ir.zig`, native blobs, utilities |
| `bridge.zig` | C11 source emission and optional external C compiler invocation | `ir.zig`, target descriptions |
| `vm.zig` | In-process IR interpreter | `ir.zig`, runtime utilities |

## Dependency rules

- `ir.zig` is the shared data contract: it must not import optimizers or emitters.
- Optimizers may transform IR, but must preserve verifier invariants and must not depend on a backend.
- Backends consume IR; they must not reach into parser or semantic-analysis internals.
- Cross-backend routing stays in `../backend.zig`; compilation orchestration stays in `../driver.zig`.
- If a feature is not implemented in a backend, reject it explicitly rather than silently approximating it.
- Add future components as focused modules here; avoid a single growing backend file or circular imports.

This layout intentionally does not claim identical backend capability or LLVM/GCC/Clang parity. Update the architecture and contributor maps when module responsibilities change.
