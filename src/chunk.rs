//! Bytecode container — a compiled unit of execution.
//!
//! A `Chunk` holds the bytecodes, constant pool, name pool, and metadata
//! for one compilation unit (script, function, block). Language frontends
//! build Chunks via the `ChunkBuilder`.

use crate::op::Op;
use crate::value::Value;
use serde::{Deserialize, Serialize};

/// A compiled bytecode unit.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
// Deserializing goes through [`ChunkWire`] so `op_hash` — which serde skips —
// is recomputed rather than left at `0`. A zero hash is a JIT cache key shared
// by every chunk that came off the wire, so two different deserialized chunks
// would run each other's native code.
#[serde(from = "ChunkWire")]
#[cfg_attr(feature = "rkyv-archive", derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize))]
#[cfg_attr(feature = "rkyv-archive", archive(check_bytes))]
#[cfg_attr(feature = "rkyv-archive", archive(bound(
    serialize = "__S: rkyv::ser::Serializer + rkyv::ser::ScratchSpace + rkyv::ser::SharedSerializeRegistry",
    deserialize = "__D: rkyv::de::SharedDeserializeRegistry",
)))]
#[cfg_attr(feature = "rkyv-archive", archive_attr(check_bytes(
    bound = "__C: rkyv::validation::ArchiveContext + rkyv::validation::SharedContext, <__C as rkyv::Fallible>::Error: std::error::Error"
)))]
pub struct Chunk {
    /// Bytecode instructions
    pub ops: Vec<Op>,
    /// Constant pool: literals, patterns, format strings
    pub constants: Vec<Value>,
    /// Name pool: variable names, function names (interned/deduped)
    pub names: Vec<String>,
    /// Source line for each op (parallel array for error reporting)
    pub lines: Vec<u32>,
    /// Compiled subroutine entry points: (name_index, op_index)
    pub sub_entries: Vec<(u16, usize)>,
    /// Block regions for map/grep/sort/foreach: (start_ip, end_ip)
    pub block_ranges: Vec<(usize, usize)>,
    /// Sub-chunks for nested execution: `$(cmd)` bodies, `<(cmd)` /
    /// `>(cmd)` bodies, trap handlers, with-redirects bodies, function bodies
    /// when they're stored as separate chunks. Indexed by `Op::CmdSubst(u16)`,
    /// `Op::ProcessSubIn(u16)`, `Op::ProcessSubOut(u16)`, `Op::TrapSet(u16)`.
    #[cfg_attr(feature = "rkyv-archive", omit_bounds, archive_attr(omit_bounds))]
    pub sub_chunks: Vec<Chunk>,
    /// Source file name (for error messages)
    pub source: String,
    /// Opt-in: native codegen (AOT/JIT) treats integer `Add`/`Sub`/`Mul` as
    /// *overflow-checked* — on i64 overflow it deopts to the interpreter (which
    /// runs the op through the frontend's numeric hook) instead of wrapping. A
    /// frontend with arbitrary-precision integers (pythonrs) sets this so its
    /// native loops stay both fast (native i64 on the common path) and correct
    /// (bignum promotion on overflow). Default `false` keeps the raw-wrapping
    /// behavior awk/shell rely on, so existing frontends are byte-identical.
    #[serde(default)]
    pub int_overflow_deopt: bool,
    /// Cached hash of ops + constants (computed once at build time for O(1) JIT cache lookup).
    ///
    /// Not part of the serde wire format: deserializing recomputes it (see
    /// [`Chunk::compute_op_hash`]), and `VM::new` fills it in for a chunk built
    /// as a struct literal. `0` therefore only survives on a chunk nobody has
    /// handed to a VM.
    #[serde(skip)]
    pub op_hash: u64,
    /// AOT native-function slot. `0` means "run through the interpreter/JIT" (the
    /// default for every normal run); a non-zero `n` means this chunk was
    /// ahead-of-time lowered and its native driver is registered at slot `n` in
    /// the AOT dispatch table (see the `aot` module). A frontend that AOT-compiles
    /// a whole program tags each method/block chunk here so its runtime can call
    /// the native code directly instead of interpreting the ops.
    #[serde(default)]
    pub native_id: u32,
    /// Number of leading frame slots (`0..aot_seeded_slots`) the caller seeds with
    /// values before the chunk runs — a native calling convention where the first
    /// N slots are the function's arguments rather than being assigned in the body.
    /// The native AOT path treats them as definitely-assigned on entry and, since
    /// their runtime type is dynamic, guards each on entry (speculating integer,
    /// deopting to the interpreter on a mismatch). `0` = no seeded slots (the
    /// default: every slot is assigned by the body before use).
    #[serde(default)]
    pub aot_seeded_slots: u16,
    /// Names of each subroutine's frame slots: `(entry_ip, names)`, where
    /// `names[i]` is the name the frontend's compiler gave slot `i`.
    ///
    /// Empty by default, and a frontend that records nothing behaves exactly as
    /// before. A frontend that does record them can address a *running* frame's
    /// variables by name — which is what an `eval` whose script must see the
    /// calling procedure's locals needs, and what `upvar`-style aliasing needs
    /// of a frame further out.
    ///
    /// Keyed by the subroutine's entry ip rather than by its name index,
    /// because that is what `Op::Call` resolves to and what a pushed frame
    /// records. Names belong to the *subroutine*, so two activations of a
    /// recursive call share them while their slot **values** stay per-frame,
    /// which is the distinction that makes recursion work.
    ///
    /// Declared last: [`Chunk`] is bincode-serialized into an ahead-of-time
    /// object, and a field appended at the end makes an older blob run out of
    /// input here instead of mis-reading something that follows.
    #[serde(default)]
    pub sub_slot_names: Vec<(usize, Vec<String>)>,
    /// Opt-in: every [`Op::CallBuiltin(id, argc)`](crate::op::Op::CallBuiltin)
    /// handler in this chunk pops **exactly** `argc` values and pushes exactly
    /// one — `argc` is a stack arity, not just a hint the handler may consult.
    ///
    /// Native codegen needs that guarantee to lower a builtin call: it holds the
    /// operand stack in registers, so it must know how many to spill before the
    /// call and how deep the stack is after. Without the guarantee it cannot,
    /// and the call becomes a deopt (or, chunk-wide, the threaded lowering).
    ///
    /// Default `false`, because it is NOT true of every frontend. zshrs, for
    /// one, emits `CallBuiltin(BUILTIN_XTRACE_ARGS, 2)` for a handler that pops
    /// one value and *peeks* the rest, leaving them for the following op — so
    /// its `argc` describes the command's word count, not the op's stack effect.
    /// A frontend sets this only when its whole builtin table is arity-honest.
    ///
    /// Declared last for the same reason as [`Chunk::sub_slot_names`]: an
    /// appended field makes an older bincode blob run out of input here rather
    /// than mis-read a field that follows.
    #[serde(default)]
    pub builtin_argc_is_arity: bool,
    /// Opt-in: in strict numeric mode, a native float `Add`, `Sub` or `Mul` whose
    /// result is NaN is handed to the numeric hook instead of being answered.
    ///
    /// IEEE-754 makes `inf - inf`, `inf * 0` and `-inf + inf` NaN, which is the
    /// right answer for most languages and a refusal for some: tclsh reports
    /// `domain error: argument not in valid range` at the operation that
    /// produces the NaN. With this set, the hook receives the op and both
    /// (native float) operands and decides: `Err` raises, `Ok` answers.
    ///
    /// The check runs only on a NaN result, so a chunk that never makes one
    /// pays nothing for it, and a chunk without the flag compiles exactly as
    /// before in every tier. With the flag, the block and trace JITs fold an
    /// unordered-compare into the strict overflow accumulator (one bail, no
    /// branch per op) and the AOT tier deopts on a NaN result, so every tier
    /// reaches the hook from the interpreter. Without a numeric hook installed
    /// the flag has no effect. `Div`, `Mod` and `Pow` are not covered.
    ///
    /// Declared last for the same reason as [`Chunk::sub_slot_names`].
    #[serde(default)]
    pub nan_result_hook: bool,
}

impl Chunk {
    /// Content hash of the ops, the constants and the NaN-hook flag: the key
    /// every JIT cache is indexed by. [`ChunkBuilder::build`] stores it in
    /// [`Chunk::op_hash`] and deserializing recomputes it, so a chunk that
    /// arrives off the wire keys its native code exactly as the original did.
    pub fn compute_op_hash(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.ops.hash(&mut h);
        self.constants.hash(&mut h);
        // A NaN-hook chunk compiles to code that bails where the same ops
        // without the flag answer, so it must never share a JIT cache entry
        // with them. Hashed only when set: every other chunk keeps its hash.
        if self.nan_result_hook {
            true.hash(&mut h);
        }
        h.finish()
    }
}

/// Serde mirror of [`Chunk`]. Same fields in the same order, so the bincode
/// and JSON encodings are unchanged; only the conversion differs, in that it
/// recomputes `op_hash`, which the wire format does not carry. A field added
/// to `Chunk` must be added here too — the `From` impl below is a complete
/// struct literal, so forgetting is a compile error.
#[derive(Deserialize)]
struct ChunkWire {
    ops: Vec<Op>,
    constants: Vec<Value>,
    names: Vec<String>,
    lines: Vec<u32>,
    sub_entries: Vec<(u16, usize)>,
    block_ranges: Vec<(usize, usize)>,
    sub_chunks: Vec<Chunk>,
    source: String,
    #[serde(default)]
    int_overflow_deopt: bool,
    #[serde(default)]
    native_id: u32,
    #[serde(default)]
    aot_seeded_slots: u16,
    #[serde(default)]
    sub_slot_names: Vec<(usize, Vec<String>)>,
    #[serde(default)]
    builtin_argc_is_arity: bool,
    #[serde(default)]
    nan_result_hook: bool,
}

impl From<ChunkWire> for Chunk {
    fn from(w: ChunkWire) -> Self {
        let mut chunk = Chunk {
            ops: w.ops,
            constants: w.constants,
            names: w.names,
            lines: w.lines,
            sub_entries: w.sub_entries,
            block_ranges: w.block_ranges,
            sub_chunks: w.sub_chunks,
            source: w.source,
            int_overflow_deopt: w.int_overflow_deopt,
            op_hash: 0,
            native_id: w.native_id,
            aot_seeded_slots: w.aot_seeded_slots,
            sub_slot_names: w.sub_slot_names,
            builtin_argc_is_arity: w.builtin_argc_is_arity,
            nan_result_hook: w.nan_result_hook,
        };
        chunk.op_hash = chunk.compute_op_hash();
        chunk
    }
}

impl Chunk {
    /// Construct an empty `Chunk` — alias for `Chunk::default()`. Use
    /// `ChunkBuilder` for the incremental-build path.
    pub fn new() -> Self {
        Self::default()
    }

    /// Find a subroutine entry by name pool index.
    pub fn find_sub(&self, name_idx: u16) -> Option<usize> {
        self.sub_entries
            .iter()
            .find(|(n, _)| *n == name_idx)
            .map(|(_, ip)| *ip)
    }

    /// The slot names recorded for the subroutine entered at `entry_ip`, or an
    /// empty slice when none were recorded.
    ///
    /// A linear scan, as [`Chunk::find_sub`] is: a chunk holds few subroutines
    /// and this is reached only when a frontend asks about a frame by name.
    pub fn sub_slot_names_at(&self, entry_ip: usize) -> &[String] {
        self.sub_slot_names
            .iter()
            .find(|(ip, _)| *ip == entry_ip)
            .map(|(_, names)| names.as_slice())
            .unwrap_or(&[])
    }

    /// Human-readable disassembly listing of this chunk (and, recursively, its
    /// `sub_chunks`). Language frontends surface this behind a `--disasm` flag.
    ///
    /// Format (stable — consumed by frontend `--disasm` output and tests):
    /// - `; source: FILE` when `source` is non-empty
    /// - `; name[i] = NAME` for each name-pool entry
    /// - `; sub_entries:` then `;   NAME @ IP` for each subroutine entry
    ///   (`?` when the name index is out of bounds — never panics)
    /// - `IIII  LLLLL     Op` per op: 4-digit op index, right-aligned source
    ///   line, then the `Op` `Debug` form
    /// - `; --- sub_chunk[n] ---` headers with each nested chunk indented two
    ///   spaces deeper (compounding per nesting level)
    ///
    /// This lives here, on the shared VM's own `Chunk`, so every fusevm
    /// frontend gets identical disassembly without copying the formatter.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        self.append_disasm(&mut out, "");
        out
    }

    fn append_disasm(&self, out: &mut String, indent: &str) {
        use std::fmt::Write;
        if !self.source.is_empty() {
            let _ = writeln!(out, "{indent}; source: {}", self.source);
        }
        for (i, n) in self.names.iter().enumerate() {
            let _ = writeln!(out, "{indent}; name[{i}] = {n}");
        }
        if !self.sub_entries.is_empty() {
            let _ = writeln!(out, "{indent}; sub_entries:");
            for (ni, ip) in &self.sub_entries {
                let name = self
                    .names
                    .get(*ni as usize)
                    .map(String::as_str)
                    .unwrap_or("?");
                let _ = writeln!(out, "{indent};   {name} @ {ip}");
            }
        }
        for (i, op) in self.ops.iter().enumerate() {
            let line = self.lines.get(i).copied().unwrap_or(0);
            let _ = writeln!(out, "{indent}{i:04} {line:>5}     {op:?}");
        }
        for (si, sub) in self.sub_chunks.iter().enumerate() {
            let _ = writeln!(out, "{indent}; --- sub_chunk[{si}] ---");
            let sub_indent = format!("{indent}  ");
            sub.append_disasm(out, &sub_indent);
        }
    }
}

/// Builder for constructing Chunks incrementally.
pub struct ChunkBuilder {
    chunk: Chunk,
    name_map: std::collections::HashMap<String, u16>,
    /// String constant → its pool index, for
    /// [`ChunkBuilder::try_intern_constant`].
    str_const_map: std::collections::HashMap<std::sync::Arc<String>, u16>,
}

impl ChunkBuilder {
    /// Construct a fresh builder with an empty chunk and empty name and
    /// string-constant intern tables.
    pub fn new() -> Self {
        Self {
            chunk: Chunk::new(),
            name_map: std::collections::HashMap::new(),
            str_const_map: std::collections::HashMap::new(),
        }
    }

    /// Opt in to overflow-checked native integer arithmetic for this chunk (see
    /// [`Chunk::int_overflow_deopt`]). Frontends with arbitrary-precision ints
    /// call this so native `Add`/`Sub`/`Mul` deopt to the interpreter on i64
    /// overflow instead of wrapping.
    pub fn set_int_overflow_deopt(&mut self, on: bool) {
        self.chunk.int_overflow_deopt = on;
    }

    /// Declare that every builtin this chunk calls pops exactly its `argc` and
    /// pushes one result, letting native codegen lower `Op::CallBuiltin` inline
    /// instead of deopting (see [`Chunk::builtin_argc_is_arity`]). Only set this
    /// when it holds for the whole builtin table — a handler that peeks its
    /// arguments, or pops a different number, would desync the operand stack.
    pub fn set_builtin_argc_is_arity(&mut self, on: bool) {
        self.chunk.builtin_argc_is_arity = on;
    }

    /// Hand a NaN result of a native float `Add`/`Sub`/`Mul` to the numeric hook
    /// (see [`Chunk::nan_result_hook`]).
    pub fn set_nan_result_hook(&mut self, on: bool) {
        self.chunk.nan_result_hook = on;
    }

    /// Emit an op at the current position.
    pub fn emit(&mut self, op: Op, line: u32) -> usize {
        let idx = self.chunk.ops.len();
        self.chunk.ops.push(op);
        self.chunk.lines.push(line);
        idx
    }

    /// How many entries a constant or name pool can hold.
    ///
    /// `Op::LoadConst`, `Op::GetVar` and the rest address a pool with a `u16`,
    /// so the pool cannot be larger than the operand that indexes it.
    pub const MAX_POOL: usize = u16::MAX as usize + 1;

    /// Add a constant to the pool, return its index — `None` when the pool is
    /// already full.
    ///
    /// Prefer this to [`ChunkBuilder::add_constant`] in a frontend that compiles
    /// input it did not write: a generated script can carry more than 65,536
    /// distinct literals, and a frontend that can see the `None` reports it as
    /// its own error instead of taking the panic.
    pub fn try_add_constant(&mut self, val: Value) -> Option<u16> {
        let idx = self.chunk.constants.len();
        if idx >= Self::MAX_POOL {
            return None;
        }
        self.chunk.constants.push(val);
        Some(idx as u16)
    }

    /// [`ChunkBuilder::try_add_constant`], except that a string equal to one
    /// an earlier call interned returns that entry's index instead of taking
    /// a new slot. The limit then counts distinct strings, not emitted ones:
    /// a generated completion function that repeats the same option specs
    /// under every subcommand stays far below it. Other values always take a
    /// new slot.
    ///
    /// Opt-in because it changes which index a repeated string gets. Sharing
    /// a slot is safe for a frontend that never writes a constant after
    /// adding it.
    pub fn try_intern_constant(&mut self, val: Value) -> Option<u16> {
        let Value::Str(s) = &val else {
            return self.try_add_constant(val);
        };
        if let Some(&idx) = self.str_const_map.get(s) {
            return Some(idx);
        }
        let s = std::sync::Arc::clone(s);
        let idx = self.try_add_constant(val)?;
        self.str_const_map.insert(s, idx);
        Some(idx)
    }

    /// Add a constant to the pool, return its index.
    ///
    /// # Panics
    /// When the pool already holds [`ChunkBuilder::MAX_POOL`] entries. It used
    /// to truncate the index instead, which silently aliased the new constant
    /// onto an old one — a chunk that then read a value the program never wrote,
    /// with no diagnostic anywhere. A panic is the lesser failure; a frontend
    /// that would rather report it uses [`ChunkBuilder::try_add_constant`].
    pub fn add_constant(&mut self, val: Value) -> u16 {
        self.try_add_constant(val).unwrap_or_else(|| {
            panic!(
                "constant pool is full at {} entries: a u16 operand cannot address another",
                Self::MAX_POOL
            )
        })
    }

    /// Intern a name, return its pool index — `None` when the pool is full and
    /// the name is not already in it.
    pub fn try_add_name(&mut self, name: &str) -> Option<u16> {
        if let Some(&idx) = self.name_map.get(name) {
            return Some(idx);
        }
        let idx = self.chunk.names.len();
        if idx >= Self::MAX_POOL {
            return None;
        }
        let idx = idx as u16;
        self.chunk.names.push(name.to_string());
        self.name_map.insert(name.to_string(), idx);
        Some(idx)
    }

    /// Intern a name, return its pool index.
    ///
    /// # Panics
    /// When the pool is full and the name is new, for the reason
    /// [`ChunkBuilder::add_constant`] documents.
    pub fn add_name(&mut self, name: &str) -> u16 {
        self.try_add_name(name).unwrap_or_else(|| {
            panic!(
                "name pool is full at {} entries: a u16 operand cannot address another",
                Self::MAX_POOL
            )
        })
    }

    /// Current bytecode position (for jump targets).
    pub fn current_pos(&self) -> usize {
        self.chunk.ops.len()
    }

    /// Patch a jump target at the given op index.
    pub fn patch_jump(&mut self, op_idx: usize, target: usize) {
        match &mut self.chunk.ops[op_idx] {
            Op::Jump(t)
            | Op::JumpIfTrue(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfTrueKeep(t)
            | Op::JumpIfFalseKeep(t) => *t = target,
            _ => panic!("patch_jump on non-jump op at {}", op_idx),
        }
    }

    /// Register a subroutine entry point.
    pub fn add_sub_entry(&mut self, name_idx: u16, ip: usize) {
        self.chunk.sub_entries.push((name_idx, ip));
    }

    /// Record the names of a subroutine's frame slots, so a running frame can be
    /// addressed by name — see [`Chunk::sub_slot_names`].
    ///
    /// `entry_ip` is the same op index given to
    /// [`ChunkBuilder::add_sub_entry`]. Recording nothing leaves the VM behaving
    /// exactly as it does without this.
    pub fn set_sub_slot_names(&mut self, entry_ip: usize, names: Vec<String>) {
        match self
            .chunk
            .sub_slot_names
            .iter_mut()
            .find(|(ip, _)| *ip == entry_ip)
        {
            Some((_, existing)) => *existing = names,
            None => self.chunk.sub_slot_names.push((entry_ip, names)),
        }
    }

    /// Register a block region (for map/grep/sort).
    pub fn add_block_range(&mut self, start: usize, end: usize) -> u16 {
        let idx = self.chunk.block_ranges.len();
        self.chunk.block_ranges.push((start, end));
        idx as u16
    }

    /// Add a nested sub-chunk (for cmd subst, process subst, trap handlers,
    /// function bodies). Returns the index used by `Op::CmdSubst`,
    /// `Op::ProcessSubIn`/`Out`, `Op::TrapSet`.
    pub fn add_sub_chunk(&mut self, sub: Chunk) -> u16 {
        let idx = self.chunk.sub_chunks.len();
        self.chunk.sub_chunks.push(sub);
        idx as u16
    }

    /// Set source file name.
    pub fn set_source(&mut self, source: impl Into<String>) {
        self.chunk.source = source.into();
    }

    /// Finalize and return the chunk with precomputed op hash.
    pub fn build(mut self) -> Chunk {
        self.chunk.op_hash = self.chunk.compute_op_hash();
        self.chunk
    }
}

impl Default for ChunkBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::Op;
    use crate::value::Value;

    #[test]
    fn new_and_default_are_equivalent() {
        let a = ChunkBuilder::new().build();
        let b = ChunkBuilder::default().build();
        assert_eq!(a.ops, b.ops);
        assert_eq!(a.names, b.names);
        assert_eq!(a.constants.len(), b.constants.len());
        assert_eq!(a.op_hash, b.op_hash);
    }

    #[test]
    fn find_sub_returns_first_match_when_duplicate_names_registered() {
        // Builder does not prevent duplicate sub_entries; lookup returns the first.
        let mut b = ChunkBuilder::new();
        let n = b.add_name("foo");
        b.add_sub_entry(n, 10);
        b.add_sub_entry(n, 20);
        let chunk = b.build();
        assert_eq!(chunk.find_sub(n), Some(10));
    }

    #[test]
    fn find_sub_distinguishes_multiple_subs() {
        let mut b = ChunkBuilder::new();
        let f = b.add_name("f");
        let g = b.add_name("g");
        b.add_sub_entry(f, 7);
        b.add_sub_entry(g, 13);
        let chunk = b.build();
        assert_eq!(chunk.find_sub(f), Some(7));
        assert_eq!(chunk.find_sub(g), Some(13));
    }

    #[test]
    fn add_sub_chunk_returns_sequential_indices() {
        let mut b = ChunkBuilder::new();
        let i0 = b.add_sub_chunk(Chunk::new());
        let i1 = b.add_sub_chunk(Chunk::new());
        let i2 = b.add_sub_chunk(Chunk::new());
        assert_eq!((i0, i1, i2), (0, 1, 2));
        assert_eq!(b.build().sub_chunks.len(), 3);
    }

    #[test]
    fn sub_chunks_preserve_inner_content() {
        let inner = {
            let mut ib = ChunkBuilder::new();
            ib.emit(Op::LoadInt(7), 1);
            ib.build()
        };
        let mut b = ChunkBuilder::new();
        let idx = b.add_sub_chunk(inner);
        let outer = b.build();
        assert_eq!(idx, 0);
        assert_eq!(outer.sub_chunks[0].ops, vec![Op::LoadInt(7)]);
    }

    /// An interned string reuses its slot; a full pool still answers for a
    /// string it already holds and refuses a new one. Non-string values and
    /// strings added with `try_add_constant` are not interned.
    #[test]
    fn interned_string_constants_share_one_slot() {
        let mut b = ChunkBuilder::new();
        let a = b.try_intern_constant(Value::str("--manifest-path")).unwrap();
        let i = b.try_intern_constant(Value::Int(1)).unwrap();
        assert_eq!(b.try_intern_constant(Value::str("--manifest-path")), Some(a));
        assert_ne!(b.try_intern_constant(Value::str("--help")), Some(a));
        assert_ne!(b.try_intern_constant(Value::Int(1)), Some(i));
        assert_ne!(b.try_add_constant(Value::str("--manifest-path")), Some(a));

        let mut full = ChunkBuilder::new();
        for k in 0..ChunkBuilder::MAX_POOL {
            assert_eq!(full.try_intern_constant(Value::str(format!("s{k}"))), Some(k as u16));
        }
        assert_eq!(full.try_intern_constant(Value::str("s7")), Some(7));
        assert_eq!(full.try_intern_constant(Value::str("new")), None);
        let chunk = full.build();
        assert_eq!(chunk.constants.len(), ChunkBuilder::MAX_POOL);
        assert_eq!(chunk.constants[7], Value::str("s7"));
    }

    #[test]
    fn add_constant_returns_monotonic_indices() {
        let mut b = ChunkBuilder::new();
        for i in 0..5u16 {
            assert_eq!(b.add_constant(Value::Int(i as i64)), i);
        }
    }

    /// A pool that cannot take another entry says so rather than aliasing.
    ///
    /// The index is a `u16`, and both adders used to hand back `len() as u16`:
    /// the 65_537th constant returned index 0 and the chunk then read the first
    /// constant in its place — a wrong value with no diagnostic. A generated
    /// script reaches this; one of 55_440 lines did.
    #[test]
    fn a_full_pool_refuses_instead_of_aliasing() {
        let mut b = ChunkBuilder::new();
        for i in 0..ChunkBuilder::MAX_POOL {
            assert_eq!(b.try_add_constant(Value::Int(i as i64)), Some(i as u16));
        }
        assert_eq!(b.try_add_constant(Value::Int(-1)), None);

        let mut n = ChunkBuilder::new();
        for i in 0..ChunkBuilder::MAX_POOL {
            assert_eq!(n.try_add_name(&format!("v{i}")), Some(i as u16));
        }
        assert_eq!(n.try_add_name("one more"), None);
        // A name already interned is still answerable when the pool is full.
        assert_eq!(n.try_add_name("v0"), Some(0));
    }

    #[test]
    fn add_name_first_index_is_zero() {
        let mut b = ChunkBuilder::new();
        assert_eq!(b.add_name("first"), 0);
        assert_eq!(b.add_name("second"), 1);
    }

    #[test]
    fn build_computes_nonzero_hash_for_nonempty_chunk() {
        let mut b = ChunkBuilder::new();
        b.emit(Op::LoadInt(1), 1);
        let c = b.build();
        // Extremely unlikely to be exactly 0 for a non-empty chunk.
        assert_ne!(c.op_hash, 0);
    }

    #[test]
    fn op_hash_ignores_line_and_name_pool() {
        // op_hash is derived from ops + constants only.
        let a = {
            let mut b = ChunkBuilder::new();
            b.add_name("alpha");
            b.emit(Op::LoadInt(1), 5);
            b.build()
        };
        let b = {
            let mut b = ChunkBuilder::new();
            b.add_name("beta");
            b.emit(Op::LoadInt(1), 99);
            b.build()
        };
        assert_eq!(a.op_hash, b.op_hash);
    }

    #[test]
    fn set_source_overwrites_previous_value() {
        let mut b = ChunkBuilder::new();
        b.set_source("first.fuse");
        b.set_source("second.fuse");
        assert_eq!(b.build().source, "second.fuse");
    }

    // ─── emit ──────────────────────────────────────────────────────────

    #[test]
    fn emit_returns_sequential_indices() {
        let mut b = ChunkBuilder::new();
        assert_eq!(b.emit(Op::LoadInt(1), 1), 0);
        assert_eq!(b.emit(Op::LoadInt(2), 1), 1);
        assert_eq!(b.emit(Op::Add, 1), 2);
    }

    #[test]
    fn emit_records_lines_parallel_to_ops() {
        let mut b = ChunkBuilder::new();
        b.emit(Op::LoadInt(1), 10);
        b.emit(Op::LoadInt(2), 20);
        b.emit(Op::Add, 30);
        let c = b.build();
        assert_eq!(c.ops.len(), c.lines.len());
        assert_eq!(c.lines, vec![10, 20, 30]);
    }

    #[test]
    fn current_pos_matches_op_count() {
        let mut b = ChunkBuilder::new();
        assert_eq!(b.current_pos(), 0);
        b.emit(Op::Nop, 1);
        assert_eq!(b.current_pos(), 1);
        b.emit(Op::Nop, 1);
        assert_eq!(b.current_pos(), 2);
    }

    // ─── add_name interning / dedup ───────────────────────────────────

    #[test]
    fn add_name_dedupes_same_name_to_same_index() {
        let mut b = ChunkBuilder::new();
        let a = b.add_name("foo");
        let bb = b.add_name("bar");
        let a2 = b.add_name("foo");
        assert_eq!(a, a2, "same name → same index");
        assert_ne!(a, bb);
        // Only 2 unique names in the pool.
        assert_eq!(b.build().names.len(), 2);
    }

    #[test]
    fn add_name_distinct_names_get_distinct_indices() {
        let mut b = ChunkBuilder::new();
        let mut seen = std::collections::HashSet::new();
        for s in ["a", "b", "c", "d", "e"] {
            assert!(seen.insert(b.add_name(s)));
        }
    }

    // ─── patch_jump ────────────────────────────────────────────────────

    #[test]
    fn patch_jump_updates_unconditional_jump() {
        let mut b = ChunkBuilder::new();
        let idx = b.emit(Op::Jump(0), 1); // placeholder target
        b.patch_jump(idx, 42);
        let c = b.build();
        assert_eq!(c.ops[idx], Op::Jump(42));
    }

    #[test]
    fn patch_jump_updates_all_conditional_variants() {
        for op in [
            Op::JumpIfTrue(0),
            Op::JumpIfFalse(0),
            Op::JumpIfTrueKeep(0),
            Op::JumpIfFalseKeep(0),
        ] {
            let mut b = ChunkBuilder::new();
            let idx = b.emit(op.clone(), 1);
            b.patch_jump(idx, 100);
            let c = b.build();
            match c.ops[idx] {
                Op::JumpIfTrue(100)
                | Op::JumpIfFalse(100)
                | Op::JumpIfTrueKeep(100)
                | Op::JumpIfFalseKeep(100) => {}
                ref other => panic!("patch failed for {op:?}, got {other:?}"),
            }
        }
    }

    #[test]
    #[should_panic(expected = "patch_jump on non-jump op")]
    fn patch_jump_panics_on_non_jump_op() {
        let mut b = ChunkBuilder::new();
        let idx = b.emit(Op::Nop, 1);
        b.patch_jump(idx, 0);
    }

    // ─── add_block_range ──────────────────────────────────────────────

    #[test]
    fn add_block_range_returns_sequential_indices_and_stores_pairs() {
        let mut b = ChunkBuilder::new();
        let i0 = b.add_block_range(0, 5);
        let i1 = b.add_block_range(10, 20);
        assert_eq!((i0, i1), (0, 1));
        let c = b.build();
        assert_eq!(c.block_ranges, vec![(0, 5), (10, 20)]);
    }

    // ─── find_sub ─────────────────────────────────────────────────────

    #[test]
    fn find_sub_returns_none_for_unknown_name_index() {
        // Empty sub_entries → always None regardless of index.
        let chunk = ChunkBuilder::new().build();
        assert!(chunk.find_sub(0).is_none());
        assert!(chunk.find_sub(99).is_none());
    }

    // ─── op_hash determinism + cross-content variance ─────────────────

    #[test]
    fn op_hash_is_deterministic_for_same_input() {
        let make = || {
            let mut b = ChunkBuilder::new();
            b.emit(Op::LoadInt(1), 1);
            b.emit(Op::LoadInt(2), 1);
            b.emit(Op::Add, 1);
            b.build()
        };
        assert_eq!(make().op_hash, make().op_hash);
    }

    #[test]
    fn op_hash_differs_when_constants_differ() {
        // Same ops, different constant pool → different hash.
        let a = {
            let mut b = ChunkBuilder::new();
            b.add_constant(Value::Int(1));
            b.emit(Op::Nop, 1);
            b.build()
        };
        let b = {
            let mut b = ChunkBuilder::new();
            b.add_constant(Value::Int(2));
            b.emit(Op::Nop, 1);
            b.build()
        };
        assert_ne!(
            a.op_hash, b.op_hash,
            "constants pool must contribute to hash"
        );
    }

    #[test]
    fn op_hash_differs_when_ops_differ() {
        let a = {
            let mut b = ChunkBuilder::new();
            b.emit(Op::Add, 1);
            b.build()
        };
        let b = {
            let mut b = ChunkBuilder::new();
            b.emit(Op::Sub, 1);
            b.build()
        };
        assert_ne!(a.op_hash, b.op_hash);
    }

    // ─── round-trip Chunk via serde JSON ──────────────────────────────

    #[test]
    fn chunk_serde_json_roundtrip() {
        // Chunk has Serialize/Deserialize; verify the full container survives.
        let mut b = ChunkBuilder::new();
        b.add_name("x");
        b.add_constant(Value::Int(42));
        b.emit(Op::LoadInt(42), 1);
        b.set_source("test.fuse");
        let chunk = b.build();
        let s = serde_json::to_string(&chunk).expect("serialize");
        let back: Chunk = serde_json::from_str(&s).expect("deserialize");
        assert_eq!(back.ops, chunk.ops);
        assert_eq!(back.names, chunk.names);
        assert_eq!(back.lines, chunk.lines);
        assert_eq!(back.source, chunk.source);
        // op_hash is not on the wire, so deserializing recomputes it.
        assert_eq!(
            back.op_hash, chunk.op_hash,
            "op_hash recomputed on deserialize"
        );
        assert_ne!(back.op_hash, 0);
    }

    // ─── disassemble() — shared frontend `--disasm` listing ───────────

    #[test]
    fn disassemble_empty_chunk_is_empty() {
        // Default chunk has empty source/names/ops/sub_entries/sub_chunks —
        // nothing to list, so no lines at all.
        assert_eq!(Chunk::default().disassemble(), "");
    }

    #[test]
    fn disassemble_emits_source_only_when_present() {
        let mut c = Chunk::default();
        assert!(!c.disassemble().contains("; source:"));
        c.source = "a.fuse".to_string();
        assert_eq!(c.disassemble(), "; source: a.fuse\n");
    }

    #[test]
    fn disassemble_names_and_ops_numbered() {
        let mut b = ChunkBuilder::new();
        b.add_name("foo");
        b.emit(Op::Nop, 1);
        b.emit(Op::Nop, 2);
        let listing = b.build().disassemble();
        assert!(listing.contains("; name[0] = foo"));
        // 4-digit op index, right-aligned line, Op Debug.
        assert!(listing.contains("0000     1     Nop"), "{listing}");
        assert!(listing.contains("0001     2     Nop"), "{listing}");
    }

    #[test]
    fn disassemble_sub_entry_unknown_index_shows_question_mark() {
        // Out-of-bounds name index must not panic — renders as "?".
        let mut c = Chunk::default();
        c.sub_entries = vec![(99u16, 17usize)];
        assert!(c.disassemble().contains(";   ? @ 17"));
    }

    #[test]
    fn disassemble_recurses_sub_chunks_with_compounding_indent() {
        let mut deepest = Chunk::default();
        deepest.source = "deep.fuse".to_string();
        let mut middle = Chunk::default();
        middle.sub_chunks = vec![deepest];
        let mut outer = Chunk::default();
        outer.sub_chunks = vec![middle];
        let listing = outer.disassemble();
        assert!(listing.contains("; --- sub_chunk[0] ---"));
        // Two levels deep → 4-space indent on the inner source line.
        assert!(
            listing.contains("    ; source: deep.fuse"),
            "two-level nesting should indent 4 spaces:\n{listing}"
        );
    }

    #[test]
    fn disassemble_op_line_defaults_to_zero_when_lines_short() {
        let mut c = Chunk::default();
        c.ops = vec![Op::Nop, Op::Nop];
        c.lines = vec![5]; // one line entry for two ops
        let listing = c.disassemble();
        assert!(listing.contains("0000     5     Nop"));
        assert!(listing.contains("0001     0     Nop"), "missing line → 0");
    }
}
