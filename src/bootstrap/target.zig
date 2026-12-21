// ════════════════════════════════════════════════════════════════════════════
// TARGET — Cross-platform Target Triple, ABI, Format & Backend Descriptor
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const builtin = @import("builtin");

pub const Arch = enum(u8) {
    x86_64 = 0,
    aarch64 = 1,
    riscv64 = 2,
    wasm32 = 3,
    /// NVIDIA PTX (sm_90a): not a host ISA — `lir build` emits PTX text for
    /// `ptxas`/driver compilation elsewhere, it never executes here.
    nvptx = 4,

    pub fn name(self: Arch) []const u8 {
        return switch (self) {
            .x86_64 => "x86_64",
            .aarch64 => "aarch64",
            .riscv64 => "riscv64",
            .wasm32 => "wasm32",
            .nvptx => "nvptx",
        };
    }

    pub fn ptrSize(self: Arch) u8 {
        return switch (self) {
            .wasm32 => 4,
            .x86_64, .aarch64, .riscv64, .nvptx => 8,
        };
    }
};

pub const OS = enum(u8) {
    linux = 0,
    macos = 1,
    windows = 2,
    wasi = 3,
    freebsd = 4,
    /// No host OS: PTX is loaded by a GPU driver, not exec'd by a kernel.
    none = 5,

    pub fn name(self: OS) []const u8 {
        return switch (self) {
            .linux => "linux",
            .macos => "macos",
            .windows => "windows",
            .wasi => "wasi",
            .freebsd => "freebsd",
            .none => "none",
        };
    }
};

pub const BinaryFormat = enum(u8) {
    elf = 0,
    macho = 1,
    pe = 2,
    wasm = 3,
    ptx = 4,

    pub fn name(self: BinaryFormat) []const u8 {
        return switch (self) {
            .elf => "ELF",
            .macho => "Mach-O",
            .pe => "PE/COFF",
            .wasm => "WebAssembly",
            .ptx => "PTX",
        };
    }
};

pub const BackendKind = enum(u8) {
    auto = 0,
    native_elf = 1,
    native_wasm = 2,
    c = 3,
    vm = 4,
    nvptx = 5,

    pub fn parse(s: []const u8) ?BackendKind {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "native") or std.mem.eql(u8, s, "elf")) return .native_elf;
        if (std.mem.eql(u8, s, "wasm")) return .native_wasm;
        if (std.mem.eql(u8, s, "c") or std.mem.eql(u8, s, "c11")) return .c;
        if (std.mem.eql(u8, s, "vm") or std.mem.eql(u8, s, "interp")) return .vm;
        if (std.mem.eql(u8, s, "nvptx") or std.mem.eql(u8, s, "ptx")) return .nvptx;
        return null;
    }

    pub fn name(self: BackendKind) []const u8 {
        return switch (self) {
            .auto => "auto",
            .native_elf => "native-elf",
            .native_wasm => "native-wasm",
            .c => "c11",
            .vm => "ir-vm",
            .nvptx => "nvptx",
        };
    }
};

pub const Target = struct {
    arch: Arch,
    os: OS,

    pub fn host() Target {
        const arch: Arch = switch (builtin.cpu.arch) {
            .x86_64 => .x86_64,
            .aarch64 => .aarch64,
            .riscv64 => .riscv64,
            .wasm32 => .wasm32,
            else => .x86_64,
        };
        const os: OS = switch (builtin.os.tag) {
            .linux => .linux,
            .macos => .macos,
            .windows => .windows,
            .wasi => .wasi,
            .freebsd => .freebsd,
            else => .linux,
        };
        return .{ .arch = arch, .os = os };
    }

    pub fn isHost(self: Target) bool {
        const h = Target.host();
        return self.arch == h.arch and self.os == h.os;
    }

    /// Returns whether this architecture/OS pair is implemented by the bootstrap compiler.
    /// Keep this list aligned with Target.parse and the backend toolchain support matrix.
    pub fn isSupported(self: Target) bool {
        return switch (self.os) {
            .linux => self.arch == .x86_64 or self.arch == .aarch64 or self.arch == .riscv64,
            .macos => self.arch == .x86_64 or self.arch == .aarch64,
            .windows => self.arch == .x86_64 or self.arch == .aarch64,
            .wasi => self.arch == .wasm32,
            .freebsd => self.arch == .x86_64 or self.arch == .aarch64,
            .none => self.arch == .nvptx,
        };
    }

    /// The direct WebAssembly emitter only supports the wasm32-wasi ABI pair.
    pub fn isWasm32Wasi(self: Target) bool {
        return self.arch == .wasm32 and self.os == .wasi;
    }

    pub fn binaryFormat(self: Target) BinaryFormat {
        return switch (self.os) {
            .linux, .freebsd => .elf,
            .macos => .macho,
            .windows => .pe,
            .wasi => .wasm,
            .none => .ptx,
        };
    }

    pub fn exeSuffix(self: Target) []const u8 {
        if (self.arch == .nvptx) return ".ptx";
        return switch (self.os) {
            .windows => ".exe",
            .wasi => ".wasm",
            else => "",
        };
    }

    pub fn triple(self: Target, buf: *[64]u8) []const u8 {
        if (self.arch == .nvptx) return "nvptx-sm90a";
        return std.fmt.bufPrint(buf, "{s}-{s}", .{ self.arch.name(), self.os.name() }) catch "x86_64-linux";
    }

    pub fn zigTriple(self: Target) []const u8 {
        return switch (self.os) {
            .linux => switch (self.arch) {
                .x86_64 => "x86_64-linux-musl",
                .aarch64 => "aarch64-linux-musl",
                .riscv64 => "riscv64-linux-musl",
                .wasm32 => "wasm32-wasi",
                .nvptx => "nvptx64-unknown-none",
            },
            .macos => switch (self.arch) {
                .x86_64 => "x86_64-macos",
                .aarch64 => "aarch64-macos",
                else => "x86_64-macos",
            },
            .windows => switch (self.arch) {
                .x86_64 => "x86_64-windows-gnu",
                .aarch64 => "aarch64-windows-gnu",
                else => "x86_64-windows-gnu",
            },
            .wasi => "wasm32-wasi",
            .freebsd => switch (self.arch) {
                .x86_64 => "x86_64-freebsd",
                .aarch64 => "aarch64-freebsd",
                else => "x86_64-freebsd",
            },
            .none => "nvptx64-unknown-none",
        };
    }

    /// Resolve effective execution/codegen backend for this target.
    pub fn resolveBackend(self: Target, requested: BackendKind) BackendKind {
        if (requested != .auto) return requested;
        if (self.arch == .nvptx) return .nvptx;
        if (self.arch == .x86_64 and self.os == .linux) return .native_elf;
        if (self.isWasm32Wasi()) return .native_wasm;
        return .c;
    }

    pub fn parse(spec: []const u8) ?Target {
        if (std.mem.eql(u8, spec, "host") or std.mem.eql(u8, spec, "native")) return Target.host();
        if (std.mem.eql(u8, spec, "nvptx-sm90a") or std.mem.eql(u8, spec, "sm90a") or std.mem.eql(u8, spec, "nvptx") or std.mem.eql(u8, spec, "nvptx64") or std.mem.eql(u8, spec, "ptx")) {
            return .{ .arch = .nvptx, .os = .none };
        }
        if (std.mem.eql(u8, spec, "linux") or std.mem.eql(u8, spec, "x86_64-linux") or std.mem.eql(u8, spec, "x86_64-linux-gnu") or std.mem.eql(u8, spec, "x86_64-linux-musl")) {
            return .{ .arch = .x86_64, .os = .linux };
        }
        if (std.mem.eql(u8, spec, "aarch64-linux") or std.mem.eql(u8, spec, "arm64-linux") or std.mem.eql(u8, spec, "linux-arm64") or std.mem.eql(u8, spec, "aarch64-linux-gnu") or std.mem.eql(u8, spec, "aarch64-linux-musl")) {
            return .{ .arch = .aarch64, .os = .linux };
        }
        if (std.mem.eql(u8, spec, "riscv64-linux") or std.mem.eql(u8, spec, "riscv64-linux-gnu") or std.mem.eql(u8, spec, "riscv64-linux-musl")) {
            return .{ .arch = .riscv64, .os = .linux };
        }
        if (std.mem.eql(u8, spec, "macos") or std.mem.eql(u8, spec, "darwin") or std.mem.eql(u8, spec, "aarch64-macos") or std.mem.eql(u8, spec, "arm64-macos") or std.mem.eql(u8, spec, "aarch64-darwin") or std.mem.eql(u8, spec, "arm64-darwin")) {
            return .{ .arch = .aarch64, .os = .macos };
        }
        if (std.mem.eql(u8, spec, "x86_64-macos") or std.mem.eql(u8, spec, "x86_64-darwin")) {
            return .{ .arch = .x86_64, .os = .macos };
        }
        if (std.mem.eql(u8, spec, "windows") or std.mem.eql(u8, spec, "win64") or std.mem.eql(u8, spec, "x86_64-windows") or std.mem.eql(u8, spec, "x86_64-windows-gnu") or std.mem.eql(u8, spec, "x86_64-windows-msvc")) {
            return .{ .arch = .x86_64, .os = .windows };
        }
        if (std.mem.eql(u8, spec, "aarch64-windows") or std.mem.eql(u8, spec, "arm64-windows") or std.mem.eql(u8, spec, "aarch64-windows-gnu")) {
            return .{ .arch = .aarch64, .os = .windows };
        }
        if (std.mem.eql(u8, spec, "wasm") or std.mem.eql(u8, spec, "wasm32") or std.mem.eql(u8, spec, "wasi") or std.mem.eql(u8, spec, "wasm32-wasi")) {
            return .{ .arch = .wasm32, .os = .wasi };
        }
        if (std.mem.eql(u8, spec, "freebsd") or std.mem.eql(u8, spec, "x86_64-freebsd")) {
            return .{ .arch = .x86_64, .os = .freebsd };
        }
        if (std.mem.eql(u8, spec, "aarch64-freebsd") or std.mem.eql(u8, spec, "arm64-freebsd")) {
            return .{ .arch = .aarch64, .os = .freebsd };
        }
        // Generic `<arch>-<os>` and `<arch>-<os>-<abi>` forms, so that the
        // triples `lir targets` prints are accepted verbatim (a well-known GCC
        // form like x86_64-unknown-linux-gnu also resolves).
        if (parseGenericTriple(spec)) |t| return t;
        return null;
    }

    fn archFromWord(w: []const u8) ?Arch {
        if (std.mem.eql(u8, w, "x86_64") or std.mem.eql(u8, w, "x86-64") or std.mem.eql(u8, w, "amd64")) return .x86_64;
        if (std.mem.eql(u8, w, "aarch64") or std.mem.eql(u8, w, "arm64")) return .aarch64;
        if (std.mem.eql(u8, w, "riscv64")) return .riscv64;
        if (std.mem.eql(u8, w, "wasm32")) return .wasm32;
        if (std.mem.eql(u8, w, "nvptx") or std.mem.eql(u8, w, "nvptx64")) return .nvptx;
        return null;
    }

    fn osFromWord(w: []const u8) ?OS {
        if (std.mem.eql(u8, w, "linux")) return .linux;
        if (std.mem.eql(u8, w, "macos") or std.mem.eql(u8, w, "darwin") or std.mem.eql(u8, w, "osx")) return .macos;
        if (std.mem.eql(u8, w, "windows") or std.mem.eql(u8, w, "win32") or std.mem.eql(u8, w, "mingw")) return .windows;
        if (std.mem.eql(u8, w, "wasi")) return .wasi;
        if (std.mem.eql(u8, w, "freebsd")) return .freebsd;
        if (std.mem.eql(u8, w, "none")) return .none;
        return null;
    }

    /// Splits `<arch>-<os>[-<abi>]`, skipping an optional vendor component.
    fn parseGenericTriple(spec: []const u8) ?Target {
        var it = std.mem.splitScalar(u8, spec, '-');
        var words: [4][]const u8 = undefined;
        var n: usize = 0;
        while (it.next()) |w| {
            if (w.len == 0) return null;
            if (n == words.len) return null;
            words[n] = w;
            n += 1;
        }
        if (n < 2) return null;
        const arch = archFromWord(words[0]) orelse return null;
        // Try os at position 1, then 2 (vendor in between, e.g. unknown-linux).
        var os = osFromWord(words[1]);
        if (os == null and n >= 3) os = osFromWord(words[2]);
        return .{ .arch = arch, .os = os orelse return null };
    }

    pub const supported_list_text =
        \\Supported LIR Targets:
        \\  x86_64-linux       ELF64    default backend: native-elf (direct x86-64 machine code)
        \\  aarch64-linux      ELF64    default backend: c11 (cross/native via cc / zig cc)
        \\  riscv64-linux      ELF64    default backend: c11 (cross/native via cc / zig cc)
        \\  x86_64-macos       Mach-O   default backend: c11 (cross/native via cc / zig cc)
        \\  aarch64-macos      Mach-O   default backend: c11 (cross/native via cc / zig cc)
        \\  x86_64-windows     PE/COFF  default backend: c11 (cross/native via cc / zig cc)
        \\  aarch64-windows    PE/COFF  default backend: c11 (cross/native via cc / zig cc)
        \\  x86_64-freebsd     ELF64    default backend: c11 (cross/native via cc / zig cc)
        \\  aarch64-freebsd    ELF64    default backend: c11 (cross/native via cc / zig cc)
        \\  wasm32-wasi        WASM     default backend: native-wasm (direct .wasm emitter)
        \\  nvptx-sm90a        PTX      default backend: nvptx (PTX text for Hopper sm_90a; build-only)
        \\
        \\Portable execution backends (all host platforms):
        \\  --backend vm       In-process IR VM (runs any verified LIR program without external tools)
        \\  --backend c        Portable C11 backend (+ --emit-c for raw .c output)
        \\  --backend wasm     Direct WebAssembly WASI binary emitter (.wasm)
        \\  --backend native   Direct x86-64 Linux ELF64 backend
        \\  --backend nvptx    PTX emitter for --target=nvptx-sm90a (build-only, never executed here)
        \\
    ;
};
