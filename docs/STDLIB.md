# The embedded standard library

LIR ships a zero-wrapper standard library: the modules are plain LIR source
embedded in the compiler executable (`src/bootstrap/stdlib.zig`) and inlined at
compile time. There is nothing to install, no runtime to link, and no version
skew between compiler and library.

```lir
import algo
import collections
import fmt
import str

fn main() -> i64 {
    println(str_trim("  lir  "))       // "lir"  — modules are not namespaced
    let ring = rb_new(8)                // ring buffer from `collections`
    rb_push(ring, 1)
    printInt(gcd_i64(12, 18))           // 6    — from `algo`
    println("")
    println(hex_encode("hi"))           // 6869 — from `fmt`
    rb_free(ring)                       // explicit, no GC
    return 0
}
```

**Rules that follow from that design:**

* `import <name>` must be the first statement of the file, one module per line.
* Members are **not** namespaced: `import str` gives you `str_trim`, not
  `str.trim`. Name collisions with your own functions are reported by `sema`.
* Every function is ordinary LIR — you can read the source with
  `lir ast`/`--emit-ir`, and step it in `--backend=vm`.
* Allocating helpers return raw pointers and require explicit `@free`/
  `@*_free`. Nothing is garbage collected.
* A module must be imported to be available; importing an unknown name fails at
  compile time with `LIR-E4004` and a suggestion.

The compiler rejects an unknown module at compile time rather than silently
emitting a stub — see `lir explain errors`.

## Modules

| Module | Purpose |
|---|---|
| `core` | integer helpers, checked/saturating arithmetic, conversions, raw syscalls, terminal controls |
| `csv` | streaming CSV reader, strict quoting/validation, row/field counts, amortized-growth writer |
| `io` | stderr output and file read/write/append/existence/size |
| `os` | arguments, environment variables, sleep and monotonic time |
| `sys` | process/user IDs, unlink and directory creation |
| `net` | IPv4 packing, byte order, TCP socket/bind/listen/accept/connect/send/receive/close |
| `crypto` | CSPRNG, random tokens/bytes, constant-time compare/select, secure zero |
| `json` | JSON string quoting and simple string/integer key-value emission; no full parser |
| `jsonl` | bounded JSON Lines record framing with CRLF/final-line support and fail-closed status codes |
| `math` | constants, floating-point/trigonometric helpers, vector math and integer algorithms |
| `testing` | assertions and elapsed-time helpers for tests |
| `str` | byte-oriented string search, trim, case conversion, replacement, padding and matching |
| `algo` | integer arithmetic and `i64` array sort/search/reduction helpers |
| `collections` | ring buffer/queue, bitset, min-heap, deque and stack |
| `hash` | FNV-1a, CRC32/CRC32C, Adler32 and Murmur3 |
| `fmt` | hex/base64 encode/decode, integer bases and byte-size formatting |
| `time` | clocks, duration differences, sleep and calendar/duration formatting |
| `http` | status text, basic response construction and request method/path extraction |
| `path` | lexical path inspection, extension changes, joining and O(n) normalization |
| `url` | percent/form encoding, URL parsing/building, origin and query helpers |
| `uuid` | UUID validation, normalization, byte conversion, comparison and CSPRNG v4 generation |

## Function index


### `core` (18 functions)

`min_i64`, `max_i64`, `clamp_i64`, `abs_i64`, `checked_add`, `checked_sub`, `checked_mul`, `saturating_add`, `saturating_sub`, `signum`, `itoa`, `utoa`, `syscall_write`, `syscall_read`, `syscall_exit`, `term_size`, `set_raw_mode`, `read_key`

### `io` (7 functions)

`eprint`, `eprintln`, `append_file`, `file_exists`, `file_size`, `read_file`, `write_file`

### `os` (5 functions)

`argc`, `argv`, `getenv`, `sleep_ms`, `now_ns`

### `sys` (5 functions)

`getpid`, `getppid`, `getuid`, `unlink_file`, `mkdir_dir`

### `net` (9 functions)

`htons`, `ipv4`, `tcp_socket`, `tcp_bind_listen`, `tcp_accept`, `tcp_connect`, `sock_send`, `sock_recv`, `sock_close`

### `crypto` (9 functions)

`random_u64`, `random_range`, `random_bytes`, `random_token_hex`, `secure_zero`, `const_time_eq`, `const_time_str_eq`, `constant_time_select`, `fnv1a_64`

### `json` (3 functions)

`json_quote`, `json_kv_str`, `json_kv_int`

### `math` (31 functions)

`pi`, `tau`, `e_const`, `abs_f`, `sqrt_f`, `sin_f`, `cos_f`, `floor_f`, `ceil_f`, `round_f`, `clamp_f`, `lerp`, `deg_to_rad`, `rad_to_deg`, `tan_f`, `hypot`, `smoothstep`, `vec2_dot`, `vec2_len_sq`, `vec2_dist_sq`, `is_prime_i64`, `next_prime_i64`, `log2_i64`, `log10_i64`, `factorial_i64`, `fibonacci_i64`, `pow_f`, `exp_f`, `ln_f`, `atan_f`, `atan2_f`

### `testing` (12 functions)

`now`, `timestampDiff`, `assert`, `assertEq`, `assertEqStr`, `assertEqFloat`, `assertRange`, `assert_true`, `assert_false`, `assert_eq_i64`, `assert_ne_i64`, `assert_eq_str`

### `str` (22 functions)

`str_starts_with`, `str_ends_with`, `str_index_of`, `str_contains`, `str_trim`, `str_to_upper`, `str_to_lower`, `str_repeat`, `str_count`, `str_replace`, `str_reverse`, `str_pad_left`, `str_pad_right`, `str_is_numeric`, `str_is_alpha`, `str_is_alphanumeric`, `str_levenshtein`, `str_glob_match`, `str_trim_left`, `str_trim_right`, `str_capitalize`, `str_join`

### `algo` (21 functions)

`gcd_i64`, `lcm_i64`, `pow_i64`, `sort_array_i64`, `sort_i64`, `bsearch_array_i64`, `binary_search_i64`, `reverse_array_i64`, `sum_array_i64`, `quick_sort_range`, `quick_sort_i64`, `lower_bound_i64`, `upper_bound_i64`, `min_element_i64`, `max_element_i64`, `shuffle_array_i64`, `dedup_sorted_i64`, `is_sorted_i64`, `count_occurrences_i64`, `find_index_i64`, `fill_array_i64`

### `collections` (54 functions)

`rb_new`, `rb_cap`, `rb_len`, `rb_is_empty`, `rb_is_full`, `rb_push`, `rb_pop`, `rb_peek`, `rb_free`, `bitset_new`, `bitset_set`, `bitset_clear`, `bitset_test`, `bitset_toggle`, `bitset_count`, `bitset_any`, `bitset_none`, `bitset_all`, `bitset_union`, `bitset_intersect`, `bitset_free`, `heap_new`, `heap_len`, `heap_push`, `heap_pop`, `heap_peek`, `heap_free`, `deque_new`, `deque_len`, `deque_push_back`, `deque_push_front`, `deque_pop_front`, `deque_pop_back`, `deque_peek_front`, `deque_peek_back`, `deque_free`, `stack_new`, `stack_len`, `stack_cap`, `stack_is_empty`, `stack_is_full`, `stack_push`, `stack_pop`, `stack_peek`, `stack_free`, `queue_new`, `queue_cap`, `queue_len`, `queue_is_empty`, `queue_is_full`, `queue_push`, `queue_pop`, `queue_peek`, `queue_free`

### `hash` (7 functions)

`fnv1a_64`, `fnv1a_buf`, `crc32`, `crc32_buf`, `crc32c`, `adler32`, `murmur3_32`

### `fmt` (10 functions)

`hex_encode`, `hex_nibble`, `hex_decode`, `base64_encode`, `b64_char_val`, `base64_decode`, `int_to_hex`, `hex_to_int`, `int_to_bin`, `format_bytes`

### `time` (9 functions)

`time_now_ns`, `time_now_ms`, `time_now_sec`, `time_diff_ms`, `time_diff_us`, `time_sleep_ms`, `is_leap_year`, `days_in_month`, `format_duration_ms`

### `http` (4 functions)

`http_status_text`, `http_build_response`, `http_parse_method`, `http_parse_path`

### `jsonl` (2 methods)

`JsonlReader.init`, `JsonlReader.next`; status constants: `JSONL_OK` (1), `JSONL_EOF` (0), `JSONL_INVALID` (-1), `JSONL_LINE_TOO_LONG` (-2). The reader returns slices of the source and does not parse JSON values.

### `csv` (14 functions/methods)

`CsvReader.init`, `CsvReader.next`, `CsvReader.skip_row`, `csv_valid_delimiter`, `csv_validate`, `csv_count_rows`, `csv_count_fields`, `CsvWriter.init`, `CsvWriter.push_field`, `CsvWriter.end_row`, `CsvWriter.finish`, `CsvWriter.reset`, `CsvWriter.free`, `csv_writer_reserve`

`CsvReader.status` is `CSV_FIELD` (1), `CSV_ROW_END` (2), `CSV_EOF` (0), `CSV_INVALID` (-1), or `CSV_NO_MEMORY` (-2). The delimiter is one nonzero ASCII byte other than quote, CR, or LF; quoted fields support doubled quotes and embedded newlines. Unquoted and unescaped quoted fields are zero-copy views into the source; doubled-quote fields are decoded into a new string. `CsvWriter` grows geometrically and must be released with `free()`.

### `path` (17 functions)

`path_is_separator`, `path_is_alpha`, `path_slice`, `path_drive_prefix`, `path_is_absolute`, `path_is_relative`, `path_has_trailing_separator`, `path_basename`, `path_dirname`, `path_extension`, `path_stem`, `path_has_extension`, `path_change_extension`, `path_normalize`, `path_join`, `path_remove_trailing_separator`, `path_common_prefix`

Path operations are lexical (no filesystem access or symlink resolution). Both slash styles are accepted; `path_normalize` emits `/`, collapses repeated separators and `.` segments, resolves possible `..` segments in one linear pass, and preserves leading `..` in relative paths.

### `url` (24 functions)

`url_slice`, `url_is_alpha`, `url_is_digit`, `url_is_unreserved`, `url_hex_value`, `url_is_percent_encoded`, `url_encode_impl`, `url_decode_impl`, `url_percent_encode`, `url_percent_decode`, `url_form_encode`, `url_form_decode`, `url_path_encode`, `url_parse`, `url_is_absolute`, `url_build`, `url_origin`, `url_strip_fragment`, `url_strip_query`, `url_query_has`, `url_query_get`, `url_query_count`, `url_query_pair`, `url_query_append`

Encoding is byte-oriented: non-unreserved bytes (including each byte of UTF-8 text) are percent-encoded. Percent decoding rejects malformed `%HH` sequences; form decoding maps `+` to space and returns the input view without allocation when no decoding is needed. `url_parse` returns `UrlParts` whose component strings are zero-copy views into the input; it checks percent escapes and scheme grammar, not every RFC-specific authority rule. Query helpers accept an optional leading `?`.

### `uuid` (15 functions)

`uuid_hex_value`, `uuid_hex_char`, `uuid_parse_bytes`, `uuid_format_bytes`, `uuid_is_valid`, `uuid_normalize`, `uuid_compact`, `uuid_to_bytes`, `uuid_from_bytes`, `uuid_version`, `uuid_variant`, `uuid_is_nil`, `uuid_compare`, `uuid_generate_v4`, `uuid_is_version`

UUID parsing accepts canonical 36-character or compact 32-character hex forms. `uuid_generate_v4` uses the compiler CSPRNG and sets RFC version/variant bits. `uuid_to_bytes`/`uuid_from_bytes` use 16-byte binary strings. `uuid_compare` returns -1/0/1 for valid values and 2 for invalid input.

## Conventions

* Names carry their type when overloading is needed: `min_i64`, `sqrt_f`.
* Heap-backed mutable structures have explicit release operations (`rb_free`,
  `bitset_free`, `heap_free`, `deque_free`, `stack_free`, `queue_free`, and
  `CsvWriter.free`). Release them when finished; LIR does not garbage-collect raw buffers.
* Check each API's failure convention: CSV reports `status` and count helpers use
  `-1` for invalid input; URL decoders return `""` on malformed escapes; UUID
  comparison returns `2` for invalid input. These sentinel APIs are not a
  substitute for `Option`/`Result` when those types fit the surrounding code.
* Bounds are checked at runtime where the compiler can prove a length: index past
  a heap array traps (exit 132) instead of reading adjacent memory.

## Writing new library code

Library code follows the same rules as user code: no `extern`, no `unsafe`, no
`asm`. It is compiled by `tests/ai_test.py`'s module-import and behavior tests,
so a module that stops compiling breaks CI. Keep larger modules as readable LIR files under
`src/bootstrap/stdlib/`, embed/register them in `src/bootstrap/stdlib.zig`, add
their names to `langref.zig`'s `import` note and module-name diagnostics, then
regenerate `docs/LANGUAGE_REFERENCE.md` and `docs/CHEATSHEET.md`.
