// A Parquet file in memory, for the fold archive (archive.cuh): what pyarrow, DuckDB and madaba read, written without
// Apache Arrow - the format's own pieces, and only those the archive uses.
//
//   - ONE ROW GROUP, ONE DATA PAGE (v1) A COLUMN. An archive is one fold: a few rows, a few MB a column at most.
//   - PLAIN values; definition and repetition levels in the RLE/bit-packing hybrid, as runs only (no bit-packed groups:
//     a reader takes either, and the runs of an archive's levels are long).
//   - OPTIONAL fields everywhere (as pyarrow writes a nullable field): a scalar, a LIST of OPTIONAL elements (the
//     three-level form parquet-format's LogicalTypes.md calls standard), and a struct of those (madaba's tensor cell).
//   - Each page through zstd when the system has libzstd (dlopen'd, never linked, as cpp/featurise/zstd.h reads it),
//     else UNCOMPRESSED - a reader takes either, the column chunk names its codec.
//   - The footer's FileMetaData in Thrift's compact protocol, with the schema's key/value metadata (pyarrow shows it as
//     schema.metadata). No ARROW:schema entry: a reader infers the Arrow types from the Parquet ones (string, binary,
//     int32, int64, float, list<element: ...>, struct).
#pragma once
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

namespace pqw {

// ---------------------------------------------------------------- Thrift's compact protocol (the subset the footer uses)
struct Thrift {
  enum : uint8_t { STOP = 0, I32 = 5, I64 = 6, BINARY = 8, LIST = 9, STRUCT = 12 };
  std::string b;
  std::vector<int16_t> last{ 0 };          // each open struct's last field id (fields are written as deltas from it)
  void byte(uint8_t v) { b.push_back((char)v); }
  void varint(uint64_t v) { while (v >= 0x80) { byte((uint8_t)(v | 0x80)); v >>= 7; } byte((uint8_t)v); }
  static uint64_t zigzag(int64_t v) { return ((uint64_t)v << 1) ^ (uint64_t)(v >> 63); }
  void field(int16_t id, uint8_t type) {
    const int delta = id - last.back();
    if (delta > 0 && delta <= 15) byte((uint8_t)(delta << 4 | type));
    else { byte(type); varint(zigzag(id)); }
    last.back() = id;
  }
  void i32(int16_t id, int32_t v) { field(id, I32); varint(zigzag(v)); }
  void i64(int16_t id, int64_t v) { field(id, I64); varint(zigzag(v)); }
  void str(int16_t id, const std::string& s) { field(id, BINARY); varint(s.size()); b += s; }
  void open(int16_t id) { field(id, STRUCT); last.push_back(0); }       // a struct field
  void close() { byte(STOP); last.pop_back(); }
  void list(int16_t id, uint8_t elem, size_t n) {
    field(id, LIST);
    if (n < 15) byte((uint8_t)(n << 4 | elem)); else { byte(0xF0 | elem); varint(n); }
  }
  void element() { last.push_back(0); }                                   // a struct element of a list...
  void elementEnd() { byte(STOP); last.pop_back(); }                      // ...and its end
  void i32Element(int32_t v) { varint(zigzag(v)); }
  void strElement(const std::string& s) { varint(s.size()); b += s; }
};

// ---------------------------------------------------------------- zstd, if the system has it
struct Zstd {
  size_t (*bound)(size_t) = nullptr;
  size_t (*compress)(void*, size_t, const void*, size_t, int) = nullptr;
  unsigned (*isError)(size_t) = nullptr;
  static const Zstd& get() {
    static const Zstd z = [] {
      Zstd z;
      void* lib = dlsym(RTLD_DEFAULT, "ZSTD_compress") ? RTLD_DEFAULT : nullptr;
      for (const char* name : { "libzstd.so.1", "libzstd.so", "libzstd.1.dylib", "libzstd.dylib" }) {
        if (lib) break;
        lib = dlopen(name, RTLD_NOW);
      }
      if (!lib) return z;
      z.bound = (size_t(*)(size_t))dlsym(lib, "ZSTD_compressBound");
      z.compress = (size_t(*)(void*, size_t, const void*, size_t, int))dlsym(lib, "ZSTD_compress");
      z.isError = (unsigned (*)(size_t))dlsym(lib, "ZSTD_isError");
      if (!z.bound || !z.compress || !z.isError) z = Zstd{};
      return z;
    }();
    return z;
  }
  bool ok() const { return compress != nullptr; }
};

// ---------------------------------------------------------------- the schema and its columns
enum Physical : int { INT32 = 1, INT64 = 2, FLOAT = 4, BYTE_ARRAY = 6 };
enum Converted : int { NONE = -1, UTF8 = 0, LIST = 3 };

// one leaf column: its levels and PLAIN values, as rows are added
struct Column {
  std::vector<std::string> path;   // path_in_schema
  Physical type;
  int maxRep, maxDef;
  std::vector<uint8_t> rep, def;
  std::string values;
  void level(int r, int d) { if (maxRep) rep.push_back((uint8_t)r); if (maxDef) def.push_back((uint8_t)d); }
  void plain(const void* p, size_t n) { values.append((const char*)p, n); }
  void bytes(const std::string& s) { uint32_t n = (uint32_t)s.size(); plain(&n, 4); values += s; }
};

// a node of the schema tree, flattened depth-first into the footer's SchemaElement list
struct Node {
  std::string name;
  int repetition;                  // 0 REQUIRED, 1 OPTIONAL, 2 REPEATED
  int type = -1;                   // a leaf's Physical, else -1
  int converted = NONE;
  std::vector<int> children;       // node indices
  int column = -1;                 // a leaf's column index
};

class File {
 public:
  File() { nodes_.push_back(Node{ "schema", 0 }); }

  // fields, at the top level or (parent >= 0) inside a struct; each returns the leaf column, or the struct's node
  int scalar(const std::string& name, Physical type, Converted conv = NONE, int parent = -1) {
    return leaf(attach(parent, Node{ name, 1, type, conv }), type, 0, depth(parent) + 1, path(parent, { name }));
  }
  // an OPTIONAL group (LIST) of a REPEATED group "list" of an OPTIONAL "element": pyarrow's list<element: T>
  int list(const std::string& name, Physical type, Converted conv = NONE, int parent = -1) {
    const int outer = attach(parent, Node{ name, 1, -1, LIST });
    const int mid = attach(outer, Node{ "list", 2 });
    return leaf(attach(mid, Node{ "element", 1, type, conv }), type, 1, depth(parent) + 3, path(parent, { name, "list", "element" }));
  }
  int group(const std::string& name, int parent = -1) { return attach(parent, Node{ name, 1 }); }

  Column& column(int c) { return columns_[c]; }
  // pyarrow's schema.metadata
  void meta(const std::string& key, const std::string& value) { kv_.push_back({ key, value }); }
  void rows(int64_t n) { rows_ = n; }

  // the file's bytes
  std::string bytes(const std::string& createdBy, int level = 3) const {
    const Zstd& z = Zstd::get();
    std::string out = "PAR1";
    struct Chunk { int64_t offset, raw, packed, values; };
    std::vector<Chunk> chunks;
    for (const Column& c : columns_) {
      std::string body;
      auto levels = [&](const std::vector<uint8_t>& lv, int maxLevel) {
        int width = 0; while ((1 << width) <= maxLevel) ++width;
        std::string runs;
        Thrift v;      // (its varint)
        for (size_t i = 0; i < lv.size();) {
          size_t j = i; while (j < lv.size() && lv[j] == lv[i]) ++j;
          v.b.clear(); v.varint((uint64_t)(j - i) << 1); runs += v.b;
          for (int k = 0; k < (width + 7) / 8; ++k) runs.push_back(k ? 0 : (char)lv[i]);
          i = j;
        }
        uint32_t n = (uint32_t)runs.size();
        body.append((const char*)&n, 4); body += runs;
      };
      const size_t entries = c.maxDef ? c.def.size() : c.maxRep ? c.rep.size() : 0;
      if (c.maxRep) levels(c.rep, c.maxRep);
      if (c.maxDef) levels(c.def, c.maxDef);
      body += c.values;
      std::string packed = body;
      if (z.ok()) {
        packed.resize(z.bound(body.size()));
        size_t n = z.compress(&packed[0], packed.size(), body.data(), body.size(), level);
        if (z.isError(n)) throw std::runtime_error("zstd could not compress a column");
        packed.resize(n);
      }
      Thrift h;      // PageHeader
      h.i32(1, 0);                                   // type DATA_PAGE
      h.i32(2, (int32_t)body.size());                // uncompressed_page_size
      h.i32(3, (int32_t)packed.size());              // compressed_page_size
      h.open(5);                                     // data_page_header
      h.i32(1, (int32_t)entries);                    //   num_values (level entries, nulls included)
      h.i32(2, 0);                                   //   encoding PLAIN
      h.i32(3, 3);                                   //   definition_level_encoding RLE
      h.i32(4, 3);                                   //   repetition_level_encoding RLE
      h.close();
      h.byte(Thrift::STOP);
      if (body.size() > 0x7fffffff || packed.size() > 0x7fffffff) throw std::runtime_error("a column past a page's 2 GB");
      chunks.push_back({ (int64_t)out.size(), (int64_t)(h.b.size() + body.size()), (int64_t)(h.b.size() + packed.size()),
                         (int64_t)entries });
      out += h.b; out += packed;
    }
    Thrift f;        // FileMetaData
    f.i32(1, 1);                                     // version
    f.list(2, Thrift::STRUCT, nodes_.size());        // schema, depth-first
    std::vector<int> order; flatten(0, order);
    for (int i : order) {
      const Node& n = nodes_[i];
      f.element();
      if (n.type >= 0) f.i32(1, n.type);
      if (i) f.i32(3, n.repetition);
      f.str(4, n.name);
      if (n.type < 0) f.i32(5, (int32_t)n.children.size());
      if (n.converted >= 0) f.i32(6, n.converted);
      f.elementEnd();
    }
    f.i64(3, rows_);                                 // num_rows
    f.list(4, Thrift::STRUCT, 1);                    // row_groups: one
    f.element();
    int64_t raw = 0;
    f.list(1, Thrift::STRUCT, columns_.size());      //   columns
    for (size_t k = 0; k < columns_.size(); ++k) {
      const Column& c = columns_[k]; const Chunk& ch = chunks[k];
      raw += ch.raw;
      f.element();
      f.i64(2, ch.offset);                           //     file_offset
      f.open(3);                                     //     meta_data
      f.i32(1, c.type);
      f.list(2, Thrift::I32, 2); f.i32Element(0); f.i32Element(3);     // encodings PLAIN, RLE
      f.list(3, Thrift::BINARY, c.path.size()); for (auto& p : c.path) f.strElement(p);
      f.i32(4, z.ok() ? 6 : 0);                      //       codec ZSTD | UNCOMPRESSED
      f.i64(5, ch.values);                           //       num_values
      f.i64(6, ch.raw);                              //       total_uncompressed_size
      f.i64(7, ch.packed);                           //       total_compressed_size
      f.i64(9, ch.offset);                           //       data_page_offset
      f.close();
      f.elementEnd();
    }
    f.i64(2, raw);                                   //   total_byte_size
    f.i64(3, rows_);                                 //   num_rows
    f.elementEnd();
    if (!kv_.empty()) {
      f.list(5, Thrift::STRUCT, kv_.size());         // key_value_metadata
      for (auto& [k, v] : kv_) { f.element(); f.str(1, k); f.str(2, v); f.elementEnd(); }
    }
    f.str(6, createdBy);
    f.byte(Thrift::STOP);
    out += f.b;
    uint32_t n = (uint32_t)f.b.size();
    out.append((const char*)&n, 4);
    out += "PAR1";
    return out;
  }

 private:
  std::vector<Node> nodes_;
  std::vector<Column> columns_;
  std::vector<std::pair<std::string, std::string>> kv_;
  int64_t rows_ = 0;
  std::vector<int> depthOf_{ 0 };    // OPTIONAL/REPEATED ancestors of each node, itself included (its max definition level)

  int attach(int parent, Node n) {
    const int p = parent < 0 ? 0 : parent;
    nodes_.push_back(std::move(n));
    const int i = (int)nodes_.size() - 1;
    nodes_[p].children.push_back(i);
    depthOf_.push_back(depthOf_[p] + (nodes_[i].repetition > 0 ? 1 : 0));
    return i;
  }
  int depth(int parent) const { return parent < 0 ? 0 : depthOf_[parent]; }
  std::vector<std::string> path(int parent, std::vector<std::string> tail) const {
    std::vector<std::string> p;
    for (int i = parent; i > 0; i = parentOf(i)) p.insert(p.begin(), nodes_[i].name);
    p.insert(p.end(), tail.begin(), tail.end());
    return p;
  }
  int parentOf(int i) const {
    for (size_t p = 0; p < nodes_.size(); ++p)
      for (int c : nodes_[p].children) if (c == i) return (int)p;
    return 0;
  }
  int leaf(int node, Physical type, int maxRep, int maxDef, std::vector<std::string> p) {
    columns_.push_back(Column{ std::move(p), type, maxRep, maxDef });
    nodes_[node].column = (int)columns_.size() - 1;
    return nodes_[node].column;
  }
  void flatten(int i, std::vector<int>& order) const {
    order.push_back(i);
    for (int c : nodes_[i].children) flatten(c, order);
  }
};

// ---------------------------------------------------------------- rows: a value, a null, a list (at definition base d0)
// A scalar's levels: present at its column's maxDef, null at `nullAt` (0 at the top; a struct field's parent present: 1).
inline void putNull(Column& c, int nullAt = 0) { c.level(0, nullAt); }
inline void putString(Column& c, const std::string& s) { c.level(0, c.maxDef); c.bytes(s); }
inline void putI32(Column& c, int32_t v) { c.level(0, c.maxDef); c.plain(&v, 4); }
inline void putI64(Column& c, int64_t v) { c.level(0, c.maxDef); c.plain(&v, 8); }
// A list column: null at `nullAt`, empty one level deeper, each element at maxDef (elements are never null here).
template <class T> inline void putList(Column& c, const std::vector<T>& v, int nullAt = 0) {
  if (v.empty()) { c.level(0, nullAt + 1); return; }
  for (size_t i = 0; i < v.size(); ++i) {
    c.level(i ? 1 : 0, c.maxDef);
    if constexpr (std::is_same_v<T, std::string>) { c.bytes(v[i]); }
    else { c.plain(&v[i], sizeof(T)); }
  }
}

}  // namespace pqw
