// --out=<name>.parquet: the fold as ONE Parquet file, every sample's structure and confidences in it - the archive a fold
// campaign keeps (schema vfp.affinity_fold.v2, af3/README.md "The archive"), written by the fold itself rather than packed
// afterwards from its files. With --save-trunk, the trunk's single and pair beside it in madaba's microscaled int8-b32
// form, <name>.trunk.parquet (vfp.affinity_trunk.v1); without it, no trunk is kept.
//
// 🔴 THE WRITERS ARE THE SAME WRITERS. Every sample's mmCIF and summary JSON are written exactly as a --out=*.cif fold
// writes them, into a private folder beside the archive (.<name>.parts-XXXXXX), read back into the archive and the folder
// removed: what an archive holds is byte for byte what a fold's files hold, and no writer has a second form to drift.
// The arrays (pLDDT, PAE, coordinates) come from the sample's own vectors, not the JSON's two decimals.
//
// 🔴 ONE JOB'S STATE. A Job lives in one runInput (one fold of a batch, one served job) and is gone after it: nothing
// here outlives a fold, so a resident server's next job starts from nothing (CLAUDE.md, the resident-server trap).
#pragma once
#include "parquet.h"
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

namespace archive {

inline constexpr const char* SCHEMA = "vfp.affinity_fold.v2";
inline constexpr const char* TRUNK_SCHEMA = "vfp.affinity_trunk.v1";
inline constexpr double PAE_STEP = 0.25;        // madaba's (artifacts/design.py PAE_STEP): uint8 codes, 0-63.75 A
inline constexpr int TRUNK_BLOCK = 32;          // madaba's int8-b32 (quantize_trunk)

inline bool wanted(const std::string& out) { return out.size() > 8 && out.compare(out.size() - 8, 8, ".parquet") == 0; }
inline std::string stemOf(const std::string& out) { return wanted(out) ? out.substr(0, out.size() - 8) : out; }

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4): the binary's, for provenance
inline std::string sha256(const std::string& data) {
  static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
  uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
  std::string m = data;
  const uint64_t bits = (uint64_t)data.size() * 8;
  m.push_back((char)0x80);
  while (m.size() % 64 != 56) m.push_back(0);
  for (int i = 7; i >= 0; --i) m.push_back((char)(bits >> (8 * i)));
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (size_t off = 0; off < m.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t)(uint8_t)m[off + 4 * i] << 24 | (uint32_t)(uint8_t)m[off + 4 * i + 1] << 16 |
             (uint32_t)(uint8_t)m[off + 4 * i + 2] << 8 | (uint32_t)(uint8_t)m[off + 4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  char hex[65];
  for (int i = 0; i < 8; ++i) snprintf(hex + 8 * i, 9, "%08x", h[i]);
  return std::string(hex, 64);
}
inline std::string readAll(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("the archive cannot read " + path);
  std::ostringstream s; s << f.rdbuf();
  return s.str();
}
// this process's own binary, hashed once a process
inline const std::string& binarySha256() {
  static const std::string h = [] { try { return sha256(readAll("/proc/self/exe")); } catch (...) { return std::string(); } }();
  return h;
}

// ---------------------------------------------------------------- JSON text
inline std::string quote(const std::string& s) {
  std::string q = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { q += '\\'; q += c; }
    else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); q += b; }
    else q += c;
  }
  return q + "\"";
}
inline std::string number(double v) {      // the shortest decimal that reads back as v (as Python's repr writes it)
  if (!std::isfinite(v)) return "null";
  char b[40];
  for (int precision = 15; precision <= 17; ++precision) {
    snprintf(b, sizeof b, "%.*g", precision, v);
    if (strtod(b, nullptr) == v) break;
  }
  return b;
}

// ---------------------------------------------------------------- ipSAE
// Dunbrack 2025 (ipsae.py), as madaba.scoring.dunbrack_ipsae computes it from a binder-first expected-PAE matrix: the
// two roles are the binder's tokens and the target's (chains within a role are one side); each aligned token's d0 from
// its own count of partner tokens under the 10 A cutoff (clipped below at 27, d0 >= 1); a token without such a partner
// scores 0; each direction the maximum over its side. From the sample's own PAE, not two decimals of it.
inline std::pair<double, double> dunbrackIpsae(const std::vector<float>& pae, const std::vector<char>& binder, int n,
                                               double cutoff = 10.0) {
  double bt = 0, tb = 0;
  for (int i = 0; i < n; ++i) {
    int count = 0;
    for (int j = 0; j < n; ++j) count += binder[i] != binder[j] && pae[(size_t)i * n + j] < cutoff;
    const double d0 = std::max(1.24 * std::cbrt((double)std::max(count, 27) - 15) - 1.8, 1.0);
    double sum = 0;
    for (int j = 0; j < n; ++j) {
      const double p = pae[(size_t)i * n + j];
      if (binder[i] != binder[j] && p < cutoff) sum += 1.0 / (1.0 + (p / d0) * (p / d0));
    }
    const double row = sum / (1e-8 + count);
    if (binder[i]) bt = std::max(bt, row); else tb = std::max(tb, row);
  }
  return { bt, tb };
}

// ---------------------------------------------------------------- the trunk, quantized on the card
// madaba.artifacts.design.quantize_trunk, as ef2's --save-trunk computes it (ef2/src/ef2.cu): one float16 scale a block of
// 32 channels, fp16(max|x| / 127), int8 codes clip(rint(x / scale), -127, 127), an all-zero block's codes 0. 🔴 af3 builds
// with --use_fast_math, whose `/` is an approximate division: __fdiv_rn is IEEE's, so the codes are numpy's bit for bit.
__global__ void quantizeB32K(const float* x, size_t nBlocks, int8_t* codes, __half* scales, int* bad) {
  size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nBlocks) return;
  float v[32], m = 0.f; bool finite = true;
  for (int k = 0; k < 32; ++k) { v[k] = x[b * 32 + k]; finite = finite && isfinite(v[k]); m = fmaxf(m, fabsf(v[k])); }
  const __half h = __float2half_rn(__fdiv_rn(m, 127.f));
  const float w = __half2float(h);
  if (!finite || isinf(w)) atomicExch(bad, 1);
  scales[b] = h;
  for (int k = 0; k < 32; ++k) codes[b * 32 + k] = w > 0.f ? (int8_t)fminf(fmaxf(rintf(__fdiv_rn(v[k], w)), -127.f), 127.f) : (int8_t)0;
}
struct Quantized { std::vector<size_t> shape; std::string codes, scales; };     // int8 and float16 bytes
inline Quantized quantize(const float* dx, std::vector<size_t> shape) {
  size_t n = 1; for (size_t d : shape) n *= d;
  if (shape.back() % TRUNK_BLOCK) throw std::runtime_error("a trunk tensor's channels are not blocks of 32");
  const size_t nb = n / 32, chunk = (size_t)1 << 20;
  Quantized q{ shape, std::string(n, '\0'), std::string(nb * 2, '\0') };
  int8_t* dc = dallocT<int8_t>(std::min(nb, chunk) * 32); __half* ds = dallocT<__half>(std::min(nb, chunk)); int* bad = dallocT<int>(1);
  CK(cudaMemsetAsync(bad, 0, sizeof(int), STREAM));
  for (size_t b0 = 0; b0 < nb; b0 += chunk) {
    const size_t cnt = std::min(chunk, nb - b0);
    quantizeB32K<<<blocks(cnt), 256, 0, STREAM>>>(dx + b0 * 32, cnt, dc, ds, bad);
    CK(cudaMemcpyAsync(&q.codes[b0 * 32], dc, cnt * 32, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(&q.scales[b0 * 2], ds, cnt * 2, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));      // (the chunk buffers are reused)
  }
  int badHost = 0;
  CK(cudaMemcpyAsync(&badHost, bad, sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  for (void* p : { (void*)dc, (void*)ds, (void*)bad }) CK(cudaFree(p));
  if (badHost) throw std::runtime_error("--save-trunk: the trunk is not finite, or past float16's scale");
  return q;
}

// ---------------------------------------------------------------- one fold's archive
struct Options {
  std::string systemId, arm, binderChains, detail;    // --system-id, --arm, --binder-chains (A,B), --detail (a JSON object)
  bool trunk = false;                                 // --save-trunk
};

// the archive's flags, on the command line or a served job's: 1 taken, 0 not one of them, -1 refused (said why)
inline int archiveFlag(const std::string& f, Options& o) {
  auto value = [&](const char* name) { return f.compare(0, strlen(name), name) == 0 ? f.c_str() + strlen(name) : nullptr; };
  if (f == "--save-trunk") { o.trunk = true; return 1; }
  if (const char* v = value("--binder-chains=")) { o.binderChains = v; return 1; }
  if (const char* v = value("--system-id=")) { o.systemId = v; return 1; }
  if (const char* v = value("--arm=")) { o.arm = v; return 1; }
  if (const char* v = value("--detail=")) {
    try {
      if (!lf::parseJson(v).isObject()) throw std::runtime_error("not an object");
    } catch (const std::exception& e) {
      fprintf(stderr, "--detail: a JSON object, the archive's evaluation_detail keys (%s)\n", e.what());
      return -1;
    }
    o.detail = v;
    return 1;
  }
  return 0;
}

class Job {
 public:
  // `path` the archive (--out); `protocol` the fold's settings as a JSON object; `model` its family (the arm's default)
  Job(const std::string& path, Options o, const std::string& model, std::string protocol)
      : path_(path), opt_(std::move(o)), model_(model), protocol_(std::move(protocol)) {
    const size_t slash = path_.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : slash == 0 ? "/" : path_.substr(0, slash);
    const std::string base = slash == std::string::npos ? path_ : path_.substr(slash + 1);
    std::string tmpl = dir + "/." + base + ".parts-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
    if (!mkdtemp(buf.data())) throw std::runtime_error("cannot make " + tmpl + " beside the archive: " + strerror(errno));
    work_ = buf.data();
    if (opt_.systemId.empty()) {       // the archive's own name: --out=<system>.parquet
      opt_.systemId = stemOf(base);
    }
    if (opt_.arm.empty()) opt_.arm = model_;
  }
  ~Job() { removeWork(); }
  Job(const Job&) = delete;
  Job& operator=(const Job&) = delete;

  // where the fold's own writers put their files (the structure path a --out=*.cif fold would be given)
  std::string foldOut() const { return work_ + "/fold.cif"; }

  // the token axis, once the input is loaded: chains, residues, each token's representative atom, the binder's tokens
  void prepare(const std::vector<uint64_t>& seeds) {
    seeds_ = seeds;
    n_ = (int)M.meta("batch.tokens"); dense_ = (int)M.meta("batch.dense");
    const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
    const int* res = M.i("batch.residueIndex");
    const float* mask = M.f("batch.predDenseAtomMask");
    const int* names = M.i(M.has("batch.displayAtomNameChars") ? "batch.displayAtomNameChars" : "batch.refAtomNameChars");
    auto chainId = [](int a) {       // (writeConfidences' own: 1 -> A, 27 -> AA)
      std::string id; for (a = a - 1; ; a = a / 26 - 1) { id.insert(id.begin(), (char)('A' + a % 26)); if (a < 26) break; }
      return id;
    };
    tokenChain_.clear(); tokenResidue_.clear(); tokenAtom_.clear(); rep_.assign(n_, -1);
    std::vector<std::string> chains;
    for (int t = 0; t < n_; ++t) {
      tokenChain_.push_back(chainId(asym[t]));
      tokenResidue_.push_back(res[t]);
      if (std::find(chains.begin(), chains.end(), tokenChain_.back()) == chains.end()) chains.push_back(tokenChain_.back());
      // the token's representative atom: its only atom, else CA, else C1' (a nucleotide's)
      std::vector<std::pair<long, std::string>> live;
      for (int a = 0; a < dense_; ++a) {
        const size_t s = (size_t)t * dense_ + a;
        if (!mask[s]) continue;
        std::string nm;
        for (int k = 0; k < 4; ++k) { int c = names[s * 4 + k]; if (c > 0) nm += (char)(c + 32); }
        live.push_back({ (long)s, nm });
      }
      std::string name;
      if (live.size() == 1) { rep_[t] = live[0].first; name = live[0].second; }
      else for (const char* want : { "CA", "C1'" }) {
        auto it = std::find_if(live.begin(), live.end(), [&](auto& l) { return l.second == want; });
        if (it != live.end()) { rep_[t] = it->first; name = it->second; break; }
      }
      tokenAtom_.push_back(name);
    }
    allRep_ = std::all_of(rep_.begin(), rep_.end(), [](long r) { return r >= 0; });
    // the binder: --binder-chains, else the first chain (a binder-first job's), when there are two chains or more
    binderChains_.clear(); targetChains_.clear();
    if (!opt_.binderChains.empty()) {
      std::istringstream in(opt_.binderChains); std::string c;
      while (std::getline(in, c, ',')) if (!c.empty()) {
        if (std::find(chains.begin(), chains.end(), c) == chains.end())
          throw std::runtime_error("--binder-chains: the fold has no chain " + c);
        binderChains_.push_back(c);
      }
    } else if (chains.size() > 1) binderChains_.push_back(chains[0]);
    for (auto& c : chains) if (std::find(binderChains_.begin(), binderChains_.end(), c) == binderChains_.end()) targetChains_.push_back(c);
    if (!binderChains_.empty() && targetChains_.empty()) throw std::runtime_error("--binder-chains: every chain is the binder's");
    binder_.assign(n_, 0); binderTokens_.clear(); targetTokens_.clear();
    for (int t = 0; t < n_; ++t) {
      binder_[t] = std::find(binderChains_.begin(), binderChains_.end(), tokenChain_[t]) != binderChains_.end();
      (binder_[t] ? binderTokens_ : targetTokens_).push_back(t);
    }
  }

  // a sample, as its structure and summary were just written (from the sample's host thread: several at once)
  void sample(uint64_t seed, int k, const std::string& cifPath, const std::vector<size_t>& order,
              const std::vector<float>& plddt, const std::vector<float>& pae, const std::vector<float>& x) {
    if (pae.size() != (size_t)n_ * n_) throw std::runtime_error("the archive's PAE is not tokens x tokens");
    Sample s{ seed, k };
    s.structure = readAll(cifPath);
    std::string summary = readAll(cifPath.substr(0, cifPath.size() - 4) + "_summary_confidences.json");
    for (size_t slot : order) s.atomPlddt.push_back(plddt[slot] / 100.f);
    if (allRep_) {
      const std::vector<float> w = writtenCoordinates(x);      // (the coordinates the mmCIF holds)
      s.xyz.resize((size_t)n_ * 12);
      for (int t = 0; t < n_; ++t) {
        s.tokenPlddt.push_back(plddt[rep_[t]] / 100.f);
        memcpy(&s.xyz[(size_t)t * 12], &w[(size_t)rep_[t] * 3], 12);
      }
    }
    s.pae.resize((size_t)n_ * n_);
    for (size_t i = 0; i < s.pae.size(); ++i) {
      if (!std::isfinite(pae[i]) || pae[i] < 0) throw std::runtime_error("the sample's PAE is not finite");
      s.pae[i] = (char)(uint8_t)std::min(255.0, std::nearbyint(pae[i] / PAE_STEP));
    }
    // the metrics: the summary's (as a --out=*.cif fold writes it), its mean pLDDT on 0-1 like every pLDDT in the
    // archive, and the two ipSAE directions
    const std::string key = "\"mean_plddt\": ";
    const size_t at = summary.find(key), close = summary.rfind('}');
    if (at == std::string::npos || close == std::string::npos) throw std::runtime_error("the summary confidences lack mean_plddt");
    char* end = nullptr;
    const double mean = strtod(summary.c_str() + at + key.size(), &end);
    summary.replace(at + key.size(), end - (summary.c_str() + at + key.size()), number(mean / 100));
    std::string extra;
    if (!binderChains_.empty()) {
      auto [bt, tb] = dunbrackIpsae(pae, binder_, n_);
      extra = ",\n  \"bt_ipsae_dunbrack\": " + number(bt) + ",\n  \"tb_ipsae_dunbrack\": " + number(tb) + "\n";
    }
    const size_t last = summary.find_last_not_of(" \n", summary.rfind('}') - 1);
    s.metrics = summary.substr(0, last + 1) + extra + (extra.empty() ? "\n" : "") + "}";
    std::lock_guard<std::mutex> lock(mu_);
    samples_.push_back(std::move(s));
  }

  // the trunk of the seeds it folded (each seed group's: the best sample's group's is kept)
  void trunk(const std::vector<uint64_t>& seeds, const float* dSingle, const float* dPair, int n, int cs, int cz) {
    Trunk tr{ seeds, n, cs, cz, quantize(dSingle, { (size_t)n, (size_t)cs }), quantize(dPair, { (size_t)n, (size_t)n, (size_t)cz }) };
    trunks_.push_back(std::move(tr));
  }

  // the archive (and the trunk's), atomically; the private folder removed
  void finish(uint64_t bestSeed) {
    std::sort(samples_.begin(), samples_.end(), [&](const Sample& a, const Sample& b) {
      auto rank = [&](uint64_t s) { return std::find(seeds_.begin(), seeds_.end(), s) - seeds_.begin(); };
      return std::make_pair(rank(a.seed), a.k) < std::make_pair(rank(b.seed), b.k);
    });
    const std::string detail = evaluationDetail();
    write(path_, events(detail));
    if (opt_.trunk) {
      const Trunk* keep = nullptr;
      for (auto& tr : trunks_) if (std::find(tr.seeds.begin(), tr.seeds.end(), bestSeed) != tr.seeds.end()) keep = &tr;
      if (!keep) throw std::runtime_error("--save-trunk: no trunk was kept for the best sample's seed");
      write(stemOf(path_) + ".trunk.parquet", trunkFile(*keep));
    }
    removeWork();
    printf("archive: %zu samples -> %s%s\n", samples_.size(), path_.c_str(),
           opt_.trunk ? (" (and its trunk, " + stemOf(path_) + ".trunk.parquet)").c_str() : "");
  }

 private:
  struct Sample {
    uint64_t seed; int k;
    std::string structure, metrics, xyz, pae;
    std::vector<float> atomPlddt, tokenPlddt;
  };
  struct Trunk { std::vector<uint64_t> seeds; int n, cs, cz; Quantized s, z; };

  std::string path_, work_;
  Options opt_;
  std::string model_, protocol_;
  std::vector<uint64_t> seeds_;
  int n_ = 0, dense_ = 0;
  std::vector<std::string> tokenChain_, tokenAtom_, binderChains_, targetChains_;
  std::vector<int32_t> tokenResidue_, binderTokens_, targetTokens_;
  std::vector<long> rep_;
  std::vector<char> binder_;
  bool allRep_ = false;
  std::mutex mu_;
  std::vector<Sample> samples_;
  std::vector<Trunk> trunks_;

  std::string evaluationDetail() const {
    std::string seeds = "[";
    for (size_t i = 0; i < seeds_.size(); ++i) seeds += (i ? ", " : "") + std::to_string(seeds_[i]);
    seeds += "]";
    std::string d = "{\"producer\": \"colabfold-cuda-oracle cf-af3\", \"native_binary_sha256\": " + quote(binarySha256()) +
                    ", \"protocol\": " + protocol_ + ", \"seeds\": " + seeds +
                    ", \"binder_chains_from\": " + quote(opt_.binderChains.empty() ? "the first chain" : "--binder-chains");
    if (const char* job = getenv("SLURM_JOB_ID")) d += ", \"slurm_job_id\": " + quote(job);
    // --detail: the caller's own keys (an MSA's source, a campaign's tier), after these - a reader keeps the last
    const size_t open = opt_.detail.find('{'), close = opt_.detail.rfind('}');
    if (open != std::string::npos && close != std::string::npos && close > open) {
      const std::string inner = opt_.detail.substr(open + 1, close - open - 1);
      if (inner.find_first_not_of(" \t\r\n") != std::string::npos) d += ", " + inner;
    }
    return d + "}";
  }

  // the identity every row carries, and the token axis the evaluation row carries
  struct Cols { int record, system, arm, binderChains, targetChains, binderTokens, targetTokens; };
  Cols identity(pqw::File& f) const {
    return { f.scalar("record", pqw::BYTE_ARRAY, pqw::UTF8), f.scalar("system_id", pqw::BYTE_ARRAY, pqw::UTF8),
             f.scalar("arm", pqw::BYTE_ARRAY, pqw::UTF8), f.list("binder_chains", pqw::BYTE_ARRAY, pqw::UTF8),
             f.list("target_chains", pqw::BYTE_ARRAY, pqw::UTF8), f.list("binder_tokens", pqw::INT32),
             f.list("target_tokens", pqw::INT32) };
  }
  void putIdentity(pqw::File& f, const Cols& c, const std::string& record) const {
    pqw::putString(f.column(c.record), record); pqw::putString(f.column(c.system), opt_.systemId);
    pqw::putString(f.column(c.arm), opt_.arm);
    pqw::putList(f.column(c.binderChains), binderChains_); pqw::putList(f.column(c.targetChains), targetChains_);
    pqw::putList(f.column(c.binderTokens), binderTokens_); pqw::putList(f.column(c.targetTokens), targetTokens_);
  }

  std::string events(const std::string& detail) const {
    using namespace pqw;
    File f;
    const Cols id = identity(f);
    const int evalDetail = f.scalar("evaluation_detail", BYTE_ARRAY, UTF8), tokChain = f.list("token_chain", BYTE_ARRAY, UTF8),
              tokRes = f.list("token_residue", INT32), tokAtom = f.list("token_atom", BYTE_ARRAY, UTF8),
              sample = f.scalar("sample", INT32), seed = f.scalar("seed", INT64), nTok = f.scalar("n_tokens", INT32),
              structure = f.scalar("structure", BYTE_ARRAY, UTF8), format = f.scalar("structure_format", BYTE_ARRAY, UTF8),
              metrics = f.scalar("metrics", BYTE_ARRAY, UTF8), plddt = f.list("plddt", FLOAT), atomPlddt = f.list("atom_plddt", FLOAT),
              xyz = f.scalar("token_xyz_f32", BYTE_ARRAY), pae = f.scalar("pae_u8", BYTE_ARRAY);
    // the evaluation row: the fold's identity, its settings and its token axis
    putIdentity(f, id, "evaluation");
    putString(f.column(evalDetail), detail);
    putList(f.column(tokChain), tokenChain_); putList(f.column(tokRes), tokenResidue_);
    if (allRep_) putList(f.column(tokAtom), tokenAtom_); else putNull(f.column(tokAtom));
    for (int c : { sample, seed, structure, format, metrics, plddt, atomPlddt, xyz, pae }) putNull(f.column(c));
    putI32(f.column(nTok), n_);
    // a row a sample, in the order they were drawn: seed by seed, each seed's samples in turn
    for (size_t i = 0; i < samples_.size(); ++i) {
      const Sample& s = samples_[i];
      putIdentity(f, id, "fold");
      for (int c : { evalDetail, tokChain, tokRes, tokAtom }) putNull(f.column(c));
      putI32(f.column(sample), (int32_t)i); putI64(f.column(seed), (int64_t)s.seed); putI32(f.column(nTok), n_);
      putString(f.column(structure), s.structure); putString(f.column(format), "cif");
      putString(f.column(metrics), s.metrics);
      if (allRep_) { putList(f.column(plddt), s.tokenPlddt); putString(f.column(xyz), s.xyz); }
      else { putNull(f.column(plddt)); putNull(f.column(xyz)); }
      putList(f.column(atomPlddt), s.atomPlddt);
      putString(f.column(pae), s.pae);
    }
    f.rows(1 + (int64_t)samples_.size());
    f.meta("schema", SCHEMA);
    f.meta("plddt_scale", "0-1");
    f.meta("pae_step", "0.25");
    f.meta("pae_encoding", "uint8 codes, tokens x tokens row-major: expected PAE = code x pae_step angstrom "
                           "(madaba.artifacts.design.encode_pae), clipped at 255");
    f.meta("token_xyz", "float32 little-endian, tokens x 3: each token's representative atom (its only atom, else CA, "
                        "else C1'), the coordinates of the structure column");
    f.meta("metrics", "AlphaFold 3's summary confidences as the fold writes them, mean_plddt on 0-1, and "
                      "bt_ipsae_dunbrack/tb_ipsae_dunbrack (madaba.scoring.dunbrack_ipsae) from the full-precision PAE");
    return f.bytes("colabfold-cuda-oracle cf-af3 (af3/src/parquet.h)");
  }

  std::string trunkFile(const Trunk& tr) const {
    using namespace pqw;
    File f;
    const Cols id = identity(f);
    const int nTok = f.scalar("n_tokens", INT32), sCh = f.scalar("single_channels", INT32), zCh = f.scalar("pair_channels", INT32),
              tokChain = f.list("token_chain", BYTE_ARRAY, UTF8), tokRes = f.list("token_residue", INT32),
              tokAtom = f.list("token_atom", BYTE_ARRAY, UTF8), detail = f.scalar("trunk_detail", BYTE_ARRAY, UTF8);
    struct Tensor { int dtype, shape, data; };
    auto tensor = [&](const char* name) {
      const int g = f.group(name);
      return Tensor{ f.scalar("dtype", BYTE_ARRAY, UTF8, g), f.list("shape", INT64, NONE, g), f.scalar("data", BYTE_ARRAY, NONE, g) };
    };
    const Tensor sq = tensor("trunk_s_q8"), ss = tensor("trunk_s_scale"), zq = tensor("trunk_z_q8"), zs = tensor("trunk_z_scale");
    putIdentity(f, id, "evaluation");
    putI32(f.column(nTok), tr.n); putI32(f.column(sCh), tr.cs); putI32(f.column(zCh), tr.cz);
    putList(f.column(tokChain), tokenChain_); putList(f.column(tokRes), tokenResidue_);
    if (allRep_) putList(f.column(tokAtom), tokenAtom_); else putNull(f.column(tokAtom));
    std::string seeds = "[";
    for (size_t i = 0; i < tr.seeds.size(); ++i) seeds += (i ? ", " : "") + std::to_string(tr.seeds[i]);
    putString(f.column(detail), "{\"block\": 32, \"encoding\": \"int8-b32\", \"protocol\": " + protocol_ + ", \"seeds\": " + seeds +
                                "], \"source\": \"folding inference\", \"native_binary_sha256\": " + quote(binarySha256()) + "}");
    auto put = [&](const Tensor& t, const char* dtype, const std::vector<size_t>& shape, const std::string& data) {
      putString(f.column(t.dtype), dtype);
      std::vector<int64_t> sh(shape.begin(), shape.end());
      putList(f.column(t.shape), sh, 1);
      putString(f.column(t.data), data);
    };
    auto scaleShape = [](std::vector<size_t> s) { s.back() /= TRUNK_BLOCK; return s; };
    put(sq, "|i1", tr.s.shape, tr.s.codes); put(ss, "<f2", scaleShape(tr.s.shape), tr.s.scales);
    put(zq, "|i1", tr.z.shape, tr.z.codes); put(zs, "<f2", scaleShape(tr.z.shape), tr.z.scales);
    f.rows(1);
    f.meta("schema", TRUNK_SCHEMA);
    return f.bytes("colabfold-cuda-oracle cf-af3 (af3/src/parquet.h)");
  }

  static void write(const std::string& path, const std::string& bytes) {
    const std::string tmp = path + ".tmp-" + std::to_string(getpid());
    {
      std::ofstream o(tmp, std::ios::binary);
      o.write(bytes.data(), bytes.size());
      if (!o) { unlink(tmp.c_str()); throw std::runtime_error("cannot write " + path); }
    }
    if (rename(tmp.c_str(), path.c_str())) { unlink(tmp.c_str()); throw std::runtime_error("cannot write " + path + ": " + strerror(errno)); }
  }
  void removeWork() {
    if (work_.empty()) return;
    if (DIR* d = opendir(work_.c_str())) {
      while (dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (name != "." && name != "..") unlink((work_ + "/" + name).c_str());
      }
      closedir(d);
    }
    rmdir(work_.c_str());
    work_.clear();
  }
};

}  // namespace archive
