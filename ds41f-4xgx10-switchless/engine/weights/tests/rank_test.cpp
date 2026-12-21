// dsw_rank_test: the loader refuses another rank's weight file (dsw::rank_mismatch; WeightFile(path, rank,
// world), which the engine constructs with its own rank). Host only: WeightFile's constructor reads the
// header and TOC and makes no CUDA call, so no device is needed (CUDA_VISIBLE_DEVICES= makes sure).
//   dsw_rank_test [DIR]        rank_mismatch on headers; then a small synthetic file per rank in DIR
//                              (default .; read with O_DIRECT, so not on tmpfs): each opened as its own
//                              rank, refused as all other ranks with the file and both ranks in the
//                              message, and opened as any rank with no rank given (world checked)
//   dsw_rank_test --file F R   a real rank file: opened as rank R of kRanks, refused as all other ranks
//   dsw_rank_test --make F R   writes a synthetic file that says rank R of kRanks (for the engine's own refusal
//                              on the ring: dsgb10_rank --weights F)
//   dsw_rank_test --plan CKPT [DSW]  check coverage, shapes, padding and optionally an existing TOC
// Exit 0 when every check passes.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "model/config.h"
#include "weights/plan.h"
#include "weights/io.h"
#include "weights/loader.h"

using namespace dsw;

namespace {

int fails = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++fails;
}

// A minimal valid rank file: the header, one TOC entry, one 4 KiB F32 tensor.
void make_file(const std::string& path, uint32_t rank, uint32_t world, uint32_t version = kVersion) {
  std::vector<uint8_t> f(3 * kAlign, 0);
  Header h{};
  std::memcpy(h.magic, kMagic, 8);
  h.version = version;
  h.header_bytes = sizeof(Header);
  h.rank = rank;
  h.world = world;
  h.n_tensors = 1;
  h.toc_entry_bytes = sizeof(TocEntry);
  h.toc_offset = kAlign;
  h.data_offset = 2 * kAlign;
  h.data_bytes = kAlign;
  h.file_bytes = 3 * kAlign;
  h.alignment = kAlign;
  std::snprintf(h.model, sizeof h.model, "dsw_rank_test");
  TocEntry e{};
  std::snprintf(e.name, sizeof e.name, "test.weight");
  e.dtype = uint32_t(DType::F32);
  e.ndim = 1;
  e.shape[0] = kAlign / 4;
  e.offset = 2 * kAlign;
  e.bytes = kAlign;
  e.kind = uint32_t(SliceKind::Replicated);
  for (size_t i = 0; i < kAlign; i++) f[2 * kAlign + i] = uint8_t(i * 7 + rank);
  e.crc32c = crc32c(&f[2 * kAlign], kAlign);
  std::memcpy(&f[kAlign], &e, sizeof e);
  h.toc_crc32c = crc32c(&e, sizeof e);
  std::memcpy(&f[0], &h, sizeof h);
  FILE* out = std::fopen(path.c_str(), "wb");
  if (!out || std::fwrite(f.data(), 1, f.size(), out) != f.size() || std::fclose(out) != 0)
    die("%s: cannot write", path.c_str());
}

// `path` opened as rank `rank` of kRanks (-1: no rank check) in a child process, which dies if refused
struct Outcome {
  bool opened = false, aborted = false;
  std::string err;  // the child's stderr
};
Outcome open_as(const std::string& path, int rank) {
  int p[2];
  if (pipe(p)) die("pipe");
  std::fflush(stdout);
  const pid_t c = fork();
  if (c < 0) die("fork");
  if (c == 0) {
    dup2(p[1], 2);
    close(p[0]);
    WeightFile wf(path, rank, kRanks);
    std::_Exit(0);
  }
  close(p[1]);
  Outcome o;
  char buf[512];
  for (ssize_t n; (n = read(p[0], buf, sizeof buf)) > 0;) o.err.append(buf, size_t(n));
  close(p[0]);
  int st = 0;
  waitpid(c, &st, 0);
  o.opened = WIFEXITED(st) && WEXITSTATUS(st) == 0;
  o.aborted = WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT;
  while (!o.err.empty() && o.err.back() == '\n') o.err.pop_back();
  return o;
}

// opened as its own rank; refused as each other rank, the message naming the file and both ranks
void check_file(const std::string& path, int own) {
  for (int r = 0; r < kRanks; r++) {
    const Outcome o = open_as(path, r);
    if (r == own) {
      expect(o.opened, path + " opened as rank " + std::to_string(r) + (o.err.empty() ? "" : ": " + o.err));
      continue;
    }
    const bool named = o.err.find(path) != std::string::npos &&
                       o.err.find("cut for rank " + std::to_string(own) + " of " + std::to_string(kRanks)) != std::string::npos &&
                       o.err.find("this process is rank " + std::to_string(r) + " of " + std::to_string(kRanks)) != std::string::npos;
    expect(o.aborted && named, "refused as rank " + std::to_string(r) + ": " + o.err);
  }
}

void check_plan(const std::string& path, const char* existing) {
  const Checkpoint ck = Checkpoint::open(path);
  check_coverage(ck, kRanks);
  const Plan plan = make_plan(ck, kRanks - 1, kRanks);
  if (existing) {
    // Check the entire TOC without reading the payload. Only the data CRCs
    // come from the existing file. The converter generates every other field.
    const WeightFile file(existing);
    const auto& h = file.header();
    const Plan ref = make_plan(ck, h.rank, kRanks);
    if (h.n_tensors != ref.tensors.size() || h.file_bytes != ref.file_bytes)
      die("%s: plan size mismatch", existing);
    std::vector<TocEntry> toc(h.n_tensors);
    for (size_t i = 0; i < toc.size(); ++i) {
      fill_entry(ref.tensors[i], toc[i]);
      toc[i].crc32c = file.tensors()[i].crc32c;
    }
    expect(crc32c(toc.data(), toc.size() * sizeof(TocEntry)) == h.toc_crc32c,
           std::string(existing) + " matches the planned TOC");
  }
  std::printf("TP=%d: complete checkpoint coverage, %zu tensors, %.3f GiB per rank\n", kRanks,
              plan.tensors.size(), plan.file_bytes / 1073741824.);
  auto shape = [&](const std::string& name, std::vector<uint64_t> dims) {
    for (const auto& t : plan.tensors)
      if (t.name == name) return expect(t.shape == dims, name + " shape");
    expect(false, "missing " + name);
  };
  shape("head.weight", {model::kVocabPart, model::kDim});
  shape("layers.0.attn.wo_a.weight", {model::kOPart, model::kWoaK});
  shape("layers.0.attn.wo_b.weight", {model::kDim, model::kOPart});
  shape("layers.0.hc_attn_fn", {model::kMix, model::kHcPart});
  shape("layers.1.engram.wkv.weight", {model::kEngramN, model::kEngramK});
  shape("layers.0.ffn.experts.w1.weight", {model::kExperts, model::kInterPart, model::kDim / 2});
  shape("layers.0.ffn.experts.w2.scale", {model::kExperts, model::kDim, model::kInterPart / 32});
  shape("mtp.0.main_proj.weight", {model::kDim / kRanks, 3 * model::kDim});
  shape("mtp.0.ffn.experts.w2.weight", {128, model::kDim, model::kInterPart / 2});
  int padded = 0;
  uint64_t extra = 0;
  for (const auto& t : plan.tensors) {
    DeviceTensor d{};
    d.name = t.name, d.dtype = t.dtype, d.layout = t.layout, d.ndim = int(t.shape.size()), d.bytes = t.bytes;
    std::copy(t.shape.begin(), t.shape.end(), d.shape);
    const ExpertPad pad = expert_pad(d);
    if (!pad.rows) continue;
    ++padded;
    extra += align_up(pad.bytes()) - align_up(t.bytes);
    if (pad.rows * pad.width != t.bytes || pad.bytes() * model::kInterPart != t.bytes * model::kInterTile)
      die("unexpected padding for %s", t.name.c_str());
  }
  std::printf("expert padding: %.3f GiB per rank on device\n", extra / 1073741824.);
  expect(padded == (kRanks == 8 ? 12 * (model::kLayers + 3) : 0), "main and draft expert padding");
  int padded288 = 0;
  uint64_t extra288 = 0;
  for (const auto& t : plan.tensors) {
    DeviceTensor d{};
    d.name = t.name, d.dtype = t.dtype, d.layout = t.layout, d.ndim = int(t.shape.size()), d.bytes = t.bytes;
    std::copy(t.shape.begin(), t.shape.end(), d.shape);
    const ExpertPad pad = expert_pad(d, true);
    if (!pad.rows) continue;
    ++padded288;
    extra288 += align_up(pad.bytes()) - align_up(t.bytes);
  }
  expect(padded288 == (kRanks == 8 ? 11 * (model::kLayers + 3) : 0), "pack288 skips routed w2.weight padding");
  if (kRanks == 8) {
    const uint64_t expected_saved = (40ull * model::kExperts + 3ull * 128ull) * model::kDim * 16ull;
    expect(extra == extra288 + expected_saved, "pack288 saves exact 1,289,748,480 bytes per rank");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--make" && argc == 4) {
    make_file(argv[2], uint32_t(std::atoi(argv[3])), kRanks);
    std::printf("%s: a synthetic weight file of rank %s of %d\n", argv[2], argv[3], kRanks);
    return 0;
  }
  if (mode == "--plan" && (argc == 3 || argc == 4)) {
    check_plan(argv[2], argc == 4 ? argv[3] : nullptr);
  } else if (mode == "--file" && argc == 4) {
    check_file(argv[2], std::atoi(argv[3]));
  } else if (argc <= 2 && mode.rfind("--", 0) != 0) {
    Header h{};
    h.rank = 2, h.world = 4;
    expect(rank_mismatch(h, 2, 4).empty(), "a header of rank 2 of 4 is rank 2 of 4's");
    expect(rank_mismatch(h, 1, 4) == "the file was cut for rank 2 of 4, but this process is rank 1 of 4",
           "and not rank 1 of 4's: " + rank_mismatch(h, 1, 4));
    expect(!rank_mismatch(h, 2, 8).empty(), "nor rank 2 of 8's: " + rank_mismatch(h, 2, 8));
    const std::string dir = argc > 1 ? argv[1] : ".";
    for (int r = 0; r < kRanks; r++) {
      const std::string path = dir + "/dsw_rank_test." + std::to_string(r) + ".dsw";
      make_file(path, uint32_t(r), kRanks);
      check_file(path, r);
      const Outcome any = open_as(path, -1);
      expect(any.opened, path + " opened with no rank given (world checked)");
      if (r == 0) {
        make_file(path, 0, kRanks == 4 ? 8 : 4);
        expect(open_as(path, 0).aborted && open_as(path, -1).aborted, "refused foreign world with and without rank");
        make_file(path, kRanks, kRanks);
        expect(open_as(path, -1).aborted, "refused out-of-range header rank");
        make_file(path, 0, kRanks, kVersion + 1);
        expect(open_as(path, 0).aborted, "refused unsupported version");
      }
      unlink(path.c_str());
    }
  } else {
    die("usage: dsw_rank_test [DIR] | --plan CKPT [DSW] | --file FILE RANK | --make FILE RANK");
  }
  std::printf("%s\n", fails ? "FAILED" : "all ok");
  return fails ? 1 : 0;
}
