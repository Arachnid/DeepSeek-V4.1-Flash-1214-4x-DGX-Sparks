// dsw_slab_test: verifies WeightFile multi-slab loading, coalesced O_DIRECT reads, slab_bytes(),
// release_slab() freeing and nulling member pointers, and Model::weight_slab() classification
// (ensuring mtp.* and L<20 wo_b stay Permanent).
#include <cuda_runtime.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "model/model.h"
#include "weights/io.h"
#include "weights/loader.h"

namespace {

int fails = 0;
void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

void make_multi_tensor_file(const std::string& path, const std::vector<std::string>& names) {
  const uint64_t n = names.size();
  const uint64_t toc_bytes = dsw::align_up(n * sizeof(dsw::TocEntry));
  const uint64_t data_off = dsw::kAlign + toc_bytes;
  const uint64_t total = data_off + n * dsw::kAlign;
  std::vector<uint8_t> buf(total, 0);

  dsw::Header h{};
  std::memcpy(h.magic, dsw::kMagic, 8);
  h.version = dsw::kVersion;
  h.header_bytes = sizeof(dsw::Header);
  h.rank = 0;
  h.world = 3;
  h.n_tensors = (uint32_t)n;
  h.toc_entry_bytes = sizeof(dsw::TocEntry);
  h.toc_offset = dsw::kAlign;
  h.data_offset = data_off;
  h.data_bytes = n * dsw::kAlign;
  h.file_bytes = total;
  h.alignment = dsw::kAlign;
  std::snprintf(h.model, sizeof h.model, "dsw_slab_test");

  std::vector<dsw::TocEntry> toc(n);
  for (uint64_t i = 0; i < n; i++) {
    dsw::TocEntry& e = toc[i];
    std::snprintf(e.name, sizeof e.name, "%s", names[i].c_str());
    e.dtype = uint32_t(dsw::DType::F32);
    e.ndim = 1;
    e.shape[0] = dsw::kAlign / 4;
    e.offset = data_off + i * dsw::kAlign;
    e.bytes = dsw::kAlign;
    e.kind = uint32_t(dsw::SliceKind::Replicated);
    uint8_t* p = buf.data() + e.offset;
    for (size_t j = 0; j < dsw::kAlign; j++) p[j] = uint8_t((i * 31 + j * 7 + 3) & 0xff);
    e.crc32c = dsw::crc32c(p, dsw::kAlign);
  }
  std::memcpy(buf.data() + dsw::kAlign, toc.data(), n * sizeof(dsw::TocEntry));
  h.toc_crc32c = dsw::crc32c(toc.data(), n * sizeof(dsw::TocEntry));
  std::memcpy(buf.data(), &h, sizeof h);

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(buf.data(), 1, buf.size(), f) != buf.size() || std::fclose(f) != 0)
    die("%s: cannot write", path.c_str());
}

}  // namespace

int main() {
  using dsw::Slab;
  using model::Model;

  // 1. Verify Model::weight_slab() classification invariants.
  expect(Model::weight_slab("embed.weight") == Slab::Permanent, "embed stays Permanent");
  expect(Model::weight_slab("head.weight") == Slab::RawHead, "head.weight -> RawHead");
  expect(Model::weight_slab("layers.0.ffn.gate.weight") == Slab::PostBind, "layers.0 gate -> PostBind");
  expect(Model::weight_slab("layers.39.hc_attn_fn") == Slab::PostBind, "layers.39 hc_attn_fn -> PostBind");
  expect(Model::weight_slab("layers.12.hc_ffn_fn") == Slab::PostBind, "layers.12 hc_ffn_fn -> PostBind");
  expect(Model::weight_slab("layers.5.attn.wq_a.weight") == Slab::PrefillBase, "L=5 wq_a -> PrefillBase");
  expect(Model::weight_slab("layers.5.attn.wkv.scale") == Slab::PrefillBase, "L=5 wkv.scale -> PrefillBase");
  expect(Model::weight_slab("layers.19.attn.wo_b.weight") == Slab::Permanent, "L<20 wo_b stays Permanent");
  expect(Model::weight_slab("layers.19.attn.wo_b.scale") == Slab::Permanent, "L<20 wo_b.scale stays Permanent");
  expect(Model::weight_slab("layers.20.attn.wo_b.weight") == Slab::PrefillBase, "L>=20 wo_b -> PrefillBase");
  expect(Model::weight_slab("layers.20.attn.wo_b.scale") == Slab::PrefillBase, "L>=20 wo_b.scale -> PrefillBase");
  expect(Model::weight_slab("layers.1.engram.wkv.weight") == Slab::PrefillEngram, "engram.wkv -> PrefillEngram");
  expect(Model::weight_slab("layers.14.engram.wkv.scale") == Slab::PrefillEngram, "engram.wkv.scale -> PrefillEngram");
  expect(Model::weight_slab("layers.19.attn.wq_b.weight") == Slab::PrefillToa, "L<20 wq_b -> PrefillToa");
  expect(Model::weight_slab("layers.0.attn.wo_a.scale") == Slab::PrefillToa, "L<20 wo_a.scale -> PrefillToa");
  expect(Model::weight_slab("layers.20.attn.wq_b.weight") == Slab::Permanent, "L>=20 wq_b stays Permanent");
  expect(Model::weight_slab("layers.20.attn.wo_a.weight") == Slab::Permanent, "L>=20 wo_a stays Permanent");
  expect(Model::weight_slab("mtp.0.attn.wq_a.weight") == Slab::Permanent, "mtp.0 wq_a stays Permanent");
  expect(Model::weight_slab("mtp.1.ffn.gate.weight") == Slab::Permanent, "mtp.1 gate stays Permanent");
  expect(Model::weight_slab("mtp.2.hc_attn_fn") == Slab::Permanent, "mtp.2 hc_attn_fn stays Permanent");

  // 2. Verify WeightFile multi-slab loading, CRC, and release_slab().
  // Use current working directory (not /tmp if tmpfs) for O_DIRECT compatibility.
  const std::string path = "dsw_slab_test_" + std::to_string(getpid()) + ".dsw";
  const std::vector<std::string> names = {
      "embed.weight",
      "head.weight",
      "layers.0.ffn.gate.weight",
      "layers.0.hc_attn_fn",
      "layers.20.attn.wo_b.weight",
      "layers.1.engram.wkv.weight",
      "layers.0.attn.wq_b.weight",
      "mtp.0.attn.wq_a.weight",
  };
  make_multi_tensor_file(path, names);
  {
    dsw::WeightFile wf(path, 0, 3);
    dsw::LoadOptions lo;
    lo.verify_crc = true;
    lo.slab_of = [](const dsw::DeviceTensor& t) { return Model::weight_slab(t.name); };
    wf.load(lo);

    expect(wf.slab_bytes(Slab::Permanent) == 2 * dsw::kAlign, "Permanent slab has embed + mtp.0");
    expect(wf.slab_bytes(Slab::RawHead) == dsw::kAlign, "RawHead slab has head.weight");
    expect(wf.slab_bytes(Slab::PostBind) == 2 * dsw::kAlign, "PostBind slab has gate + hc_attn_fn");
    expect(wf.slab_bytes(Slab::PrefillBase) == dsw::kAlign, "PrefillBase slab has L20 wo_b");
    expect(wf.slab_bytes(Slab::PrefillEngram) == dsw::kAlign, "PrefillEngram slab has engram.wkv");
    expect(wf.slab_bytes(Slab::PrefillToa) == dsw::kAlign, "PrefillToa slab has L0 wq_b");

    const uint64_t freed = wf.release_slab(Slab::PostBind);
    expect(freed == 2 * dsw::kAlign, "release_slab(PostBind) returns exact freed bytes");
    expect(wf.slab_bytes(Slab::PostBind) == 0, "PostBind slab_bytes zeroed");
    expect(wf.find("layers.0.ffn.gate.weight")->data == nullptr, "released PostBind tensor data nulled");
    expect(wf.find("layers.0.hc_attn_fn")->data == nullptr, "released PostBind tensor 2 data nulled");
    expect(wf.find("embed.weight")->data != nullptr, "Permanent tensor stays live");
    expect(wf.find("mtp.0.attn.wq_a.weight")->data != nullptr, "mtp tensor stays live");
    expect(wf.release_slab(Slab::PostBind) == 0, "second release_slab(PostBind) is safe no-op");

    expect(wf.release_slab(Slab::RawHead, dsw::kAlign) == dsw::kAlign, "release_slab(RawHead) exact check");
    expect(wf.find("head.weight")->data == nullptr, "head.weight data nulled");
    expect(wf.release_slab(Slab::PrefillBase) == dsw::kAlign, "release_slab(PrefillBase)");
    expect(wf.release_slab(Slab::PrefillEngram) == dsw::kAlign, "release_slab(PrefillEngram)");
    expect(wf.release_slab(Slab::PrefillToa) == dsw::kAlign, "release_slab(PrefillToa)");
    expect(wf.arena() != nullptr && wf.arena_bytes() == 2 * dsw::kAlign, "Permanent arena intact");
  }
  std::filesystem::remove(path);

  if (fails) {
    std::fprintf(stderr, "%d checks failed\n", fails);
    return 1;
  }
  return 0;
}
