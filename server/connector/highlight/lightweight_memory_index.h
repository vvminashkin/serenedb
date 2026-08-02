////////////////////////////////////////////////////////////////////////////////
/// DISCLAIMER
///
/// Copyright 2026 SereneDB GmbH, Berlin, Germany
///
/// Licensed under the Apache License, Version 2.0 (the "License");
/// you may not use this file except in compliance with the License.
/// You may obtain a copy of the License at
///
///     http://www.apache.org/licenses/LICENSE-2.0
///
/// Unless required by applicable law or agreed to in writing, software
/// distributed under the License is distributed on an "AS IS" BASIS,
/// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
/// See the License for the specific language governing permissions and
/// limitations under the License.
///
/// Copyright holder is SereneDB GmbH, Berlin, Germany
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <absl/container/flat_hash_map.h>

#include <cstdint>
#include <iresearch/analysis/token_attributes.hpp>
#include <iresearch/formats/formats.hpp>
#include <iresearch/index/field_meta.hpp>
#include <iresearch/index/index_features.hpp>
#include <iresearch/index/index_meta.hpp>
#include <iresearch/index/index_reader.hpp>
#include <iresearch/index/iterators.hpp>
#include <iresearch/utils/string.hpp>
#include <iresearch/utils/type_limits.hpp>
#include <memory>
#include <string>
#include <vector>

namespace sdb::connector::highlight {

// In-memory inverted index for a single chunk and a single text field.
//
// Replaces the codec round-trip of `MemoryIndex` (IndexWriter -> Commit ->
// DirectoryReader) with a flat term dictionary over parallel posting arrays.
// The iresearch `Filter::prepare`/`Query::visit` paths drive the reader
// adapter directly. Used only for offset extraction (ts_offsets); there is no
// scoring, so posting iterators expose only position + offset attributes.
class LightweightMemoryIndex {
 public:
  using TermId = uint32_t;

  // Parallel posting arrays for a single term. Rows are appended in document
  // order, and positions within a document are appended in increasing order,
  // so all four arrays are sorted by (doc_id, position).
  struct TermPostings {
    irs::bstring term;
    std::vector<irs::doc_id_t> docs;
    std::vector<uint32_t> positions;
    std::vector<uint32_t> starts;
    std::vector<uint32_t> ends;
  };

  // Records the postings of a single chunk. Mirrors the subset of the
  // iresearch document/segment-writer API that ts_offsets uses
  // (`Insert(field)` + `NextDocument()`), so the call site is unchanged.
  class DocBuilder {
   public:
    explicit DocBuilder(LightweightMemoryIndex& owner) noexcept
      : _owner{owner} {}

    template<typename Field>
    bool Insert(Field& field) {
      if (_owner._field_name.empty()) {
        _owner._field_name.assign(field.Name());
        _owner._features = field.GetIndexFeatures();
      }
      auto& stream = field.GetTokens();
      const auto* term = irs::get<irs::TermAttr>(stream);
      const auto* inc = irs::get<irs::IncAttr>(stream);
      const auto* offs = irs::get<irs::OffsAttr>(stream);
      if (!term || !inc || !offs) {
        return false;
      }
      // Mirror FieldData::invert: absolute position is the running sum of
      // increments; offsets are taken verbatim (single value per document).
      uint32_t pos = irs::pos_limits::invalid();
      while (stream.next()) {
        pos += inc->value;
        _owner.AddPosting(term->value, _doc, pos, offs->start, offs->end);
      }
      return true;
    }

    void NextDocument() noexcept { ++_doc; }

   private:
    LightweightMemoryIndex& _owner;
    irs::doc_id_t _doc = irs::doc_limits::min();
  };

  // Builds the index for a chunk and returns a non-owning reader over it.
  // The returned reader is valid until the next IndexChunk call (it aliases
  // storage owned by *this).
  template<typename WriteDocs>
  std::shared_ptr<const irs::SubReader> IndexChunk(size_t row_count,
                                                   WriteDocs&& write_docs) {
    Reset(static_cast<uint32_t>(row_count));
    DocBuilder builder{*this};
    write_docs(builder);
    return MakeReader();
  }

  // --- accessors used by the reader adapter (defined in the .cpp) ---

  const TermPostings& Get(TermId id) const noexcept { return _terms[id]; }

  // Sorted term ids (by term bytes), built lazily.
  const std::vector<TermId>& Sorted() const;

  const irs::FieldMeta& FieldMeta() const noexcept { return _field_meta; }
  const irs::SegmentInfo& SegmentInfo() const noexcept { return _segment_info; }
  std::string_view FieldName() const noexcept { return _field_name; }
  size_t TermCount() const noexcept { return _terms.size(); }

 private:
  void Reset(uint32_t row_count);
  void AddPosting(irs::bytes_view term, irs::doc_id_t doc, uint32_t pos,
                  uint32_t start, uint32_t end);
  std::shared_ptr<const irs::SubReader> MakeReader();

  absl::flat_hash_map<std::string, TermId> _term_ids;
  std::vector<TermPostings> _terms;
  mutable std::vector<TermId> _sorted;
  mutable bool _sorted_valid = false;

  std::string _field_name;
  irs::IndexFeatures _features = irs::IndexFeatures::None;
  irs::FieldMeta _field_meta;
  irs::SegmentInfo _segment_info;

  // Reader objects alias *this; rebuilt/reused across chunks.
  std::shared_ptr<irs::SubReader> _reader;
};

}  // namespace sdb::connector::highlight
