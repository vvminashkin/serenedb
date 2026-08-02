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

#include "connector/highlight/lightweight_memory_index.h"

#include <algorithm>
#include <iresearch/formats/seek_cookie.hpp>
#include <iresearch/utils/automaton_utils.hpp>

#include "basics/system-compiler.h"

namespace sdb::connector::highlight {
namespace {

using TermId = LightweightMemoryIndex::TermId;
using TermPostings = LightweightMemoryIndex::TermPostings;

// Seek cookie identifying a term row. Owned by the prepared filter state;
// stays valid for the lifetime of the chunk's index.
struct LwCookie final : irs::SeekCookie {
  explicit LwCookie(TermId id) noexcept : id{id} {}

  irs::Attribute* GetMutable(irs::TypeInfo::type_id) noexcept final {
    return nullptr;
  }

  TermId id;
};

// Position attribute over a single document's slice of a term's posting
// arrays. Exposes the per-position byte offsets via OffsAttr.
class LwPosition final : public irs::PosAttr {
 public:
  explicit LwPosition(const TermPostings* postings) noexcept
    : _postings{postings} {}

  // Reposition over the rows [begin, end) belonging to the current document.
  void SetDocRange(size_t begin, size_t end) noexcept {
    _begin = begin;
    _end = end;
    _cur = begin;
    _value = irs::pos_limits::invalid();
    _offs.clear();
  }

  irs::Attribute* GetMutable(irs::TypeInfo::type_id type) noexcept final {
    return type == irs::Type<irs::OffsAttr>::id() ? &_offs : nullptr;
  }

  bool next() final {
    if (_cur >= _end) {
      _value = irs::pos_limits::eof();
      return false;
    }
    _value = _postings->positions[_cur];
    _offs.start = _postings->starts[_cur];
    _offs.end = _postings->ends[_cur];
    ++_cur;
    return true;
  }

  value_t seek(value_t target) final {
    while (_value < target) {
      if (!next()) {
        break;
      }
    }
    return _value;
  }

  void reset() final {
    _cur = _begin;
    _value = irs::pos_limits::invalid();
    _offs.clear();
  }

 private:
  const TermPostings* _postings;
  size_t _begin = 0;
  size_t _end = 0;
  size_t _cur = 0;
  irs::OffsAttr _offs;
};

// Posting (document) iterator over a single term, with an embedded position
// iterator. Drives the generic GetMutable<PosAttr>/get<OffsAttr> path used by
// every ts_offsets consumer.
// Not `final`: instantiated via memory::make_managed, which derives OnHeap<>
// from it.
class LwPostingIterator : public irs::DocIterator {
 public:
  explicit LwPostingIterator(const TermPostings* postings) noexcept
    : _postings{postings}, _pos{postings} {}

  irs::Attribute* GetMutable(irs::TypeInfo::type_id type) noexcept final {
    return type == irs::Type<irs::PosAttr>::id() ? &_pos : nullptr;
  }

  irs::doc_id_t advance() final {
    const auto& docs = _postings->docs;
    if (_row >= docs.size()) {
      _doc = irs::doc_limits::eof();
      return _doc;
    }
    _doc = docs[_row];
    const size_t begin = _row;
    while (_row < docs.size() && docs[_row] == _doc) {
      ++_row;
    }
    _pos.SetDocRange(begin, _row);
    return _doc;
  }

  irs::doc_id_t seek(irs::doc_id_t target) final {
    while (!irs::doc_limits::eof(_doc) &&
           (!irs::doc_limits::valid(_doc) || _doc < target)) {
      advance();
    }
    return _doc;
  }

 private:
  const TermPostings* _postings;
  size_t _row = 0;
  LwPosition _pos;
};

// Term-dictionary iterator over the sorted term view. Serves RandomOnly
// (exact seek) and NORMAL (sorted seek_ge/next) uniformly, and is wrapped by
// irs::AutomatonTermIterator for wildcard/regexp/levenshtein.
// Not `final`: instantiated via memory::make_managed, which derives OnHeap<>
// from it.
class LwTermIterator : public irs::SeekTermIterator {
 public:
  explicit LwTermIterator(const LightweightMemoryIndex& index) noexcept
    : _index{index}, _sorted{index.Sorted()} {}

  irs::bytes_view value() const noexcept final { return _term; }

  bool next() final {
    if (_next >= _sorted.size()) {
      _term = {};
      return false;
    }
    SetTo(_next++);
    return true;
  }

  void read() final {}

  irs::DocIterator::ptr postings(irs::IndexFeatures /*features*/) const final {
    return irs::memory::make_managed<irs::DocIterator, LwPostingIterator>(
      &_index.Get(_cur_id));
  }

  irs::SeekResult seek_ge(irs::bytes_view target) final {
    const auto it = std::lower_bound(
      _sorted.begin(), _sorted.end(), target, [&](TermId id, irs::bytes_view t) {
        return irs::bytes_view{_index.Get(id).term} < t;
      });
    const size_t idx = static_cast<size_t>(it - _sorted.begin());
    if (idx >= _sorted.size()) {
      _next = _sorted.size();
      _term = {};
      return irs::SeekResult::End;
    }
    SetTo(idx);
    _next = idx + 1;
    return _term == target ? irs::SeekResult::Found : irs::SeekResult::NotFound;
  }

  bool seek(irs::bytes_view target) final {
    return seek_ge(target) == irs::SeekResult::Found;
  }

  irs::SeekCookie::ptr cookie() const final {
    return std::make_unique<LwCookie>(_cur_id);
  }

  irs::Attribute* GetMutable(irs::TypeInfo::type_id type) noexcept final {
    return type == irs::Type<irs::TermAttr>::id() ? &_term_attr : nullptr;
  }

 private:
  void SetTo(size_t i) noexcept {
    _cur_id = _sorted[i];
    _term = _index.Get(_cur_id).term;
    _term_attr.value = _term;
  }

  const LightweightMemoryIndex& _index;
  const std::vector<TermId>& _sorted;
  size_t _next = 0;
  TermId _cur_id = 0;
  irs::bytes_view _term;
  irs::TermAttr _term_attr;
};

// Single-field term reader over the lightweight store.
class LwTermReader final : public irs::TermReader {
 public:
  explicit LwTermReader(const LightweightMemoryIndex& index) noexcept
    : _index{index} {}

  irs::SeekTermIterator::ptr iterator(irs::SeekMode /*mode*/) const final {
    return irs::memory::make_managed<irs::SeekTermIterator, LwTermIterator>(
      _index);
  }

  irs::SeekTermIterator::ptr iterator(
    irs::automaton_table_matcher& matcher) const final {
    return irs::memory::make_managed<irs::SeekTermIterator,
                                     irs::AutomatonTermIterator>(
      matcher.GetFst(), iterator(irs::SeekMode::NORMAL));
  }

  irs::DocIterator::ptr Iterator(irs::IndexFeatures /*features*/,
                                 std::span<const irs::PostingCookie> cookies,
                                 irs::WandContext /*options*/,
                                 size_t /*min_match*/,
                                 irs::ScoreMergeType /*type*/) const final {
    if (cookies.empty() || cookies[0].cookie == nullptr) {
      return irs::DocIterator::empty();
    }
    const auto& cookie = static_cast<const LwCookie&>(*cookies[0].cookie);
    return irs::memory::make_managed<irs::DocIterator, LwPostingIterator>(
      &_index.Get(cookie.id));
  }

  void read_documents(irs::bytes_view /*term*/,
                      Acceptor /*acceptor*/) const final {
    SDB_UNREACHABLE();
  }

  irs::TermMeta term(irs::bytes_view /*term*/) const final {
    SDB_UNREACHABLE();
  }

  size_t BitUnion(const cookie_provider& /*provider*/,
                  size_t* /*bitset*/) const final {
    SDB_UNREACHABLE();
  }

  const irs::FieldMeta& meta() const final { return _index.FieldMeta(); }

  size_t size() const final { return _index.TermCount(); }

  uint64_t docs_count() const final {
    return _index.SegmentInfo().docs_count;
  }

  irs::bytes_view(min)() const final {
    const auto& sorted = _index.Sorted();
    return sorted.empty() ? irs::bytes_view{}
                          : irs::bytes_view{_index.Get(sorted.front()).term};
  }

  irs::bytes_view(max)() const final {
    const auto& sorted = _index.Sorted();
    return sorted.empty() ? irs::bytes_view{}
                          : irs::bytes_view{_index.Get(sorted.back()).term};
  }

  bool has_scorer(uint8_t /*index*/) const final { return false; }

  irs::Attribute* GetMutable(irs::TypeInfo::type_id /*type*/) noexcept final {
    return nullptr;
  }

 private:
  const LightweightMemoryIndex& _index;
};

// Single-segment reader over the lightweight store.
class LwSubReader final : public irs::SubReader {
 public:
  explicit LwSubReader(const LightweightMemoryIndex& index) noexcept
    : _index{index}, _term_reader{index} {}

  uint64_t CountMappedMemory() const final { return 0; }

  const irs::SegmentInfo& Meta() const final {
    return _index.SegmentInfo();
  }

  const irs::DocumentMask* docs_mask() const final { return nullptr; }

  irs::DocIterator::ptr docs_iterator() const final { SDB_UNREACHABLE(); }

  irs::FieldIterator::ptr fields() const final { SDB_UNREACHABLE(); }

  const irs::TermReader* field(std::string_view name) const final {
    return name == _index.FieldName() ? &_term_reader : nullptr;
  }

  irs::NormReader::ptr norms(irs::field_id /*field*/) const final {
    return nullptr;
  }

 private:
  const LightweightMemoryIndex& _index;
  LwTermReader _term_reader;
};

}  // namespace

void LightweightMemoryIndex::Reset(uint32_t row_count) {
  _term_ids.clear();
  _terms.clear();
  _sorted.clear();
  _sorted_valid = false;
  _field_name.clear();
  _features = irs::IndexFeatures::None;
  _segment_info = irs::SegmentInfo{};
  _segment_info.docs_count = row_count;
  _segment_info.live_docs_count = row_count;
}

void LightweightMemoryIndex::AddPosting(irs::bytes_view term, irs::doc_id_t doc,
                                        uint32_t pos, uint32_t start,
                                        uint32_t end) {
  std::string_view key{reinterpret_cast<const char*>(term.data()),
                       term.size()};
  auto [it, inserted] =
    _term_ids.try_emplace(std::string{key}, static_cast<TermId>(_terms.size()));
  if (inserted) {
    auto& postings = _terms.emplace_back();
    postings.term.assign(term.data(), term.size());
  }
  auto& postings = _terms[it->second];
  postings.docs.push_back(doc);
  postings.positions.push_back(pos);
  postings.starts.push_back(start);
  postings.ends.push_back(end);
}

const std::vector<LightweightMemoryIndex::TermId>&
LightweightMemoryIndex::Sorted() const {
  if (!_sorted_valid) {
    _sorted.resize(_terms.size());
    for (TermId i = 0; i < _terms.size(); ++i) {
      _sorted[i] = i;
    }
    std::sort(_sorted.begin(), _sorted.end(), [this](TermId a, TermId b) {
      return _terms[a].term < _terms[b].term;
    });
    _sorted_valid = true;
  }
  return _sorted;
}

std::shared_ptr<const irs::SubReader> LightweightMemoryIndex::MakeReader() {
  _field_meta = irs::FieldMeta{_field_name, _features};
  if (!_reader) {
    _reader = std::make_shared<LwSubReader>(*this);
  }
  return _reader;
}

}  // namespace sdb::connector::highlight
