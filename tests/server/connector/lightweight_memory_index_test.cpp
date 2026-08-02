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

// Differential test: for every filter shape ts_offsets can produce, the
// LightweightMemoryIndex must yield byte-identical highlight offsets to the
// codec-backed MemoryIndex it replaces. MemoryIndex is the oracle.

#include <gtest/gtest.h>

#include <cstdint>
#include <iresearch/analysis/analyzers.hpp>
#include <iresearch/analysis/token_attributes.hpp>
#include <iresearch/analysis/tokenizer.hpp>
#include <iresearch/formats/formats.hpp>
#include <iresearch/index/index_features.hpp>
#include <iresearch/search/filter.hpp>
#include <iresearch/search/phrase_filter.hpp>
#include <iresearch/search/prefix_filter.hpp>
#include <iresearch/search/regexp_filter.hpp>
#include <iresearch/search/scorer.hpp>
#include <iresearch/search/scorers.hpp>
#include <iresearch/search/term_filter.hpp>
#include <iresearch/search/wildcard_filter.hpp>
#include <iresearch/store/data_output.hpp>
#include <iresearch/utils/compression.hpp>
#include <iresearch/utils/type_limits.hpp>
#include <span>
#include <string>
#include <vector>

#include "connector/highlight/highlight_types.h"
#include "connector/highlight/lightweight_memory_index.h"
#include "connector/highlight/memory_index.h"
#include "connector/offsets_collector.hpp"

namespace sdb::connector {
namespace {

irs::bstring Bytes(std::string_view s) {
  return irs::bstring{reinterpret_cast<const irs::byte_type*>(s.data()),
                      s.size()};
}

// Whitespace tokenizer emitting term/increment/offset attributes. Positions
// advance by one per token, offsets are the token's byte span -- matching how
// FieldData::invert would index a single-valued field.
class WhitespaceTokenizer final : public irs::Tokenizer {
 public:
  irs::Attribute* GetMutable(irs::TypeInfo::type_id type) noexcept final {
    if (type == irs::Type<irs::TermAttr>::id()) {
      return &_term;
    }
    if (type == irs::Type<irs::IncAttr>::id()) {
      return &_inc;
    }
    if (type == irs::Type<irs::OffsAttr>::id()) {
      return &_offs;
    }
    return nullptr;
  }

  void reset(std::string_view value) {
    _data = value;
    _pos = 0;
  }

  bool next() final {
    while (_pos < _data.size() && _data[_pos] == ' ') {
      ++_pos;
    }
    if (_pos >= _data.size()) {
      return false;
    }
    const size_t start = _pos;
    while (_pos < _data.size() && _data[_pos] != ' ') {
      ++_pos;
    }
    _token.assign(_data.data() + start, _pos - start);
    _term.value = irs::bytes_view{
      reinterpret_cast<const irs::byte_type*>(_token.data()), _token.size()};
    _inc.value = 1;
    _offs.start = static_cast<uint32_t>(start);
    _offs.end = static_cast<uint32_t>(_pos);
    return true;
  }

 private:
  std::string _data;
  std::string _token;
  size_t _pos = 0;
  irs::TermAttr _term;
  irs::IncAttr _inc;
  irs::OffsAttr _offs;
};

// Minimal field mirroring the shape of ts_offsets' IndexField so both indexes
// consume it identically.
class TestField {
 public:
  explicit TestField(std::string name) : _name{std::move(name)} {}

  std::string_view Name() const noexcept { return _name; }

  irs::IndexFeatures GetIndexFeatures() const noexcept {
    return irs::IndexFeatures::Freq | irs::IndexFeatures::Pos |
           irs::IndexFeatures::Offs;
  }

  irs::Tokenizer& GetTokens() const noexcept { return _tokenizer; }

  bool Write(irs::DataOutput&) const noexcept { return false; }

  void SetValue(std::string_view value) const { _tokenizer.reset(value); }

 private:
  std::string _name;
  mutable WhitespaceTokenizer _tokenizer;
};

using Offsets = std::vector<std::vector<highlight::HitRange>>;

// Mirrors OffsetsScalarFn: index the chunk, prepare the filter, visit, then
// collect per-row offsets.
template<typename Index>
Offsets Collect(Index& index, const std::vector<std::string>& docs,
                const irs::Filter& filter, const std::string& field_name) {
  constexpr size_t kLimit = 1 << 12;
  TestField field{field_name};
  const size_t count = docs.size();

  auto segment = index.IndexChunk(count, [&](auto& doc) {
    for (const auto& value : docs) {
      if (!value.empty()) {
        field.SetValue(value);
        doc.Insert(field);
      }
      doc.NextDocument();
    }
  });

  Offsets result(count);
  auto query = filter.prepare({.index = *segment});
  if (!query) {
    return result;
  }

  FieldEntry entry{.name = field_name};
  OffsetsCollector visitor{std::span{&entry, 1}};
  query->visit(*segment, visitor, irs::kNoBoost);

  std::vector<highlight::HitRange> offsets;
  for (size_t r = 0; r < count; ++r) {
    const auto target = static_cast<irs::doc_id_t>(irs::doc_limits::min() + r);
    FillRowOffsets(entry.state, *segment, target, kLimit, offsets);
    result[r] = offsets;
  }
  return result;
}

void ExpectSameOffsets(const std::vector<std::string>& docs,
                       const irs::Filter& filter,
                       const std::string& field = "body") {
  highlight::MemoryIndex heavy;
  highlight::LightweightMemoryIndex light;
  const auto expected = Collect(heavy, docs, filter, field);
  const auto actual = Collect(light, docs, filter, field);
  EXPECT_EQ(expected, actual);
}

const std::vector<std::string>& SampleDocs() {
  static const std::vector<std::string> docs = {
    "the quick brown fox",
    "brown bin barn brown",
    "",
    "a quick brown quick brown fox",
    "the lazy dog",
  };
  return docs;
}

// Fixture: registers iresearch formats/analyzers/scorers/compression once so
// MemoryIndex's codec (formats::Get("1_5simd")) resolves. Mirrors the other
// connector tests (see SearchFilterBuilderTest::SetUpTestCase).
class LightweightMemoryIndexTest : public ::testing::Test {
 public:
  static void SetUpTestCase() {
    irs::analysis::analyzers::Init();
    irs::formats::Init();
    irs::scorers::Init();
    irs::compression::Init();
  }
};

TEST_F(LightweightMemoryIndexTest, Term) {
  irs::ByTerm filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->term = Bytes("brown");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, TermNoMatch) {
  irs::ByTerm filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->term = Bytes("missing");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, Prefix) {
  irs::ByPrefix filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->term = Bytes("b");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, WildcardAutomaton) {
  // Interior '%' (any-string) -> complex automaton path, not a prefix
  // shortcut. Exercises TermReader::iterator(automaton_table_matcher&).
  irs::ByWildcard filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->term = Bytes("b%n");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, Regexp) {
  irs::ByRegexp filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->pattern = Bytes("b.*n");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, FixedPhrase) {
  // Exercises the de-concretized FixedPhraseQuery::ExecuteWithOffsets path.
  irs::ByPhrase filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->push_back<irs::ByTermOptions>().term =
    Bytes("quick");
  filter.mutable_options()->push_back<irs::ByTermOptions>().term =
    Bytes("brown");
  ExpectSameOffsets(SampleDocs(), filter);
}

TEST_F(LightweightMemoryIndexTest, VariadicPhrase) {
  // A non-term phrase part makes this a VariadicPhraseQuery.
  irs::ByPhrase filter;
  *filter.mutable_field() = "body";
  filter.mutable_options()->push_back<irs::ByTermOptions>().term =
    Bytes("quick");
  filter.mutable_options()->push_back<irs::ByPrefixOptions>().term =
    Bytes("bro");
  ExpectSameOffsets(SampleDocs(), filter);
}

}  // namespace
}  // namespace sdb::connector
