// Longest contiguous matches of at least 48 token IDs.
// A 48-token interval contains a 32-token anchor on the 16-token grid.
// Index held-out anchors, slide over each training record and verify every hit.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using Hash = std::uint64_t;
using Token = std::uint16_t;
using Index = std::uint32_t;
constexpr Index width = 32, stride = 16, min_length = 48;
constexpr Hash factor = 1099511628211ULL;

struct Ref {
  Index doc, pos;
};
struct Field {
  Index shard, number, field, len;
  std::vector<Token> body;
};
struct Hit {
  Index train, shard, item, field, train_offset, eval_offset, length;
  void write(std::ostream &out) const {
    out << train << '\t' << shard << '\t' << item << '\t' << field << '\t'
        << train_offset << '\t' << eval_offset << '\t' << length << '\n';
  }
};

Hash key(const Token *s) {
  Hash h = 0;
  for (Index i = 0; i < width; ++i)
    h = h * factor + s[i] + 1;
  return h;
}

void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

void match_spans(std::istream &eval, std::istream &input,
                 std::ostream &training, std::ostream &evals) {
  std::vector<Field> rows;
  std::unordered_map<Hash, std::vector<Ref>> index;
  // The bitmap prevents most lookups of absent anchors.
  std::vector<std::uint8_t> seen(1u << 25);
  auto loc = [](Hash h) { return (h ^ (h >> 32)) & ((1u << 25) - 1); };
  while (eval.peek() != EOF) {
    Field r{};
    eval.read(reinterpret_cast<char *>(&r.shard), 4);
    eval.read(reinterpret_cast<char *>(&r.number), 4);
    eval.read(reinterpret_cast<char *>(&r.field), 4);
    eval.read(reinterpret_cast<char *>(&r.len), 4);
    require(eval && r.len > 0 && r.len < 10000000 && r.shard >= 2 &&
                r.number > 0,
            "invalid held-out header");
    r.body.resize(r.len);
    eval.read(reinterpret_cast<char *>(r.body.data()), 2 * r.len);
    require(bool(eval), "incomplete held-out field");
    for (Index j = 0; j + width <= r.len; j += stride) {
      Hash h = key(&r.body[j]);
      seen[loc(h)] = 1;
      index[h].push_back({static_cast<Index>(rows.size()), j});
    }
    rows.push_back(std::move(r));
  }
  Hash power = 1;
  for (Index j = 0; j < width; j++)
    power *= factor;
  Index train = 0;
  std::map<std::pair<Index, Index>, Hit> held;
  std::array<Token, 2049> ids{};
  while (input.peek() != EOF) {
    input.read(reinterpret_cast<char *>(ids.data()), 2 * ids.size());
    require(input && ids[0] == 0, "invalid training window");
    for (Index begin = 1; begin < ids.size() && ids[begin] != 3;) {
      auto s = ids.data() + begin;
      Index n = std::find(s, ids.data() + ids.size(), 0) - s;
      require(n > 0 && begin + n < ids.size(), "invalid training boundary");
      ++train;
      begin += n + 1;
      if (n < min_length)
        continue;
      Hash h = key(s);
      std::map<Index, Hit> best;
      for (Index i = 0; i + width <= n; ++i) {
        if (i)
          h = h * factor + s[i + width - 1] + 1 - power * (s[i - 1] + 1);
        if (!seen[loc(h)])
          continue;
        auto it = index.find(h);
        if (it == index.end())
          continue;
        for (Ref ref : it->second) {
          const auto &d = rows[ref.doc];
          auto t = &d.body[ref.pos];
          if (!std::equal(s + i, s + i + width, t))
            continue;
          // An earlier identical anchor already extended this span.
          if (i >= stride && ref.pos >= stride &&
              std::equal(s + i - stride, s + i, t - stride))
            continue;
          Index l = 0, r = width;
          while (l < i && l < ref.pos &&
                 s[i - 1 - l] == d.body[ref.pos - 1 - l])
            ++l;
          while (i + r < n && ref.pos + r < d.len && s[i + r] == t[r])
            ++r;
          if (l + r < min_length)
            continue;
          Hit hit{train, d.shard, d.number, d.field, i - l, ref.pos - l, r + l};
          auto &local = best[d.shard];
          if (local.length < hit.length)
            local = hit;
          auto &other = held[{d.shard, d.number}];
          if (other.length < hit.length)
            other = hit;
        }
      }
      for (const auto &item : best)
        item.second.write(training);
    }
  }
  for (const auto &item : held)
    item.second.write(evals);
  require(train && !eval.bad() && !input.bad() && training.flush() &&
              evals.flush(),
          "I/O error");
  std::cout << train << " training rows, " << held.size()
            << " held-out witnesses\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 5, "expected eval-fields ids.bin train.tsv held.tsv");
    require(std::endian::native == std::endian::little,
            "little-endian host required");
    std::ifstream eval(argv[1], std::ios::binary),
        input(argv[2], std::ios::binary);
    std::ofstream training(argv[3]), evals(argv[4]);
    require(eval && input && training && evals, "cannot open files");
    match_spans(eval, input, training, evals);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
