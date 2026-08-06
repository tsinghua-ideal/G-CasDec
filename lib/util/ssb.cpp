#include <unordered_map>

#include "casdec/util/ssb.hpp"

namespace casdec::ssb::detail {

std::string innerJoinWithLo(std::string_view dataDir,
                            std::string_view colName) {
  std::string_view loKeyName;
  std::string_view joinKeyName;
  switch (colName[0]) {
  case 's': {
    loKeyName = "lo_suppkey"sv;
    joinKeyName = "s_suppkey"sv;
    break;
  }
  case 'c': {
    loKeyName = "lo_custkey"sv;
    joinKeyName = "c_custkey"sv;
    break;
  }
  case 'p': {
    loKeyName = "lo_partkey"sv;
    joinKeyName = "p_partkey"sv;
    break;
  }
  default:
    throw std::runtime_error("Cannot join column: " + std::string(colName));
  }

  auto resultBaseName = "LINEORDER" + lookup(colName);
  auto resultPath = std::filesystem::path(dataDir) / resultBaseName;
  if (std::filesystem::exists(resultPath)) {
    // Already exists.
    return resultBaseName;
  }

  using T = unsigned;

  // First build hash map from join key to column value.
  std::unordered_map<T, T> hashMap;
  {
    auto joinKey = loadColumn<T>(dataDir, joinKeyName);
    auto col = loadColumn<T>(dataDir, colName);
    if (joinKey.size() != col.size()) {
      throw std::runtime_error("Column size mismatch when joining " +
                               std::string(colName));
    }
    for (unsigned i = 0; i < joinKey.size(); ++i) {
      hashMap.try_emplace(joinKey[i], col[i]);
    }
  }

  // Then probe with lo_key to get the joined column.
  std::vector<T> result;
  auto loKey = loadColumn<T>(dataDir, loKeyName);
  result.reserve(loKey.size());
  for (auto key : loKey) {
    result.push_back(hashMap.at(key));
  }

  writeToFile(std::move(resultPath), std::span(result));
  return resultBaseName;
}

} // namespace casdec::ssb::detail
