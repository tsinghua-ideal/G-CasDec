#pragma once

#include <cassert>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "./io.hpp"

namespace casdec::ssb {

namespace detail {

using std::string_view_literals::operator""sv;

inline std::string_view lineorder[] = {
    "lo_orderkey"sv,      "lo_linenumber"sv,    "lo_custkey"sv,
    "lo_partkey"sv,       "lo_suppkey"sv,       "lo_orderdate"sv,
    "lo_orderpriority"sv, "lo_shippriority"sv,  "lo_quantity"sv,
    "lo_extendedprice"sv, "lo_ordtotalprice"sv, "lo_discount"sv,
    "lo_revenue"sv,       "lo_supplycost"sv,    "lo_tax"sv,
    "lo_commitdate"sv,    "lo_shipmode"sv,
};

inline std::string_view part[] = {
    "p_partkey"sv, "p_name"sv, "p_mfgr"sv, "p_category"sv,  "p_brand1"sv,
    "p_color"sv,   "p_type"sv, "p_size"sv, "p_container"sv,
};

inline std::string_view supplier[] = {
    "s_suppkey"sv, "s_name"sv,   "s_address"sv, "s_city"sv,
    "s_nation"sv,  "s_region"sv, "s_phone"sv,
};

inline std::string_view customer[] = {
    "c_custkey"sv, "c_name"sv,   "c_address"sv, "c_city"sv,
    "c_nation"sv,  "c_region"sv, "c_phone"sv,   "c_mktsegment"sv,
};
inline std::string_view date[] = {
    "d_datekey"sv,
    "d_date"sv,
    "d_dayofweek"sv,
    "d_month"sv,
    "d_year"sv,
    "d_yearmonthnum"sv,
    "d_yearmonth"sv,
    "d_daynuminweek"sv,
    "d_daynuminmonth"sv,
    "d_daynuminyear"sv,
    "d_sellingseason"sv,
    "d_lastdayinweekfl"sv,
    "d_lastdayinmonthfl"sv,
    "d_holidayfl"sv,
    "d_weekdayfl"sv,
};

inline int indexOf(std::span<std::string_view> arr, std::string_view val) {
  auto res = std::ranges::find(arr, val);
  if (res == arr.end()) {
    return -1;
  }
  return std::ranges::distance(arr.begin(), res);
}

inline int indexOfChecked(std::span<std::string_view> arr,
                          std::string_view val) {
  int index = indexOf(arr, val);
  if (index == -1) {
    throw std::runtime_error("Unknown column name: " + std::string(val));
  }
  return index;
}

inline std::string lookup(std::string_view colName) {
  switch (colName[0]) {
  case 'l': {
    int index = indexOf(lineorder, colName);
    if (index == -1) {
      // This may be a flattened column name like "lo_p_brand1"
      if (!colName.starts_with("lo_"))
        throw std::runtime_error("Unknown column name: " +
                                 std::string(colName));
      return {};
    }
    return "LINEORDER" + std::to_string(index);
  }
  case 's': {
    int index = indexOfChecked(supplier, colName);
    return "SUPPLIER" + std::to_string(index);
  }
  case 'c': {
    int index = indexOfChecked(customer, colName);
    return "CUSTOMER" + std::to_string(index);
  }
  case 'p': {
    int index = indexOfChecked(part, colName);
    return "PART" + std::to_string(index);
  }
  case 'd': {
    int index = indexOfChecked(date, colName);
    return "DDATE" + std::to_string(index);
  }
  default:
    throw std::runtime_error("Unknown column name: " + std::string(colName));
  }
}

std::string innerJoinWithLo(std::string_view dataDir, std::string_view colName);

} // namespace detail

inline std::filesystem::path getColumnPath(std::string_view dataDir,
                                           std::string_view colName) {
  std::filesystem::path filename = dataDir;
  auto colFilename = detail::lookup(colName);
  if (colFilename.empty()) {
    // Need to perform join to get this column.
    // Remove "lo_" prefix.
    auto subColName = colName.substr(sizeof("lo_") - 1);
    colFilename = detail::innerJoinWithLo(dataDir, subColName);
  }
  filename /= colFilename;
  return filename;
}

template <typename T>
inline std::vector<T> loadColumn(std::string_view dataDir,
                                 std::string_view colName) {
  return readFromFile<T>(getColumnPath(dataDir, colName));
}

} // namespace casdec::ssb
