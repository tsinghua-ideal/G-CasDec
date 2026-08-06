#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>

#include <boost/interprocess/file_mapping.hpp>
#include <boost/interprocess/mapped_region.hpp>
#include <boost/program_options.hpp>

namespace ip = boost::interprocess;
namespace po = boost::program_options;

namespace {

struct MappedFile {
  ip::file_mapping mapping;
  ip::mapped_region region;

  MappedFile(const char *filePath)
      : mapping(filePath, ip::read_only), region(mapping, ip::read_only) {}

  const char *data() const {
    return static_cast<const char *>(region.get_address());
  }
  size_t size() const { return region.get_size(); }

  std::string_view asStringView() const {
    return std::string_view(data(), size());
  }
};

constexpr char kRowDelimiter = '\n';
constexpr char kColumnDelimiter = '|';

constexpr std::string_view getColumn(std::string_view row,
                                     size_t columnNumber) {
  size_t start = 0;
  size_t end = 0;
  size_t currentColumn = 0;

  while (end != std::string_view::npos) {
    end = row.find(kColumnDelimiter, start);
    if (currentColumn == columnNumber) {
      if (end == std::string_view::npos) {
        return row.substr(start);
      }
      return row.substr(start, end - start);
    }
    start = (end == std::string_view::npos) ? end : end + 1;
    ++currentColumn;
  }
  return std::string_view(); // not found
}
static_assert(getColumn("a|b|c|d", 2) == "c");
static_assert(getColumn("a|b|c|d", 0) == "a");
static_assert(getColumn("a|b|c|d", 3) == "d");
static_assert(getColumn("a|b|c|d", 4) == "");

void writeUint32Le(std::ofstream &out, uint32_t v) {
  char buf[4];
  buf[0] = static_cast<char>(v & 0xFF);
  buf[1] = static_cast<char>((v >> 8) & 0xFF);
  buf[2] = static_cast<char>((v >> 16) & 0xFF);
  buf[3] = static_cast<char>((v >> 24) & 0xFF);
  out.write(buf, 4);
}

void writeInt32Le(std::ofstream &out, int32_t value) {
  writeUint32Le(out, static_cast<uint32_t>(value));
}

void writeFloat32Le(std::ofstream &out, float value) {
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  writeUint32Le(out, bits);
}

template <typename T>
bool parseValue(std::string_view raw, T &value);

template <>
bool parseValue<int32_t>(std::string_view raw, int32_t &value) {
  long long tmp = 0;
  auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), tmp);
  if (ec != std::errc() || ptr != raw.data() + raw.size()) {
    return false;
  }
  if (tmp < std::numeric_limits<int32_t>::min() ||
      tmp > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  value = static_cast<int32_t>(tmp);
  return true;
}

template <>
bool parseValue<float>(std::string_view raw, float &value) {
  auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), value);
  return ec == std::errc() && ptr == raw.data() + raw.size();
}

void writeBinaryValue(std::ofstream &out, int32_t value) {
  writeInt32Le(out, value);
}

void writeBinaryValue(std::ofstream &out, float value) {
  writeFloat32Le(out, value);
}

enum class OutputType { Int32, Float32 };

OutputType parseOutputType(std::string_view raw) {
  if (raw == "int32") {
    return OutputType::Int32;
  }
  if (raw == "float32") {
    return OutputType::Float32;
  }
  throw std::invalid_argument("unknown output type");
}

template <typename T>
int extractColumnToBinary(const std::string &csvFile, size_t columnNumber,
                          const std::string &outputFile) {
  auto inFile = MappedFile(csvFile.c_str());
  auto in = inFile.asStringView();
  auto out = std::ofstream(outputFile, std::ios::binary);
  if (!out) {
    std::cerr << "Failed to open output file: " << outputFile << "\n";
    return 1;
  }

  int64_t numLines = 0;
  int64_t numNulls = 0;
  bool hasNullValue = false;
  T nullValue = 0;
  size_t pendingNulls = 0;

  for (const auto rowRange : in | std::views::split(kRowDelimiter)) {
    auto row = std::string_view(std::ranges::data(rowRange),
                                std::ranges::size(rowRange));
    if (row.empty())
      continue; // skip empty lines
    ++numLines;
    auto raw = getColumn(row, columnNumber);
    if (raw.empty()) {
      std::cerr << "On line " << numLines << ": missing column " << columnNumber
                << ".\n";
      return 1;
    }

    if (raw == "null") {
      ++numNulls;
      if (hasNullValue) {
        // use previous non-null value immediately
        writeBinaryValue(out, nullValue);
      } else {
        // defer writing until we find a non-null value
        ++pendingNulls;
      }
    } else {
      T val = 0;
      if (!parseValue<T>(raw, val)) {
        std::cerr << "On line " << numLines << ": invalid value '" << raw
                  << "'.\n";
        return 1;
      }
      // update nullValue if first non-null found
      if (!hasNullValue) {
        nullValue = val;
        hasNullValue = true;
      }
      // write pending nulls + current value
      for (size_t i = 0; i < pendingNulls; ++i)
        writeBinaryValue(out, nullValue);
      writeBinaryValue(out, val);
      pendingNulls = 0;
    }
  }

  // If there are still pending nulls at the end, the whole column (or tail) is
  // null.
  for (size_t i = 0; i < pendingNulls; ++i) {
    writeBinaryValue(out, T{0});
  }

  std::cerr << "Processed " << numLines << " lines, with "
            << (numLines - numNulls) << " values and " << numNulls
            << " nulls.\n";
  return 0;
}

int extractColumnToBinary(const std::string &csvFile, size_t columnNumber,
                          const std::string &outputFile,
                          OutputType outputType) {
  switch (outputType) {
  case OutputType::Int32:
    return extractColumnToBinary<int32_t>(csvFile, columnNumber, outputFile);
  case OutputType::Float32:
    return extractColumnToBinary<float>(csvFile, columnNumber, outputFile);
  }
  return 1;
}

int extractColumnToCsv(const std::string &csvFile, size_t columnNumber,
                       const std::string &outputFile) {
  auto inFile = MappedFile(csvFile.c_str());
  auto in = inFile.asStringView();
  auto out = std::ofstream(outputFile);
  if (!out) {
    std::cerr << "Failed to open output file: " << outputFile << "\n";
    return 1;
  }

  for (const auto rowRange : in | std::views::split(kRowDelimiter)) {
    auto row = std::string_view(std::ranges::data(rowRange),
                                std::ranges::size(rowRange));
    if (row.empty())
      continue; // skip empty lines
    auto raw = getColumn(row, columnNumber);
    if (raw.empty()) {
      std::cerr << "On line " << row << ": missing column " << columnNumber
                << ".\n";
      return 1;
    }
    out << raw << '\n';
  }

  return 0;
}

} // namespace

int main(int argc, char **argv) {
  po::options_description desc("Allowed options");
  desc.add_options()("help,h", "produce help message")(
      "output-csv", po::bool_switch()->default_value(false),
      "If set, output as CSV text file instead of binary")(
      "type", po::value<std::string>()->default_value("int32"),
      "Binary output type: int32 or float32")(
      "csv_file", po::value<std::string>(), "Path to the input CSV file.")(
      "column_number", po::value<size_t>(),
      "Column number to extract (0-based index).")(
      "output_file", po::value<std::string>(), "Path to the output file.");

  po::positional_options_description p;
  p.add("csv_file", 1);
  p.add("column_number", 1);
  p.add("output_file", 1);

  po::variables_map vm;
  po::store(
      po::command_line_parser(argc, argv).options(desc).positional(p).run(),
      vm);
  po::notify(vm);

  if (vm.count("help") || !vm.count("csv_file") || !vm.count("column_number") ||
      !vm.count("output_file")) {
    std::cerr << "Usage: extract_column <csv_file> <column_number> "
                 "<output_file> [--output-csv] [--type int32|float32]\n\n";
    std::cerr << desc << "\n";
    return 0;
  }

  const std::string csvFile = vm["csv_file"].as<std::string>();
  const size_t columnNumber = vm["column_number"].as<size_t>();
  const std::string outputFile = vm["output_file"].as<std::string>();
  const bool outputCsv = vm["output-csv"].as<bool>();
  OutputType outputType;
  try {
    outputType = parseOutputType(vm["type"].as<std::string>());
  } catch (const std::invalid_argument &) {
    std::cerr << "Invalid --type. Expected int32 or float32.\n";
    return 1;
  }

  if (outputCsv) {
    return extractColumnToCsv(csvFile, columnNumber, outputFile);
  }
  return extractColumnToBinary(csvFile, columnNumber, outputFile, outputType);
}
