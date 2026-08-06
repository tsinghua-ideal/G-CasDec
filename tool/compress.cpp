#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/casdec.hpp"
#include "casdec/storage/printer.hpp"
#include "casdec/util/datagen.hpp"
#include "casdec/util/ssb.hpp"
#include "casdec/util/statistics.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description general("General options");
  general.add_options()("help,h", "Print help message");
  general.add_options()("input", po::value<std::string>(), "Input file");
  general.add_options()("input-ssb-dir", po::value<std::string>(),
                        "SSB input data directory");
  general.add_options()("input-ssb-column", po::value<std::string>(),
                        "SSB input column name");
  general.add_options()("output-uncompressed", po::value<std::string>(),
                        "Output file for uncompressed data");
  general.add_options()("output,o", po::value<std::string>(), "Output file");
  general.add_options()("update-plan",
                        "Update the plan in the compressed data, without "
                        "needing to redo the full compression");
  general.add_options()("preview", "Print preview of the data");
  general.add_options()("checksum", "Compute sum of the data");
  general.add_options()("output-statistics", po::value<std::string>(),
                        "Output statistics file");

  po::options_description comp("Compression options");
  comp.add_options()(
      "allow", po::value<std::vector<std::string>>(),
      "Allowed compression schemes; if this is specified, only the allowed "
      "schemes will be used, otherwise all schemes are allowed by default");
  comp.add_options()("type", po::value<std::string>()->default_value("int32"),
                     "Logical input type: int32 or float32");
  comp.add_options()("disallow", po::value<std::vector<std::string>>(),
                     "Disallowed compression schemes");
  comp.add_options()("no-cascading", "Disable cascading compression");
  comp.add_options()("fastlanes-cpu-trees",
                     "Restrict cascading to FastLanes-CPU int32 tree shapes "
                     "supported by CasDec");
  comp.add_options()("custom", po::value<std::string>(),
                     "Custom compression scheme");
  comp.add_options()("print", po::value<size_t>(),
                     "Print preview for given number of chunks. 0 for all.");

  po::options_description generate("Generation options");
  generate.add_options()("generate,g",
                         "Generate data instead of reading from file.");
  generate.add_options()("iota", "Generate consecutive integers");
  generate.add_options()("bitpack", po::value<unsigned>(),
                         "Generate bitpack data with given width");
  generate.add_options()("delta", po::value<unsigned>(),
                         "Generate delta-encodable data, the deltas of which "
                         "can be bit-packed into the given width");
  generate.add_options()("rle", po::value<unsigned>(),
                         "Generate fastlanes-rle-encodable data, with the "
                         "given value as the average running length");
  generate.add_options()("rows", po::value<size_t>(),
                         "Number of generated rows");

  po::options_description desc("Options");
  desc.add(general).add(comp).add(generate);

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }

  if (vm.count("update-plan")) {
    if (!vm.count("output")) {
      std::cerr << "Error: Output file must be specified when updating plan."
                << std::endl;
      return 1;
    }
    std::filesystem::path outPath = vm["output"].as<std::string>();
    auto output = casdec::readFromFile<std::byte>(outPath);
    casdec::plan::attachPlanToColumn(output.data());
    casdec::writeToFile(outPath, std::span(output));
    std::cerr << "Updated plan in " << outPath << std::endl;
    casdec::statistics::logCompressionStatistics();
    if (vm.count("output-statistics")) {
      std::filesystem::path statsPath =
          vm["output-statistics"].as<std::string>();
      std::ofstream statsFile(statsPath);
      casdec::statistics::writeCompressionStatistics(statsFile);
    }
    return 0;
  }

  auto logicalType = casdec::parseLogicalType(vm["type"].as<std::string>());

  static_assert(sizeof(std::uint32_t) ==
                casdec::CompressionDefaults::kElementSize);
  std::vector<std::uint32_t> data;

  if (vm.count("input") || vm.count("input-ssb-dir")) {
    std::filesystem::path inPath;
    if (vm.count("input")) {
      inPath = vm["input"].as<std::string>();
    } else {
      inPath =
          casdec::ssb::getColumnPath(vm["input-ssb-dir"].as<std::string>(),
                                     vm["input-ssb-column"].as<std::string>());
    }
    std::cerr << "Reading input from " << inPath << std::endl;
    data = casdec::readFromFile<std::uint32_t>(std::move(inPath));
  } else if (vm.count("generate")) {
    if (logicalType != casdec::LogicalType::Int32) {
      std::cerr << "Error: --generate currently supports only int32."
                << std::endl;
      return 1;
    }
    auto rows = vm["rows"].as<size_t>();
    data.resize(rows);
    std::mt19937_64 rng(42);
    unsigned sum = 0;
    if (vm.count("iota")) {
      sum = casdec::datagen::iota(std::span(data));
    } else if (vm.count("bitpack")) {
      unsigned w = vm["bitpack"].as<unsigned>();
      sum = casdec::datagen::bitpack(std::span(data), w, true, rng);
    } else if (vm.count("delta")) {
      unsigned w = vm["delta"].as<unsigned>();
      sum = casdec::datagen::delta(std::span(data), w, rng);
    } else if (vm.count("rle")) {
      unsigned length = vm["rle"].as<unsigned>();
      sum = casdec::datagen::rle(std::span(data), length, rng);
    } else {
      std::cerr << "Error: No generation scheme selected." << std::endl;
      return 1;
    }
    std::cerr << "Generated data sum: " << sum << std::endl;
  } else {
    std::cerr << "Error: No input file specified." << std::endl;
    return 1;
  }

  if (vm.count("preview")) {
    std::cerr << "Preview: ";
    for (auto value : data | std::views::take(10)) {
      if (logicalType == casdec::LogicalType::Float32) {
        std::cerr << std::bit_cast<float>(value) << ' ';
      } else {
        std::cerr << std::bit_cast<std::int32_t>(value) << ' ';
      }
    }
    std::cerr << std::endl;
  }

  if (vm.count("checksum")) {
    if (logicalType == casdec::LogicalType::Float32) {
      double sum = std::accumulate(data.begin(), data.end(), 0.0,
                                   [](double acc, uint32_t val) {
                                     return acc + std::bit_cast<float>(val);
                                   });
      std::cerr << "Checksum: " << sum << std::endl;
    } else {
      long long sum = std::accumulate(
          data.begin(), data.end(), 0LL, [](long long acc, uint32_t val) {
            return acc + std::bit_cast<int32_t>(val);
          });
      std::cerr << "Checksum: " << sum << std::endl;
    }
  }

  auto rawSize = data.size() * sizeof(decltype(data)::value_type);
  std::cerr << "Raw data size: " << rawSize << std::endl;
  std::vector<std::uint32_t> preprocessed(
      casdec::fallback::preprocessColumnRows(data.size()));
  auto preprocessedSize =
      preprocessed.size() * sizeof(decltype(preprocessed)::value_type);
  std::cerr << "Preprocessed data size: " << preprocessedSize << std::endl;
  casdec::fallback::preprocessColumn(data, preprocessed.data());

  if (vm.count("output-uncompressed")) {
    std::filesystem::path outPath = vm["output-uncompressed"].as<std::string>();
    casdec::writeToFile(outPath, std::span(preprocessed));
  }

  casdec::CascadingCompressionOptions options =
      casdec::CascadingCompressionOptions::cascading();
  if (vm.count("allow")) {
    auto allowedSchemesStr = vm["allow"].as<std::vector<std::string>>();
    for (const auto &schemeStr : allowedSchemesStr) {
      auto scheme = casdec::parseScheme(schemeStr);
      options.allow(scheme);
      std::cerr << "Allowed scheme: " << casdec::getSchemeName(scheme)
                << std::endl;
    }
  }
  if (vm.count("disallow")) {
    auto disallowedSchemesStr = vm["disallow"].as<std::vector<std::string>>();
    for (const auto &schemeStr : disallowedSchemesStr) {
      auto scheme = casdec::parseScheme(schemeStr);
      options.disallow(scheme);
      std::cerr << "Disallowed scheme: " << casdec::getSchemeName(scheme)
                << std::endl;
    }
  }
  auto numExclusiveCompressionModes = vm.count("no-cascading") +
                                      vm.count("fastlanes-cpu-trees") +
                                      vm.count("custom");
  if (numExclusiveCompressionModes > 1) {
    std::cerr << "Error: --no-cascading, --fastlanes-cpu-trees, and "
                 "--custom are mutually exclusive."
              << std::endl;
    return 1;
  }
  if (vm.count("no-cascading")) {
    std::cerr << "Cascading compression disabled." << std::endl;
    options.kind = casdec::CascadingCompressionOptions::NonCascading();
  } else if (vm.count("fastlanes-cpu-trees")) {
    std::cerr << "Restricting cascading to FastLanes-CPU int32 tree shapes."
              << std::endl;
    options.kind = casdec::CascadingCompressionOptions::FastLanesCpuTrees();
  } else if (vm.count("custom")) {
    auto schemesStr = vm["custom"].as<std::string>();
    std::cerr << "Custom compression schemes: ";
    auto schemes = casdec::parseSchemes(schemesStr);
    for (auto scheme : schemes) {
      std::cerr << casdec::getSchemeName(scheme) << ' ';
    }
    std::cerr << std::endl;
    options.kind =
        casdec::CascadingCompressionOptions::Custom(std::move(schemes));
  }
  casdec::BasicCompressionOptions basicOptions;
  basicOptions.numRows = data.size();
  basicOptions.elementSize = sizeof(decltype(data)::value_type);
  basicOptions.logicalType = logicalType;
  auto result = casdec::fallback::compress(
      reinterpret_cast<const std::byte *>(preprocessed.data()), basicOptions,
      options);
  const auto compressedSize = result.size();
  std::cerr << "Compressed data size: " << compressedSize << std::endl;
  std::cerr << "Compression rate: "
            << static_cast<double>(compressedSize) / rawSize << std::endl;
  std::cerr << "Compression ratio: "
            << static_cast<double>(rawSize) / compressedSize << std::endl;

  casdec::statistics::logCompressionStatistics();

  if (vm.count("output-statistics")) {
    std::filesystem::path statsPath = vm["output-statistics"].as<std::string>();
    std::ofstream statsFile(statsPath);
    casdec::statistics::writeCompressionStatistics(statsFile);
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    casdec::writeToFile(outPath, std::span(result));
  } else {
    std::cout.write(reinterpret_cast<const char *>(result.data()),
                    result.size());
  }

  if (vm.count("print")) {
    size_t chunks = vm["print"].as<size_t>();
    if (chunks == 0) {
      chunks = std::numeric_limits<size_t>::max();
    }
    casdec::column::Printer(result, stderr).print(chunks);
  }

  return 0;
}
