#include <algorithm>
#include <execution>
#include <iostream>
#include <vector>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/util/io.hpp"
#include "casdec/util/ssb.hpp"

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
  general.add_options()("show-input-path", "Only show the input file path");
  general.add_options()("output,o", po::value<std::string>(), "Output file");
  general.add_options()("checksum", "Compute sum of the data");

  po::options_description functionalities("Functionality options");
  functionalities.add_options()("sort", "Sort data");

  po::options_description desc("Options");
  desc.add(general).add(functionalities);

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }

  std::vector<unsigned> data;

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
    if (vm.count("show-input-path")) {
      std::cout << inPath.string() << std::endl;
      return 0;
    }
    // TODO: Support other data types.
    data = casdec::readFromFile<unsigned>(inPath);
  } else {
    std::cerr << "Error: No input file specified." << std::endl;
    return 1;
  }

  auto rawSize = data.size() * sizeof(decltype(data)::value_type);
  std::cerr << "Raw data size: " << rawSize << std::endl;

  if (vm.count("sort")) {
    std::sort(std::execution::par, data.begin(), data.end());
    // std::ranges::sort(data);
  }

  if (vm.count("checksum")) {
    long long sum = 0;
    for (auto value : data) {
      sum += value;
    }
    std::cerr << "Checksum: " << sum << std::endl;
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    casdec::writeToFile(outPath, std::span(data));
  } else {
    for (auto value : data) {
      std::cout << value << '\n';
    }
  }

  return 0;
}
