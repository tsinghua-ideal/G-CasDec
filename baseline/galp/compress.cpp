#include <filesystem>
#include <iostream>

#include <boost/program_options.hpp>

#include "codec.hpp"

int main(int argc, char **argv) {
  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input f32 file");
  desc.add_options()("output,o", po::value<std::string>(), "Output directory");

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }
  if (!vm.count("input")) {
    std::cerr << "Error: No input file specified." << std::endl;
    return 1;
  }
  if (!vm.count("output")) {
    std::cerr << "Error: No output directory specified." << std::endl;
    return 1;
  }

  const auto inputPath = std::filesystem::path(vm["input"].as<std::string>());
  const auto outputDir = std::filesystem::path(vm["output"].as<std::string>());
  auto input = galp::readFloatFile(inputPath);
  const auto rawSize = input.size() * sizeof(float);
  std::cerr << "Raw data size: " << rawSize << std::endl;

  auto column = galp::encodeFloatColumn(input);
  galp::writeColumn(column, outputDir);

  std::cerr << "G-ALP vectors: " << column.nVecs << std::endl;
  std::cerr << "G-ALP exceptions: " << column.nExceptions << std::endl;
  std::cerr << "Compressed data size: " << column.compressedSizeBytes
            << std::endl;
  std::cerr << "Compression rate: "
            << static_cast<double>(column.compressedSizeBytes) / rawSize
            << std::endl;
  std::cerr << "Compression ratio: "
            << static_cast<double>(rawSize) / column.compressedSizeBytes
            << std::endl;

  return 0;
}
