#include <iostream>

#include <boost/program_options.hpp>

#include "casdec/util/io.hpp"
#include "casdec/util/tool.hpp"

#include "common.hpp"

int main(int argc, char **argv) {
  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input file");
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
  auto input = casdec::readFromFile<unsigned>(vm["input"].as<std::string>());
  const auto rawSize = std::span(input).size_bytes();
  std::cerr << "Raw data size: " << rawSize << std::endl;

  if (!vm.count("output")) {
    std::cerr << "Error: No output file specified." << std::endl;
    return 1;
  }
  auto outDir = std::filesystem::path(vm["output"].as<std::string>());
  std::cerr << "Writing compressed output to " << outDir << std::endl;
  if (!std::filesystem::exists(outDir)) {
    std::filesystem::create_directories(outDir);
  }

  auto binpacked = run_binpack(input);
  auto binSize = binpacked.arr_byte_size;
  auto deltaBinpacked = run_deltabinpack(input);
  auto dbinSize = deltaBinpacked.arr_byte_size;
  auto rleBinpacked = run_rlebinpack(input);
  auto rbinSize = rleBinpacked[0].arr_byte_size + rleBinpacked[1].arr_byte_size;

  const char *method;
  unsigned compressedSize = 0;

  if (binSize <= dbinSize && binSize <= rbinSize) {
    std::cerr << "Using BinPack." << std::endl;
    compressedSize = binSize;
    method = "bin";
    storeEncodedColumn(method, outDir, binpacked);
  } else if (dbinSize <= binSize && dbinSize <= rbinSize) {
    std::cerr << "Using Delta BinPack." << std::endl;
    compressedSize = dbinSize;
    method = "dbin";
    storeEncodedColumn(method, outDir, deltaBinpacked);
  } else {
    std::cerr << "Using RLE BinPack." << std::endl;
    compressedSize = rbinSize;
    method = "rbin";
    storeEncodedColumn("valbin", outDir, rleBinpacked[0]);
    storeEncodedColumn("rlbin", outDir, rleBinpacked[1]);
  }

  {
    auto metadataFile = outDir / "metadata.txt";
    std::ofstream metadata(metadataFile);
    metadata << input.size() << std::endl;
    metadata << method << std::endl;
  }

  std::cerr << "Compressed data size: " << compressedSize << std::endl;
  std::cerr << "Compression rate: "
            << static_cast<double>(compressedSize) / rawSize << std::endl;
  std::cerr << "Compression ratio: "
            << static_cast<double>(rawSize) / compressedSize << std::endl;

  return 0;
}
