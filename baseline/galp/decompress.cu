#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>

#include <boost/program_options.hpp>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/io.hpp"

#include "codec.hpp"
#include "device_column.cuh"
#include "engine/kernels.cuh"

int main(int argc, char **argv) {
  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input directory");
  desc.add_options()("output,o", po::value<std::string>(), "Output f32 file");
  desc.add_options()("output-benchmark", po::value<std::string>(),
                     "Output benchmark result file");

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }
  if (!vm.count("input")) {
    std::cerr << "Error: No input directory specified." << std::endl;
    return 1;
  }

  casdec::benchmark::Stream stream;
  auto column = galp::readColumn(vm["input"].as<std::string>());

  const std::size_t nVecDesired = casdec::benchmark::getDesiredNumVectors();
  const auto numRepetitions =
      std::min((nVecDesired + column.nVecs - 1) / column.nVecs,
               static_cast<std::size_t>(4096));

  galp::DeviceColumn deviceColumn(column, numRepetitions, stream);
  const auto view = deviceColumn.view();

  casdec::Buffer<float> decompressed(column.nEncodedValues * numRepetitions);

  constexpr unsigned kUnpackNVectors = 1;
  constexpr unsigned kUnpackNValues = 1;
  const unsigned nBlocks = galp::kernels::getNumBlocks(column.nVecs);
  const unsigned nThreadsPerBlock = galp::kernels::getNumThreadsPerBlock();

  const auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();
  auto bench = casdec::benchmark::benchmarkKernel(
      [&] {
        using Decompressor = galp::kernels::ALPExtendedDecompressor<
            float, kUnpackNVectors>;
        galp::kernels::device::decompress_column<
            float, kUnpackNVectors, kUnpackNValues, Decompressor>
            <<<dim3(nBlocks, numRepetitions), nThreadsPerBlock, 0, stream>>>(
                view, decompressed.writeDevice(), column.nEncodedValues);
      },
      numTotalRuns, stream);

  const auto time = bench / numRepetitions;
  const auto speed = column.nValues / time * 1e3;
  const auto throughput = column.nValues * sizeof(float) / time / 1e6;
  const auto bandwidth =
      (column.compressedSizeBytes + column.nValues * sizeof(float)) / time /
      1e6;
  std::cerr << "Decompression time: " << time << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Decompression throughput " << throughput << " GB/s"
            << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto file = std::ofstream(vm["output-benchmark"].as<std::string>());
    file << "time,speed,throughput,bandwidth,bench\n";
    file << time.average << "," << speed.average << ","
         << throughput.average << "," << bandwidth.average << ","
         << bench.average << "\n";
  }

  if (vm.count("output")) {
    casdec::writeToFile(std::filesystem::path(vm["output"].as<std::string>()),
                        decompressed.readHostSpan().subspan(0, column.nValues));
  }

  return 0;
}
