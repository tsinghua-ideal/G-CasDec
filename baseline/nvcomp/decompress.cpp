#include <iostream>

#include <boost/program_options.hpp>
#include <nvcomp.h>
#include <nvcomp/cascaded.hpp>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

int main(int argc, char **argv) {
  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("input,i", po::value<std::string>(), "Input file");
  desc.add_options()("output,o", po::value<std::string>(), "Output file");
  desc.add_options()("checksum,c",
                     "Enable checksum computation and verification during "
                     "compression and decompression");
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
    std::cerr << "Error: No input file specified." << std::endl;
    return 1;
  }
  auto compressed = casdec::readBufferFromFile(vm["input"].as<std::string>());

  nvcomp::ChecksumPolicy checksumPolicy = nvcomp::NoComputeNoVerify;
  if (vm.count("checksum")) {
    std::cerr << "Checksum enabled." << std::endl;
    checksumPolicy = nvcomp::ComputeAndVerifyIfPresent;
  }

  const auto chunkSize = 1 << 16;

  auto compressOpts = nvcompBatchedCascadedCompressDefaultOpts;
  // TODO: Support other data types.
  const auto dataType = NVCOMP_TYPE_INT;
  compressOpts.type = dataType;
  using DataType = int32_t;

  const auto decompressOpts = nvcompBatchedCascadedDecompressDefaultOpts;

  casdec::benchmark::Stream stream;

  auto manager = nvcomp::CascadedManager(
      chunkSize, compressOpts, decompressOpts, stream, checksumPolicy);

  size_t uncompressedSize;

  // Unbatched. Its performance sucks, so we do batched decompression later.
  {
    const auto decompressConfig = manager.configure_decompression(
        reinterpret_cast<const uint8_t *>(compressed.readDevice()));

    uncompressedSize = decompressConfig.decomp_data_size;

    auto decompressed = casdec::Buffer<uint8_t>(uncompressedSize);

    manager.decompress(
        decompressed.writeDevice(),
        reinterpret_cast<const uint8_t *>(compressed.readDevice()),
        decompressConfig);
    CASDEC_CHECK_CUDA(cudaStreamSynchronize(stream));

    if (vm.count("checksum")) {
      auto decompressStatus = *decompressConfig.get_status();
      if (decompressStatus == nvcompErrorBadChecksum) {
        throw std::runtime_error("Checksum incorrect.\n");
      }
    }
  }

  const size_t nVecDesired = casdec::benchmark::getDesiredNumVectors();

  const size_t numRows = uncompressedSize / sizeof(DataType);
  constexpr size_t kVecSize = 1024;
  const size_t nVec = (numRows + kVecSize - 1) / kVecSize;
  const size_t numRepetitions =
      std::min((nVecDesired + nVec - 1) / nVec, static_cast<size_t>(4096));

  const size_t nTup = nVec * kVecSize;
  const size_t decompressedSize = nTup * sizeof(DataType);
  auto decompressed =
      casdec::Buffer<uint8_t>(decompressedSize * numRepetitions);

  const size_t compressedSize = compressed.size();
  // Replicate compressed data if needed.
  auto [compressedReplicated, compressedSizeAligned] =
      casdec::replicateBuffer(compressed, numRepetitions, stream);

  std::vector<uint8_t *> decompressedPtrs(numRepetitions);
  std::vector<const uint8_t *> compressedPtrs(numRepetitions);
  for (size_t i = 0; i < numRepetitions; ++i) {
    decompressedPtrs[i] =
        reinterpret_cast<uint8_t *>(decompressed.writeDevice()) +
        i * decompressedSize;
    compressedPtrs[i] =
        reinterpret_cast<const uint8_t *>(compressedReplicated.readDevice()) +
        i * compressedSizeAligned;
  }

  auto decompressConfigs =
      manager.configure_decompression(compressedPtrs.data(), numRepetitions);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();
  auto bench = casdec::benchmark::benchmarkKernel(
      [&] {
        manager.decompress(decompressedPtrs.data(), compressedPtrs.data(),
                           decompressConfigs);
      },
      numTotalRuns, stream);

  // Time per repetition.
  auto time = bench / numRepetitions;
  // Processing speed in rows/s.
  auto speed = numRows / time * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = uncompressedSize / time / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = (compressedSize + uncompressedSize) / time / 1e6;

  std::cerr << "Decompression time: " << time << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Decompression throughput " << throughput << " GB/s"
            << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto file = std::ofstream(vm["output-benchmark"].as<std::string>());
    file << "time,speed,throughput,bandwidth,bench\n";
    file << time.average << "," << speed.average << "," << throughput.average
         << "," << bandwidth.average << "," << bench.average << "\n";
  }

  if (vm.count("output")) {
    std::filesystem::path outPath = vm["output"].as<std::string>();
    casdec::writeToFile(
        outPath, decompressed.readHostSpan().subspan(0, uncompressedSize));
  }
  return 0;
}
