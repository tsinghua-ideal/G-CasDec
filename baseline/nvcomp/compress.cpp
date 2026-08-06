#include <iostream>

#include <boost/program_options.hpp>
#include <nvcomp.h>
#include <nvcomp/cascaded.hpp>

#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/io.hpp"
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
  auto input = casdec::readBufferFromFile(vm["input"].as<std::string>());
  const auto rawSize = input.sizeBytes();
  std::cerr << "Raw data size: " << rawSize << std::endl;

  nvcomp::ChecksumPolicy checksumPolicy = nvcomp::NoComputeNoVerify;
  if (vm.count("checksum")) {
    std::cerr << "Checksum enabled." << std::endl;
    checksumPolicy = nvcomp::ComputeAndVerifyIfPresent;
  }

  const auto chunkSize = 1 << 16;

  auto defaultCompressOpts = nvcompBatchedCascadedCompressDefaultOpts;
  // TODO: Support other data types.
  const auto dataType = NVCOMP_TYPE_INT;
  defaultCompressOpts.type = dataType;

  const auto decompressOpts = nvcompBatchedCascadedDecompressDefaultOpts;

  casdec::benchmark::Stream stream;

  // RLE, Delta; BitPacking is always performed.
  // Try different combinations, to find the best one.
  constexpr std::pair<int, int> configs[] = {
      {0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 1}, {1, 2},
  };

  size_t compressedSize = std::numeric_limits<size_t>::max();
  casdec::Buffer<uint8_t> output;
  std::pair<int, int> best = {-1, -1};

  size_t *outputSize;
  CASDEC_CHECK_CUDA(cudaMallocManaged(&outputSize, sizeof(size_t)));

  for (const auto &config : configs) {
    const auto &[numRLEs, numDeltas] = config;
    auto compressOpts = defaultCompressOpts;
    compressOpts.num_RLEs = numRLEs;
    compressOpts.num_deltas = numDeltas;

    auto manager = nvcomp::CascadedManager(
        chunkSize, compressOpts, decompressOpts, stream, checksumPolicy);

    const auto compressConfig = manager.configure_compression(rawSize);

    auto trial =
        casdec::Buffer<uint8_t>(compressConfig.max_compressed_buffer_size);

    manager.compress(reinterpret_cast<const uint8_t *>(input.readDevice()),
                     trial.writeDevice(), compressConfig, outputSize);
    CASDEC_CHECK_CUDA(cudaStreamSynchronize(stream));

    std::cerr << "Trial with numRLEs = " << numRLEs
              << ", numDeltas = " << numDeltas
              << ": compressed size = " << *outputSize << std::endl;

    if (*outputSize < compressedSize) {
      compressedSize = *outputSize;
      output = std::move(trial);
      best = config;
    }
  }

  CASDEC_CHECK_CUDA(cudaFree(outputSize));

  std::cerr << "Best config: numRLEs = " << best.first
            << ", numDeltas = " << best.second << std::endl;
  std::cerr << "Compressed data size: " << compressedSize << std::endl;
  std::cerr << "Compression rate: "
            << static_cast<double>(compressedSize) / rawSize << std::endl;
  std::cerr << "Compression ratio: "
            << static_cast<double>(rawSize) / compressedSize << std::endl;

  if (vm.count("output")) {
    auto outPath = vm["output"].as<std::string>();
    std::cerr << "Writing compressed output to " << outPath << std::endl;
    casdec::writeToFile(outPath,
                        output.readHostSpan().subspan(0, compressedSize));
  } else {
    std::cout.write(reinterpret_cast<const char *>(output.readHost()),
                    compressedSize);
  }

  return 0;
}
