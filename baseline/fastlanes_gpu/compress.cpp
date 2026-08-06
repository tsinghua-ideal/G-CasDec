#include <iostream>

#include <boost/program_options.hpp>

#include "casdec/util/io.hpp"
#include "casdec/util/tool.hpp"
#include "fls_gen/pack/pack.hpp"
#include "fls_gen/transpose/transpose.hpp"
#include "fls_gen/unrsum/unrsum.hpp"

#include "./common.hpp"

namespace {

PackResult pack(std::span<const unsigned> unencoded) {
  using T = decltype(unencoded)::value_type;

  const int bitwidth =
      unencoded.empty() ? 0 : std::bit_width(std::ranges::max(unencoded));
  const size_t nVec = (unencoded.size() + kVecSize - 1) / kVecSize;
  const size_t encodedVecWords = bitwidth * 32;
  const size_t encodedWords = nVec * encodedVecWords;

  std::vector<uint32_t> encoded(encodedWords);
  for (size_t vecId = 0; vecId < nVec; vecId++) {
    auto *out = encoded.data() + vecId * encodedVecWords;
    if (vecId == nVec - 1) {
      // Last vector
      std::vector<T> lastVec(kVecSize, 0);
      const size_t remain = unencoded.size() - vecId * kVecSize;
      std::copy_n(unencoded.subspan(vecId * kVecSize, remain).begin(), remain,
                  lastVec.begin());
      auto *in = lastVec.data();
      generated::pack::fallback::scalar::pack(in, out, bitwidth);
    } else {
      auto *in = unencoded.data() + vecId * kVecSize;
      generated::pack::fallback::scalar::pack(in, out, bitwidth);
    }
  }
  return {bitwidth, std::move(encoded)};
}

UnrsumResult unrsum(std::span<const uint32_t> unencoded) {
  const size_t nVec = (unencoded.size() + kVecSize - 1) / kVecSize;
  const size_t nBase = 32 * nVec;
  const size_t nTup = nVec * kVecSize;

  std::vector<uint32_t> base(nBase);
  std::vector<uint32_t> unrsumed(nTup);
  for (size_t vecId = 0; vecId < nVec; vecId++) {
    std::vector<uint32_t> transposed(kVecSize);
    if (vecId == nVec - 1) {
      // Last vector
      std::vector<uint32_t> lastVec(kVecSize, 0);
      const size_t remain = unencoded.size() - vecId * kVecSize;
      std::copy_n(unencoded.subspan(vecId * kVecSize, remain).begin(), remain,
                  lastVec.begin());
      // Pad with the last value
      auto pad = lastVec[remain - 1];
      std::fill(lastVec.begin() + remain, lastVec.end(), pad);
      auto *in = lastVec.data();
      generated::transpose::fallback::scalar::transpose_i(in,
                                                          transposed.data());
    } else {
      auto *in = unencoded.data() + vecId * kVecSize;
      generated::transpose::fallback::scalar::transpose_i(in,
                                                          transposed.data());
    }

    auto *baseOut = base.data() + vecId * 32;
    std::copy_n(transposed.data(), 32, baseOut);

    auto *unrsumedOut = unrsumed.data() + vecId * kVecSize;
    generated::unrsum::fallback::scalar::unrsum(transposed.data(), unrsumedOut);
  }

  auto packed = pack(std::span(unrsumed));
  return {
      packed.bitwidth,
      std::move(base),
      std::move(packed.encoded),
  };
}

} // namespace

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

  auto packed = pack(std::span(input));
  auto packedSize = packed.encodedBytes();
  std::cerr << "Packed data size: " << packedSize << std::endl;

  auto unrsumed = unrsum(std::span(packed.encoded));
  auto unrsumedSize = unrsumed.encodedBytes();
  std::cerr << "Unrsumed data size: " << unrsumedSize << std::endl;

  bool useUnrsum = false;
  size_t compressedSize = 0;
  if (unrsumedSize < packedSize) {
    std::cerr << "Using unrsum." << std::endl;
    useUnrsum = true;
    compressedSize = unrsumedSize;
  } else {
    std::cerr << "Using pack." << std::endl;
    compressedSize = packedSize;
  }

  std::cerr << "Compressed data size: " << compressedSize << std::endl;
  std::cerr << "Compression rate: "
            << static_cast<double>(compressedSize) / rawSize << std::endl;
  std::cerr << "Compression ratio: "
            << static_cast<double>(rawSize) / compressedSize << std::endl;

  if (!vm.count("output")) {
    std::cerr << "Error: No output file specified." << std::endl;
    return 1;
  }
  auto outDir = std::filesystem::path(vm["output"].as<std::string>());
  std::cerr << "Writing compressed output to " << outDir << std::endl;
  if (!std::filesystem::exists(outDir)) {
    std::filesystem::create_directories(outDir);
  }
  if (useUnrsum) {
    unrsumed.write(input.size(), outDir);
  } else {
    packed.write(input.size(), outDir);
  }
  return 0;
}
