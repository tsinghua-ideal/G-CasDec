#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./q11.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("lo-orderdate", po::value<std::string>(),
                     "Compressed lo_orderdate file");
  desc.add_options()("lo-discount", po::value<std::string>(),
                     "Compressed lo_discount file");
  desc.add_options()("lo-quantity", po::value<std::string>(),
                     "Compressed lo_quantity file");
  desc.add_options()("uncompressed-lo-extendedprice", po::value<std::string>(),
                     "Uncompressed lo_extendedprice file");
  desc.add_options()("output-benchmark", po::value<std::string>(),
                     "Output benchmark result file");

  po::variables_map vm;
  po::store(po::parse_command_line(argc, argv, desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cerr << desc << std::endl;
    return 0;
  }

  auto compressedLoOrderdate =
      casdec::readBufferFromFile(vm["lo-orderdate"].as<std::string>());
  auto compressedLoDiscount =
      casdec::readBufferFromFile(vm["lo-discount"].as<std::string>());
  auto compressedLoQuantity =
      casdec::readBufferFromFile(vm["lo-quantity"].as<std::string>());
  auto uncompressedLoExtendedPrice = casdec::readBufferFromFile(
      vm["uncompressed-lo-extendedprice"].as<std::string>());

  // Copy to GPU.
  compressedLoOrderdate.sync();
  compressedLoDiscount.sync();
  compressedLoQuantity.sync();
  uncompressedLoExtendedPrice.sync();

  // Read metadata.
  std::vector<const std::byte *> compressedColumns = {
      compressedLoOrderdate.readHost(),
      compressedLoDiscount.readHost(),
      compressedLoQuantity.readHost(),
  };
  auto plan = casdec::plan::getMultiColumnPlan(compressedColumns);
  auto launchPlan = getQuerySSBQ11LaunchPlan(plan);

  // Allocate memory for the result.
  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();
  casdec::Buffer<unsigned long long> result(numTotalRuns);
  result.zero();

  casdec::benchmark::Stream stream;

  auto bench = casdec::benchmark::benchmarkKernel(
      [&](unsigned i) {
        querySSBQ11(plan,                               //
                    launchPlan,                         //
                    compressedLoOrderdate.readDevice(), //
                    compressedLoDiscount.readDevice(),  //
                    compressedLoQuantity.readDevice(),  //
                    reinterpret_cast<const unsigned *>(
                        uncompressedLoExtendedPrice.readDevice()), //
                    result.writeDevice() + i,                      //
                    stream);
      },
      numTotalRuns, stream);

  std::cout << *result.readHost() << std::endl;

  // Processing speed in rows/s.
  auto speed = plan.column.numRows() / bench * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = plan.column.uncompressedSize() * 4 / bench / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = (compressedLoOrderdate.size() + compressedLoDiscount.size() +
                    compressedLoQuantity.size()) /
                   bench / 1e6;

  std::cerr << "Query time: " << bench << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Decompression throughput " << throughput
            << " GB/s, note that this includes the whole lo_extendedprice"
            << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth
            << " GB/s, note that this does not include lo_extendedprice"
            << std::endl;

  auto benchH2D = casdec::benchmark::benchmarkKernel(
      [&] {
        compressedLoOrderdate.unsafeCopyHostToDeviceAsync(stream);
        compressedLoDiscount.unsafeCopyHostToDeviceAsync(stream);
        compressedLoQuantity.unsafeCopyHostToDeviceAsync(stream);
        uncompressedLoExtendedPrice.unsafeCopyHostToDeviceAsync(stream);
      },
      numTotalRuns, stream);
  auto speedH2D = plan.column.numRows() / benchH2D * 1e3;
  auto bandwidthH2D =
      (compressedLoOrderdate.sizeBytes() + compressedLoDiscount.sizeBytes() +
       compressedLoQuantity.sizeBytes() +
       uncompressedLoExtendedPrice.sizeBytes()) /
      benchH2D / 1e6;
  std::cerr << "H2D time: " << benchH2D << " ms" << std::endl;
  std::cerr << "H2D speed: " << speedH2D << " rows/s" << std::endl;
  std::cerr << "H2D bandwidth: " << bandwidthH2D << " GB/s" << std::endl;

  if (vm.count("output-benchmark")) {
    auto path = std::filesystem::path(vm["output-benchmark"].as<std::string>());
    std::filesystem::create_directories(path.parent_path());
    auto file = std::ofstream(path);
    file << "time,speed,h2d_time,h2d_speed,h2d_bandwidth\n";
    file << bench.average << "," << speed.average << "," << benchH2D.average
         << "," << speedH2D.average << "," << bandwidthH2D.average << "\n";
  }
  return 0;
}
