#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./q21.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("lo-orderdate", po::value<std::string>(),
                     "Compressed lo_orderdate file");
  desc.add_options()("lo-partkey", po::value<std::string>(),
                     "Compressed lo_partkey file");
  desc.add_options()("lo-suppkey", po::value<std::string>(),
                     "Compressed lo_suppkey file");
  desc.add_options()("uncompressed-lo-revenue", po::value<std::string>(),
                     "Uncompressed lo_revenue file");
  desc.add_options()("uncompressed-d-datekey", po::value<std::string>(),
                     "Uncompressed d_datekey file");
  desc.add_options()("uncompressed-d-year", po::value<std::string>(),
                     "Uncompressed d_year file");
  desc.add_options()("uncompressed-p-partkey", po::value<std::string>(),
                     "Uncompressed p_partkey file");
  desc.add_options()("uncompressed-p-brand1", po::value<std::string>(),
                     "Uncompressed p_brand1 file");
  desc.add_options()("uncompressed-p-category", po::value<std::string>(),
                     "Uncompressed p_category file");
  desc.add_options()("uncompressed-s-suppkey", po::value<std::string>(),
                     "Uncompressed s_suppkey file");
  desc.add_options()("uncompressed-s-region", po::value<std::string>(),
                     "Uncompressed s_region file");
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
  auto compressedLoPartkey =
      casdec::readBufferFromFile(vm["lo-partkey"].as<std::string>());
  auto compressedLoSuppkey =
      casdec::readBufferFromFile(vm["lo-suppkey"].as<std::string>());
  auto uncompressedLoRevenue = casdec::readBufferFromFile(
      vm["uncompressed-lo-revenue"].as<std::string>());
  auto uncompressedDDatekey = casdec::readBufferFromFile(
      vm["uncompressed-d-datekey"].as<std::string>());
  auto uncompressedDYear =
      casdec::readBufferFromFile(vm["uncompressed-d-year"].as<std::string>());
  auto uncompressedPPartkey = casdec::readBufferFromFile(
      vm["uncompressed-p-partkey"].as<std::string>());
  auto uncompressedPBrand1 =
      casdec::readBufferFromFile(vm["uncompressed-p-brand1"].as<std::string>());
  auto uncompressedPCategory = casdec::readBufferFromFile(
      vm["uncompressed-p-category"].as<std::string>());
  auto uncompressedSSuppkey = casdec::readBufferFromFile(
      vm["uncompressed-s-suppkey"].as<std::string>());
  auto uncompressedSRegion =
      casdec::readBufferFromFile(vm["uncompressed-s-region"].as<std::string>());

  // Copy to GPU.
  compressedLoOrderdate.sync();
  compressedLoPartkey.sync();
  compressedLoSuppkey.sync();
  uncompressedLoRevenue.sync();
  uncompressedDDatekey.sync();
  uncompressedDYear.sync();
  uncompressedPPartkey.sync();
  uncompressedPBrand1.sync();
  uncompressedPCategory.sync();
  uncompressedSSuppkey.sync();
  uncompressedSRegion.sync();

  // Read metadata.
  std::vector<const std::byte *> compressedColumns = {
      compressedLoOrderdate.readHost(),
      compressedLoPartkey.readHost(),
      compressedLoSuppkey.readHost(),
  };
  auto plan = casdec::plan::getMultiColumnPlan(compressedColumns);
  auto launchPlan = getQuerySSBQ21LaunchPlan(plan);

  // Allocate memory for the result.
  constexpr auto kNumResults = (kDYearMax - kDYearMin + 1) * kPBrand1Max;
  casdec::Buffer<Q21Result> result(kNumResults);
  result.zero();

  // Get allocator for temporary device memory.
  auto allocator = casdec::runtime::Allocator(true);

  casdec::benchmark::Stream stream;

  const auto numRowsD = uncompressedDDatekey.sizeBytes() / sizeof(unsigned);
  const auto numRowsP = uncompressedPPartkey.sizeBytes() / sizeof(unsigned);
  const auto numRowsS = uncompressedSSuppkey.sizeBytes() / sizeof(unsigned);

  auto workspace =
      prepareSSBQ21(allocator, numRowsD, numRowsP, numRowsS, stream);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  auto bench = casdec::benchmark::benchmarkKernel(
      [&]([[maybe_unused]] unsigned i) {
        querySSBQ21(plan,                               //
                    launchPlan,                         //
                    compressedLoOrderdate.readDevice(), //
                    compressedLoPartkey.readDevice(),   //
                    compressedLoSuppkey.readDevice(),   //
                    reinterpret_cast<const unsigned *>(
                        uncompressedLoRevenue.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedDDatekey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedDYear.readDevice()), //
                    numRowsD,                            //
                    reinterpret_cast<const unsigned *>(
                        uncompressedPPartkey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedPBrand1.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedPCategory.readDevice()), //
                    numRowsP,                                //
                    reinterpret_cast<const unsigned *>(
                        uncompressedSSuppkey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedSRegion.readDevice()), //
                    numRowsS,                              //
                    workspace,                             //
                    result.writeDeviceSpan(),              //
                    stream);
      },
      numTotalRuns, stream);

  for (const auto &res : result.readHostSpan().subspan(0, kNumResults)) {
    if (res.dYear) {
      std::cout << res.dYear << "," << res.pBrand1 << "," << res.sumLoRevenue
                << std::endl;
    }
  }

  // Processing speed in rows/s.
  auto speed = plan.column.numRows() / bench * 1e3;
  // Decompression throughput in GB/s.
  auto throughput = plan.column.uncompressedSize() * 4 / bench / 1e6;
  // Memory bandwidth in GB/s.
  auto bandwidth = (compressedLoOrderdate.size() + compressedLoPartkey.size() +
                    compressedLoSuppkey.size()) /
                   bench / 1e6;

  std::cerr << "Query time: " << bench << " ms" << std::endl;
  std::cerr << "Processing speed: " << speed << " rows/s" << std::endl;
  std::cerr << "Decompression throughput " << throughput
            << " GB/s, note that this includes the whole lo_revenue"
            << std::endl;
  std::cerr << "Memory bandwidth " << bandwidth
            << " GB/s, note that this does not include lo_revenue" << std::endl;

  auto benchH2D = casdec::benchmark::benchmarkKernel(
      [&] {
        compressedLoOrderdate.unsafeCopyHostToDeviceAsync(stream);
        compressedLoPartkey.unsafeCopyHostToDeviceAsync(stream);
        compressedLoSuppkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedLoRevenue.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDDatekey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDYear.unsafeCopyHostToDeviceAsync(stream);
        uncompressedPPartkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedPBrand1.unsafeCopyHostToDeviceAsync(stream);
        uncompressedPCategory.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSSuppkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSRegion.unsafeCopyHostToDeviceAsync(stream);
      },
      numTotalRuns, stream);
  auto speedH2D = plan.column.numRows() / benchH2D * 1e3;
  auto bandwidthH2D =
      (compressedLoOrderdate.sizeBytes() + compressedLoPartkey.sizeBytes() +
       compressedLoSuppkey.sizeBytes() + uncompressedLoRevenue.sizeBytes() +
       uncompressedDDatekey.sizeBytes() + uncompressedDYear.sizeBytes() +
       uncompressedPPartkey.sizeBytes() + uncompressedPBrand1.sizeBytes() +
       uncompressedPCategory.sizeBytes() + uncompressedSSuppkey.sizeBytes() +
       uncompressedSRegion.sizeBytes()) /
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
