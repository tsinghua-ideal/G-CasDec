#include <iostream>

#include <boost/program_options.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include "casdec/plan/launch.hpp"
#include "casdec/util/benchmark.hpp"
#include "casdec/util/cuda.hpp"
#include "casdec/util/tool.hpp"

#include "./q31.hpp"

int main(int argc, const char *argv[]) {
  spdlog::set_default_logger(spdlog::stderr_color_mt("casdec"));

  namespace po = boost::program_options;

  po::options_description desc("Options");
  desc.add_options()("help,h", "Print help message");
  desc.add_options()("lo-orderdate", po::value<std::string>(),
                     "Compressed lo_orderdate file");
  desc.add_options()("lo-custkey", po::value<std::string>(),
                     "Compressed lo_custkey file");
  desc.add_options()("lo-suppkey", po::value<std::string>(),
                     "Compressed lo_suppkey file");
  desc.add_options()("uncompressed-lo-revenue", po::value<std::string>(),
                     "Uncompressed lo_revenue file");
  desc.add_options()("uncompressed-d-datekey", po::value<std::string>(),
                     "Uncompressed d_datekey file");
  desc.add_options()("uncompressed-d-year", po::value<std::string>(),
                     "Uncompressed d_year file");
  desc.add_options()("uncompressed-c-custkey", po::value<std::string>(),
                     "Uncompressed c_custkey file");
  desc.add_options()("uncompressed-c-nation", po::value<std::string>(),
                     "Uncompressed c_nation file");
  desc.add_options()("uncompressed-c-region", po::value<std::string>(),
                     "Uncompressed c_region file");
  desc.add_options()("uncompressed-s-suppkey", po::value<std::string>(),
                     "Uncompressed s_suppkey file");
  desc.add_options()("uncompressed-s-nation", po::value<std::string>(),
                     "Uncompressed s_nation file");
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
  auto compressedLoCustkey =
      casdec::readBufferFromFile(vm["lo-custkey"].as<std::string>());
  auto compressedLoSuppkey =
      casdec::readBufferFromFile(vm["lo-suppkey"].as<std::string>());
  auto uncompressedLoRevenue = casdec::readBufferFromFile(
      vm["uncompressed-lo-revenue"].as<std::string>());
  auto uncompressedDDatekey = casdec::readBufferFromFile(
      vm["uncompressed-d-datekey"].as<std::string>());
  auto uncompressedDYear =
      casdec::readBufferFromFile(vm["uncompressed-d-year"].as<std::string>());
  auto uncompressedCCustkey = casdec::readBufferFromFile(
      vm["uncompressed-c-custkey"].as<std::string>());
  auto uncompressedCNation =
      casdec::readBufferFromFile(vm["uncompressed-c-nation"].as<std::string>());
  auto uncompressedCRegion =
      casdec::readBufferFromFile(vm["uncompressed-c-region"].as<std::string>());
  auto uncompressedSSuppkey = casdec::readBufferFromFile(
      vm["uncompressed-s-suppkey"].as<std::string>());
  auto uncompressedSNation =
      casdec::readBufferFromFile(vm["uncompressed-s-nation"].as<std::string>());
  auto uncompressedSRegion =
      casdec::readBufferFromFile(vm["uncompressed-s-region"].as<std::string>());

  compressedLoOrderdate.sync();
  compressedLoCustkey.sync();
  compressedLoSuppkey.sync();
  uncompressedLoRevenue.sync();
  uncompressedDDatekey.sync();
  uncompressedDYear.sync();
  uncompressedCCustkey.sync();
  uncompressedCNation.sync();
  uncompressedCRegion.sync();
  uncompressedSSuppkey.sync();
  uncompressedSNation.sync();
  uncompressedSRegion.sync();

  std::vector<const std::byte *> compressedColumns = {
      compressedLoOrderdate.readHost(),
      compressedLoCustkey.readHost(),
      compressedLoSuppkey.readHost(),
  };
  auto plan = casdec::plan::getMultiColumnPlan(compressedColumns);
  auto launchPlan = getQuerySSBQ31LaunchPlan(plan);

  constexpr auto kNumResults =
      kQ31NationCardinality * kQ31NationCardinality * kQ31NumYears;
  casdec::Buffer<Q31Result> result(kNumResults);
  result.zero();

  auto allocator = casdec::runtime::Allocator(true);
  casdec::benchmark::Stream stream;

  const auto numRowsD = uncompressedDDatekey.sizeBytes() / sizeof(unsigned);
  const auto numRowsC = uncompressedCCustkey.sizeBytes() / sizeof(unsigned);
  const auto numRowsS = uncompressedSSuppkey.sizeBytes() / sizeof(unsigned);

  auto workspace =
      prepareSSBQ31(allocator, numRowsD, numRowsC, numRowsS, stream);

  auto numTotalRuns = casdec::benchmark::getDefaultNumTotalRuns();

  auto bench = casdec::benchmark::benchmarkKernel(
      [&]([[maybe_unused]] unsigned i) {
        querySSBQ31(plan,                               //
                    launchPlan,                         //
                    compressedLoOrderdate.readDevice(), //
                    compressedLoCustkey.readDevice(),   //
                    compressedLoSuppkey.readDevice(),   //
                    reinterpret_cast<const unsigned *>(
                        uncompressedLoRevenue.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedDDatekey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedDYear.readDevice()), //
                    numRowsD,                            //
                    reinterpret_cast<const unsigned *>(
                        uncompressedCCustkey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedCNation.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedCRegion.readDevice()), //
                    numRowsC,                              //
                    reinterpret_cast<const unsigned *>(
                        uncompressedSSuppkey.readDevice()), //
                    reinterpret_cast<const unsigned *>(
                        uncompressedSNation.readDevice()), //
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
      std::cout << res.dYear << "," << res.cNation << "," << res.sNation << ","
                << res.sumLoRevenue << std::endl;
    }
  }

  auto speed = plan.column.numRows() / bench * 1e3;
  auto throughput = plan.column.uncompressedSize() * 4 / bench / 1e6;
  auto bandwidth = (compressedLoOrderdate.size() + compressedLoCustkey.size() +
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
        compressedLoCustkey.unsafeCopyHostToDeviceAsync(stream);
        compressedLoSuppkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedLoRevenue.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDDatekey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedDYear.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCCustkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCNation.unsafeCopyHostToDeviceAsync(stream);
        uncompressedCRegion.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSSuppkey.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSNation.unsafeCopyHostToDeviceAsync(stream);
        uncompressedSRegion.unsafeCopyHostToDeviceAsync(stream);
      },
      numTotalRuns, stream);
  auto speedH2D = plan.column.numRows() / benchH2D * 1e3;
  auto bandwidthH2D =
      (compressedLoOrderdate.sizeBytes() + compressedLoCustkey.sizeBytes() +
       compressedLoSuppkey.sizeBytes() + uncompressedLoRevenue.sizeBytes() +
       uncompressedDDatekey.sizeBytes() + uncompressedDYear.sizeBytes() +
       uncompressedCCustkey.sizeBytes() + uncompressedCNation.sizeBytes() +
       uncompressedCRegion.sizeBytes() + uncompressedSSuppkey.sizeBytes() +
       uncompressedSNation.sizeBytes() + uncompressedSRegion.sizeBytes()) /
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
