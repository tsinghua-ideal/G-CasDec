#include <charconv>
#include <iostream>
#include <map>
#include <string>

int main() {
  std::map<std::string, long long> kv;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty())
      continue;

    std::size_t commaPos = line.find(',');
    if (commaPos == std::string::npos) {
      // malformed line
      throw std::runtime_error("Malformed line: " + line);
    }

    long long value = 0;
    if (auto [_, err] = std::from_chars(line.data() + commaPos + 1,
                                        line.data() + line.size(), value);
        err != std::errc()) {
      throw std::runtime_error("Malformed value: " + line.substr(commaPos + 1));
    }

    // Get the key
    line.resize(commaPos);
    if (auto it = kv.find(line); it != kv.end()) {
      it->second += value;
    } else {
      kv.try_emplace(std::move(line), value);
    }
  }

  for (const auto &[k, v] : kv) {
    std::cout << k << "," << v << "\n";
  }

  return 0;
}
