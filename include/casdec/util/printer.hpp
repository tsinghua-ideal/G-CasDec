#pragma once

#include <fmt/core.h>

namespace casdec {

// Indentation util. Usage:
//    fmt::print("{}Hello\n", Indentation{1});
struct Indentation {
  int level;
};

} // namespace casdec

template <>
struct fmt::formatter<casdec::Indentation> {
  constexpr auto parse(format_parse_context &ctx) const { return ctx.begin(); }
  constexpr auto format(casdec::Indentation f, format_context &ctx) const {
    return std::fill_n(ctx.out(), f.level * 2, ' ');
  }
};

namespace casdec {

template <typename... T>
void indentedPrintLn(std::FILE *out, int level, fmt::format_string<T...> fmt,
                     T &&...args) {
  fmt::print(out, "{}", Indentation{level});
  fmt::println(out, fmt, std::forward<T>(args)...);
}

// Basic printer with indentation support.
struct IndentedPrinter {
  std::FILE *out;
  int level;

  struct Level {
    IndentedPrinter &p;
    Level(IndentedPrinter &p) : p(p) { p.level++; }
    ~Level() noexcept { p.level--; }
  };

  IndentedPrinter(std::FILE *out, int level = 0) : out(out), level(level) {}

  [[nodiscard]] Level indent() { return Level(*this); }

  void printIndentation() const { fmt::print(out, "{}", Indentation{level}); }

  template <typename... T>
  void printPlain(fmt::format_string<T...> fmt, T &&...args) const {
    fmt::print(out, fmt, std::forward<T>(args)...);
  }

  void println() const { fmt::println(out, ""); }

  template <typename... T>
  void println(fmt::format_string<T...> fmt, T &&...args) const {
    printIndentation();
    fmt::println(out, fmt, std::forward<T>(args)...);
  }
};

} // namespace casdec
