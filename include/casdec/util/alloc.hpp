#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace casdec {

// Reference: https://stackoverflow.com/a/70994249/7146184
template <typename ElementType, std::size_t Alignment = 64>
class AlignedAllocator {
private:
  static_assert(
      Alignment >= alignof(ElementType),
      "Beware that types like int have minimum alignment requirements "
      "or access will result in crashes.");

public:
  using value_type = ElementType;
  static std::align_val_t constexpr kAlignment{Alignment};

  /**
   * This is only necessary because AlignedAllocator has a second template
   * argument for the alignment that will make the default
   * std::allocator_traits implementation fail during compilation.
   * @see https://stackoverflow.com/a/48062758/2191065
   */
  template <class OtherElementType>
  struct rebind {
    using other = AlignedAllocator<OtherElementType, Alignment>;
  };

public:
  constexpr AlignedAllocator() noexcept = default;

  constexpr AlignedAllocator(const AlignedAllocator &) noexcept = default;

  template <typename U>
  constexpr AlignedAllocator(AlignedAllocator<U, Alignment> const &) noexcept {}

  [[nodiscard]] ElementType *allocate(std::size_t nElementsToAllocate) {
    if (nElementsToAllocate >
        std::numeric_limits<std::size_t>::max() / sizeof(ElementType)) {
      throw std::bad_array_new_length();
    }

    auto const nBytesToAllocate = nElementsToAllocate * sizeof(ElementType);
    return reinterpret_cast<ElementType *>(
        ::operator new[](nBytesToAllocate, kAlignment));
  }

  void deallocate(ElementType *allocatedPointer,
                  [[maybe_unused]] std::size_t nBytesAllocated) {
    /* According to the C++20 draft n4868 § 17.6.3.3, the delete operator
     * must be called with the same alignment argument as the new expression.
     * The size argument can be omitted but if present must also be equal to
     * the one used in new. */
    ::operator delete[](allocatedPointer, kAlignment);
  }
};

template <typename T, std::size_t Alignment = 64>
using AlignedVector = std::vector<T, AlignedAllocator<T, Alignment>>;

} // namespace casdec
