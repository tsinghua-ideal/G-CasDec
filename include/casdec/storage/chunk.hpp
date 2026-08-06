#pragma once

#include <cassert>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <vector>

#include "casdec/breakpoints.hpp"
#include "casdec/chunk.hpp"
#include "casdec/layout.hpp"
#include "casdec/plan.hpp"
#include "casdec/plan/compile.hpp"
#include "casdec/scheme/all.hpp"
#include "casdec/util/alloc.hpp"

namespace casdec::chunk {

struct CASDEC_ALIGNAS(kMetadataAlignment) NodeHeader {
  uint8_t type;
  uint8_t numBatches;
  // Parent node. The root node has no parent.
  NodeOffsetType parent;
  // Normal child. One-to-one mapping of batches.
  NodeOffsetType child;
  // Embedded child. Contains another full chunk. One batch of embedded child
  // may correspond to multiple batches.
  NodeOffsetType embeddedChild;

  bool hasParent() const { return parent != kInvalidNodeOffset; }
  bool hasChild() const { return child != kInvalidNodeOffset; }
  bool hasEmbeddedChild() const { return embeddedChild != kInvalidNodeOffset; }
};

struct CASDEC_ALIGNAS(kMetadataAlignment) EmbeddingNodeHeader : NodeHeader {
  OffsetType breakPoints;

  static constexpr unsigned
  breakPointsSizePerChunkUnaligned(unsigned numBatches) {
    return numBatches * static_cast<unsigned>(sizeof(BreakPointsType));
  }

  static constexpr unsigned breakPointsSizePerChunk(unsigned numBatches) {
    // The break points may not be aligned. We have to manually align them.
    return alignTo(breakPointsSizePerChunkUnaligned(numBatches),
                   kCompressedDataAlignment);
  }
};

// Helper class to create a node with child.
template <typename Node>
struct NodeBase : NodeHeader {
  NodeBase(unsigned numBatches, NodeOffsetType parent, NodeOffsetType child)
      : NodeHeader{
            .type = static_cast<decltype(NodeHeader::type)>(Node::kType),
            .numBatches =
                static_cast<decltype(NodeHeader::numBatches)>(numBatches),
            .parent = parent,
            .child = child,
            .embeddedChild = kInvalidNodeOffset,
        } {}
};

// Helper class to create a node with embedded child.
template <typename Node>
struct EmbeddingNodeBase : EmbeddingNodeHeader {
  EmbeddingNodeBase(unsigned numBatches, NodeOffsetType parent,
                    NodeOffsetType child, NodeOffsetType embeddedChild,
                    OffsetType breakPoints)
      : EmbeddingNodeHeader{
            {
                .type = static_cast<decltype(NodeHeader::type)>(Node::kType),
                .numBatches =
                    static_cast<decltype(NodeHeader::numBatches)>(numBatches),
                .parent = parent,
                .child = child,
                .embeddedChild = embeddedChild,
            },
            breakPoints,
        } {
    assert(embeddedChild != kInvalidNodeOffset);
  }
};

// Tree decoder.
struct Tree {
  // Raw data resides in global memory, while the cached metadata resides in
  // shared memory.
  const std::byte *raw;

  Tree(const std::byte *raw) : raw(raw) {
    assert(reinterpret_cast<size_t>(raw) % kCompressedDataAlignment == 0);
  }

  const Metadata &chunkMetadata() const {
    return *std::launder(reinterpret_cast<const Metadata *>(raw));
  }

  const Header &chunkHeader() const {
    return *std::launder(reinterpret_cast<const Header *>(raw));
  }

  template <typename T = NodeHeader>
  const T &node(NodeOffsetType offset) const {
    assert(offset % alignof(T) == 0 && "metadata pointer is not aligned");
    return *std::launder(reinterpret_cast<const T *>(raw + offset));
  }
  const EmbeddingNodeHeader &embeddingNode(NodeOffsetType offset) const {
    return node<EmbeddingNodeHeader>(offset);
  }

  const NodeHeader &root() const { return node(chunkHeader().root); }

  const NodeHeader &parent(const NodeHeader &n) const {
    assert(n.hasParent());
    return node(n.parent);
  }
  const NodeHeader &parent(NodeOffsetType n) const { return parent(node(n)); }

  const NodeHeader &child(const NodeHeader &n) const {
    assert(n.hasChild());
    return node(n.child);
  }
  const NodeHeader &child(NodeOffsetType n) const { return child(node(n)); }

  const NodeHeader &embeddedChild(const EmbeddingNodeHeader &n) const {
    assert(n.hasEmbeddedChild());
    return node(n.embeddedChild);
  }
  const NodeHeader &embeddedChild(NodeOffsetType n) const {
    return embeddedChild(embeddingNode(n));
  }

  BreakPoints breakPoints(const EmbeddingNodeHeader &n) const {
    return BreakPoints(
        reinterpret_cast<const BreakPointsType *>(raw + n.breakPoints));
  }

  const std::byte *extract(OffsetType offset) const { return raw + offset; }
};

template <typename Derived, template <SchemeTag> typename TagToType,
          typename Params>
struct Visitor : Tree {
  static_assert(std::is_same_v<std::underlying_type_t<SchemeTag>,
                               decltype(NodeHeader::type)>);

  using Tree::Tree;

  unsigned elementSize() const { return chunkHeader().elementSize; }
  unsigned rootNumBatches() const { return chunkHeader().rootNumBatches; }
  unsigned uncompressedSizePerBatch() const {
    return chunkHeader().uncompressedSizePerBatch();
  }

  template <size_t I>
  void visitEach(const NodeHeader &node, Params params) {
    constexpr auto curTag = static_cast<SchemeTag>(I);
    auto tag = static_cast<SchemeTag>(node.type);
    if (curTag == tag) {
      static_cast<Derived &>(*this).visit(
          static_cast<const typename TagToType<curTag>::Type &>(node), params);
    }
  }

  template <size_t... Is>
  void visitForEach(const NodeHeader &node, Params params,
                    std::index_sequence<Is...>) {
    (visitEach<Is>(node, params), ...);
  }

  // Invoke the corresponding decode function based on the tag.
  void visit(const NodeHeader &node, Params params) {
    constexpr size_t count = kSchemeListSize;
    visitForEach(node, params, std::make_index_sequence<count>());
  }
};

class Encoder {
public:
  struct NodeBase;
  enum class LinkKind : bool {
    Normal,
    Embedded,
  };
  struct Link {
    std::shared_ptr<NodeBase> node;
    LinkKind kind;
    Link(std::shared_ptr<NodeBase> node, LinkKind kind)
        : node(std::move(node)), kind(kind) {}
    const NodeBase *get() const { return node.get(); }
    static Link empty() { return {{}, {}}; }
    bool isEmpty() const { return static_cast<bool>(node); }
    static Link sentinel() { return {sentinelNode, {}}; }
    bool isSentinel() const { return node == sentinelNode; }
  };
  class Materializer;
  struct NodeBase : std::enable_shared_from_this<NodeBase> {
    unsigned numBatches;
    Link parent;

    NodeBase(unsigned numBatches, Link &&parent)
        : numBatches(numBatches), parent(std::move(parent)) {}
    NodeBase(const NodeBase &) = delete;
    NodeBase &operator=(const NodeBase &) = delete;
    NodeBase(NodeBase &&) = delete;
    NodeBase &operator=(NodeBase &&) = delete;

    Link getNormalLink() { return {shared_from_this(), LinkKind::Normal}; }
    Link getEmbeddedLink() { return {shared_from_this(), LinkKind::Embedded}; }

    virtual SchemeTag getType() const = 0;

    virtual unsigned metadataSize() const = 0;
    virtual void materialize(Materializer &encoder) const = 0;

    virtual ~NodeBase() noexcept = default;
  };
  template <typename Node>
  struct NodeImpl : NodeBase {
    using NodeBase = NodeBase;
    using NodeLink = Link;
    using NodeBase::NodeBase;
    SchemeTag getType() const final override { return Node::Base::kType; }
    unsigned metadataSize() const final override {
      static_assert(std::is_trivially_copyable_v<typename Node::Base>,
                    "Metadata must be trivially copyable.");
      static_assert(sizeof(typename Node::Base) % kMetadataAlignment == 0,
                    "Metadata size must be a multiple of OffsetType.");
      return sizeof(typename Node::Base);
    }
  };
  class Materializer {
  protected:
    virtual std::byte *getMetadataAddress(const NodeBase &node) const = 0;

  public:
    virtual NodeOffsetType getParent(const NodeBase *node) const = 0;
    virtual NodeOffsetType getChild(const NodeBase *node) const = 0;
    virtual NodeOffsetType getEmbeddedChild(const NodeBase *node) const = 0;
    virtual OffsetType
    addCompressedSpan(std::span<const std::byte> appended) = 0;
    template <typename T>
    OffsetType addCompressed(const T &appended) {
      return addCompressedSpan(std::as_bytes(std::span(appended)));
    }
    virtual OffsetType
    addUnalignedCompressedSpan(std::span<const std::byte> appended) = 0;
    template <typename T>
    OffsetType addUnalignedCompressed(const T &appended) {
      return addUnalignedCompressedSpan(std::as_bytes(std::span(appended)));
    }
    template <typename T, typename... Args>
    void addNode(const T &node, Args &&...args) const {
      auto *addr = getMetadataAddress(node);
      if (addr) {
        assert(reinterpret_cast<size_t>(addr) % kMetadataAlignment == 0);
        new (addr) typename T::Base(std::forward<Args>(args)...);
      }
    }
  };

  unsigned elementSize;
  unsigned rootNumBatches;

private:
  std::vector<std::shared_ptr<NodeBase>> nodes;

  struct SentinelNode final : NodeBase {
    SentinelNode() : NodeBase(0, Link::empty()) {}
    SchemeTag getType() const override {
      throw std::runtime_error("SentinelNode has no type");
    }
    unsigned metadataSize() const override {
      throw std::runtime_error("SentinelNode has no metadata");
    }
    void materialize(Materializer &) const override {
      throw std::runtime_error("SentinelNode cannot be materialized");
    }
  };
  static inline std::shared_ptr<SentinelNode> sentinelNode =
      std::make_shared<SentinelNode>();

  class ConcreteMaterializer final : public Materializer {
    struct NodeData {
      NodeOffsetType offset;
      const NodeBase *child;
      const NodeBase *embeddedChild;
      NodeData(NodeOffsetType offset = kInvalidNodeOffset,
               const NodeBase *child = nullptr,
               const NodeBase *embeddedChild = nullptr)
          : offset(offset), child(child), embeddedChild(embeddedChild) {}
    };

    const Encoder &encoder;
    NodeOffsetType metadataOffset = 0;
    std::map<const NodeBase *, NodeData> nodeData;
    std::byte *metadata;
    std::byte *compressed;

    [[nodiscard]] NodeOffsetType allocateMetadata(unsigned sz) {
      auto result = metadataOffset;
      auto alignedSz = alignTo(sz, kMetadataAlignment);
      metadataOffset += alignedSz;
      assert(result + alignedSz <= kTreeSize && "metadata overflow");
      return result;
    }

    std::byte *getMetadataAddress(const NodeBase &node) const override {
      return metadata + nodeData.at(&node).offset;
    }

  public:
    ConcreteMaterializer(const Encoder &encoder) : encoder(encoder) {}

    void operator()(std::byte *buffer) {
      metadata = buffer;
      compressed = buffer + kMetadataSize;

      // Reserve space for chunk metadata.
      std::ignore = allocateMetadata(sizeof(Header));

      // Allocate metadata for all nodes.
      for (const auto &node : encoder.nodes) {
        nodeData.try_emplace(node.get(),
                             allocateMetadata(node->metadataSize()));
      }

      // Collect children information.
      [[maybe_unused]] unsigned numRoots = 0;
      for (const auto &node : encoder.nodes) {
        if (node->parent.isSentinel()) {
          ++numRoots;
          continue;
        }
        switch (node->parent.kind) {
        case LinkKind::Normal:
          nodeData[node->parent.get()].child = node.get();
          break;
        case LinkKind::Embedded:
          nodeData[node->parent.get()].embeddedChild = node.get();
          break;
        }
      }
      assert(numRoots == 1 && "There must be exactly one root node.");

      // Materialize all nodes.
      for (const auto &node : encoder.nodes) {
        node->materialize(*this);
      }

      // Materialize chunk metadata.
      auto *chunkHeader = reinterpret_cast<Header *>(metadata);
      *chunkHeader = Header(nodeData.at(encoder.nodes.front().get()).offset,
                            encoder.elementSize, encoder.rootNumBatches);
    }

    NodeOffsetType get(const NodeBase *node) const {
      if (node == sentinelNode.get())
        return kInvalidNodeOffset;
      return nodeData.at(node).offset;
    }

    NodeOffsetType getParent(const NodeBase *node) const override {
      return get(node->parent.get());
    }

    NodeOffsetType getChild(const NodeBase *node) const override {
      return get(nodeData.at(node).child);
    }

    NodeOffsetType getEmbeddedChild(const NodeBase *node) const override {
      return get(nodeData.at(node).embeddedChild);
    }

    OffsetType addCompressedSpan(std::span<const std::byte> appended) override {
      assert(appended.size() % kCompressedDataAlignment == 0);
      OffsetType result = compressed - metadata;
      if (!appended.empty()) {
        std::memcpy(compressed, appended.data(), appended.size());
      }
      compressed += appended.size();
      return result;
    }

    OffsetType
    addUnalignedCompressedSpan(std::span<const std::byte> appended) override {
      OffsetType result = compressed - metadata;
      OffsetType contentSize = appended.size();
      OffsetType totalSize = alignTo(contentSize, kCompressedDataAlignment);
      if (!appended.empty()) {
        std::memcpy(compressed, appended.data(), contentSize);
      }
      compressed += totalSize;
      return result;
    }
  };

  class SizeMaterializer final : public Materializer {
    const Encoder &encoder;
    unsigned size = kMetadataSize;

    std::byte *getMetadataAddress(const NodeBase &) const override {
      return nullptr;
    }

  public:
    SizeMaterializer(const Encoder &encoder) : encoder(encoder) {}
    unsigned operator()() {
      for (const auto &node : encoder.nodes) {
        node->materialize(*this);
      }
      return size;
    }
    NodeOffsetType getParent(const NodeBase *) const override {
      return kInvalidNodeOffset;
    }
    NodeOffsetType getChild(const NodeBase *) const override {
      return kInvalidNodeOffset;
    }
    NodeOffsetType getEmbeddedChild(const NodeBase *) const override {
      return kInvalidNodeOffset;
    }
    OffsetType addCompressedSpan(std::span<const std::byte> appended) override {
      assert(appended.size() % kCompressedDataAlignment == 0);
      size += appended.size();
      return size;
    }
    OffsetType
    addUnalignedCompressedSpan(std::span<const std::byte> appended) override {
      size += alignTo(static_cast<unsigned>(appended.size()),
                      kCompressedDataAlignment);
      return size;
    }
  };

public:
  Encoder(unsigned elementSize, unsigned rootNumBatches)
      : elementSize(elementSize), rootNumBatches(rootNumBatches) {}

  static Link root() { return Link::sentinel(); }

  unsigned uncompressedSizePerBatch() const {
    return elementSize * Layout::kBatchSize;
  }

  template <typename T, typename... Args>
  typename T::Node *createNode(unsigned numBatches, Link parent,
                               Args &&...args) {
    auto node = std::make_shared<typename T::Node>(
        *this, numBatches, std::move(parent), std::forward<Args>(args)...);
    auto result = node.get();
    nodes.push_back(std::move(node));
    return result;
  }

  size_t numNodes() const { return nodes.size(); }

  std::span<const std::shared_ptr<NodeBase>> getNodes() const {
    return std::span(nodes);
  }

  size_t size() const { return SizeMaterializer(*this)(); }

  void encode(std::byte *output) const {
    assert(reinterpret_cast<size_t>(output) % kCompressedDataAlignment == 0);

    ConcreteMaterializer (*this)(output);
  }

  void encodeWithPlan(std::byte *output) const {
    encode(output);
    plan::attachPlan(output);
  }

  auto encode() const {
    AlignedVector<std::byte, kCompressedDataAlignment> buffer(size());
    encode(buffer.data());
    return buffer;
  }

  auto encodeWithPlan() const {
    AlignedVector<std::byte, kCompressedDataAlignment> buffer(size());
    encodeWithPlan(buffer.data());
    return buffer;
  }
};

} // namespace casdec::chunk
