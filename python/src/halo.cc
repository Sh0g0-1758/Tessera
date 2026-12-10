// Python bindings for the halo dialect: builders used by `triton.language.halo`
// and by the `tl.use_smem` / `tl.load_smem` source hints.

#include "ir.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;
using namespace mlir;
namespace halo = mlir::triton::halo;
namespace ttg = mlir::triton::gpu;

namespace {

Value optionalValue(std::optional<Value> v) { return v ? *v : Value(); }

halo::Padding parsePadding(const std::string &name) {
  auto padding = halo::symbolizePadding(name);
  if (!padding)
    throw std::invalid_argument("unknown padding mode '" + name +
                                "', expected zero, replicate or reflect");
  return *padding;
}

} // namespace

void init_triton_halo(py::module_ &&m) {
  m.def("get_tile_type",
        [](TritonOpBuilder &self, Type elementType, int64_t numElements,
           int numCTAs) -> Type {
          return halo::getTileMemDescType(self.getContext(), elementType,
                                          numElements, numCTAs);
        });

  m.def("get_barrier_type", [](TritonOpBuilder &self, int numCTAs) -> Type {
    auto *ctx = self.getContext();
    auto cga = ttg::CGAEncodingAttr::get1DLayout(ctx, numCTAs);
    auto enc = ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, {0}, cga);
    return ttg::MemDescType::get({1}, IntegerType::get(ctx, 64), enc,
                                 ttg::SharedMemorySpaceAttr::get(ctx),
                                 /*mutableMemory=*/true);
  });

  m.def("create_alloc",
        [](TritonOpBuilder &self, Type type, int alignment) -> Value {
          auto memTy = cast<ttg::MemDescType>(type);
          return self.create<ttg::LocalAllocOp>(memTy, Value(), alignment);
        });

  m.def(
      "create_load",
      [](TritonOpBuilder &self, Value base, Value dst,
         std::vector<Value> origin, std::vector<Value> bounds,
         std::vector<Value> strides, std::optional<Value> dstOffset,
         std::vector<int64_t> shape, std::vector<int64_t> pitches,
         const std::string &padding, bool async) {
        auto &b = self.getBuilder();
        self.create<halo::LoadOp>(
            base, dst, origin, bounds, strides, optionalValue(dstOffset),
            b.getDenseI64ArrayAttr(shape), b.getDenseI64ArrayAttr(pitches),
            halo::PaddingAttr::get(self.getContext(), parsePadding(padding)),
            b.getI32IntegerAttr(1), /*boundsAligned=*/UnitAttr(),
            async ? b.getUnitAttr() : UnitAttr());
      },
      py::arg("self"), py::arg("base"), py::arg("dst"), py::arg("origin"),
      py::arg("bounds"), py::arg("strides"), py::arg("dstOffset").none(),
      py::arg("shape"), py::arg("pitches"), py::arg("padding"),
      py::arg("async"));

  m.def(
      "create_tma_load",
      [](TritonOpBuilder &self, Value desc, Value dst, Value barrier,
         std::vector<Value> coords, std::optional<Value> dstOffset,
         std::optional<Value> phase, std::vector<int64_t> shape,
         std::vector<int64_t> pitches) {
        auto &b = self.getBuilder();
        self.create<halo::TMALoadOp>(
            desc, dst, barrier, coords, optionalValue(dstOffset),
            optionalValue(phase), b.getDenseI64ArrayAttr(shape),
            b.getDenseI64ArrayAttr(pitches));
      },
      py::arg("self"), py::arg("desc"), py::arg("dst"), py::arg("barrier"),
      py::arg("coords"), py::arg("dstOffset").none(), py::arg("phase").none(),
      py::arg("shape"), py::arg("pitches"));

  m.def(
      "create_window",
      [](TritonOpBuilder &self, Type resultType, Value src,
         std::vector<Value> offsets, std::optional<Value> srcOffset,
         std::vector<int64_t> shape, std::vector<int64_t> pitches,
         std::vector<int64_t> window, std::vector<int64_t> strides,
         std::optional<double> other) -> Value {
        auto &b = self.getBuilder();
        TypedAttr otherAttr;
        if (other) {
          Type elemTy = cast<RankedTensorType>(resultType).getElementType();
          if (isa<FloatType>(elemTy))
            otherAttr = b.getFloatAttr(elemTy, *other);
          else
            otherAttr = b.getIntegerAttr(elemTy, static_cast<int64_t>(*other));
        }
        return self.create<halo::WindowOp>(
            resultType, src, offsets, optionalValue(srcOffset),
            b.getDenseI64ArrayAttr(shape), b.getDenseI64ArrayAttr(pitches),
            b.getDenseI64ArrayAttr(window), b.getDenseI64ArrayAttr(strides),
            otherAttr);
      },
      py::arg("self"), py::arg("resultType"), py::arg("src"),
      py::arg("offsets"), py::arg("srcOffset").none(), py::arg("shape"),
      py::arg("pitches"), py::arg("window"), py::arg("strides"),
      py::arg("other").none());

  m.def(
      "create_store",
      [](TritonOpBuilder &self, Value value, Value dst,
         std::vector<Value> offsets, std::optional<Value> dstOffset,
         std::vector<int64_t> shape, std::vector<int64_t> pitches,
         bool masked) {
        auto &b = self.getBuilder();
        self.create<halo::StoreOp>(
            value, dst, offsets, optionalValue(dstOffset),
            b.getDenseI64ArrayAttr(shape), b.getDenseI64ArrayAttr(pitches),
            masked ? b.getUnitAttr() : UnitAttr());
      },
      py::arg("self"), py::arg("value"), py::arg("dst"), py::arg("offsets"),
      py::arg("dstOffset").none(), py::arg("shape"), py::arg("pitches"),
      py::arg("masked"));

  m.def("create_load_smem",
        [](TritonOpBuilder &self, Type resultType, Value src,
           std::vector<Value> offsets, bool strict) -> Value {
          return self.create<halo::LoadSmemOp>(
              resultType, src, offsets,
              strict ? self.getBuilder().getUnitAttr() : UnitAttr());
        });

  m.def("create_async_wait", [](TritonOpBuilder &self) {
    self.create<ttg::AsyncWaitOp>(ValueRange(), 0);
  });

  m.def("create_init_barrier",
        [](TritonOpBuilder &self, Value barrier, int count) {
          self.create<mlir::triton::nvidia_gpu::InitBarrierOp>(barrier, count);
        });

  m.def("mark_smem", [](TritonOpBuilder &self, Value value) {
    if (Operation *def = value.getDefiningOp())
      def->setAttr(halo::kSmemAttrName, UnitAttr::get(self.getContext()));
  });

  m.def("mark_fixed_order", [](TritonOpBuilder &self, Operation *op) {
    op->setAttr(halo::kFixedOrderAttrName, UnitAttr::get(self.getContext()));
  });
}
