#pragma once

// Core
#include "openkl/core/types.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/c_data.hpp"
#include "openkl/core/nulls.hpp"
#include "openkl/core/categorical.hpp"
#include "openkl/core/decimal.hpp"
#include "openkl/core/nested.hpp"
#include "openkl/core/multiindex.hpp"
#include "openkl/core/interop.hpp"
#include "openkl/core/dlpack.hpp"

// Analytics
#include "openkl/analytics/relational.hpp"
#include "openkl/analytics/expr.hpp"
#include "openkl/analytics/scan.hpp"
#include "openkl/analytics/join.hpp"
#include "openkl/analytics/groupby_spill.hpp"
#include "openkl/analytics/temporal.hpp"
#include "openkl/analytics/resample.hpp"
#include "openkl/analytics/reshape.hpp"
#include "openkl/analytics/window.hpp"
#include "openkl/analytics/adaptive_opt.hpp"
#include "openkl/analytics/tuner.hpp"

// Storage
#include "openkl/storage/io.hpp"
#include "openkl/storage/spill.hpp"
#include "openkl/storage/nvme_stream.hpp"
#include "openkl/storage/stream_engine.hpp"
#include "openkl/storage/lakehouse.hpp"
#include "openkl/storage/cloud_storage.hpp"
#include "openkl/storage/flight_server.hpp"
#include "openkl/storage/ipc_engine.hpp"
#include "openkl/storage/adbc_engine.hpp"

// Compute
#include "openkl/compute/engine.hpp"
#include "openkl/compute/jit.hpp"
#include "openkl/compute/codegen.hpp"
#include "openkl/compute/multi_gpu.hpp"
#include "openkl/compute/ndarray.hpp"
#include "openkl/compute/linalg.hpp"
#include "openkl/compute/random.hpp"
#include "openkl/compute/fft.hpp"
#include "openkl/sparse.hpp"
#include "openkl/jit.hpp"

// Ai
#include "openkl/ai/vector_engine.hpp"
#include "openkl/ai/rag_engine.hpp"
#include "openkl/ai/ml_engine.hpp"
#include "openkl/ai/dl_loader.hpp"
#include "openkl/transformer.hpp"
#include "openkl/vector.hpp"
#include "openkl/multimodal.hpp"
#include "openkl/mamba.hpp"
#include "openkl/diffusion.hpp"
#include "openkl/quant.hpp"

// Distributed
#include "openkl/distributed/consensus.hpp"
#include "openkl/distributed/federated_engine.hpp"
#include "openkl/distributed/shuffle_engine.hpp"

// Extensions
#include "openkl/extensions/string_engine.hpp"
#include "openkl/extensions/timeseries_engine.hpp"
#include "openkl/extensions/geo_engine.hpp"
#include "openkl/extensions/h3_engine.hpp"
#include "openkl/extensions/graph_engine.hpp"
#include "openkl/extensions/crypto_engine.hpp"
#include "openkl/extensions/media_engine.hpp"
#include "openkl/extensions/nlq_engine.hpp"
#include "openkl/extensions/codec.hpp"
#include "openkl/extensions/ivm_engine.hpp"
#include "openkl/extensions/wasm_engine.hpp"
#include "openkl/extensions/web_engine.hpp"
#include "openkl/extensions/plot.hpp"

