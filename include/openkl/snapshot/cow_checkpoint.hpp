#pragma once

#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <cstdint>
#include <unordered_map>

namespace openkl {
namespace snapshot {

struct SnapshotTensorRecord {
    std::string name;
    void* original_data_ptr = nullptr;
    size_t size_bytes = 0;
    void* clone_page_addr = nullptr;
    size_t clone_size_bytes = 0;
    size_t page_offset = 0;
    std::vector<size_t> shape;
    DataType dtype = DataType::Float32;
    bool is_page_cloned = false;
};

class CheckpointSnapshot {
public:
    CheckpointSnapshot(uint64_t snapshot_id, const std::string& tag = "");
    ~CheckpointSnapshot();

    // Disable copy
    CheckpointSnapshot(const CheckpointSnapshot&) = delete;
    CheckpointSnapshot& operator=(const CheckpointSnapshot&) = delete;

    // Enable move
    CheckpointSnapshot(CheckpointSnapshot&& other) noexcept;
    CheckpointSnapshot& operator=(CheckpointSnapshot&& other) noexcept;

    uint64_t id() const { return snapshot_id_; }
    const std::string& tag() const { return tag_; }
    uint64_t timestamp_ns() const { return timestamp_ns_; }
    size_t num_tensors() const { return records_.size(); }
    size_t total_bytes_tracked() const;

    void add_record(SnapshotTensorRecord record);
    const std::vector<SnapshotTensorRecord>& records() const { return records_; }

    // Rollback / restore all registered tensors to the exact state saved in this snapshot
    bool restore();

    // Release cloned virtual pages
    void release();

private:
    uint64_t snapshot_id_ = 0;
    std::string tag_;
    uint64_t timestamp_ns_ = 0;
    std::vector<SnapshotTensorRecord> records_;
};

class CoWCheckpointManager {
public:
    CoWCheckpointManager();
    ~CoWCheckpointManager();

    // Register a named buffer/tensor to be tracked by future snapshots
    void register_tensor(const std::string& name,
                         void* data_ptr,
                         size_t size_bytes,
                         const std::vector<size_t>& shape = {},
                         DataType dtype = DataType::Float32);

    void unregister_tensor(const std::string& name);
    void clear_registered_tensors();

    // Create a nanosecond Copy-on-Write snapshot of all registered tensors
    std::shared_ptr<CheckpointSnapshot> create_checkpoint(const std::string& tag = "");

    // Restore state from a given snapshot
    bool restore(const CheckpointSnapshot& snapshot);

    size_t num_registered_tensors() const { return registered_tensors_.size(); }
    size_t total_managed_bytes() const;

    // Time-travel / snapshot management
    size_t snapshot_history_count() const { return snapshots_.size(); }
    std::shared_ptr<CheckpointSnapshot> get_snapshot_by_id(uint64_t id) const;

private:
    struct RegisteredTensor {
        std::string name;
        void* data_ptr = nullptr;
        size_t size_bytes = 0;
        std::vector<size_t> shape;
        DataType dtype = DataType::Float32;
    };

    uint64_t next_snapshot_id_ = 1;
    std::unordered_map<std::string, RegisteredTensor> registered_tensors_;
    std::vector<std::shared_ptr<CheckpointSnapshot>> snapshots_;
};

} // namespace snapshot
} // namespace openkl
